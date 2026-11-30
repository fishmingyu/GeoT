"""Time unit-routed decode attention end to end against dense decode.

One full-attention layer of Qwen3.5-9B shape (4 KV heads x 4 query heads,
head dim 256, bf16). For each batch size, context length, unit size and KV
budget we time, as CUDA-graph replays with L2 flushed:

  router     score all unit summaries (batched matmul, max over query heads)
             and take the top-k units;
  attention  gather the selected units plus 64 sink and 64 recent tokens and
             attend (geot.routing.routed_decode_attention, incl. the merge);
  routed     router + attention, i.e. one decode step of the layer;
  dense      FlashInfer's tensor-core batch decode over the full cache, and
             the same gather kernel reading every token.

Summaries are built once per context (not timed per step; reported
separately as `summary_build_ms`).

    python experiments/seg_routing/bench_routed_decode.py --out results/seg_routing/bench
"""
from __future__ import annotations

import ctypes
import os

_SYS_STDCXX = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"  # FlashInfer JIT ops need the system libstdc++
if os.path.exists(_SYS_STDCXX):
    try:
        ctypes.CDLL(_SYS_STDCXX, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from geot.harness.exclusive import gpu_lease, wait_for_exclusive  # noqa: E402
from geot.harness.timing import capture_graph, clock_status, time_kernel  # noqa: E402
from geot.routing import route_units, routed_decode_attention, unit_summaries  # noqa: E402


def graph_time(fn, reps):
    g, _ = capture_graph(fn)
    return time_kernel(g.replay, warmup=5, reps=reps, min_warmup_ms=100).median_ms


def bench_context(B, L, H, G, D, args, ws, dev, PS=16):
    import flashinfer

    torch.manual_seed(0)
    k = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn(B, H * G, D, device=dev, dtype=torch.bfloat16)
    # dense: FlashInfer over the same cache viewed as 16-token pages
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", use_tensor_cores=True)
    n_pages = L // PS
    indptr = torch.arange(0, (B + 1) * n_pages, n_pages, device=dev, dtype=torch.int32)
    indices = torch.arange(B * n_pages, device=dev, dtype=torch.int32)
    last = torch.full((B,), PS, device=dev, dtype=torch.int32)
    w.plan(indptr, indices, last, H * G, H, D, PS, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    kp, vp = k.view(B * n_pages, PS, H, D), v.view(B * n_pages, PS, H, D)
    dense_fi = graph_time(lambda: w.run(q, (kp, vp)), args.reps)
    all64 = torch.arange(L // 64, device=dev, dtype=torch.int32).repeat(B, H, 1)
    dense_gather = graph_time(lambda: routed_decode_attention(q, k, v, all64, 64, sink=0, recent=0), args.reps)
    rows = []
    for unit, frac in itertools.product(args.units, args.budgets):
        n_sel = max(1, int(frac * L) // unit)
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        summ = unit_summaries(k, unit)
        t1.record()
        torch.cuda.synchronize()
        units = route_units(q, summ, n_sel)
        t_router = graph_time(lambda: route_units(q, summ, n_sel), args.reps)
        t_attn = graph_time(lambda: routed_decode_attention(q, k, v, units, unit), args.reps)
        t_total = graph_time(lambda: routed_decode_attention(q, k, v, route_units(q, summ, n_sel), unit), args.reps)
        r = dict(batch=B, context=L, unit=unit, budget=frac, selected_tokens=n_sel * unit,
                 router_ms=t_router, attention_ms=t_attn, routed_ms=t_total,
                 dense_flashinfer_ms=dense_fi, dense_gather_ms=dense_gather,
                 speedup_vs_flashinfer=dense_fi / t_total, router_share=t_router / t_total,
                 summary_build_ms=t0.elapsed_time(t1), summary_bytes=summ.numel() * summ.element_size(),
                 kv_bytes_read=(128 + n_sel * unit) * H * D * 2 * 2 * B, dense_kv_bytes=L * H * D * 2 * 2 * B)
        rows.append(r)
        print(f"B={B:3d} L={L:6d} unit={unit:3d} budget={frac:.2f}: routed {t_total*1e3:7.1f} us "
              f"(router {t_router*1e3:6.1f}, attn {t_attn*1e3:6.1f}) | dense FlashInfer {dense_fi*1e3:7.1f} us, "
              f"gather-all {dense_gather*1e3:7.1f} us -> {r['speedup_vs_flashinfer']:.2f}x", flush=True)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batch", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--context", type=int, nargs="+", default=[8192, 32768, 131072])
    p.add_argument("--units", type=int, nargs="+", default=[4, 16, 64])
    p.add_argument("--budgets", type=float, nargs="+", default=[0.02, 0.05])
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu-lock", default="results/gpu.lock")
    args = p.parse_args(argv)

    H, G, D = 4, 4, 256
    dev = torch.device("cuda")
    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    with gpu_lease(args.gpu_lock or None):
        wait_for_exclusive(dev, 600)
        ws = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
        for B, L in itertools.product(args.batch, args.context):
            rows += bench_context(B, L, H, G, D, args, ws, dev)
            torch.cuda.empty_cache()
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "bench.csv", index=False)
    (args.out / "meta.json").write_text(json.dumps({"clock": clock_status(), "shape": dict(H=H, G=G, D=D),
                                                    "sink": 64, "recent": 64}, indent=2))
    print(df.pivot_table(index=["batch", "context"], columns=["budget", "unit"], values="speedup_vs_flashinfer").round(2).to_string())


if __name__ == "__main__":
    main()
