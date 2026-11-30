"""Sweep tile size, warps, pipeline stages and split count of the routed-attention kernel.

Times `routed_decode_attention` alone (no router) as CUDA-graph replays on a
few representative cases and reports the best configuration per case and the
achieved KV bandwidth.

    python experiments/seg_routing/tune_routed_kernel.py --out results/seg_routing/tune
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from geot.harness.exclusive import gpu_lease, wait_for_exclusive  # noqa: E402
from geot.harness.timing import capture_graph, time_kernel  # noqa: E402
from geot.routing import route_units, routed_decode_attention, unit_summaries  # noqa: E402

CASES = [  # (batch, context, unit, budget); budget None = read every token
    (1, 32768, 16, 0.05), (8, 32768, 16, 0.05), (32, 131072, 16, 0.05), (8, 32768, 64, None)]
GRID = dict(block_tokens=(32, 64, 128), num_warps=(4, 8), num_stages=(2, 3, 4), programs_per_sm=(2, 4, 8))


def time_case(B, L, unit, budget, H=4, G=4, D=256, reps=30):
    torch.manual_seed(0)
    dev = torch.device("cuda")
    k = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn(B, H * G, D, device=dev, dtype=torch.bfloat16)
    if budget is None:
        units, sink, recent = torch.arange(L // unit, device=dev, dtype=torch.int32).repeat(B, H, 1), 0, 0
    else:
        units, sink, recent = route_units(q, unit_summaries(k, unit), max(1, int(budget * L) // unit)), 64, 64
    kv_bytes = (sink + recent + units.shape[-1] * unit) * H * D * 2 * 2 * B
    out = []
    for cfg in (dict(zip(GRID, vals)) for vals in itertools.product(*GRID.values())):
        try:
            g, _ = capture_graph(lambda: routed_decode_attention(q, k, v, units, unit, sink=sink, recent=recent, **cfg))
            t = time_kernel(g.replay, warmup=5, reps=reps).median_ms
        except Exception as exc:  # e.g. out of shared memory for big tiles
            out.append(dict(cfg, ms=float("inf"), error=type(exc).__name__))
            continue
        out.append(dict(cfg, ms=t, tb_per_s=kv_bytes / (t * 1e-3) / 1e12))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu-lock", default="results/gpu.lock")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    report = []
    with gpu_lease(args.gpu_lock or None):
        wait_for_exclusive(torch.device("cuda"), 600)
        for B, L, unit, budget in CASES:
            res = time_case(B, L, unit, budget)
            default = next(r for r in res if r["block_tokens"] == 64 and r["num_warps"] == 4
                           and r["num_stages"] == 3 and r["programs_per_sm"] == 2)
            best = min(res, key=lambda r: r["ms"])
            report.append(dict(batch=B, context=L, unit=unit, budget=budget, default=default, best=best,
                               all=res))
            print(f"B={B} L={L} unit={unit} budget={budget}: default {default['ms']*1e3:.1f} us "
                  f"({default.get('tb_per_s', 0):.2f} TB/s) -> best {best['ms']*1e3:.1f} us "
                  f"({best.get('tb_per_s', 0):.2f} TB/s) with "
                  f"{ {k: best[k] for k in GRID} }", flush=True)
            torch.cuda.empty_cache()
    (args.out / "tune.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
