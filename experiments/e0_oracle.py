"""E0: baselines vs. per-input oracle, plus the coverage curve (feeds E2).

For each input, every known variant is checked against the FP32 reference and
timed; the oracle is the fastest correct one. We report, per variant used as
a static policy, the gap to the oracle (geomean ratio - 1), the p90 ratio and
the failure rate, plus the single best static variant and the greedy-cover
curve over K.

    python experiments/e0_oracle.py spmm --scale small --ogb ogbn-arxiv ogbn-products --crystals
    python experiments/e0_oracle.py moe                       # synthetic routing
    python experiments/e0_oracle.py moe --trace data/traces/qwen35_35b_a3b_*.npz --no-synthetic
    python experiments/e0_oracle.py attn --source sharegpt swe-agent --tokenizer <path>

MoE and decode attention are timed as CUDA-graph replays by default (decode
runs under CUDA graphs in serving engines); SpMM is timed eagerly.
"""
from __future__ import annotations

# FlashInfer's JIT ops are built by the system compiler and need a newer
# libstdc++ than the one conda ships; load the system one first so later
# dlopen()s resolve to it (same SONAME). Must happen before importing torch.
import ctypes
import os

_SYS_STDCXX = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
if os.path.exists(_SYS_STDCXX):
    try:
        ctypes.CDLL(_SYS_STDCXX, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

from geot.harness import best_static, clock_status, oracle_times, static_policy  # noqa: E402
from geot.harness.runner import run_workload, to_matrix  # noqa: E402
from geot.portfolio import greedy_cover, k_for_coverage  # noqa: E402
from geot.workloads import get_workload  # noqa: E402


def spmm_records(args):
    from geot.traces import graphs as G
    from geot.workloads.spmm import records
    gs = [] if args.no_synthetic else G.default_suite(args.scale, seed=args.seed)
    for name in args.ogb or []:
        gs.append(G.load_ogb(name, root=args.data_root))
    if args.crystals:
        gs += [G.crystal_radius_graph("Si", 64_000, 5.0, seed=args.seed),
               G.crystal_radius_graph("Cu", 32_000, 5.0, seed=args.seed),
               G.crystal_radius_graph("Fe", 54_000, 6.0, seed=args.seed),
               G.crystal_radius_graph("NaCl", 64_000, 6.0, seed=args.seed),
               G.water_box_graph(20_000, 5.0, seed=args.seed)]
    if args.spatial_order:  # add Morton-renumbered copies of every graph with atom coordinates
        gs += [G.spatial_order(g) for g in gs if g.coords is not None]
    return records(gs, tuple(args.feat))


def moe_records(args):
    from geot.traces import moe_routing as R
    recs = []
    if args.trace:
        for path in args.trace:
            for phase in args.phase:
                toks = args.tokens or ((1024, 4096, 8192) if phase == "prefill" else (1, 8, 32, 128, 256))
                recs += R.records_from_trace(path, toks, phase=phase, layers=args.layers,
                                             per_setting=args.per_setting, seed=args.seed)
    if not args.trace or not args.no_synthetic:
        recs += R.synthetic_records(args.model, tokens=tuple(args.tokens or (1, 8, 32, 128, 512, 2048, 8192)),
                                    seed=args.seed)
    return recs


BUILTIN_REQUEST_SOURCES = {
    "sharegpt": ("anon8231489123/ShareGPT_Vicuna_unfiltered", "ShareGPT_V3_unfiltered_cleaned_split.json"),
    "swe-agent": ("nebius/SWE-agent-trajectories", "data/train-00000-of-00012.parquet"),
}


def attn_records(args):
    from geot.traces import attn_lengths as A
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
    recs = []
    for src in args.source:
        if src in BUILTIN_REQUEST_SOURCES:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(*BUILTIN_REQUEST_SOURCES[src], repo_type="dataset")
            reader = A.sharegpt_requests if src == "sharegpt" else A.swe_agent_requests
            reqs, name = reader(path, tok, seed=args.seed), src
        elif src.endswith(".json"):
            reqs, name = A.sharegpt_requests(src, tok), Path(src).stem
        elif src.endswith(".jsonl"):
            reqs, name = A.jsonl_requests(src, tok), Path(src).stem
        else:
            reqs, name = A.synthetic_requests(src, args.n_requests, seed=args.seed), src
        recs += A.records_from_requests(reqs, name, n_records=args.per_source, model=args.model,
                                        max_batch=args.max_batch, max_kv_tokens=args.max_kv_tokens,
                                        batch_caps=args.batch_caps, seed=args.seed)
    return recs


def summarize(df, out_dir: Path, meta: dict) -> dict:
    T, inputs, names = to_matrix(df)
    oracle = oracle_times(T)
    per_variant = {}
    for j, n in enumerate(names):
        per_variant[n] = static_policy(T, j, oracle)
    bj, bs = best_static(T)
    steps = greedy_cover(T, k_max=16)
    fam = df.drop_duplicates("variant").set_index("variant")["family"].to_dict()
    summary = {
        **meta,
        "n_inputs": len(inputs),
        "n_variants": len(names),
        "best_static": {"variant": names[bj], **bs},
        "variants": {n: {"family": fam.get(n, ""), **s} for n, s in per_variant.items()},
        "cover_curve": [{"k": s.k, "added": names[s.added], "coverage": s.coverage,
                         "gap": s.gap, "p90_ratio": s.p90_ratio} for s in steps],
        "k_for_95pct_within_5pct": k_for_coverage(steps, 0.95),
        "n_without_oracle": int((~np.isfinite(oracle)).sum()),
        "n_contended": int(df["contended"].fillna(False).astype(bool).sum()) if "contended" in df else 0,
        "timing_modes": (df[df["status"] == "ok"].groupby("variant")["timing_mode"].agg(
            lambda m: ",".join(sorted(set(m)))).to_dict() if "timing_mode" in df else {}),
        "oracle_winner_counts": {names[j]: int(c) for j, c in
                                 zip(*np.unique(np.argmin(T[np.isfinite(oracle)], axis=1),
                                                return_counts=True))},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def print_summary(s: dict) -> None:
    print(f"\n== {s['workload']}: {s['n_inputs']} inputs x {s['n_variants']} variants ==")
    print(f"{'variant':42s} {'family':16s} {'gap':>8s} {'p90':>7s} {'<=5%':>6s} {'fail':>6s}")
    rows = sorted(s["variants"].items(), key=lambda kv: (kv[1]["fail_rate"], kv[1]["gap"]))
    for n, v in rows:
        print(f"{n:42s} {v['family']:16s} {v['gap']:8.3f} {v['p90_ratio']:7.2f} "
              f"{v['within_5pct']:6.2f} {v['fail_rate']:6.2f}")
    b = s["best_static"]
    print(f"\nbest static: {b['variant']}  gap={b['gap']:.3f}  p90={b['p90_ratio']:.2f}")
    print("oracle winners:", s["oracle_winner_counts"])
    print("cover curve (K: coverage / gap):",
          ", ".join(f"{c['k']}:{c['coverage']:.2f}/{c['gap']:.3f}" for c in s["cover_curve"]))
    print("K for 95% of inputs within 5% of oracle:", s["k_for_95pct_within_5pct"])
    if s.get("n_contended"):
        print(f"WARNING: {s['n_contended']} measurements ran while another process was on the GPU")
    eager = sorted(v for v, m in s.get("timing_modes", {}).items() if "eager" in m)
    if s["args"].get("cuda_graph") != "off" and eager:
        print("timed eagerly (not graph-capturable):", eager)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("workload", choices=["spmm", "moe", "attn"])
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--variants", nargs="*", default=None)
    p.add_argument("--no-synthetic", action="store_true")
    p.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B")
    p.add_argument("--gpu-lock", default=os.environ.get("GEOT_GPU_LOCK", "results/gpu.lock"),
                   help="lock file held (flock) for the whole run; '' disables")
    p.add_argument("--exclusive-wait", type=float, default=900.0,
                   help="seconds to wait for other GPU processes to leave before each measurement")
    p.add_argument("--cuda-graph", default=None, choices=["off", "prefer", "require"],
                   help="default: off for spmm, prefer for moe / attn")
    # spmm
    p.add_argument("--scale", default="small", choices=["tiny", "small", "medium"])
    p.add_argument("--feat", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--ogb", nargs="*", default=None)
    p.add_argument("--data-root", default="data/ogb")
    p.add_argument("--crystals", action="store_true", help="add rattled-crystal and water radius graphs")
    p.add_argument("--spatial-order", action="store_true",
                   help="also add copies of atom graphs renumbered along a Morton curve")
    # moe
    p.add_argument("--trace", nargs="*", default=None)
    p.add_argument("--phase", nargs="+", default=["prefill", "decode"])
    p.add_argument("--tokens", type=int, nargs="*", default=None)
    p.add_argument("--layers", type=int, nargs="*", default=None)
    p.add_argument("--per-setting", type=int, default=2)
    # attn
    p.add_argument("--source", nargs="+", default=["chat", "agent"],
                   help="sharegpt | swe-agent | chat | agent (synthetic) | path.json | path.jsonl")
    p.add_argument("--tokenizer", default=None, help="tokenizer for request lengths (default ~4 chars/token)")
    p.add_argument("--n-requests", type=int, default=4000)
    p.add_argument("--per-source", type=int, default=12)
    p.add_argument("--max-batch", type=int, default=256)
    p.add_argument("--max-kv-tokens", type=int, default=2_000_000)
    p.add_argument("--batch-caps", type=int, nargs="*", default=[1, 4, 16, 64, 256])
    args = p.parse_args(argv)
    if args.cuda_graph is None:
        args.cuda_graph = "off" if args.workload == "spmm" else "prefer"

    recs = {"spmm": spmm_records, "moe": moe_records, "attn": attn_records}[args.workload](args)
    w = get_workload(args.workload)
    out_dir = Path(args.out or f"results/e0_{args.workload}_{time.strftime('%Y%m%d_%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(recs)} inputs -> {out_dir}", flush=True)
    from geot.harness.exclusive import gpu_lease
    with gpu_lease(args.gpu_lock or None):
        df = run_workload(w, recs, variant_names=args.variants, seed=args.seed,
                      warmup=args.warmup, reps=args.reps, cuda_graph=args.cuda_graph,
                      exclusive_wait_s=args.exclusive_wait)
    df.to_csv(out_dir / "table.csv", index=False)
    meta = {"workload": args.workload, "args": vars(args), "clock": clock_status(),
            "loadavg_1_5_15": list(os.getloadavg()), "cpus": os.cpu_count()}
    print_summary(summarize(df, out_dir, meta))


if __name__ == "__main__":
    main()
