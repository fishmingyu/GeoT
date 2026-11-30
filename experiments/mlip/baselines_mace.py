"""Size sweep of MACE force-evaluation baselines: how much is left for a whole-step kernel?

For each structure class (rMD17 molecule batches, liquid water, Si diamond)
and size, and each backend (e3nn, cuEquivariance, cuEquivariance with the
fused convolution), the script records

  eager_ms   energy + forces as MACE runs them (median of CUDA-event timings);
  graph_ms   the same captured as one CUDA graph and replayed, where capture
             works (e3nn; cuEquivariance 0.14 invalidates stream capture);
  busy_ms    GPU kernel time per evaluation from the profiler: the time a
             perfect capture of that backend would approach, and the floor a
             whole-step kernel must beat by removing per-kernel and HBM costs;
  kernels    CUDA kernels launched per evaluation.

Every (backend, input) pair runs in a fresh process so that captured-graph
memory pools and allocator state do not carry over. Model as in
profile_mace.py (MACE-OFF23-medium shaped, random weights).

    PYTHONPATH=<mace, e3nn, cuequivariance> python experiments/mlip/baselines_mace.py \
        --rmd17 data/traces/graph_shift/sources --out results/mlip/baselines_mace
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_mace import batch_of, build, crystal, molecules, water  # noqa: E402


def sweep(src: Path):
    out = {}
    for frames in (8, 32, 128, 512):
        out[f"aspirin_x{frames}"] = ("molecules", lambda f=frames: molecules(src, "aspirin", f))
    for n in (100, 1000, 3000, 10000):
        out[f"water_{3 * n}"] = ("water", lambda n=n: water(n))
    for reps in (4, 8, 16):
        out[f"si_{8 * reps ** 3}"] = ("crystal", lambda r=reps: crystal("Si", r))
    return out


def busy(fn, reps=5):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    ev = [e for e in prof.key_averages() if str(e.device_type) == "DeviceType.CUDA"]
    return sum(e.self_device_time_total for e in ev) / reps / 1e3, sum(e.count for e in ev) / reps


def worker(rmd17: Path, backend: str, name: str) -> dict:
    from geot.harness.timing import capture_graph, time_kernel

    dev = torch.device("cuda")
    cls, make = sweep(rmd17)[name]
    model = build(backend, dev, 20.0)
    b = batch_of(make(), dev)
    row = dict(backend=backend, input=name, cls=cls, atoms=int(b["positions"].shape[0]), edges=int(b["edge_index"].shape[1]))
    fn = lambda: model(dict(b), training=False, compute_force=True)["forces"]  # noqa: E731
    try:
        ref = fn().detach().clone()
        row["eager_ms"] = time_kernel(fn, warmup=3, reps=20, min_warmup_ms=200, flush=False).median_ms
        row["busy_ms"], row["kernels"] = busy(fn)
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        if "out of memory" not in str(exc):
            raise
        row["error"] = "out of memory"
        return row
    try:
        g, out = capture_graph(fn)
        g.replay()
        torch.cuda.synchronize()
        row["graph_err"] = float((out - ref).abs().max())
        row["graph_ms"] = time_kernel(g.replay, warmup=3, reps=30, min_warmup_ms=200, flush=False).median_ms
    except Exception as exc:  # noqa: BLE001
        row["graph_error"] = type(exc).__name__
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rmd17", type=Path, required=True)
    p.add_argument("--backends", nargs="+", default=["e3nn", "cueq", "cueq_fused", "oeq_fused"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu-lock", default="results/gpu.lock")
    p.add_argument("--worker", nargs=2, metavar=("BACKEND", "INPUT"), help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        print(json.dumps(worker(args.rmd17, *args.worker)), flush=True)
        return
    import pandas as pd
    from geot.harness.exclusive import gpu_lease, wait_for_exclusive

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with gpu_lease(args.gpu_lock or None):
        for backend in args.backends:
            for name in sweep(args.rmd17):
                wait_for_exclusive(torch.device("cuda"), 1800)
                r = subprocess.run([sys.executable, __file__, "--rmd17", str(args.rmd17), "--out", str(args.out),
                                    "--gpu-lock", "", "--worker", backend, name], capture_output=True, text=True)
                lines = [x for x in r.stdout.splitlines() if x.startswith("{")]
                err = (r.stderr.strip().splitlines() or ["no output"])[-1][:200]
                row = json.loads(lines[-1]) if lines else dict(backend=backend, input=name, error=err)
                rows.append(row)
                print(json.dumps(row), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "baselines.csv", index=False)
    pd.set_option("display.width", 200)
    for col in ("eager_ms", "graph_ms", "busy_ms", "kernels"):
        if col in df:
            print("==", col)
            print(df.pivot(index="input", columns="backend", values=col).round(2).to_string())


if __name__ == "__main__":
    main()
