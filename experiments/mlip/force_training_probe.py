"""Where does a MACE force-training step spend its time? (go / no-go probe for a fused double backward)

Training an interatomic potential on forces differentiates the forces
F = -dE/dx with respect to the weights, so every step runs a double
backward. For each backend (e3nn, cuEquivariance, fused cuEquivariance,
OpenEquivariance) and input, in a fresh process per pair, the script records

  inf_*     energy + forces, as in inference (training=False);
  fcg_*     energy + forces with create_graph=True (the forward half of a step);
  train_*   the full step: energy + forces with create_graph, an energy + force
            loss, and loss.backward() into the weights (no optimizer);

each as eager median time, profiler busy time (summed kernel time, what a
perfect CUDA-graph capture would approach) and kernel count. It also records
the step's kernel-time categories and top kernels, peak memory, the step's
FLOPs as counted by PyTorch on the e3nn backend (the same math for every
backend), and a central-difference check of the weight gradient along its
own direction (does the backend's double backward give the right gradient?).

    PYTHONPATH=<mace, e3nn, cuequivariance[, openequivariance]> python experiments/mlip/force_training_probe.py \
        --rmd17 data/traces/graph_shift/sources --out results/mlip/force_training_probe
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from baselines_mace import busy, sweep  # noqa: E402
from profile_mace import batch_of, breakdown, build  # noqa: E402

class OpFlops(TorchDispatchMode):
    """FLOPs of matmul-like aten ops (PyTorch's flop registry), without FlopCounterMode's module hooks,
    which break the autograd.grad call inside MACE's forward."""

    def __init__(self):
        super().__init__()
        self.total = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        from torch.utils.flop_counter import flop_registry

        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        f = flop_registry.get(func._overloadpacket)
        if f is not None:
            self.total += f(*args, **kwargs, out_val=out)
        return out


INPUTS = ["aspirin_x8", "aspirin_x32", "aspirin_x128", "water_300", "si_512", "water_3000", "si_4096"]


def worker(rmd17: Path, backend: str, name: str) -> dict:
    from geot.harness.timing import time_kernel

    dev = torch.device("cuda")
    cls, make = sweep(rmd17)[name]
    model = build(backend, dev, 20.0)
    b = batch_of(make(), dev)
    n = int(b["positions"].shape[0])
    row = dict(backend=backend, input=name, cls=cls, atoms=n, edges=int(b["edge_index"].shape[1]))
    g = torch.Generator(device=dev).manual_seed(1)
    e_ref = torch.randn(int(b["ptr"].numel() - 1), generator=g, device=dev)
    f_ref = 0.1 * torch.randn(n, 3, generator=g, device=dev)
    params = [p for p in model.parameters() if p.requires_grad]
    row["n_params"] = sum(p.numel() for p in params)

    def loss_fn():
        out = model(dict(b), training=True, compute_force=True)
        return ((out["energy"] - e_ref) ** 2).mean() + 10.0 * ((out["forces"] - f_ref) ** 2).mean()

    def train():
        for p in params:
            p.grad = None
        loss = loss_fn()
        loss.backward()
        return loss

    phases = {"inf": lambda: model(dict(b), training=False, compute_force=True)["forces"],
              "fcg": lambda: model(dict(b), training=True, compute_force=True)["forces"],
              "train": train}
    for ph, fn in phases.items():
        try:
            fn()
            torch.cuda.synchronize()
            row[f"{ph}_ms"] = time_kernel(fn, warmup=3, reps=15, min_warmup_ms=200, flush=False).median_ms
            row[f"{ph}_busy_ms"], row[f"{ph}_kernels"] = busy(fn)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).splitlines()[0][:160] if str(exc) else type(exc).__name__
            row[f"{ph}_error"] = f"{type(exc).__name__}: {msg}"
            if "out of memory" in msg:
                torch.cuda.empty_cache()
    if "train_ms" not in row:
        return row
    torch.cuda.reset_peak_memory_stats()
    train()
    torch.cuda.synchronize()
    row["train_peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    cats, top = breakdown(train, reps=3)
    row["train_share"] = {k: round(v, 3) for k, v in cats.items()}
    row["train_top"] = top
    if backend == "e3nn":
        fc = OpFlops()
        with fc:
            train()
        row["train_gflop_counted"] = fc.total / 1e9
    # gradient check: d/de L(theta + e * u) at e = 0 should equal |grad| for u = grad / |grad|
    loss0 = float(train())
    grad = torch.cat([p.grad.reshape(-1) for p in params if p.grad is not None]).double()
    gnorm = float(grad.norm())
    row["loss"], row["grad_norm"] = loss0, gnorm
    u = [(p.grad / gnorm).detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
    eps = 1e-3
    vals = []
    for s in (eps, -eps):                     # forces need autograd, so only the weight updates are under no_grad
        with torch.no_grad():
            for p, d in zip(params, u):
                p.add_(s * d)
        vals.append(float(loss_fn().detach()))
        with torch.no_grad():
            for p, d in zip(params, u):
                p.sub_(s * d)
    fd = (vals[0] - vals[1]) / (2 * eps)
    row["grad_check_rel_err"] = abs(fd - gnorm) / gnorm
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rmd17", type=Path, required=True)
    p.add_argument("--backends", nargs="+", default=["e3nn", "cueq", "cueq_fused", "oeq_fused"])
    p.add_argument("--inputs", nargs="+", default=INPUTS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-wait-s", type=float, default=4 * 3600)
    p.add_argument("--worker", nargs=2, metavar=("BACKEND", "INPUT"), help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        print(json.dumps(worker(args.rmd17, *args.worker)), flush=True)
        return
    import pandas as pd
    from geot.harness.exclusive import other_gpu_processes, wait_for_exclusive

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    dev = torch.device("cuda")
    for backend in args.backends:
        for name in args.inputs:
            wait_for_exclusive(dev, args.max_wait_s)
            r = subprocess.run([sys.executable, __file__, "--rmd17", str(args.rmd17), "--out", str(args.out),
                                "--worker", backend, name], capture_output=True, text=True)
            lines = [x for x in r.stdout.splitlines() if x.startswith("{")]
            err = (r.stderr.strip().splitlines() or ["no output"])[-1][:200]
            row = json.loads(lines[-1]) if lines else dict(backend=backend, input=name, error=err)
            row["contended"] = bool(other_gpu_processes(dev))
            rows.append(row)
            print(json.dumps(row), flush=True)
            (args.out / "rows.jsonl").open("a").write(json.dumps(row) + "\n")
    df = pd.DataFrame(rows)
    df.drop(columns=[c for c in ("train_share", "train_top") if c in df]).to_csv(args.out / "probe.csv", index=False)
    pd.set_option("display.width", 220)
    for col in ("train_busy_ms", "fcg_busy_ms", "inf_busy_ms", "train_ms", "grad_check_rel_err"):
        if col in df:
            print("==", col)
            print(df.pivot(index="input", columns="backend", values=col).round(4).to_string())


if __name__ == "__main__":
    main()
