"""Does the best schedule for MACE's equivariant convolution depend on the structure?

The convolution of MACE's second interaction block (node irreps
128x0e+128x1o, edge spherical harmonics up to l=3, per-edge radial weights,
messages scatter-summed to the receiving atom) is timed on the edge sets of
molecule batches, liquid water and Si crystals with five schedules:

  e3nn            gather + e3nn tensor product + scatter_sum
  cueq            gather + cuEquivariance channel-wise tensor product + scatter_sum
  cueq_fused      cuEquivariance segmented polynomial with gather / scatter indices
  oeq_atomic      OpenEquivariance fused convolution, atomic accumulation
  oeq_sorted      OpenEquivariance fused convolution, receiver-sorted (deterministic) reduction

For forward and forward + backward (forces need gradients through the
convolution) the script reports GPU kernel time per call from the profiler,
so that schedules compare on kernel efficiency whether or not they can be
captured in a CUDA graph, plus eager wall time.

    PYTHONPATH=<mace, e3nn, cuequivariance, openequivariance> python experiments/mlip/conv_schedules.py \
        --rmd17 data/traces/graph_shift/sources --out results/mlip/conv_schedules
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines_mace import sweep  # noqa: E402
from profile_mace import batch_of  # noqa: E402

SCHEDULES = ["e3nn", "cueq", "cueq_fused", "oeq_atomic", "oeq_sorted"]


def problem():
    from e3nn import o3
    from mace.modules.irreps_tools import tp_out_irreps_with_instructions

    node = o3.Irreps("128x0e+128x1o")
    sh = o3.Irreps.spherical_harmonics(3)
    target = (sh * 128).sort()[0].simplify()
    mid, instructions = tp_out_irreps_with_instructions(node, sh, target)
    return node, sh, mid, instructions


def make(schedule):
    """Return (module, call) where call(X, Y, W, edge_index, extras) runs one convolution."""
    from mace.modules.wrapper_ops import CuEquivarianceConfig, TensorProduct
    from mace.tools.scatter import scatter_sum

    node, sh, mid, ins = problem()
    if schedule in ("e3nn", "cueq"):
        cfg = CuEquivarianceConfig(enabled=True, layout="mul_ir", group="O3_e3nn", optimize_all=True) if schedule == "cueq" else None
        tp = TensorProduct(node, sh, mid, instructions=ins, shared_weights=False, internal_weights=False, cueq_config=cfg)

        def call(X, Y, W, ei, extras):
            return scatter_sum(src=tp(X[ei[0]], Y, W), index=ei[1], dim=0, dim_size=X.shape[0])
        return tp, call
    if schedule == "cueq_fused":
        cfg = CuEquivarianceConfig(enabled=True, layout="mul_ir", group="O3_e3nn", optimize_all=True, conv_fusion=True)
        tp = TensorProduct(node, sh, mid, instructions=ins, shared_weights=False, internal_weights=False, cueq_config=cfg)
        return tp, (lambda X, Y, W, ei, extras: tp(X, Y, W, ei))
    import openequivariance as oeq

    tpp = oeq.TPProblem(node, sh, mid, ins, shared_weights=False, internal_weights=False,
                        irrep_dtype=np.float32, weight_dtype=np.float32)
    conv = oeq.TensorProductConv(tpp, deterministic=schedule == "oeq_sorted")
    if schedule == "oeq_atomic":
        return conv, (lambda X, Y, W, ei, extras: conv(X, Y, W, ei[1], ei[0]))
    return conv, (lambda X, Y, W, ei, extras: conv(X, Y, W, extras["rows"], extras["cols"], extras["perm"]))


def weight_numel(mod):
    for attr in ("weight_numel",):
        if hasattr(mod, attr):
            return int(getattr(mod, attr))
    return int(mod.input_args["problem"].weight_numel)


def busy(fn, reps=10):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    ev = [e for e in prof.key_averages() if str(e.device_type) == "DeviceType.CUDA"]
    return sum(e.self_device_time_total for e in ev) / reps / 1e3


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rmd17", type=Path, required=True)
    p.add_argument("--inputs", nargs="+", default=["aspirin_x32", "aspirin_x512", "water_3000", "water_9000", "si_4096", "si_32768"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu-lock", default="results/gpu.lock")
    args = p.parse_args(argv)
    import pandas as pd
    from geot.harness.exclusive import gpu_lease, wait_for_exclusive
    from geot.harness.timing import time_kernel

    dev = torch.device("cuda")
    structures = sweep(args.rmd17)
    node, sh, mid, _ = problem()
    mods = {s: make(s) for s in SCHEDULES}
    for m, _ in mods.values():
        if isinstance(m, torch.nn.Module):
            m.to(dev)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with gpu_lease(args.gpu_lock or None):
        wait_for_exclusive(dev, 1800)
        for name in args.inputs:
            b = batch_of(structures[name][1](), dev)
            ei, n = b["edge_index"], b["positions"].shape[0]
            order = torch.argsort(ei[1] * n + ei[0])                      # receiver-major order for the sorted schedule
            ei_s = ei[:, order]
            perm = torch.argsort(ei_s[0] * n + ei_s[1])                   # transposes receiver-major to sender-major
            g = torch.Generator(device=dev).manual_seed(0)
            X = torch.randn(n, node.dim, device=dev, generator=g)
            Y = torch.randn(ei.shape[1], sh.dim, device=dev, generator=g)
            ref = None
            for s in SCHEDULES:
                mod, call = mods[s]
                W = torch.randn(ei.shape[1], weight_numel(mod), device=dev, generator=torch.Generator(device=dev).manual_seed(1))
                use_ei, Ys, Ws = (ei_s, Y[order], W[order]) if s == "oeq_sorted" else (ei, Y, W)
                extras = dict(rows=ei_s[1].contiguous(), cols=ei_s[0].contiguous(), perm=perm)
                Xg, Yg, Wg = (t.detach().clone().requires_grad_(True) for t in (X, Ys, Ws))
                fwd = lambda: call(X, Ys, Ws, use_ei, extras)  # noqa: E731

                def fwd_bwd():
                    out = call(Xg, Yg, Wg, use_ei, extras)
                    return torch.autograd.grad(out, (Xg, Yg, Wg), grad_outputs=torch.ones_like(out))
                row = dict(input=name, schedule=s, atoms=int(n), edges=int(ei.shape[1]))
                try:
                    out = fwd()
                    if ref is None and s == "e3nn":
                        ref = out.detach()
                    row["fwd_busy_ms"] = busy(fwd)
                    row["fwd_eager_ms"] = time_kernel(fwd, warmup=3, reps=20, flush=False).median_ms
                    fwd_bwd()
                    row["fb_busy_ms"] = busy(fwd_bwd)
                    row["fb_eager_ms"] = time_kernel(fwd_bwd, warmup=3, reps=20, flush=False).median_ms
                except Exception as exc:  # noqa: BLE001
                    row["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
                rows.append(row)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "conv_schedules.csv", index=False)
    pd.set_option("display.width", 200)
    for col in ("fwd_busy_ms", "fb_busy_ms"):
        if col in df:
            t = df.pivot(index="input", columns="schedule", values=col)
            print("==", col)
            print(t.round(3).to_string())
            print("best:", t.idxmin(axis=1).to_dict())


if __name__ == "__main__":
    main()
