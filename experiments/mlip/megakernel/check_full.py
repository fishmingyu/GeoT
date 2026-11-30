"""Whole-step forward kernel (MACE energy): correctness and timing.

Energies of the generated kernel are compared with MACE's own float32
forward and with the float64 unrolled reference; times are compared with the
energy-only forward of the e3nn backend (captured as a CUDA graph) and the
fused cuEquivariance backend (eager, and its GPU kernel time).

    PYTHONPATH=<mace, e3nn, cuequivariance> python experiments/mlip/megakernel/check_full.py \
        --rmd17 data/traces/graph_shift/sources --out results/mlip/megakernel/check_full_v0.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2])]
from baselines_mace import sweep  # noqa: E402
from check_block import busy  # noqa: E402
from codegen_full import WEIGHT_ORDER, build_full_spec, load_full  # noqa: E402
from profile_mace import batch_of, build  # noqa: E402
from reference_full import energy_unrolled  # noqa: E402


def kernel_inputs(b):
    n = b["positions"].shape[0]
    ei = b["edge_index"]
    order = torch.argsort(ei[1] * n + ei[0])
    rowptr = torch.zeros(n + 1, dtype=torch.int32, device=ei.device)
    rowptr[1:] = torch.cumsum(torch.bincount(ei[1], minlength=n), 0).int()
    return dict(pos=b["positions"].float().contiguous(), shift=b["shifts"][order].float().contiguous(), rowptr=rowptr,
                senders=ei[0, order].int().contiguous(), elem=b["node_attrs"].argmax(1).int().contiguous(),
                batch=b["batch"].int().contiguous(), n_graphs=int(b["batch"].max()) + 1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rmd17", type=Path, required=True)
    p.add_argument("--inputs", nargs="+", default=["aspirin_x8", "aspirin_x32", "aspirin_x128", "water_300", "si_512",
                                                   "water_3000", "si_4096"])
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    from geot.harness.timing import capture_graph, time_kernel

    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = build("e3nn", dev, 20.0)
    spec = build_full_spec(model)
    ext = load_full(spec)
    W = [spec.tensors[k].to(dev) for k in WEIGHT_ORDER]
    grid_max = int(ext.max_grid())
    cue = build("cueq_fused", dev, 20.0)
    ref64 = build("e3nn", dev, 20.0)
    ref64.load_state_dict(model.state_dict())
    ref64 = ref64.double()
    structures = sweep(args.rmd17)
    rows = []
    for name in args.inputs:
        b = batch_of(structures[name][1](), dev)
        K = kernel_inputs(b)
        run = lambda: ext.forward(K["pos"], K["shift"], K["rowptr"], K["senders"], K["elem"], K["batch"],  # noqa: E731
                                  K["n_graphs"], W, min(grid_max, K["pos"].shape[0]))[0]
        e_kernel = run().double()
        with torch.no_grad():
            e_mace = model(dict(b), training=False, compute_force=False)["energy"].double()
            b64 = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in b.items()}
            e_ref = energy_unrolled(ref64, b64)
        scale = float(e_ref.abs().max())
        row = dict(input=name, atoms=int(K["pos"].shape[0]), edges=int(K["senders"].shape[0]),
                   err_vs_fp64=float((e_kernel - e_ref).abs().max()) / scale,
                   mace_fp32_err_vs_fp64=float((e_mace - e_ref).abs().max()) / scale)
        row["kernel_eager_ms"] = time_kernel(run, warmup=3, reps=30, min_warmup_ms=100, flush=False).median_ms
        row["kernel_busy_ms"], row["kernel_launches"] = busy(run)
        g, _ = capture_graph(run)
        row["kernel_graph_ms"] = time_kernel(g.replay, warmup=3, reps=30, min_warmup_ms=100, flush=False).median_ms
        g = None
        with torch.no_grad():
            f_e3nn = lambda: model(dict(b), training=False, compute_force=False)["energy"]  # noqa: E731
            ge, _ = capture_graph(f_e3nn)
            row["e3nn_graph_ms"] = time_kernel(ge.replay, warmup=3, reps=30, min_warmup_ms=100, flush=False).median_ms
            ge = None
            f_cue = lambda: cue(dict(b), training=False, compute_force=False)["energy"]  # noqa: E731
            f_cue()
            row["cueq_eager_ms"] = time_kernel(f_cue, warmup=3, reps=30, min_warmup_ms=100, flush=False).median_ms
            row["cueq_busy_ms"], row["cueq_kernels"] = busy(f_cue)
        rows.append(row)
        print(json.dumps({k: (f"{v:.2e}" if "err" in k else round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
              flush=True)
        torch.cuda.empty_cache()
    if args.out:
        import pandas as pd

        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
