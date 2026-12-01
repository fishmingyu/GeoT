"""Energy + forces from the generated kernels (forward + backward launch): correctness and timing.

Forces are compared with MACE's own autograd forces in float32 and float64;
the step time (both launches) with the energy + forces evaluation of the e3nn
backend captured as a CUDA graph and of the fused cuEquivariance backend
(eager and GPU kernel time).

    PYTHONPATH=<mace, e3nn, cuequivariance> python experiments/mlip/megakernel/check_step.py \
        --rmd17 data/traces/graph_shift/sources --out results/mlip/megakernel/check_step_v0.csv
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
from check_full import kernel_inputs  # noqa: E402
from codegen_step import STEP_ORDER, WEIGHT_ORDER, build_step_spec, load_step  # noqa: E402
from profile_mace import batch_of, build  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rmd17", type=Path, required=True)
    p.add_argument("--inputs", nargs="+", default=["aspirin_x8", "aspirin_x32", "aspirin_x128", "water_300", "si_512",
                                                   "water_3000", "si_4096"])
    p.add_argument("--no-baselines", action="store_true")
    p.add_argument("--no-check", action="store_true", help="time only (large inputs where the fp64 reference does not fit)")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    from geot.harness.exclusive import other_gpu_processes, wait_for_exclusive
    from geot.harness.timing import capture_graph, time_kernel

    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = build("e3nn", dev, 20.0)
    spec = build_step_spec(model)
    ext = load_step(spec)
    W = [spec.tensors[k].to(dev) for k in WEIGHT_ORDER]
    WB = [spec.tensors[k].to(dev) for k in STEP_ORDER]
    gf, gb = int(ext.max_grid()), int(ext.max_grid_bwd())
    m64 = build("e3nn", dev, 20.0)
    m64.load_state_dict(model.state_dict())
    m64 = m64.double()
    cue = None if args.no_baselines else build("cueq_fused", dev, 20.0)
    structures = sweep(args.rmd17)
    rows = []
    for name in args.inputs:
        b = batch_of(structures[name][1](), dev)
        K = kernel_inputs(b)
        n = K["pos"].shape[0]

        def step():
            out = ext.forward(K["pos"], K["shift"], K["rowptr"], K["senders"], K["elem"], K["batch"], K["n_graphs"], W, min(gf, n))
            f = ext.backward(K["pos"], K["shift"], K["rowptr"], K["senders"], K["elem"], list(out[1:]), WB, min(gb, n), torch.empty(0, dtype=torch.int64, device=dev))
            return out[0], f
        e_k, f_k = step()
        torch.cuda.synchronize()
        row = dict(input=name, atoms=n, edges=int(K["senders"].shape[0]))
        if args.no_check:
            row["finite"] = bool(torch.isfinite(f_k).all() and torch.isfinite(e_k).all())
        else:
            f32 = model(dict(b), training=False, compute_force=True)["forces"].detach().double()
            b64 = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in b.items()}
            r64 = m64(dict(b64), training=False, compute_force=True)
            f64, e64 = r64["forces"].detach(), r64["energy"].detach()
            scale = float(f64.abs().max())
            row.update(force_err_vs_fp64=float((f_k.double() - f64).abs().max()) / scale,
                       mace_fp32_force_err=float((f32 - f64).abs().max()) / scale,
                       energy_err=float((e_k.double() - e64).abs().max() / e64.abs().max()))
        wait_for_exclusive(dev, 3600)                                  # timings only on an otherwise idle GPU
        row["step_eager_ms"] = time_kernel(step, warmup=3, reps=30, min_warmup_ms=100, flush=False).median_ms
        row["step_busy_ms"], row["step_launches"] = busy(step)
        g, _ = capture_graph(step)
        row["step_graph_ms"] = time_kernel(g.replay, warmup=3, reps=30, min_warmup_ms=100, flush=False).median_ms
        g = None
        if not args.no_baselines:
            fe = lambda: model(dict(b), training=False, compute_force=True)["forces"]  # noqa: E731
            ge, _ = capture_graph(fe)
            row["e3nn_graph_ms"] = time_kernel(ge.replay, warmup=3, reps=30, min_warmup_ms=100, flush=False).median_ms
            ge = None
            fc = lambda: cue(dict(b), training=False, compute_force=True)["forces"]  # noqa: E731
            fc()
            row["cueq_eager_ms"] = time_kernel(fc, warmup=3, reps=30, min_warmup_ms=100, flush=False).median_ms
            row["cueq_busy_ms"], row["cueq_kernels"] = busy(fc)
        row["contended"] = bool(other_gpu_processes(dev))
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
