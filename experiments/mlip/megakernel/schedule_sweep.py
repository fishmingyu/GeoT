"""Does the best backward schedule of the step kernel depend on the structure?

Times one MD step (energy + forces) for every combination of backward chunk
size (edges per chunk) and __launch_bounds__ minimum blocks per SM on
molecule batches, liquid water, Si and Cu, then reports the per-input best
schedule, the best single (static) schedule and its gap to the per-input
oracle: the same oracle-relative measurement as the SpMM portfolio study.

    PYTHONPATH=<mace, e3nn> python experiments/mlip/megakernel/schedule_sweep.py \
        --rmd17 data/traces/graph_shift/sources --out results/mlip/megakernel/schedule_sweep.csv
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2])]
from baselines_mace import sweep  # noqa: E402
from check_full import kernel_inputs  # noqa: E402
from codegen_step import STEP_ORDER, WEIGHT_ORDER, build_step_spec, load_step  # noqa: E402
from profile_mace import batch_of, build, crystal  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rmd17", type=Path, required=True)
    p.add_argument("--chunks", type=int, nargs="+", default=[4, 8, 12, 16, 24, 32])
    p.add_argument("--min-blocks", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    import pandas as pd
    from geot.harness.exclusive import other_gpu_processes, wait_for_exclusive
    from geot.harness.timing import time_kernel

    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = build("e3nn", dev, 20.0)
    st = sweep(args.rmd17)
    inputs = {k: st[k][1]() for k in ("aspirin_x8", "aspirin_x32", "aspirin_x128", "water_300", "water_3000", "si_512", "si_4096")}
    inputs["cu_4000"] = crystal("Cu", 10)
    data = {k: kernel_inputs(batch_of(v, dev)) for k, v in inputs.items()}
    rows = []
    for mb, minb in itertools.product(args.chunks, args.min_blocks):
        smem = 4 * (128 * 16 + mb * (16 + 8 + 3 * 64 + 128 + 4 * 128 + 4 * 16 + 2 * 64 + 8 + 64) + 128 * 4 + 8)
        if smem > 227 * 1024 or smem * minb > 228 * 1024:
            continue
        try:
            spec = build_step_spec(model, mb=mb, min_blocks=minb)
            ext = load_step(spec)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps(dict(chunk=mb, min_blocks=minb, error=type(exc).__name__)), flush=True)
            continue
        W = [spec.tensors[k].to(dev) for k in WEIGHT_ORDER]
        WB = [spec.tensors[k].to(dev) for k in STEP_ORDER]
        gf, gb = int(ext.max_grid()), int(ext.max_grid_bwd())
        for name, K in data.items():
            n = K["pos"].shape[0]

            def step():
                out = ext.forward(K["pos"], K["shift"], K["rowptr"], K["senders"], K["elem"], K["batch"], K["n_graphs"], W, min(gf, n))
                return ext.backward(K["pos"], K["shift"], K["rowptr"], K["senders"], K["elem"], list(out[1:]), WB, min(gb, n),
                                    torch.empty(0, dtype=torch.int64, device=dev))
            step()
            wait_for_exclusive(dev, 3600)
            ms = time_kernel(step, warmup=3, reps=30, min_warmup_ms=100, flush=False).median_ms
            row = dict(chunk=mb, min_blocks=minb, input=name, atoms=n, edges=int(K["senders"].shape[0]), ms=ms,
                       contended=bool(other_gpu_processes(dev)))
            rows.append(row)
            print(json.dumps(row), flush=True)
        ext = None
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    T = df.pivot_table(index="input", columns=["chunk", "min_blocks"], values="ms")
    oracle = T.min(1)
    gaps = (np.exp(np.log(T.div(oracle, axis=0)).mean(0)) - 1).sort_values()
    best = gaps.index[0]
    print("per-input best:", {k: tuple(v) for k, v in T.idxmin(1).items()})
    print("best static schedule", best, f"geomean gap {100 * gaps.iloc[0]:.1f}%")
    print("per-input loss of the static schedule (%):", (100 * (T[best] / oracle - 1)).round(1).to_dict())


if __name__ == "__main__":
    main()
