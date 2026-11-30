"""Estimate the intrinsic floating-point work of one MACE force evaluation.

Equivariant operations (convolution, linear layers, symmetric contraction)
are counted from the cuEquivariance polynomial descriptors the model
executes (`flop(batch)`, batch = rows of the largest tensor input), and the
remaining dense matrix products (radial MLPs, readout) with PyTorch's
FlopCounterMode. The forward + backward (forces) total is estimated as 3x
the forward work. This counts the work the structured kernels perform, not
the much larger dense einsums of the e3nn implementation.

    PYTHONPATH=<mace, e3nn, cuequivariance> python experiments/mlip/flops_mace.py \
        --rmd17 data/traces/graph_shift/sources --out results/mlip/flops_mace.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines_mace import sweep  # noqa: E402
from profile_mace import batch_of, build  # noqa: E402


def tensors(x):
    if torch.is_tensor(x):
        yield x
    elif isinstance(x, (list, tuple)):
        for y in x:
            yield from tensors(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from tensors(y)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rmd17", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    import pandas as pd
    from torch.utils.flop_counter import FlopCounterMode

    dev = torch.device("cuda")
    model = build("cueq_fused", dev, 20.0)
    seen = []
    for name, m in model.named_modules():
        poly = getattr(m, "_polynomial_orig", None) or getattr(m, "etp", None)
        if poly is None or not hasattr(poly, "flop"):
            continue

        def hook(mod, inp, out, name=name, poly=poly):
            rows = [t.shape[0] for t in tensors(inp) if t.dim() >= 2]
            seen.append((name, max(rows) if rows else 1, poly.flop(max(rows) if rows else 1)))
        m.register_forward_hook(hook)
    rows = []
    for key, (cls, make) in sweep(args.rmd17).items():
        b = batch_of(make(), dev)
        seen.clear()
        with FlopCounterMode(display=False) as fc:
            model(dict(b), training=False, compute_force=False)
        # a polynomial module may wrap another one (e.g. f and f.m): keep the outermost of nested names
        names = [s[0] for s in seen]
        outer = [s for s in seen if not any(s[0] != o and s[0].startswith(o + ".") for o in names)]
        equiv = sum(s[2] for s in outer)
        dense = fc.get_total_flops()
        rows.append(dict(input=key, cls=cls, atoms=int(b["positions"].shape[0]), edges=int(b["edge_index"].shape[1]),
                         fwd_dense_gflop=dense / 1e9, fwd_equivariant_gflop=equiv / 1e9,
                         fwd_bwd_gflop_est=3 * (dense + equiv) / 1e9))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    df["ms_at_30tflops"] = df.fwd_bwd_gflop_est / 30
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
