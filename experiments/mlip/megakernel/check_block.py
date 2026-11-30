"""Correctness and timing of the fused interaction-block kernel against the reference and cuEquivariance.

For each input the script builds the inputs of MACE interaction block 1
(radial edge features, spherical harmonics, random node features), runs the
generated kernel on receiver-sorted edges, checks it against the float64
unrolled reference (`reference.py`), and compares GPU kernel time with the
same block of the fused-convolution cuEquivariance model (radial MLP,
linear_up, fused convolution, linear; the skip connection is excluded on
both sides).

    PYTHONPATH=<mace, e3nn, cuequivariance> python experiments/mlip/megakernel/check_block.py \
        --rmd17 data/traces/graph_shift/sources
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
from codegen import build_spec, load  # noqa: E402
from profile_mace import batch_of, build  # noqa: E402
from reference import block_unrolled  # noqa: E402


def block_inputs(model, b):
    from mace.modules.utils import get_edge_vectors_and_lengths

    vectors, lengths = get_edge_vectors_and_lengths(b["positions"], b["edge_index"], b["shifts"])
    sh = model.spherical_harmonics(vectors)
    feats, cutoff = model.radial_embedding(lengths, b["node_attrs"], b["edge_index"], model.atomic_numbers)
    assert cutoff is None
    return sh, feats


def busy(fn, reps=20):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    ev = [e for e in prof.key_averages() if str(e.device_type) == "DeviceType.CUDA"]
    return sum(e.self_device_time_total for e in ev) / reps / 1e3, sum(e.count for e in ev) / reps


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rmd17", type=Path, required=True)
    p.add_argument("--inputs", nargs="+", default=["aspirin_x8", "aspirin_x32", "aspirin_x128", "water_300", "si_512", "water_3000"])
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    from geot.harness.timing import capture_graph, time_kernel

    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = build("e3nn", dev, 20.0)
    blk = model.interactions[1]
    spec = build_spec(blk)
    ext = load(spec)
    T = {k: v.to(dev).contiguous() for k, v in spec.tensors.items()}
    grid = int(ext.max_grid())
    cue = build("cueq_fused", dev, 20.0)
    cblk = cue.interactions[1]
    rows = []
    structures = sweep(args.rmd17)
    for name in args.inputs:
        b = batch_of(structures[name][1](), dev)
        n = b["positions"].shape[0]
        sh, feats = block_inputs(model, b)
        ei = b["edge_index"]
        order = torch.argsort(ei[1] * n + ei[0])
        snd, rcv = ei[0, order], ei[1, order]
        rowptr = torch.zeros(n + 1, dtype=torch.int32, device=dev)
        rowptr[1:] = torch.cumsum(torch.bincount(rcv, minlength=n), 0).int()
        x = torch.randn(n, 512, device=dev)
        run = lambda: ext.run(x, T["W_up"], rowptr, snd.int().contiguous(), feats[order].contiguous(),  # noqa: E731
                              sh[order].contiguous(), T["W1"], T["W2"], T["W3"], T["W4"], T["W_lin"], min(grid, n))
        out = run()
        with torch.no_grad():
            ref = block_unrolled(blk.double(), x.double(), sh.double(), feats.double(), ei)
            blk.float()
        err = float((out.double() - ref).abs().max() / ref.abs().max())
        t_kernel = time_kernel(run, warmup=3, reps=30, min_warmup_ms=100, flush=False).median_ms
        k_busy, k_n = busy(run)
        g, _ = capture_graph(run)
        t_graph = time_kernel(g.replay, warmup=3, reps=30, min_warmup_ms=100, flush=False).median_ms
        # cuEquivariance block on the same shapes (message path only: linear_up, radial MLP, fused conv, linear)
        csh, cfe = block_inputs(cue, b)
        xc = torch.randn(n, cblk.linear_up.irreps_in.dim, device=dev)

        def cue_msg():
            up = cblk.linear_up(xc)
            w = cblk.conv_tp_weights(cfe)
            m = cblk.conv_tp(up, csh, w, ei)
            return cblk.linear(m) / cblk.avg_num_neighbors
        cue_msg()
        c_busy, c_n = busy(cue_msg)
        c_eager = time_kernel(cue_msg, warmup=3, reps=30, min_warmup_ms=100, flush=False).median_ms
        row = dict(input=name, atoms=int(n), edges=int(ei.shape[1]), rel_err=err, fused_eager_ms=t_kernel,
                   fused_graph_ms=t_graph, fused_busy_ms=k_busy, fused_kernels=k_n, cueq_busy_ms=c_busy,
                   cueq_kernels=c_n, cueq_eager_ms=c_eager)
        rows.append(row)
        print(json.dumps({k: (f"{v:.2e}" if k == "rel_err" else round(v, 4) if isinstance(v, float) else v)
                          for k, v in row.items()}), flush=True)
    if args.out:
        import pandas as pd

        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
