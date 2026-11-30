"""Unrolled reference for one MACE interaction block: the exact math a fused kernel must implement.

Everything is read from the e3nn modules of a MACE model (instructions,
path weights, Wigner 3j coefficients, linear-layer weights) and evaluated
with plain einsums, then compared with the modules themselves:

  linear_up      e3nn o3.Linear, one weight matrix per irrep type
  conv_tp        channel-wise ("uvu") tensor product with per-edge weights:
                 out[i_out][e, u, k] += path_weight * w[e, path, u] *
                                        sum_ij x1[e, u, i] x2[e, j] C(l1, l2, l3)[i, j, k]
  scatter        sum of messages over edges into their receiving atom
  linear         e3nn o3.Linear on the message irreps, divided by avg_num_neighbors

Layout is e3nn "mul_ir": a block of irrep (mul, l) stores mul copies of the
2l+1 components contiguously, index u * (2l + 1) + i.

    PYTHONPATH=<mace, e3nn> python experiments/mlip/megakernel/reference.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def blocks(irreps):
    """[(start, mul, l)] for each irrep block of an e3nn Irreps."""
    out, start = [], 0
    for mul, ir in irreps:
        out.append((start, mul, ir.l))
        start += mul * (2 * ir.l + 1)
    return out


def tp_unrolled(tp, x1, x2, w):
    """Channel-wise tensor product of an e3nn TensorProduct, from its instructions."""
    from e3nn import o3

    b1, b2, bo = blocks(tp.irreps_in1), blocks(tp.irreps_in2), blocks(tp.irreps_out)
    E = x1.shape[0]
    out = x1.new_zeros(E, tp.irreps_out.dim)
    woff = 0
    for ins in tp.instructions:
        assert ins.connection_mode == "uvu" and ins.has_weight
        s1, m1, l1 = b1[ins.i_in1]
        s2, m2, l2 = b2[ins.i_in2]
        so, mo, lo = bo[ins.i_out]
        a = x1[:, s1:s1 + m1 * (2 * l1 + 1)].view(E, m1, 2 * l1 + 1)
        b = x2[:, s2:s2 + m2 * (2 * l2 + 1)].view(E, m2, 2 * l2 + 1)[:, 0]
        ww = w[:, woff:woff + m1]
        woff += m1
        C = o3.wigner_3j(l1, l2, lo, dtype=x1.dtype, device=x1.device)
        blk = ins.path_weight * torch.einsum("eu,eui,ej,ijk->euk", ww, a, b, C)
        out[:, so:so + mo * (2 * lo + 1)] += blk.reshape(E, -1)
    assert woff == w.shape[1]
    return out


def linear_unrolled(lin, x):
    """e3nn o3.Linear: per instruction, y_out[:, v, k] += path_weight * sum_u x_in[:, u, k] W[u, v]."""
    bi, bo = blocks(lin.irreps_in), blocks(lin.irreps_out)
    N = x.shape[0]
    y = x.new_zeros(N, lin.irreps_out.dim)
    woff = 0
    for ins in lin.instructions:
        si, mi, li = bi[ins.i_in]
        so, mo, lo = bo[ins.i_out]
        W = lin.weight[woff:woff + mi * mo].view(mi, mo)
        woff += mi * mo
        xi = x[:, si:si + mi * (2 * li + 1)].view(N, mi, 2 * li + 1)
        y[:, so:so + mo * (2 * lo + 1)] += (ins.path_weight * torch.einsum("nuk,uv->nvk", xi, W)).reshape(N, -1)
    if lin.bias.numel():
        raise NotImplementedError("biases are not used by MACE's equivariant linears")
    return y


def block_unrolled(blk, node_feats, edge_attrs, edge_feats, edge_index):
    """Message part of RealAgnosticResidualInteractionBlock (everything except the skip connection)."""
    up = linear_unrolled(blk.linear_up, node_feats)
    w = blk.conv_tp_weights(edge_feats)
    msg = tp_unrolled(blk.conv_tp, up[edge_index[0]], edge_attrs, w)
    agg = torch.zeros(node_feats.shape[0], msg.shape[1], device=msg.device, dtype=msg.dtype).index_add_(0, edge_index[1], msg)
    return linear_unrolled(blk.linear, agg) / blk.avg_num_neighbors


def main():
    from baselines_mace import sweep
    from profile_mace import batch_of, build

    torch.manual_seed(0)
    dev = torch.device("cuda")
    model = build("e3nn", dev, 20.0).double()
    b = batch_of(sweep(Path("data/traces/graph_shift/sources"))["aspirin_x32"][1](), dev)
    b = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in b.items()}
    # inputs of interaction block 1 exactly as MACE computes them
    from mace.modules.utils import get_edge_vectors_and_lengths

    vectors, lengths = get_edge_vectors_and_lengths(b["positions"], b["edge_index"], b["shifts"])
    edge_attrs = model.spherical_harmonics(vectors)
    edge_feats, cutoff = model.radial_embedding(lengths, b["node_attrs"], b["edge_index"], model.atomic_numbers)
    blk = model.interactions[1]
    node_feats = torch.randn(b["positions"].shape[0], blk.linear_up.irreps_in.dim, device=dev, dtype=torch.float64)
    with torch.no_grad():
        up_ref = blk.linear_up(node_feats)
        up = linear_unrolled(blk.linear_up, node_feats)
        w = blk.conv_tp_weights(edge_feats)
        if cutoff is not None:
            w = w * cutoff
        x1 = up_ref[b["edge_index"][0]]
        tp_ref = blk.conv_tp(x1, edge_attrs, w)
        tp_un = tp_unrolled(blk.conv_tp, x1, edge_attrs, w)
        msg_ref, _ = blk(node_attrs=b["node_attrs"], node_feats=node_feats, edge_attrs=edge_attrs,
                         edge_feats=edge_feats, edge_index=b["edge_index"], cutoff=cutoff)
        up2 = linear_unrolled(blk.linear_up, node_feats)
        m = tp_unrolled(blk.conv_tp, up2[b["edge_index"][0]], edge_attrs, w)
        agg = torch.zeros(node_feats.shape[0], m.shape[1], device=dev, dtype=m.dtype).index_add_(0, b["edge_index"][1], m)
        msg_un = linear_unrolled(blk.linear, agg) / blk.avg_num_neighbors
    rel = lambda a, r: float((a - r).abs().max() / r.abs().max())  # noqa: E731
    print(f"linear_up   max rel err {rel(up, up_ref):.2e}")
    print(f"conv_tp     max rel err {rel(tp_un, tp_ref):.2e}")
    # the block returns reshape_irreps(message): [N, mul, sum_l (2l+1)], channel-major within each irrep
    N = msg_un.shape[0]
    parts = [msg_un[:, st:st + mul * (2 * l + 1)].view(N, mul, 2 * l + 1) for st, mul, l in blocks(blk.linear.irreps_out)]
    msg_un_r = torch.cat(parts, -1)
    print(f"block msg   max rel err {rel(msg_un_r, msg_ref):.2e}  (cutoff passed separately: {cutoff is not None})")


if __name__ == "__main__":
    main()
