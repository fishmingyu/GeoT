"""Unrolled reference for the whole MACE energy (forward pass): the spec for the whole-step kernel.

Extends reference.py from one interaction block to the full model:

  node embedding     o3.Linear on the one-hot element attributes
  per layer i        interaction block (linear_up, radial MLP, channel-wise
                     tensor product, receiver sum, linear / avg) and skip
                     connection sc = FullyConnectedTensorProduct(h, attrs);
                     product block: symmetric contraction of the message,
                       out[b, c, m] = sum_nu sum U_nu[m, i1..i_nu, k] w_nu[e_b, k, c] x[b, c, i1] ... x[b, c, i_nu]
                     evaluated term by term over the nonzeros of U, then
                     o3.Linear and + sc
  readouts           linear (layer 0) and MLP with normalized SiLU (last layer)
  energy             per-structure sum of atomic energies E0 and readouts

Spherical harmonics and the radial basis are taken from the model's own
modules here; the kernel will need them as explicit formulas later.

    PYTHONPATH=<mace, e3nn> python experiments/mlip/megakernel/reference_full.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2])]
from reference import blocks, linear_unrolled, tp_unrolled  # noqa: E402


def fctp_unrolled(fctp, x1, x2):
    """e3nn FullyConnectedTensorProduct ("uvw"): out[w, k] += pw sum_{u,v,i,j} W[u, v, w] x1[u, i] x2[v, j] C[i, j, k]."""
    from e3nn import o3

    b1, b2, bo = blocks(fctp.irreps_in1), blocks(fctp.irreps_in2), blocks(fctp.irreps_out)
    N = x1.shape[0]
    out = x1.new_zeros(N, fctp.irreps_out.dim)
    woff = 0
    for ins in fctp.instructions:
        assert ins.connection_mode == "uvw" and ins.has_weight
        s1, m1, l1 = b1[ins.i_in1]
        s2, m2, l2 = b2[ins.i_in2]
        so, mo, lo = bo[ins.i_out]
        W = fctp.weight[woff:woff + m1 * m2 * mo].view(m1, m2, mo)
        woff += m1 * m2 * mo
        a = x1[:, s1:s1 + m1 * (2 * l1 + 1)].view(N, m1, 2 * l1 + 1)
        b = x2[:, s2:s2 + m2 * (2 * l2 + 1)].view(N, m2, 2 * l2 + 1)
        C = o3.wigner_3j(l1, l2, lo, dtype=x1.dtype, device=x1.device)
        blk = ins.path_weight * torch.einsum("uvw,nui,nvj,ijk->nwk", W, a, b, C)
        out[:, so:so + mo * (2 * lo + 1)] += blk.reshape(N, -1)
    return out


def contraction_terms(con):
    """For one Contraction module: [(nu, U nonzero indices [nnz, nu + 2] as (m, i1..i_nu, k), values, weight)]."""
    terms = []
    for nu in range(1, con.correlation + 1):
        U = con.U_tensors(nu)
        if U.dim() == nu + 1:                       # scalar output: no m axis
            U = U.unsqueeze(0)
        nz = U.nonzero()
        w = con.weights_max if nu == con.correlation else con.weights[con.correlation - nu - 1]
        terms.append((nu, nz, U[tuple(nz.T)], w))
    return terms


def symmetric_contraction_unrolled(sc, x, attrs):
    """x: [N, channels, 16] (MACE reshaped layout); attrs one-hot [N, n_elements] -> [N, channels * sum(2l+1)] mul_ir."""
    e = attrs.argmax(1)
    outs = []
    for con in sc.contractions:
        M = None
        for nu, nz, vals, w in contraction_terms(con):
            mono = vals.to(x.dtype)
            prod = x[:, :, nz[:, 1]]
            for j in range(2, nu + 1):
                prod = prod * x[:, :, nz[:, j]]
            contrib = prod * mono                                        # [N, C, nnz]
            wk = w[e][:, nz[:, -1], :].permute(0, 2, 1).to(x.dtype)       # [N, C, nnz]
            m_dim = int(nz[:, 0].max()) + 1
            acc = x.new_zeros(x.shape[0], x.shape[1], m_dim)
            acc.index_add_(2, nz[:, 0], contrib * wk)
            M = acc if M is None else M + acc
        outs.append(M.reshape(x.shape[0], -1))                           # channel-major: [c, m] -> mul_ir for this irrep
    return torch.cat(outs, -1)


def to_reshaped(x, irreps):
    """mul_ir [N, sum mul (2l+1)] -> MACE reshape_irreps layout [N, mul, sum (2l+1)]."""
    N = x.shape[0]
    return torch.cat([x[:, s:s + m * (2 * l + 1)].view(N, m, 2 * l + 1) for s, m, l in blocks(irreps)], -1)


def readout_unrolled(r, h):
    if hasattr(r, "linear_1"):
        z = linear_unrolled(r.linear_1, h)
        z = r.non_linearity(z)                 # e3nn Activation: normalized SiLU on 16x0e
        return linear_unrolled(r.linear_2, z)
    return linear_unrolled(r.linear, h)


def energy_unrolled(model, b):
    from mace.modules.utils import get_edge_vectors_and_lengths

    vectors, lengths = get_edge_vectors_and_lengths(b["positions"], b["edge_index"], b["shifts"])
    sh = model.spherical_harmonics(vectors)
    feats, cutoff = model.radial_embedding(lengths, b["node_attrs"], b["edge_index"], model.atomic_numbers)
    assert cutoff is None
    attrs = b["node_attrs"]
    ei = b["edge_index"]
    h = linear_unrolled(model.node_embedding.linear, attrs)
    node_e = (attrs @ model.atomic_energies_fn.atomic_energies.to(attrs.dtype).reshape(-1, 1)).squeeze(-1)
    for i, (blk, prod) in enumerate(zip(model.interactions, model.products)):
        sc = fctp_unrolled(blk.skip_tp, h, attrs)
        up = linear_unrolled(blk.linear_up, h)
        w = blk.conv_tp_weights(feats)
        msg = tp_unrolled(blk.conv_tp, up[ei[0]], sh, w)
        agg = torch.zeros(h.shape[0], msg.shape[1], device=h.device, dtype=h.dtype).index_add_(0, ei[1], msg)
        A = to_reshaped(linear_unrolled(blk.linear, agg) / blk.avg_num_neighbors, blk.linear.irreps_out)
        B = symmetric_contraction_unrolled(prod.symmetric_contractions, A, attrs)
        h = linear_unrolled(prod.linear, B) + sc
        node_e = node_e + readout_unrolled(model.readouts[i], h).squeeze(-1)
    n_graphs = int(b["batch"].max()) + 1
    return torch.zeros(n_graphs, device=h.device, dtype=h.dtype).index_add_(0, b["batch"], node_e)


def main():
    from baselines_mace import sweep
    from profile_mace import batch_of, build

    dev = torch.device("cuda")
    model = build("e3nn", dev, 20.0).double()
    for name in ("aspirin_x8", "water_300", "si_512"):
        b = batch_of(sweep(Path("data/traces/graph_shift/sources"))[name][1](), dev)
        b = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in b.items()}
        with torch.no_grad():
            ref = model(dict(b), training=False, compute_force=False)["energy"]
            mine = energy_unrolled(model, b)
        print(f"{name:12s} energies {ref.shape[0]:3d}  max rel err {float((mine - ref).abs().max() / ref.abs().max()):.2e}  "
              f"(|E| ~ {float(ref.abs().mean()):.3g})")


if __name__ == "__main__":
    main()
