"""Manual backward pass (forces) for the two-layer MACE model: the spec for the kernel's backward stages.

Forces are F_a = -dE/dpos_a, and the energy depends on positions only through
the edge vectors v_e = pos[receiver] - pos[sender] + shift. The backward runs
through the readouts, product linears, symmetric contractions, interaction
linears, the channel-wise tensor products (gradients with respect to the
per-edge weights, the edge spherical harmonics and the sender features), the
radial MLPs, the layer-0 -> layer-1 node-feature path (linear_up, skip
connection, readout 0), and finally the edge geometry (spherical harmonics and
Bessel x cutoff as functions of v, differentiated with sympy). Every
vector-Jacobian product is written out explicitly, checked against
torch.autograd, and the composed forces against MACE's own autograd forces.

    PYTHONPATH=<mace, e3nn> python experiments/mlip/megakernel/reference_bwd.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2])]
from reference import blocks, linear_unrolled, tp_unrolled  # noqa: E402
from reference_full import contraction_terms, fctp_unrolled, symmetric_contraction_unrolled, to_reshaped  # noqa: E402


# --------------------------------------------------------------------------- geometry (sympy)
def geometry_exprs(r_max: float, n_basis: int, p: float):
    """Sympy expressions of Y_j(v) (16) and F_n(v) (n_basis) and of grad_v (sum gY.Y + gF.F)."""
    import sympy as sp

    vx, vy, vz = sp.symbols("vx vy vz", real=True)
    r = sp.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
    x, y, z = vx / r, vy / r, vz / r
    s3, s5, s7, s15, s42, s168 = (sp.sqrt(k) for k in (3, 5, 7, 15, 42, 168))
    s20, s21, y2, x2z2 = s15 * x * z, s15 * x * y, y ** 2, x ** 2 + z ** 2
    s22, s23, s24 = s5 * (y2 - x2z2 / 2), s15 * y * z, s15 / 2 * (z ** 2 - x ** 2)
    Y = [sp.Integer(1), s3 * x, s3 * y, s3 * z, s20, s21, s22, s23, s24,
         s42 / 6 * (s20 * z + s24 * x), s7 * s20 * y, s168 / 8 * (4 * y2 - x2z2) * x,
         s7 / 2 * y * (2 * y2 - 3 * x2z2), s168 / 8 * z * (4 * y2 - x2z2), s7 * s24 * y, s42 / 6 * (s24 * z - s20 * x)]
    P = sp.Rational(int(round(p * 2)), 2) if abs(p * 2 - round(p * 2)) < 1e-9 else sp.Float(p)
    t = r / sp.Float(r_max)
    env = 1 - (P + 1) * (P + 2) / 2 * t ** P + P * (P + 2) * t ** (P + 1) - P * (P + 1) / 2 * t ** (P + 2)
    F = [sp.sqrt(sp.Float(2.0 / r_max)) * env * sp.sin(n * sp.pi / sp.Float(r_max) * r) / r for n in range(1, n_basis + 1)]
    gY = sp.symbols(f"gY0:{len(Y)}", real=True)
    gF = sp.symbols(f"gF0:{n_basis}", real=True)
    L = sum(a * b for a, b in zip(gY, Y)) + sum(a * b for a, b in zip(gF, F))
    grad = [sp.diff(L, v) for v in (vx, vy, vz)]
    return (vx, vy, vz), gY, gF, Y, F, grad


def geometry_vjp_fn(r_max, n_basis, p):
    """Numerical function (v [E,3], gY [E,16], gF [E,n]) -> grad_v [E,3] from the sympy expressions."""
    import sympy as sp

    v, gY, gF, _, _, grad = geometry_exprs(r_max, n_basis, p)
    f = sp.lambdify((*v, *gY, *gF), grad, modules="math")
    import numpy as np

    fv = np.vectorize(lambda *a: tuple(f(*a)), otypes=[float, float, float])

    def vjp(vec, gYt, gFt):
        args = [vec[:, i].cpu().numpy() for i in range(3)] + [gYt[:, j].cpu().numpy() for j in range(gYt.shape[1])] + \
               [gFt[:, j].cpu().numpy() for j in range(gFt.shape[1])]
        gx, gy, gz = fv(*args)
        return torch.tensor(np.stack([gx, gy, gz], 1), dtype=vec.dtype, device=vec.device)
    return vjp


# --------------------------------------------------------------------------- vector-Jacobian products
def linear_vjp(lin, gy):
    bi, bo = blocks(lin.irreps_in), blocks(lin.irreps_out)
    N = gy.shape[0]
    gx = gy.new_zeros(N, lin.irreps_in.dim)
    woff = 0
    for ins in lin.instructions:
        si, mi, li = bi[ins.i_in]
        so, mo, lo = bo[ins.i_out]
        W = lin.weight[woff:woff + mi * mo].view(mi, mo).to(gy.dtype)
        woff += mi * mo
        g = gy[:, so:so + mo * (2 * lo + 1)].view(N, mo, 2 * lo + 1)
        gx[:, si:si + mi * (2 * li + 1)] += (ins.path_weight * torch.einsum("nvk,uv->nuk", g, W)).reshape(N, -1)
    return gx


def tp_vjp(tp, x1, Y, w, g):
    """Gradients of the channel-wise tensor product with respect to x1, Y and w."""
    from e3nn import o3

    b1, b2, bo = blocks(tp.irreps_in1), blocks(tp.irreps_in2), blocks(tp.irreps_out)
    E = x1.shape[0]
    gx1, gY, gw = torch.zeros_like(x1), torch.zeros_like(Y), torch.zeros_like(w)
    woff = 0
    for ins in tp.instructions:
        s1, m1, l1 = b1[ins.i_in1]
        s2, _, l2 = b2[ins.i_in2]
        so, mo, lo = bo[ins.i_out]
        a = x1[:, s1:s1 + m1 * (2 * l1 + 1)].view(E, m1, 2 * l1 + 1)
        b = Y[:, s2:s2 + 2 * l2 + 1]
        ww = w[:, woff:woff + m1]
        gg = g[:, so:so + mo * (2 * lo + 1)].view(E, mo, 2 * lo + 1)
        C = o3.wigner_3j(l1, l2, lo, dtype=x1.dtype, device=x1.device)
        pw = ins.path_weight
        gw[:, woff:woff + m1] += pw * torch.einsum("euk,eui,ej,ijk->eu", gg, a, b, C)
        gx1[:, s1:s1 + m1 * (2 * l1 + 1)] += (pw * torch.einsum("eu,euk,ej,ijk->eui", ww, gg, b, C)).reshape(E, -1)
        gY[:, s2:s2 + 2 * l2 + 1] += pw * torch.einsum("eu,euk,eui,ijk->ej", ww, gg, a, C)
        woff += m1
    return gx1, gY, gw


def mlp_forward_cached(net, F):
    cache, x = [], F
    for lay in net:
        if lay.act is not None:
            W = lay.weight.to(F.dtype) / (lay.h_in * lay.var_in) ** 0.5
            z = x @ W
            s = float(getattr(lay.act, "cst", 1.0)) * lay.var_out ** 0.5
            cache.append((x, W, z, s))
            x = s * torch.nn.functional.silu(z)
        else:
            W = lay.weight.to(F.dtype) / (lay.h_in * lay.var_in / lay.var_out) ** 0.5
            cache.append((x, W, None, None))
            x = x @ W
    return x, cache


def mlp_vjp(cache, g):
    for x, W, z, s in reversed(cache):
        if z is not None:
            sig = torch.sigmoid(z)
            g = g * s * sig * (1 + z * (1 - sig))
        g = g @ W.T
    return g


def sc_vjp(sc, x, attrs, gB):
    """Symmetric contraction: x [N, C, 16], gB mul_ir over the output irreps -> gx [N, C, 16]."""
    e = attrs.argmax(1)
    gx = torch.zeros_like(x)
    N, C = x.shape[0], x.shape[1]
    off = 0
    for con in sc.contractions:
        terms = contraction_terms(con)
        m_dim = max(int(nz[:, 0].max()) + 1 for _, nz, _, _ in terms)
        g = gB[:, off:off + C * m_dim].view(N, C, m_dim)
        off += C * m_dim
        for nu, nz, vals, w in terms:
            base = vals.to(x.dtype) * w[e][:, nz[:, -1], :].permute(0, 2, 1).to(x.dtype) * g[:, :, nz[:, 0]]
            for t in range(1, nu + 1):
                part = base
                for j in range(1, nu + 1):
                    if j != t:
                        part = part * x[:, :, nz[:, j]]
                gx.index_add_(2, nz[:, t], part)
    return gx


def fctp_vjp_x1(fctp, x2, g):
    from e3nn import o3

    b1, b2, bo = blocks(fctp.irreps_in1), blocks(fctp.irreps_in2), blocks(fctp.irreps_out)
    N = g.shape[0]
    gx1 = g.new_zeros(N, fctp.irreps_in1.dim)
    woff = 0
    for ins in fctp.instructions:
        s1, m1, l1 = b1[ins.i_in1]
        s2, m2, l2 = b2[ins.i_in2]
        so, mo, lo = bo[ins.i_out]
        W = fctp.weight[woff:woff + m1 * m2 * mo].view(m1, m2, mo).to(g.dtype)
        woff += m1 * m2 * mo
        b = x2[:, s2:s2 + m2 * (2 * l2 + 1)].view(N, m2, 2 * l2 + 1)
        gg = g[:, so:so + mo * (2 * lo + 1)].view(N, mo, 2 * lo + 1)
        C = o3.wigner_3j(l1, l2, lo, dtype=g.dtype, device=g.device)
        gx1[:, s1:s1 + m1 * (2 * l1 + 1)] += (ins.path_weight * torch.einsum("uvw,nvj,nwk,ijk->nui", W, b, gg, C)).reshape(N, -1)
    return gx1


def from_reshaped(xr, irreps):
    """MACE reshape_irreps layout [N, mul, sum (2l+1)] -> mul_ir."""
    N, parts, off = xr.shape[0], [], 0
    for _, mul, l in blocks(irreps):
        parts.append(xr[:, :, off:off + 2 * l + 1].reshape(N, -1))
        off += 2 * l + 1
    return torch.cat(parts, -1)


def readout_vjp(r, h):
    """d(sum of the readout output) / dh."""
    if hasattr(r, "linear_1"):
        z = linear_unrolled(r.linear_1, h)
        ones = h.new_ones(h.shape[0], 1)
        ga = linear_vjp(r.linear_2, ones)
        with torch.enable_grad():                                # elementwise normalized SiLU derivative
            zz = z.detach().clone().requires_grad_(True)
            (gz,) = torch.autograd.grad(r.non_linearity(zz), zz, ga)
        return linear_vjp(r.linear_1, gz)
    return linear_vjp(r.linear, h.new_ones(h.shape[0], 1))


# --------------------------------------------------------------------------- composed forces
def forces_manual(model, b, geometry_vjp):
    from mace.modules.utils import get_edge_vectors_and_lengths

    vec, lengths = get_edge_vectors_and_lengths(b["positions"], b["edge_index"], b["shifts"])
    Y = model.spherical_harmonics(vec)
    F, _ = model.radial_embedding(lengths, b["node_attrs"], b["edge_index"], model.atomic_numbers)
    attrs, ei = b["node_attrs"], b["edge_index"]
    n = attrs.shape[0]
    h = linear_unrolled(model.node_embedding.linear, attrs)
    caches = []
    for blk, prod in zip(model.interactions, model.products):
        up = linear_unrolled(blk.linear_up, h)
        w, mc = mlp_forward_cached(blk.conv_tp_weights, F)
        msg = tp_unrolled(blk.conv_tp, up[ei[0]], Y, w)
        agg = torch.zeros(n, msg.shape[1], dtype=h.dtype, device=h.device).index_add_(0, ei[1], msg)
        A = to_reshaped(linear_unrolled(blk.linear, agg) / blk.avg_num_neighbors, blk.linear.irreps_out)
        caches.append(dict(up=up, w=w, mc=mc, A=A, h_in=h))
        h = linear_unrolled(prod.linear, symmetric_contraction_unrolled(prod.symmetric_contractions, A, attrs)) + \
            fctp_unrolled(blk.skip_tp, h, attrs)
        caches[-1]["h_out"] = h
    # backward
    gY, gF = torch.zeros_like(Y), torch.zeros_like(F)
    g_h = readout_vjp(model.readouts[1], caches[1]["h_out"])
    for li in (1, 0):
        blk, prod, c = model.interactions[li], model.products[li], caches[li]
        gB = linear_vjp(prod.linear, g_h)
        gA = sc_vjp(prod.symmetric_contractions, c["A"], attrs, gB)
        g_agg = linear_vjp(blk.linear, from_reshaped(gA, blk.linear.irreps_out) / blk.avg_num_neighbors)
        gx1, gYl, gw = tp_vjp(blk.conv_tp, c["up"][ei[0]], Y, c["w"], g_agg[ei[1]])
        gY += gYl
        gF += mlp_vjp(c["mc"], gw)
        if li == 1:
            g_up = torch.zeros_like(c["up"]).index_add_(0, ei[0], gx1)
            g_h = linear_vjp(blk.linear_up, g_up) + fctp_vjp_x1(blk.skip_tp, attrs, g_h) + \
                readout_vjp(model.readouts[0], c["h_in"])
    gv = geometry_vjp(vec, gY, gF)
    forces = torch.zeros(n, 3, dtype=vec.dtype, device=vec.device)
    forces.index_add_(0, ei[1], -gv)
    forces.index_add_(0, ei[0], gv)
    return forces


def main():
    from baselines_mace import sweep
    from profile_mace import batch_of, build

    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = build("e3nn", dev, 20.0).double()
    geo = geometry_vjp_fn(float(model.r_max), len(model.radial_embedding.bessel_fn.bessel_weights),
                          float(model.radial_embedding.cutoff_fn.p))
    # unit checks of the geometry jacobian against autograd through the model's own modules
    d = torch.nn.functional.normalize(torch.randn(256, 3, device=dev, dtype=torch.float64), dim=-1)
    radius = 0.5 + 4.4 * torch.rand(256, 1, device=dev, dtype=torch.float64)       # inside the cutoff, like real edges
    v = (d * radius).requires_grad_(True)
    Yt = model.spherical_harmonics(v)
    Ft, _ = model.radial_embedding(v.norm(dim=-1, keepdim=True), None, None, None)
    gYt, gFt = torch.randn_like(Yt), torch.randn_like(Ft)
    (ref,) = torch.autograd.grad((Yt * gYt).sum() + (Ft * gFt).sum(), v)
    print(f"geometry vjp   max rel err {float((geo(v.detach(), gYt, gFt) - ref).abs().max() / ref.abs().max()):.2e}")
    for name in ("aspirin_x8", "water_300", "si_512"):
        b = batch_of(sweep(Path("data/traces/graph_shift/sources"))[name][1](), dev)
        b = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in b.items()}
        ref_f = model(dict(b), training=False, compute_force=True)["forces"].detach()
        with torch.no_grad():
            mine = forces_manual(model, b, geo)
        print(f"{name:12s} forces max rel err {float((mine - ref_f).abs().max() / ref_f.abs().max()):.2e}  (|F|max {float(ref_f.abs().max()):.3g})")


if __name__ == "__main__":
    main()
