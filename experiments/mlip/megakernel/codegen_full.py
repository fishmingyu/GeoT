"""Generate the whole-step forward kernel (MACE energy) from a two-layer MACE model.

One cooperative launch, 128 threads per block (thread u owns channel u),
three stages separated by grid-wide barriers:

  A  per atom      node embedding h0, linear_up of layer 0, skip connection sc0
  B  per receiver  edge geometry (unit vector, spherical harmonics l<=3,
                   Bessel basis x polynomial cutoff) computed from positions,
                   radial MLP, channel-wise tensor product over the incoming
                   edges (receiver-sorted CSR, segmented accumulation),
                   output linear; symmetric contraction (correlation 3) of the
                   message, product linear + sc0 -> h1; linear readout;
                   linear_up and skip connection of layer 1
  C  per receiver  the same for layer 1 (ten tensor-product paths), symmetric
                   contraction to scalars, product linear + sc1 -> h2; MLP
                   readout; per-structure energy accumulated with atomics

All coefficients (Wigner 3j, U-tensor nonzeros, path weights, normalization
constants) are read from the e3nn / MACE modules and baked into the source.
fp32, CUDA cores. Specification: reference_full.py.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch

from reference import blocks
from reference_full import contraction_terms

MAX_DEG = 32
MUL = 128


@dataclass
class FullSpec:
    source: str
    tensors: dict
    n_elements: int


def f32(x: float) -> str:
    return repr(float(x)) + "f"


# --------------------------------------------------------------------------- generators
def gen_tp(tp, acc: str, wexpr: str) -> tuple[str, int]:
    """Channel-wise tensor product code. Uses a0 (0e) / a1[3] (1o) of the sender for this channel, Y[16]."""
    from e3nn import o3

    b_in, b_sh, b_mid = blocks(tp.irreps_in1), blocks(tp.irreps_in2), blocks(tp.irreps_out)
    mid_off, off = [], 0
    for _, _, l in b_mid:
        mid_off.append(off)
        off += 2 * l + 1
    lines = []
    for p, ins in enumerate(tp.instructions):
        _, _, l1 = b_in[ins.i_in1]
        s2, _, l2 = b_sh[ins.i_in2]
        _, _, l3 = b_mid[ins.i_out]
        C = o3.wigner_3j(l1, l2, l3, dtype=torch.float64)
        lines.append(f"      case {p}: {{ const float pw = {f32(ins.path_weight)} * {wexpr};")
        for k in range(2 * l3 + 1):
            terms = []
            for i in range(2 * l1 + 1):
                for j in range(2 * l2 + 1):
                    c = float(C[i, j, k])
                    if abs(c) > 1e-12:
                        terms.append(f"{f32(c)} * {'a0' if l1 == 0 else f'a1[{i}]'} * Y[{s2 + j}]")
            if terms:
                lines.append(f"        {acc}[{mid_off[ins.i_out] + k}] += pw * ({' + '.join(terms)});")
        lines.append("      } break;")
    return "\n".join(lines), off


def linear_mats(lin, scale=1.0):
    """o3.Linear -> list of (i_in, i_out, W [mul_in, mul_out] scaled by path weight)."""
    out, woff = [], 0
    for ins in lin.instructions:
        mi, mo = ins.path_shape
        W = lin.weight[woff:woff + mi * mo].view(mi, mo).double() * ins.path_weight * scale
        woff += mi * mo
        out.append((ins.i_in, ins.i_out, W))
    return out


def gen_linear(lin, src: str, stride: int, in_off: list[int], dst: str, out_off: list[int], wname: str) -> str:
    """dst[out_off[o] + k] += sum_q src[q * stride + in_off[i] + k] * W[q, u] for every instruction (i -> o)."""
    b_in = blocks(lin.irreps_in)
    lines = []
    for r, (bi, bo, _) in enumerate(linear_mats(lin)):
        l = b_in[bi][2]
        lines.append(f"    {{ const float* W = {wname} + {r} * {MUL * MUL};")
        lines.append(f"      for (int q = 0; q < {MUL}; ++q) {{ const float wq = W[q * {MUL} + u];")
        for k in range(2 * l + 1):
            lines.append(f"        {dst}[{out_off[bo] + k}] += wq * {src}[q * {stride} + {in_off[bi] + k}];")
        lines.append("      } }")
    return "\n".join(lines)


def gen_sc(sc, xname: str, dst: str, wname: str, n_el: int) -> tuple[str, list[torch.Tensor], int]:
    """Symmetric contraction for this thread's channel; x[16] in registers, element e. Returns code, weights, out dim."""
    lines, weights, out_dim = [], [], 0
    woff = 0
    for con in sc.contractions:
        m_dim = None
        for nu, nz, vals, w in contraction_terms(con):
            P = w.shape[1]
            weights.append(w.detach().double().reshape(n_el, P, MUL))
            # group the nonzeros by (m, k): S_mk = sum val * x[i1]...x[i_nu]
            groups = {}
            for row, v in zip(nz.tolist(), vals.tolist()):
                m, idx, k = row[0], row[1:-1], row[-1]
                groups.setdefault((m, k), []).append((v, idx))
            m_dim = max(m_dim or 0, int(nz[:, 0].max()) + 1)
            for (m, k), tl in sorted(groups.items()):
                expr = " + ".join(f"{f32(v)} * " + " * ".join(f"{xname}[{i}]" for i in idx) for v, idx in tl)
                lines.append(f"    {dst}[{out_dim + m}] += {wname}[{woff} + (e * {P} + {k}) * {MUL} + u] * ({expr});")
            woff += n_el * P * MUL
        out_dim += m_dim
    return "\n".join(lines), weights, out_dim


def gen_geometry(r_max: float, n_basis: int, p: float) -> str:
    """Per-edge geometry: unit vector, spherical harmonics (e3nn, component normalization), Bessel x cutoff."""
    s3, s15, s5, s7, s42, s168 = (math.sqrt(v) for v in (3, 15, 5, 7, 42, 168))
    return f"""
__device__ __forceinline__ void edge_geometry(float vx, float vy, float vz, float* Y, float* F) {{
  const float r = sqrtf(vx * vx + vy * vy + vz * vz);
  const float inv = 1.f / fmaxf(r, 1e-12f);
  const float x = vx * inv, y = vy * inv, z = vz * inv;
  Y[0] = 1.f; Y[1] = {f32(s3)} * x; Y[2] = {f32(s3)} * y; Y[3] = {f32(s3)} * z;
  const float s20 = {f32(s15)} * x * z, s21 = {f32(s15)} * x * y, y2 = y * y, x2z2 = x * x + z * z;
  const float s22 = {f32(s5)} * (y2 - 0.5f * x2z2), s23 = {f32(s15)} * y * z, s24 = 0.5f * {f32(s15)} * (z * z - x * x);
  Y[4] = s20; Y[5] = s21; Y[6] = s22; Y[7] = s23; Y[8] = s24;
  Y[9] = {f32(s42 / 6)} * (s20 * z + s24 * x);
  Y[10] = {f32(s7)} * s20 * y;
  Y[11] = {f32(s168 / 8)} * (4.f * y2 - x2z2) * x;
  Y[12] = {f32(s7 / 2)} * y * (2.f * y2 - 3.f * x2z2);
  Y[13] = {f32(s168 / 8)} * z * (4.f * y2 - x2z2);
  Y[14] = {f32(s7)} * s24 * y;
  Y[15] = {f32(s42 / 6)} * (s24 * z - s20 * x);
  const float t = r / {f32(r_max)};
  const float tp = powf(t, {f32(p)});
  float env = 1.f - {f32((p + 1) * (p + 2) / 2)} * tp + {f32(p * (p + 2))} * tp * t - {f32(p * (p + 1) / 2)} * tp * t * t;
  env = (r < {f32(r_max)}) ? env : 0.f;
  const float pre = {f32(math.sqrt(2.0 / r_max))} * env / r;
#pragma unroll
  for (int n = 0; n < {n_basis}; ++n) F[n] = pre * __sinf({f32(math.pi / r_max)} * (n + 1) * r);
}}
"""


def mlp_tensors(net):
    layers = list(net)
    Ws, act_scale = [], None
    for lay in layers:
        if lay.act is not None:
            Ws.append(lay.weight.double() / (lay.h_in * lay.var_in) ** 0.5)
            s = float(getattr(lay.act, "cst", 1.0)) * lay.var_out ** 0.5
            assert act_scale is None or abs(act_scale - s) < 1e-12
            act_scale = s
        else:
            Ws.append(lay.weight.double() / (lay.h_in * lay.var_in / lay.var_out) ** 0.5)
    return Ws, act_scale


def build_full_spec(model) -> FullSpec:
    from e3nn import o3

    assert len(model.interactions) == 2
    n_el = model.node_embedding.linear.irreps_in.dim
    T = {}
    # node embedding (6x0e -> 128x0e)
    (_, _, W_emb), = linear_mats(model.node_embedding.linear)
    T["Wemb"] = W_emb                                                     # [n_el, 128]
    code = {}
    act_scales = []
    for li, (blk, prod) in enumerate(zip(model.interactions, model.products)):
        Ws, a = mlp_tensors(blk.conv_tp_weights)
        act_scales.append(a)
        for j, W in enumerate(Ws):
            T[f"L{li}_W{j + 1}"] = W
        # linear_up: one matrix per irrep type of the node features
        T[f"L{li}_Wup"] = torch.stack([W for _, _, W in linear_mats(blk.linear_up)])
        # skip connection FCTP(h, attrs) -> only the 0e x 0e -> 0e path survives for one-hot attrs
        fctp = blk.skip_tp
        woff, sc_mats = 0, []
        for ins in fctp.instructions:
            m1, m2, mo = ins.path_shape
            W = fctp.weight[woff:woff + m1 * m2 * mo].view(m1, m2, mo).double() * ins.path_weight
            woff += m1 * m2 * mo
            l1 = blocks(fctp.irreps_in1)[ins.i_in1][2]
            lo = blocks(fctp.irreps_out)[ins.i_out][2]
            C = float(o3.wigner_3j(l1, 0, lo, dtype=torch.float64)[0, 0, 0]) if l1 == 0 else None
            sc_mats.append((l1, lo, W, C))
        assert [(l1, lo) for l1, lo, _, _ in sc_mats] in ([(0, 0)], [(0, 0), (1, 1)]), [(a, b) for a, b, _, _ in sc_mats]
        T[f"L{li}_Wsc"] = (sc_mats[0][2] * sc_mats[0][3]).permute(1, 0, 2).contiguous()   # [n_el, q, w], 0e only
        tp_code, n_mid = gen_tp(blk.conv_tp, "acc", "w")
        code[f"TP{li}"] = tp_code
        code[f"NMID{li}"] = n_mid
        code[f"NPATHS{li}"] = len(blk.conv_tp.instructions)
        # output linear of the interaction, / avg_num_neighbors, into o[16] (0e, 1o, 2e, 3o)
        mid_off, off = [], 0
        for _, _, l in blocks(blk.conv_tp.irreps_out):
            mid_off.append(off)
            off += 2 * l + 1
        out_off = [0, 1, 4, 9]
        assert [l for _, _, l in blocks(blk.linear.irreps_out)] == [0, 1, 2, 3]
        T[f"L{li}_Wlin"] = torch.stack([W for _, _, W in linear_mats(blk.linear, 1.0 / float(blk.avg_num_neighbors))])
        code[f"LIN{li}"] = gen_linear(blk.linear, "agg", n_mid, mid_off, "A", out_off, f"L{li}_Wlin")
        # symmetric contraction
        sc_code, sc_w, sc_dim = gen_sc(prod.symmetric_contractions, "A", "B", f"L{li}_Wsym", n_el)
        T[f"L{li}_Wsym"] = torch.cat([w.reshape(-1) for w in sc_w])
        code[f"SC{li}"] = sc_code
        code[f"NB{li}"] = sc_dim
        # product linear
        b_prod = blocks(prod.linear.irreps_in)
        T[f"L{li}_Wprod"] = torch.stack([W for _, _, W in linear_mats(prod.linear)])
        poff, off = [], 0
        for _, _, l in b_prod:
            poff.append(off)
            off += 2 * l + 1
        code[f"PROD{li}"] = gen_linear(prod.linear, "bsh", sc_dim, poff, "h", poff, f"L{li}_Wprod")
    # readouts
    (_, _, W_r0), = linear_mats(model.readouts[0].linear)
    T["R0"] = W_r0[:, 0]                                                  # 0e part only
    r1 = model.readouts[1]
    (_, _, W_a), = linear_mats(r1.linear_1)
    (_, _, W_b), = linear_mats(r1.linear_2)
    T["R1a"], T["R1b"] = W_a, W_b[:, 0]                                   # [128, 16], [16]
    z = torch.linspace(-3, 3, 7, dtype=torch.float64)
    ratio = r1.non_linearity(z.to(W_a.dtype).reshape(-1, 1).repeat(1, W_a.shape[1]))[:, 0].double() / torch.nn.functional.silu(z)
    read_act = float(ratio[ratio.isfinite()].mean())
    T["E0"] = model.atomic_energies_fn.atomic_energies.double().reshape(-1)
    geo = gen_geometry(float(model.r_max), len(model.radial_embedding.bessel_fn.bessel_weights),
                       float(model.radial_embedding.cutoff_fn.p))
    src = SOURCE
    for k, v in code.items():
        src = src.replace(f"@{k}@", str(v))
    src = src.replace("@GEOMETRY@", geo).replace("@ACT0@", f32(act_scales[0])).replace("@ACT1@", f32(act_scales[1])) \
        .replace("@READ_ACT@", f32(read_act)).replace("@MAX_DEG@", str(MAX_DEG)).replace("@NEL@", str(n_el))
    return FullSpec(source=src, tensors={k: v.float().contiguous() for k, v in T.items()}, n_elements=n_el)


SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#define MAX_DEG @MAX_DEG@
#define NEL @NEL@
@GEOMETRY@
__device__ __forceinline__ float silu_s(float z, float s) { return s * z / (1.f + __expf(-z)); }

struct Params {
  const float *pos, *shift; const int *rowptr, *senders, *elem, *batch; int n, n_graphs;
  const float *Wemb, *E0, *R0, *R1a, *R1b;
  const float *L0_W1, *L0_W2, *L0_W3, *L0_W4, *L0_Wup, *L0_Wsc, *L0_Wlin, *L0_Wsym, *L0_Wprod;
  const float *L1_W1, *L1_W2, *L1_W3, *L1_W4, *L1_Wup, *L1_Wsc, *L1_Wlin, *L1_Wsym, *L1_Wprod;
  float *up0, *sc0, *up1, *sc1, *energy;
};

// radial MLP layers 1-3 for the edges of one chunk (shared H[2][MAX_DEG*64] in/out, result in H[0])
__device__ __forceinline__ void mlp3(const float* F, float (*H)[MAX_DEG * 64], int deg, const float* W1,
                                     const float* W2, const float* W3, float s, int u) {
  for (int t = u; t < deg * 64; t += 128) {
    const int e = t >> 6, j = t & 63; float z = 0.f;
    for (int i = 0; i < 8; ++i) z += F[e * 8 + i] * W1[i * 64 + j];
    H[1][t] = silu_s(z, s);
  }
  __syncthreads();
  for (int t = u; t < deg * 64; t += 128) {
    const int e = t >> 6, j = t & 63; float z = 0.f;
    for (int i = 0; i < 64; ++i) z += H[1][e * 64 + i] * W2[i * 64 + j];
    H[0][t] = silu_s(z, s);
  }
  __syncthreads();
  for (int t = u; t < deg * 64; t += 128) {
    const int e = t >> 6, j = t & 63; float z = 0.f;
    for (int i = 0; i < 64; ++i) z += H[0][e * 64 + i] * W3[i * 64 + j];
    H[1][t] = silu_s(z, s);
  }
  __syncthreads();
}

__device__ __forceinline__ float block_sum(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = 0.f;
  if (threadIdx.x == 0) for (int w = 0; w < 4; ++w) s += red[w];
  __syncthreads();
  return s;
}

__global__ void __launch_bounds__(128) mace_forward(Params P) {
  cg::grid_group grid = cg::this_grid();
  const int u = threadIdx.x;
  __shared__ float hs[128 * 4];
  __shared__ float H[2][MAX_DEG * 64];
  __shared__ float Ysh[MAX_DEG * 16];
  __shared__ float Fsh[MAX_DEG * 8];
  __shared__ float agg[128 * 40];
  __shared__ float red[8];

  // ---------------- stage A: embedding, linear_up / skip of layer 0
  if (blockIdx.x == 0) for (int g = u; g < P.n_graphs; g += 128) P.energy[g] = 0.f;
  for (int a = blockIdx.x; a < P.n; a += gridDim.x) {
    const int e = P.elem[a];
    hs[u] = P.Wemb[e * 128 + u];
    __syncthreads();
    float up = 0.f, sc = 0.f;
    for (int q = 0; q < 128; ++q) { up += hs[q] * P.L0_Wup[q * 128 + u]; sc += hs[q] * P.L0_Wsc[(e * 128 + q) * 128 + u]; }
    P.up0[(size_t)a * 128 + u] = up;
    P.sc0[(size_t)a * 128 + u] = sc;
    __syncthreads();
  }
  grid.sync();

  // ---------------- stage B: layer 0 message, product, readout 0, layer 1 linear_up / skip
  for (int r = blockIdx.x; r < P.n; r += gridDim.x) {
    const int e = P.elem[r];
    float acc[@NMID0@];
#pragma unroll
    for (int k = 0; k < @NMID0@; ++k) acc[k] = 0.f;
    const float rx = P.pos[3 * r], ry = P.pos[3 * r + 1], rz = P.pos[3 * r + 2];
    for (int e0 = P.rowptr[r]; e0 < P.rowptr[r + 1]; e0 += MAX_DEG) {
      const int deg = min(MAX_DEG, P.rowptr[r + 1] - e0);
      for (int t = u; t < deg; t += 128) {
        const int s = P.senders[e0 + t];
        edge_geometry(rx - P.pos[3 * s] + P.shift[3 * (e0 + t)], ry - P.pos[3 * s + 1] + P.shift[3 * (e0 + t) + 1],
                      rz - P.pos[3 * s + 2] + P.shift[3 * (e0 + t) + 2], Ysh + t * 16, Fsh + t * 8);
      }
      __syncthreads();
      mlp3(Fsh, H, deg, P.L0_W1, P.L0_W2, P.L0_W3, @ACT0@, u);
      for (int p = 0; p < @NPATHS0@; ++p) {
        float wcol[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) wcol[i] = P.L0_W4[i * (@NPATHS0@ * 128) + p * 128 + u];
        for (int ee = 0; ee < deg; ++ee) {
          float w = 0.f;
#pragma unroll
          { float w1 = 0.f, w2 = 0.f, w3 = 0.f;
#pragma unroll
            for (int i = 0; i < 64; i += 4) { w += H[1][ee * 64 + i] * wcol[i]; w1 += H[1][ee * 64 + i + 1] * wcol[i + 1];
                                              w2 += H[1][ee * 64 + i + 2] * wcol[i + 2]; w3 += H[1][ee * 64 + i + 3] * wcol[i + 3]; }
            w = (w + w1) + (w2 + w3); }
          const float a0 = P.up0[(size_t)P.senders[e0 + ee] * 128 + u];
          const float* Y = Ysh + ee * 16;
          switch (p) {
@TP0@
          }
        }
      }
      __syncthreads();
    }
    for (int k = 0; k < @NMID0@; ++k) agg[u * @NMID0@ + k] = acc[k];
    __syncthreads();
    float A[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) A[k] = 0.f;
    const float* L0_Wlin = P.L0_Wlin;
@LIN0@
    __syncthreads();
    float B[@NB0@];
#pragma unroll
    for (int k = 0; k < @NB0@; ++k) B[k] = 0.f;
    const float* L0_Wsym = P.L0_Wsym;
@SC0@
    float* bsh = agg;
    for (int k = 0; k < @NB0@; ++k) bsh[u * @NB0@ + k] = B[k];
    __syncthreads();
    float h[@NB0@];
#pragma unroll
    for (int k = 0; k < @NB0@; ++k) h[k] = 0.f;
    const float* L0_Wprod = P.L0_Wprod;
@PROD0@
    h[0] += P.sc0[(size_t)r * 128 + u];
    const float e_r0 = block_sum(P.R0[u] * h[0], red);
    if (u == 0) atomicAdd(P.energy + P.batch[r], e_r0 + P.E0[e]);
    // layer 1 linear_up (0e and 1o) and skip connection (0e)
    for (int k = 0; k < 4; ++k) hs[u * 4 + k] = h[k];
    __syncthreads();
    float o0 = 0.f, o1[3] = {0.f, 0.f, 0.f}, sc = 0.f;
    for (int q = 0; q < 128; ++q) {
      const float w0 = P.L1_Wup[q * 128 + u], w1 = P.L1_Wup[128 * 128 + q * 128 + u];
      o0 += hs[q * 4] * w0;
      o1[0] += hs[q * 4 + 1] * w1; o1[1] += hs[q * 4 + 2] * w1; o1[2] += hs[q * 4 + 3] * w1;
      sc += hs[q * 4] * P.L1_Wsc[(e * 128 + q) * 128 + u];
    }
    P.up1[(size_t)r * 512 + u] = o0;
    for (int i = 0; i < 3; ++i) P.up1[(size_t)r * 512 + 128 + 3 * u + i] = o1[i];
    P.sc1[(size_t)r * 128 + u] = sc;
    __syncthreads();
  }
  grid.sync();

  // ---------------- stage C: layer 1 message, product, MLP readout
  for (int r = blockIdx.x; r < P.n; r += gridDim.x) {
    const int e = P.elem[r];
    float acc[@NMID1@];
#pragma unroll
    for (int k = 0; k < @NMID1@; ++k) acc[k] = 0.f;
    const float rx = P.pos[3 * r], ry = P.pos[3 * r + 1], rz = P.pos[3 * r + 2];
    for (int e0 = P.rowptr[r]; e0 < P.rowptr[r + 1]; e0 += MAX_DEG) {
      const int deg = min(MAX_DEG, P.rowptr[r + 1] - e0);
      for (int t = u; t < deg; t += 128) {
        const int s = P.senders[e0 + t];
        edge_geometry(rx - P.pos[3 * s] + P.shift[3 * (e0 + t)], ry - P.pos[3 * s + 1] + P.shift[3 * (e0 + t) + 1],
                      rz - P.pos[3 * s + 2] + P.shift[3 * (e0 + t) + 2], Ysh + t * 16, Fsh + t * 8);
      }
      __syncthreads();
      mlp3(Fsh, H, deg, P.L1_W1, P.L1_W2, P.L1_W3, @ACT1@, u);
      for (int p = 0; p < @NPATHS1@; ++p) {
        float wcol[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) wcol[i] = P.L1_W4[i * (@NPATHS1@ * 128) + p * 128 + u];
        for (int ee = 0; ee < deg; ++ee) {
          float w = 0.f;
#pragma unroll
          { float w1 = 0.f, w2 = 0.f, w3 = 0.f;
#pragma unroll
            for (int i = 0; i < 64; i += 4) { w += H[1][ee * 64 + i] * wcol[i]; w1 += H[1][ee * 64 + i + 1] * wcol[i + 1];
                                              w2 += H[1][ee * 64 + i + 2] * wcol[i + 2]; w3 += H[1][ee * 64 + i + 3] * wcol[i + 3]; }
            w = (w + w1) + (w2 + w3); }
          const size_t sb = (size_t)P.senders[e0 + ee] * 512;
          const float a0 = P.up1[sb + u];
          const float a1[3] = {P.up1[sb + 128 + 3 * u], P.up1[sb + 128 + 3 * u + 1], P.up1[sb + 128 + 3 * u + 2]};
          const float* Y = Ysh + ee * 16;
          switch (p) {
@TP1@
          }
        }
      }
      __syncthreads();
    }
    for (int k = 0; k < @NMID1@; ++k) agg[u * @NMID1@ + k] = acc[k];
    __syncthreads();
    float A[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) A[k] = 0.f;
    const float* L1_Wlin = P.L1_Wlin;
@LIN1@
    __syncthreads();
    float B[@NB1@];
#pragma unroll
    for (int k = 0; k < @NB1@; ++k) B[k] = 0.f;
    const float* L1_Wsym = P.L1_Wsym;
@SC1@
    float* bsh = agg;
    for (int k = 0; k < @NB1@; ++k) bsh[u * @NB1@ + k] = B[k];
    __syncthreads();
    float h[@NB1@];
#pragma unroll
    for (int k = 0; k < @NB1@; ++k) h[k] = 0.f;
    const float* L1_Wprod = P.L1_Wprod;
@PROD1@
    h[0] += P.sc1[(size_t)r * 128 + u];
    hs[u] = h[0];
    __syncthreads();
    float zr = 0.f;
    if (u < 16) {
      for (int q = 0; q < 128; ++q) zr += hs[q] * P.R1a[q * 16 + u];
      zr = silu_s(zr, @READ_ACT@) * P.R1b[u];
    }
    const float e_r1 = block_sum(u < 16 ? zr : 0.f, red);
    if (u == 0) atomicAdd(P.energy + P.batch[r], e_r1);
    __syncthreads();
  }
}

std::vector<torch::Tensor> forward(torch::Tensor pos, torch::Tensor shift, torch::Tensor rowptr, torch::Tensor senders,
                                   torch::Tensor elem, torch::Tensor batch, int64_t n_graphs,
                                   std::vector<torch::Tensor> W, int64_t grid) {
  const int n = pos.size(0);
  auto opt = pos.options();
  auto up0 = torch::empty({n, 128}, opt), sc0 = torch::empty({n, 128}, opt);
  auto up1 = torch::empty({n, 512}, opt), sc1 = torch::empty({n, 128}, opt);
  auto energy = torch::empty({n_graphs}, opt);
  Params P;
  P.pos = pos.data_ptr<float>(); P.shift = shift.data_ptr<float>(); P.rowptr = rowptr.data_ptr<int>();
  P.senders = senders.data_ptr<int>(); P.elem = elem.data_ptr<int>(); P.batch = batch.data_ptr<int>();
  P.n = n; P.n_graphs = (int)n_graphs;
  int i = 0;
  P.Wemb = W[i++].data_ptr<float>(); P.E0 = W[i++].data_ptr<float>(); P.R0 = W[i++].data_ptr<float>();
  P.R1a = W[i++].data_ptr<float>(); P.R1b = W[i++].data_ptr<float>();
  P.L0_W1 = W[i++].data_ptr<float>(); P.L0_W2 = W[i++].data_ptr<float>(); P.L0_W3 = W[i++].data_ptr<float>();
  P.L0_W4 = W[i++].data_ptr<float>(); P.L0_Wup = W[i++].data_ptr<float>(); P.L0_Wsc = W[i++].data_ptr<float>();
  P.L0_Wlin = W[i++].data_ptr<float>(); P.L0_Wsym = W[i++].data_ptr<float>(); P.L0_Wprod = W[i++].data_ptr<float>();
  P.L1_W1 = W[i++].data_ptr<float>(); P.L1_W2 = W[i++].data_ptr<float>(); P.L1_W3 = W[i++].data_ptr<float>();
  P.L1_W4 = W[i++].data_ptr<float>(); P.L1_Wup = W[i++].data_ptr<float>(); P.L1_Wsc = W[i++].data_ptr<float>();
  P.L1_Wlin = W[i++].data_ptr<float>(); P.L1_Wsym = W[i++].data_ptr<float>(); P.L1_Wprod = W[i++].data_ptr<float>();
  P.up0 = up0.data_ptr<float>(); P.sc0 = sc0.data_ptr<float>(); P.up1 = up1.data_ptr<float>();
  P.sc1 = sc1.data_ptr<float>(); P.energy = energy.data_ptr<float>();
  void* args[] = {&P};
  cudaLaunchCooperativeKernel((void*)mace_forward, dim3((unsigned)grid), dim3(128), args, 0, at::cuda::getCurrentCUDAStream());
  return {energy, up0, up1};
}

int64_t max_grid() {
  int dev, sms, per_sm;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mace_forward, 128, 0);
  return (int64_t)sms * per_sm;
}
"""

WEIGHT_ORDER = ["Wemb", "E0", "R0", "R1a", "R1b"] + [f"L{li}_{k}" for li in (0, 1)
                                                      for k in ("W1", "W2", "W3", "W4", "Wup", "Wsc", "Wlin", "Wsym", "Wprod")]


def load_full(spec: FullSpec, verbose=False):
    from torch.utils.cpp_extension import load_inline

    name = "mace_fwd_" + hashlib.sha1(spec.source.encode()).hexdigest()[:10]
    decl = ("std::vector<torch::Tensor> forward(torch::Tensor pos, torch::Tensor shift, torch::Tensor rowptr, "
            "torch::Tensor senders, torch::Tensor elem, torch::Tensor batch, int64_t n_graphs, "
            "std::vector<torch::Tensor> W, int64_t grid);\nint64_t max_grid();")
    return load_inline(name=name, cpp_sources=decl, cuda_sources=spec.source, functions=["forward", "max_grid"],
                       extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"], verbose=verbose)
