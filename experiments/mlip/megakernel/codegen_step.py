"""Energy + forces: the forward kernel of codegen_full.py plus a backward kernel for the forces.

The forward kernel is reused with three extra outputs saved for the backward:
the inputs of both symmetric contractions (A0, A1: [N, 16, 128]) and the
pre-activations of the MLP readout ([N, 16]). The backward is a second
cooperative kernel (128 threads per block, thread u owns channel u):

  D  per receiver, layer 1: readout -> product linear -> symmetric contraction
     -> interaction linear (all transposed); over the incoming edges the
     geometry and radial MLP are recomputed, and per tensor-product path the
     gradients with respect to the per-edge weights (reduced into the last MLP
     layer), the spherical harmonics (warp-reduced over channels) and the sender
     features (scattered to the senders with atomics); MLP backward to the radial
     basis; edge geometry vector-Jacobian product (sympy-generated) into the forces;
     the layer-1 node-feature gradient from the skip connection and readout 0
  grid barrier
  E  per receiver, layer 0: node-feature gradient completed with linear_up^T of
     the scattered sender gradients, then the same chain for layer 0 (no sender
     gradient needed: layer-0 node features depend only on the element)

Forces are accumulated with atomics (receiver and sender ends of every edge).
Specification: reference_bwd.py.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

from codegen_full import MUL, WEIGHT_ORDER, build_full_spec, f32, linear_mats
from reference import blocks
from reference_bwd import geometry_exprs
from reference_full import contraction_terms

MB = 16          # edges per backward chunk


@dataclass
class StepSpec:
    source: str
    tensors: dict
    smem_bytes: int


def gen_tp_bwd(tp, gname: str, with_x1: bool) -> str:
    """Per path: gw (this channel, this edge), gx1 into gx1p, partial gY reduced over the warp into gYs."""
    from e3nn import o3

    b_in, b_sh, b_mid = blocks(tp.irreps_in1), blocks(tp.irreps_in2), blocks(tp.irreps_out)
    mid_off, off = [], 0
    for _, _, l in b_mid:
        mid_off.append(off)
        off += 2 * l + 1
    out = []
    for p, ins in enumerate(tp.instructions):
        _, _, l1 = b_in[ins.i_in1]
        s2, _, l2 = b_sh[ins.i_in2]
        _, _, l3 = b_mid[ins.i_out]
        C = o3.wigner_3j(l1, l2, l3, dtype=torch.float64)
        g = [f"{gname}[{mid_off[ins.i_out] + k}]" for k in range(2 * l3 + 1)]
        xv = (lambda i: "a0") if l1 == 0 else (lambda i: f"a1[{i}]")
        nzs = [(i, j, k, float(C[i, j, k])) for i in range(2 * l1 + 1) for j in range(2 * l2 + 1)
               for k in range(2 * l3 + 1) if abs(float(C[i, j, k])) > 1e-12]
        out.append(f"      case {p}: {{ const float pw = {f32(ins.path_weight)};")
        out.append("        gw = pw * (" + " + ".join(f"{f32(c)} * {g[k]} * {xv(i)} * Y[{s2 + j}]" for i, j, k, c in nzs) + ");")
        out.append("        const float pww = pw * w;")
        if with_x1:
            for i in range(2 * l1 + 1):
                ts = [f"{f32(c)} * {g[k]} * Y[{s2 + j}]" for ii, j, k, c in nzs if ii == i]
                if ts:
                    out.append(f"        gx1p[(ee * 4 + {0 if l1 == 0 else 1 + i}) * 128 + u] += pww * ({' + '.join(ts)});")
        for j in range(2 * l2 + 1):
            ts = [f"{f32(c)} * {g[k]} * {xv(i)}" for i, jj, k, c in nzs if jj == j]
            if ts:
                out.append(f"        {{ float t = pww * ({' + '.join(ts)});")
                out.append("          for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);")
                out.append(f"          if ((u & 31) == 0) atomicAdd(gYs + ee * 16 + {s2 + j}, t); }}")
        out.append("      } break;")
    return "\n".join(out)


def gen_sc_bwd(sc, xname: str, gname: str, dst: str, wname: str, n_el: int) -> str:
    """Gradient of the symmetric contraction with respect to its 16 inputs, this thread's channel."""
    lines, woff, out_dim = [], 0, 0
    for con in sc.contractions:
        m_dim = 0
        for nu, nz, vals, w in contraction_terms(con):
            P = w.shape[1]
            m_dim = max(m_dim, int(nz[:, 0].max()) + 1)
            groups = {}
            for row, v in zip(nz.tolist(), vals.tolist()):
                groups.setdefault((row[0], row[-1]), []).append((v, row[1:-1]))
            for (m, k), tl in sorted(groups.items()):
                lines.append(f"    {{ const float c = {wname}[{woff} + (e * {P} + {k}) * {MUL} + u] * {gname}[{out_dim + m}];")
                for v, idx in tl:
                    for t in range(nu):
                        others = [f"{xname}[{idx[j]}]" for j in range(nu) if j != t]
                        lines.append(f"      {dst}[{idx[t]}] += c * {f32(v)}" + "".join(f" * {o}" for o in others) + ";")
                lines.append("    }")
            woff += n_el * P * MUL
        out_dim += m_dim
    return "\n".join(lines)


def gen_linear_T(lin, src: str, stride: int, out_off: list[int], dst: str, in_off: list[int], wname: str) -> str:
    """dst[in_off[i] + k] += sum_v W[u, v] * src[v * stride + out_off[o] + k] (transposed o3.Linear, thread u = input channel)."""
    b_in = blocks(lin.irreps_in)
    lines = []
    for r, (bi, bo, _) in enumerate(linear_mats(lin)):
        l = b_in[bi][2]
        lines.append(f"    {{ const float* W = {wname} + {r} * {MUL * MUL} + u * {MUL};")
        lines.append(f"      for (int v = 0; v < {MUL}; ++v) {{ const float wv = W[v];")
        for k in range(2 * l + 1):
            lines.append(f"        {dst}[{in_off[bi] + k}] += wv * {src}[v * {stride} + {out_off[bo] + k}];")
        lines.append("      } }")
    return "\n".join(lines)


def gen_geometry_vjp(r_max: float, n_basis: int, p: float) -> str:
    import sympy as sp
    from sympy.codegen.ast import float32, real

    (vx, vy, vz), gY, gF, _, _, grad = geometry_exprs(r_max, n_basis, p)
    subs, exprs = sp.cse(grad, optimizations="basic")
    ren = {s: sp.Symbol(f"G[{i}]") for i, s in enumerate(gY)}
    ren.update({s: sp.Symbol(f"H[{i}]") for i, s in enumerate(gF)})
    lines = []
    for sym, ex in subs:
        lines.append(f"  const float {sym} = {sp.ccode(ex.xreplace(ren), type_aliases={real: float32})};")
    for i, ex in enumerate(exprs):
        lines.append(f"  gv[{i}] = {sp.ccode(ex.xreplace(ren), type_aliases={real: float32})};")
    body = "\n".join(lines)
    # integer powers as products: --use_fast_math evaluates powf(x, y) as exp2(y * log2(x)), NaN for x < 0
    import re

    body = re.sub(r"powf\((\w+), (\d+)\)", lambda m: "(" + "*".join([m.group(1)] * int(m.group(2))) + ")", body)
    assert not re.search(r"powf\((?!x5)\w+, \d", body), "remaining integer powers of a possibly negative base"
    return f"""
__device__ __forceinline__ void edge_geometry_vjp(float vx, float vy, float vz, const float* G, const float* Hin, float* gv) {{
  const float r = sqrtf(vx * vx + vy * vy + vz * vz);
  float H[{n_basis}];
  for (int n = 0; n < {n_basis}; ++n) H[n] = (r < {f32(r_max)}) ? Hin[n] : 0.f;
{body}
}}
"""


BWD = r"""
#define MB @MB@
__device__ __forceinline__ float dsilu_s(float z, float s) { const float g = 1.f / (1.f + __expf(-z)); return s * g * (1.f + z * (1.f - g)); }

struct BParams {
  const float *pos, *shift; const int *rowptr, *senders, *elem; int n;
  const float *A0s, *A1s, *z1s, *up1;
  const float *R0, *R1a, *R1b;
  const float *L0_W1, *L0_W2, *L0_W3, *L0_W4, *L0_Wlin, *L0_Wsym, *L0_Wprod;
  const float *L1_W1, *L1_W2, *L1_W3, *L1_W4, *L1_Wlin, *L1_Wsym, *L1_Wprod, *L1_Wup, *L1_Wsc;
  float *dup1, *gh1, *forces;
};

// recompute geometry and the radial MLP pre-activations for a chunk of edges; Z[3][MB*64]
__device__ __forceinline__ void chunk_forward(const BParams& P, int r, int e0, int deg, float* Ysh, float* Fsh, float* Z,
                                              const float* W1, const float* W2, const float* W3, float s, int u) {
  const float rx = P.pos[3 * r], ry = P.pos[3 * r + 1], rz = P.pos[3 * r + 2];
  for (int t = u; t < deg; t += 128) {
    const int sd = P.senders[e0 + t];
    edge_geometry(rx - P.pos[3 * sd] + P.shift[3 * (e0 + t)], ry - P.pos[3 * sd + 1] + P.shift[3 * (e0 + t) + 1],
                  rz - P.pos[3 * sd + 2] + P.shift[3 * (e0 + t) + 2], Ysh + t * 16, Fsh + t * 8);
  }
  __syncthreads();
  for (int t = u; t < deg * 64; t += 128) {
    const int e = t >> 6, j = t & 63; float z = 0.f;
    for (int i = 0; i < 8; ++i) z += Fsh[e * 8 + i] * W1[i * 64 + j];
    Z[t] = z;
  }
  __syncthreads();
  for (int t = u; t < deg * 64; t += 128) {
    const int e = t >> 6, j = t & 63; float z = 0.f;
    for (int i = 0; i < 64; ++i) z += silu_s(Z[e * 64 + i], s) * W2[i * 64 + j];
    Z[MB * 64 + t] = z;
  }
  __syncthreads();
  for (int t = u; t < deg * 64; t += 128) {
    const int e = t >> 6, j = t & 63; float z = 0.f;
    for (int i = 0; i < 64; ++i) z += silu_s(Z[MB * 64 + e * 64 + i], s) * W3[i * 64 + j];
    Z[2 * MB * 64 + t] = z;
  }
  __syncthreads();
}

// radial MLP backward from ga [MB*64] (gradient of the last hidden activation) to gF [MB*8]; uses gb as scratch
__device__ __forceinline__ void chunk_mlp_backward(int deg, const float* Z, float* ga, float* gb, float* gF,
                                                   const float* W1, const float* W2, const float* W3, float s, int u) {
  for (int t = u; t < deg * 64; t += 128) ga[t] *= dsilu_s(Z[2 * MB * 64 + t], s);
  __syncthreads();
  for (int t = u; t < deg * 64; t += 128) {
    const int e = t >> 6, i = t & 63; float g = 0.f;
    for (int j = 0; j < 64; ++j) g += ga[e * 64 + j] * W3[i * 64 + j];
    gb[t] = g * dsilu_s(Z[MB * 64 + t], s);
  }
  __syncthreads();
  for (int t = u; t < deg * 64; t += 128) {
    const int e = t >> 6, i = t & 63; float g = 0.f;
    for (int j = 0; j < 64; ++j) g += gb[e * 64 + j] * W2[i * 64 + j];
    ga[t] = g * dsilu_s(Z[t], s);
  }
  __syncthreads();
  for (int t = u; t < deg * 8; t += 128) {
    const int e = t >> 3, i = t & 7; float g = 0.f;
    for (int j = 0; j < 64; ++j) g += ga[e * 64 + j] * W1[i * 64 + j];
    gF[t] = g;
  }
  __syncthreads();
}

// geometry VJP of a chunk into the forces (receiver end summed in-block, sender end with atomics)
__device__ __forceinline__ void chunk_forces(const BParams& P, int r, int e0, int deg, const float* gYs, const float* gF,
                                             float* red, int u) {
  float fx = 0.f, fy = 0.f, fz = 0.f;
  const float rx = P.pos[3 * r], ry = P.pos[3 * r + 1], rz = P.pos[3 * r + 2];
  for (int t = u; t < deg; t += 128) {
    const int sd = P.senders[e0 + t];
    float gv[3];
    edge_geometry_vjp(rx - P.pos[3 * sd] + P.shift[3 * (e0 + t)], ry - P.pos[3 * sd + 1] + P.shift[3 * (e0 + t) + 1],
                      rz - P.pos[3 * sd + 2] + P.shift[3 * (e0 + t) + 2], gYs + t * 16, gF + t * 8, gv);
    fx -= gv[0]; fy -= gv[1]; fz -= gv[2];
    atomicAdd(P.forces + 3 * sd, gv[0]); atomicAdd(P.forces + 3 * sd + 1, gv[1]); atomicAdd(P.forces + 3 * sd + 2, gv[2]);
  }
  fx = block_sum(fx, red); fy = block_sum(fy, red); fz = block_sum(fz, red);
  if (u == 0) { atomicAdd(P.forces + 3 * r, fx); atomicAdd(P.forces + 3 * r + 1, fy); atomicAdd(P.forces + 3 * r + 2, fz); }
}

__global__ void __launch_bounds__(128) mace_backward(BParams P) {
  cg::grid_group grid = cg::this_grid();
  const int u = threadIdx.x;
  extern __shared__ float smem[];
  float* gAs = smem;                    // 128 * 16
  float* Ysh = gAs + 128 * 16;          // MB * 16
  float* Fsh = Ysh + MB * 16;           // MB * 8
  float* Z = Fsh + MB * 8;              // 3 * MB * 64
  float* gwp = Z + 3 * MB * 64;         // MB * 128
  float* gx1p = gwp + MB * 128;         // MB * 4 * 128
  float* gYs = gx1p + MB * 4 * 128;     // MB * 16
  float* ga = gYs + MB * 16;            // MB * 64
  float* gb = ga + MB * 64;             // MB * 64
  float* gF = gb + MB * 64;             // MB * 8
  float* vec = gF + MB * 8;             // 128 * 4 scratch
  float* red = vec + 128 * 4;           // 8

  for (int a = blockIdx.x; a < P.n; a += gridDim.x) {
    for (int t = u; t < 512; t += 128) P.dup1[(size_t)a * 512 + t] = 0.f;
    if (u < 3) P.forces[3 * a + u] = 0.f;
  }
  grid.sync();

  // ---------------- stage D: layer 1
  for (int r = blockIdx.x; r < P.n; r += gridDim.x) {
    const int e = P.elem[r];
    if (u < 16) { const float z = P.z1s[r * 16 + u]; vec[u] = dsilu_s(z, @READ_ACT@) * P.R1b[u]; }
    __syncthreads();
    float gh2 = 0.f;
    for (int j = 0; j < 16; ++j) gh2 += P.R1a[u * 16 + j] * vec[j];
    __syncthreads();
    vec[u] = gh2;
    __syncthreads();
    float gB[@NB1@];
    for (int k = 0; k < @NB1@; ++k) gB[k] = 0.f;
    { float s = 0.f; for (int v = 0; v < 128; ++v) s += P.L1_Wprod[u * 128 + v] * vec[v]; gB[0] = s; }
    // layer-1 node-feature gradient: skip connection (0e) + readout 0 (0e); 1o part from linear_up^T in stage E
    { float s = 0.f; for (int w = 0; w < 128; ++w) s += P.L1_Wsc[(e * 128 + u) * 128 + w] * vec[w];
      P.gh1[(size_t)r * 512 + u] = s + P.R0[u];
      for (int i = 0; i < 3; ++i) P.gh1[(size_t)r * 512 + 128 + 3 * u + i] = 0.f; }
    float A[16], gA[16];
    for (int k = 0; k < 16; ++k) { A[k] = P.A1s[((size_t)r * 16 + k) * 128 + u]; gA[k] = 0.f; }
    const float* L1_Wsym = P.L1_Wsym;
@SCB1@
    __syncthreads();
    for (int k = 0; k < 16; ++k) gAs[u * 16 + k] = gA[k];
    __syncthreads();
    float gagg[@NMID1@];
    for (int k = 0; k < @NMID1@; ++k) gagg[k] = 0.f;
    const float* L1_Wlin = P.L1_Wlin;
@LINT1@
    for (int e0 = P.rowptr[r]; e0 < P.rowptr[r + 1]; e0 += MB) {
      const int deg = min(MB, P.rowptr[r + 1] - e0);
      chunk_forward(P, r, e0, deg, Ysh, Fsh, Z, P.L1_W1, P.L1_W2, P.L1_W3, @ACT1@, u);
      for (int t = u; t < deg * 4 * 128; t += 128) gx1p[t] = 0.f;
      for (int t = u; t < deg * 16; t += 128) gYs[t] = 0.f;
      for (int t = u; t < deg * 64; t += 128) ga[t] = 0.f;
      __syncthreads();
      for (int p = 0; p < @NPATHS1@; ++p) {
        float wcol[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) wcol[i] = P.L1_W4[i * (@NPATHS1@ * 128) + p * 128 + u];
        for (int ee = 0; ee < deg; ++ee) {
          float w = 0.f;
#pragma unroll
          for (int i = 0; i < 64; ++i) w += silu_s(Z[2 * MB * 64 + ee * 64 + i], @ACT1@) * wcol[i];
          const size_t sb = (size_t)P.senders[e0 + ee] * 512;
          const float a0 = P.up1[sb + u];
          const float a1[3] = {P.up1[sb + 128 + 3 * u], P.up1[sb + 128 + 3 * u + 1], P.up1[sb + 128 + 3 * u + 2]};
          const float* Y = Ysh + ee * 16;
          float gw = 0.f;
          switch (p) {
@TPB1@
          }
          gwp[ee * 128 + u] = gw;
        }
        __syncthreads();
        for (int t = u; t < deg * 64; t += 128) {
          const int ee = t >> 6, k = t & 63; float g = 0.f;
          const float* W4row = P.L1_W4 + k * (@NPATHS1@ * 128) + p * 128;
          for (int q = 0; q < 128; ++q) g += gwp[ee * 128 + q] * W4row[q];
          ga[t] += g;
        }
        __syncthreads();
      }
      // sender scatter of the node-feature gradient (0e, 1o)
      for (int ee = 0; ee < deg; ++ee) {
        const size_t sb = (size_t)P.senders[e0 + ee] * 512;
        atomicAdd(P.dup1 + sb + u, gx1p[(ee * 4) * 128 + u]);
        for (int i = 0; i < 3; ++i) atomicAdd(P.dup1 + sb + 128 + 3 * u + i, gx1p[(ee * 4 + 1 + i) * 128 + u]);
      }
      chunk_mlp_backward(deg, Z, ga, gb, gF, P.L1_W1, P.L1_W2, P.L1_W3, @ACT1@, u);
      chunk_forces(P, r, e0, deg, gYs, gF, red, u);
      __syncthreads();
    }
  }
  grid.sync();

  // ---------------- stage E: layer 0
  for (int r = blockIdx.x; r < P.n; r += gridDim.x) {
    const int e = P.elem[r];
    // gh1 = skip + readout0 (from stage D) + linear_up1^T(dup1)
    float g0 = P.gh1[(size_t)r * 512 + u], g1[3] = {0.f, 0.f, 0.f};
    for (int t = u; t < 512; t += 128) vec[t] = P.dup1[(size_t)r * 512 + t];
    __syncthreads();
    for (int v = 0; v < 128; ++v) {
      g0 += P.L1_Wup[u * 128 + v] * vec[v];
      const float w1 = P.L1_Wup[128 * 128 + u * 128 + v];
      g1[0] += w1 * vec[128 + 3 * v]; g1[1] += w1 * vec[128 + 3 * v + 1]; g1[2] += w1 * vec[128 + 3 * v + 2];
    }
    __syncthreads();
    vec[u * 4] = g0; vec[u * 4 + 1] = g1[0]; vec[u * 4 + 2] = g1[1]; vec[u * 4 + 3] = g1[2];
    __syncthreads();
    float gB[@NB0@];
    for (int k = 0; k < @NB0@; ++k) gB[k] = 0.f;
    const float* L0_Wprod = P.L0_Wprod;
@PRODT0@
    float A[16], gA[16];
    for (int k = 0; k < 16; ++k) { A[k] = P.A0s[((size_t)r * 16 + k) * 128 + u]; gA[k] = 0.f; }
    const float* L0_Wsym = P.L0_Wsym;
@SCB0@
    __syncthreads();
    for (int k = 0; k < 16; ++k) gAs[u * 16 + k] = gA[k];
    __syncthreads();
    float gagg[@NMID0@];
    for (int k = 0; k < @NMID0@; ++k) gagg[k] = 0.f;
    const float* L0_Wlin = P.L0_Wlin;
@LINT0@
    for (int e0 = P.rowptr[r]; e0 < P.rowptr[r + 1]; e0 += MB) {
      const int deg = min(MB, P.rowptr[r + 1] - e0);
      chunk_forward(P, r, e0, deg, Ysh, Fsh, Z, P.L0_W1, P.L0_W2, P.L0_W3, @ACT0@, u);
      for (int t = u; t < deg * 16; t += 128) gYs[t] = 0.f;
      for (int t = u; t < deg * 64; t += 128) ga[t] = 0.f;
      __syncthreads();
      for (int p = 0; p < @NPATHS0@; ++p) {
        float wcol[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) wcol[i] = P.L0_W4[i * (@NPATHS0@ * 128) + p * 128 + u];
        for (int ee = 0; ee < deg; ++ee) {
          float w = 0.f;
#pragma unroll
          for (int i = 0; i < 64; ++i) w += silu_s(Z[2 * MB * 64 + ee * 64 + i], @ACT0@) * wcol[i];
          const float a0 = P.up0[(size_t)P.senders[e0 + ee] * 128 + u];
          const float* Y = Ysh + ee * 16;
          float gw = 0.f;
          switch (p) {
@TPB0@
          }
          gwp[ee * 128 + u] = gw;
        }
        __syncthreads();
        for (int t = u; t < deg * 64; t += 128) {
          const int ee = t >> 6, k = t & 63; float g = 0.f;
          const float* W4row = P.L0_W4 + k * (@NPATHS0@ * 128) + p * 128;
          for (int q = 0; q < 128; ++q) g += gwp[ee * 128 + q] * W4row[q];
          ga[t] += g;
        }
        __syncthreads();
      }
      chunk_mlp_backward(deg, Z, ga, gb, gF, P.L0_W1, P.L0_W2, P.L0_W3, @ACT0@, u);
      chunk_forces(P, r, e0, deg, gYs, gF, red, u);
      __syncthreads();
    }
  }
}
"""


def build_step_spec(model) -> StepSpec:
    fwd = build_full_spec(model)
    n_el = fwd.n_elements
    # ---- backward generated pieces
    code = {}
    for li, (blk, prod) in enumerate(zip(model.interactions, model.products)):
        code[f"TPB{li}"] = gen_tp_bwd(blk.conv_tp, "gagg", with_x1=(li == 1))
        code[f"SCB{li}"] = gen_sc_bwd(prod.symmetric_contractions, "A", "gB", "gA", f"L{li}_Wsym", n_el)
        mid_off, off = [], 0
        for _, _, l in blocks(blk.conv_tp.irreps_out):
            mid_off.append(off)
            off += 2 * l + 1
        code[f"NMID{li}"] = off
        code[f"NPATHS{li}"] = len(blk.conv_tp.instructions)
        code[f"LINT{li}"] = gen_linear_T(blk.linear, "gAs", 16, [0, 1, 4, 9], "gagg", mid_off, f"L{li}_Wlin")
        poff, off = [], 0
        for _, _, l in blocks(prod.linear.irreps_in):
            poff.append(off)
            off += 2 * l + 1
        code[f"NB{li}"] = off
        if li == 0:
            code["PRODT0"] = gen_linear_T(prod.linear, "vec", 4, poff, "gB", poff, "L0_Wprod")
    bwd = BWD.replace("@MB@", str(MB))
    for k, v in code.items():
        bwd = bwd.replace(f"@{k}@", str(v))
    geo_vjp = gen_geometry_vjp(float(model.r_max), len(model.radial_embedding.bessel_fn.bessel_weights),
                               float(model.radial_embedding.cutoff_fn.p))
    # ACT constants: reuse the values substituted into the forward source
    import re

    act0 = re.search(r"P\.L0_W3, (\S+?f), u\);", fwd.source).group(1)
    act1 = re.search(r"P\.L1_W3, (\S+?f), u\);", fwd.source).group(1)
    read_act = re.search(r"zr = silu_s\(zr, (\S+?f)\)", fwd.source).group(1)
    bwd = bwd.replace("@ACT0@", act0).replace("@ACT1@", act1).replace("@READ_ACT@", read_act)
    bwd = bwd.replace("P.up0[", "P.up0_[")                                # layer-0 sender features (forward output)
    bwd = bwd.replace("  const float *A0s, *A1s, *z1s, *up1;", "  const float *A0s, *A1s, *z1s, *up1, *up0_;")
    full = fwd.source
    for old, new in [("  float *up0, *sc0, *up1, *sc1, *energy;", "  float *up0, *sc0, *up1, *sc1, *energy, *A0s, *A1s, *z1s;")]:
        full = full.replace(old, new)
    # apply the forward-saving edits to the substituted forward source
    for li in (0, 1):
        nb = re.search(r"float B\[(\d+)\];", full.split("stage C" if li == 1 else "stage B", 1)[1]).group(1)
        anchor = f"    float B[{nb}];"
        part_split = "stage C" if li == 1 else "stage B"
        head, tail = full.split(part_split, 1)
        tail = tail.replace(anchor, f"    for (int k = 0; k < 16; ++k) P.A{li}s[((size_t)r * 16 + k) * 128 + u] = A[k];\n" + anchor, 1)
        full = head + part_split + tail
    full = re.sub(r"(      zr = silu_s\(zr, \S+?f\) \* P\.R1b\[u\];)", r"      P.z1s[r * 16 + u] = zr;\n\1", full, count=1)
    full = full.replace("  auto energy = torch::empty({n_graphs}, opt);",
                        "  auto energy = torch::empty({n_graphs}, opt);\n"
                        "  auto A0s = torch::empty({n, 16, 128}, opt), A1s = torch::empty({n, 16, 128}, opt), z1s = torch::empty({n, 16}, opt);")
    full = full.replace("P.sc1 = sc1.data_ptr<float>(); P.energy = energy.data_ptr<float>();",
                        "P.sc1 = sc1.data_ptr<float>(); P.energy = energy.data_ptr<float>();\n"
                        "  P.A0s = A0s.data_ptr<float>(); P.A1s = A1s.data_ptr<float>(); P.z1s = z1s.data_ptr<float>();")
    full = full.replace("  return {energy, up0, up1};", "  return {energy, up0, up1, A0s, A1s, z1s};")
    assert full.count("P.A0s[") == 1 and full.count("P.A1s[") == 1 and full.count("P.z1s[") == 1, "forward save edits"
    smem = 4 * (128 * 16 + MB * 16 + MB * 8 + 3 * MB * 64 + MB * 128 + MB * 4 * 128 + MB * 16 + 2 * MB * 64 + MB * 8 + 128 * 4 + 8)
    host = HOST_BWD.replace("@SMEM@", str(smem))
    source = full.replace("int64_t max_grid() {", geo_vjp + bwd + host + "\nint64_t max_grid() {", 1)
    return StepSpec(source=source, tensors=fwd.tensors, smem_bytes=smem)


HOST_BWD = r"""
torch::Tensor backward(torch::Tensor pos, torch::Tensor shift, torch::Tensor rowptr, torch::Tensor senders,
                       torch::Tensor elem, std::vector<torch::Tensor> saved, std::vector<torch::Tensor> W, int64_t grid) {
  const int n = pos.size(0);
  auto opt = pos.options();
  auto dup1 = torch::empty({n, 512}, opt), gh1 = torch::empty({n, 512}, opt), forces = torch::empty({n, 3}, opt);
  BParams P;
  P.pos = pos.data_ptr<float>(); P.shift = shift.data_ptr<float>(); P.rowptr = rowptr.data_ptr<int>();
  P.senders = senders.data_ptr<int>(); P.elem = elem.data_ptr<int>(); P.n = n;
  P.up0_ = saved[0].data_ptr<float>(); P.up1 = saved[1].data_ptr<float>();
  P.A0s = saved[2].data_ptr<float>(); P.A1s = saved[3].data_ptr<float>(); P.z1s = saved[4].data_ptr<float>();
  // W in WEIGHT_ORDER: Wemb, E0, R0, R1a, R1b, L0_{W1,W2,W3,W4,Wup,Wsc,Wlin,Wsym,Wprod}, L1_{...}
  P.R0 = W[2].data_ptr<float>(); P.R1a = W[3].data_ptr<float>(); P.R1b = W[4].data_ptr<float>();
  P.L0_W1 = W[5].data_ptr<float>(); P.L0_W2 = W[6].data_ptr<float>(); P.L0_W3 = W[7].data_ptr<float>(); P.L0_W4 = W[8].data_ptr<float>();
  P.L0_Wlin = W[11].data_ptr<float>(); P.L0_Wsym = W[12].data_ptr<float>(); P.L0_Wprod = W[13].data_ptr<float>();
  P.L1_W1 = W[14].data_ptr<float>(); P.L1_W2 = W[15].data_ptr<float>(); P.L1_W3 = W[16].data_ptr<float>(); P.L1_W4 = W[17].data_ptr<float>();
  P.L1_Wup = W[18].data_ptr<float>(); P.L1_Wsc = W[19].data_ptr<float>(); P.L1_Wlin = W[20].data_ptr<float>();
  P.L1_Wsym = W[21].data_ptr<float>(); P.L1_Wprod = W[22].data_ptr<float>();
  P.dup1 = dup1.data_ptr<float>(); P.gh1 = gh1.data_ptr<float>(); P.forces = forces.data_ptr<float>();
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(mace_backward, cudaFuncAttributeMaxDynamicSharedMemorySize, @SMEM@); attr = true; }
  void* args[] = {&P};
  cudaLaunchCooperativeKernel((void*)mace_backward, dim3((unsigned)grid), dim3(128), args, @SMEM@, at::cuda::getCurrentCUDAStream());
  return forces;
}

int64_t max_grid_bwd() {
  int dev, sms, per_sm;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaFuncSetAttribute(mace_backward, cudaFuncAttributeMaxDynamicSharedMemorySize, @SMEM@);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mace_backward, 128, @SMEM@);
  return (int64_t)sms * per_sm;
}
"""


def load_step(spec: StepSpec, verbose=False):
    from torch.utils.cpp_extension import load_inline

    name = "mace_step_" + hashlib.sha1(spec.source.encode()).hexdigest()[:10]
    decl = ("std::vector<torch::Tensor> forward(torch::Tensor pos, torch::Tensor shift, torch::Tensor rowptr, "
            "torch::Tensor senders, torch::Tensor elem, torch::Tensor batch, int64_t n_graphs, "
            "std::vector<torch::Tensor> W, int64_t grid);\n"
            "torch::Tensor backward(torch::Tensor pos, torch::Tensor shift, torch::Tensor rowptr, torch::Tensor senders, "
            "torch::Tensor elem, std::vector<torch::Tensor> saved, std::vector<torch::Tensor> W, int64_t grid);\n"
            "int64_t max_grid();\nint64_t max_grid_bwd();")
    return load_inline(name=name, cpp_sources=decl, cuda_sources=spec.source,
                       functions=["forward", "backward", "max_grid", "max_grid_bwd"],
                       extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"], verbose=verbose)


__all__ = ["build_step_spec", "load_step", "WEIGHT_ORDER", "MB"]
