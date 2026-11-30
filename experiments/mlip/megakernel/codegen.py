"""Generate and build the fused forward kernel of one MACE interaction block (message path).

The kernel is one cooperative launch with two stages separated by a grid-wide
barrier:

  stage 1  per atom: linear_up (one 128x128 matrix per irrep type, applied
           to every component), written to a global scratch buffer;
  stage 2  per receiving atom, over its incoming edges in receiver-sorted CSR
           order (segmented reduction, no atomics): the radial MLP
           (8 -> 64 -> 64 -> 64, normalized SiLU) for all edges of the atom in
           shared memory, then for each tensor-product path the path's 128
           per-edge weights (last MLP layer, never materialized in memory)
           and the channel-wise tensor product with the gathered sender
           features and the edge spherical harmonics, accumulated in
           registers; finally the output linear and 1 / avg_num_neighbors.

One thread block of 128 threads handles one atom at a time, thread u owns
channel u. Wigner 3j coefficients, path weights and layer constants are read
from the e3nn modules of the MACE block and baked into the generated source.
fp32 throughout; this is the correctness-first version (CUDA cores, no tensor
cores, one atom per block).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

from reference import blocks

MAX_DEG = 32          # edges per chunk kept in shared memory (static shared memory < 48 KB)


@dataclass
class Spec:
    """Everything the kernel needs from one MACE interaction block, host side."""
    n_in1: int                 # node feature dim (128x0e+128x1o = 512)
    n_mid: int                 # tensor-product output dim per channel (sum of 2l+1 over the 10 paths = 40)
    n_out: int                 # output dim per channel (0e+1o+2e+3o = 16)
    source: str
    tensors: dict


def build_spec(blk) -> Spec:
    from e3nn import o3

    tp, up, lin, net = blk.conv_tp, blk.linear_up, blk.linear, blk.conv_tp_weights
    mul = 128
    b_in = blocks(tp.irreps_in1)
    assert [(m, l) for _, m, l in b_in] == [(mul, 0), (mul, 1)], tp.irreps_in1
    b_sh = blocks(tp.irreps_in2)
    b_mid = blocks(tp.irreps_out)
    b_out = blocks(lin.irreps_out)
    assert all(m == mul for _, m, _ in b_mid + b_out)
    assert [l for _, _, l in b_out] == [0, 1, 2, 3], lin.irreps_out
    mid_off, off = [], 0                     # per-channel offset of each mid block in acc[]
    for _, _, l in b_mid:
        mid_off.append(off)
        off += 2 * l + 1
    n_mid = off
    out_off, off = [], 0
    for _, _, l in b_out:
        out_off.append(off)
        off += 2 * l + 1
    n_out = off
    # ---- tensor product paths: generated straight-line code
    lines = []
    for p, ins in enumerate(tp.instructions):
        _, _, l1 = b_in[ins.i_in1]
        s2, _, l2 = b_sh[ins.i_in2]
        _, _, l3 = b_mid[ins.i_out]
        C = o3.wigner_3j(l1, l2, l3, dtype=torch.float64)
        x = "a0" if l1 == 0 else "a1"
        lines.append(f"    case {p}: {{  // path {p}: l1={l1} x l2={l2} -> l3={l3}, weight {ins.path_weight:.6f}")
        lines.append(f"      const float pw = {ins.path_weight!r}f * w;")
        for k in range(2 * l3 + 1):
            terms = []
            for i in range(2 * l1 + 1):
                for j in range(2 * l2 + 1):
                    c = float(C[i, j, k])
                    if abs(c) > 1e-12:
                        xi = f"{x}[{i}]" if l1 else "a0[0]"
                        terms.append(f"{c!r}f * {xi} * Y[{s2 + j}]")
            if terms:
                lines.append(f"      acc[{mid_off[ins.i_out] + k}] += pw * ({' + '.join(terms)});")
        lines.append("    } break;")
    tp_code = "\n".join(lines)
    n_paths = len(tp.instructions)
    # ---- output linear: per output irrep, the mid blocks feeding it
    lin_rows = []                            # (mid block, out block, path weight, weight offset)
    woff = 0
    for ins in lin.instructions:
        lin_rows.append((ins.i_in, ins.i_out, ins.path_weight, woff))
        woff += mul * mul
    W_lin = torch.stack([lin.weight[o:o + mul * mul].view(mul, mul).double() * pw / float(blk.avg_num_neighbors)
                         for _, _, pw, o in lin_rows])
    lin_code = []
    for r, (bi, bo, _, _) in enumerate(lin_rows):
        l = b_mid[bi][2]
        assert b_out[bo][2] == l
        lin_code.append(f"    {{ const float* W = Wlin + {r} * 128 * 128;")
        lin_code.append("      for (int q = 0; q < 128; ++q) { const float wq = W[q * 128 + u];")
        for k in range(2 * l + 1):
            lin_code.append(f"        o[{out_off[bo] + k}] += wq * agg[q * NMID + {mid_off[bi] + k}];")
        lin_code.append("      } }")
    # ---- linear_up
    assert len(up.instructions) == 2
    W_up = torch.stack([up.weight[i * mul * mul:(i + 1) * mul * mul].view(mul, mul).double() * ins.path_weight
                        for i, ins in enumerate(up.instructions)])
    # ---- radial MLP (e3nn FullyConnectedNet): fold 1/sqrt(fan_in), var factors
    layers = list(net)
    assert len(layers) == 4 and all(lay.act is not None for lay in layers[:3]) and layers[3].act is None
    Ws, act_scale = [], None
    for lay in layers:
        if lay.act is not None:
            Ws.append(lay.weight.double() / (lay.h_in * lay.var_in) ** 0.5)
            cst = float(getattr(lay.act, "cst", 1.0))
            s = cst * lay.var_out ** 0.5
            assert act_scale is None or abs(act_scale - s) < 1e-12
            act_scale = s
        else:
            Ws.append(lay.weight.double() / (lay.h_in * lay.var_in / lay.var_out) ** 0.5)
    assert [tuple(w.shape) for w in Ws] == [(8, 64), (64, 64), (64, 64), (64, n_paths * mul)]
    src = SOURCE.replace("@TP_CODE@", tp_code).replace("@LIN_CODE@", "\n".join(lin_code)) \
        .replace("@NMID@", str(n_mid)).replace("@NOUT@", str(n_out)).replace("@NPATHS@", str(n_paths)) \
        .replace("@ACT_SCALE@", repr(act_scale) + "f").replace("@MAX_DEG@", str(MAX_DEG))
    tensors = dict(W_up=W_up.float(), W1=Ws[0].float(), W2=Ws[1].float(), W3=Ws[2].float(), W4=Ws[3].float(),
                   W_lin=W_lin.float())
    return Spec(n_in1=512, n_mid=n_mid, n_out=n_out, source=src, tensors=tensors)


SOURCE = r"""
#include <torch/extension.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

#define NMID @NMID@
#define NOUT @NOUT@
#define NPATHS @NPATHS@
#define MAX_DEG @MAX_DEG@

__device__ __forceinline__ float silu_n(float z) { return @ACT_SCALE@ * z / (1.f + __expf(-z)); }

__global__ void __launch_bounds__(128) block_fwd(
    const float* __restrict__ x, const float* __restrict__ Wup, float* __restrict__ up,
    const int* __restrict__ rowptr, const int* __restrict__ senders,
    const float* __restrict__ efeat, const float* __restrict__ sh,
    const float* __restrict__ W1, const float* __restrict__ W2, const float* __restrict__ W3,
    const float* __restrict__ W4, const float* __restrict__ Wlin, float* __restrict__ out, int n) {
  cg::grid_group grid = cg::this_grid();
  const int u = threadIdx.x;
  __shared__ float xs[512];
  __shared__ float H[2][MAX_DEG * 64];
  __shared__ float Ysh[MAX_DEG * 16];
  __shared__ float agg[128 * NMID];

  // ---- stage 1: linear_up
  for (int a = blockIdx.x; a < n; a += gridDim.x) {
    for (int t = u; t < 512; t += 128) xs[t] = x[(size_t)a * 512 + t];
    __syncthreads();
    float o0 = 0.f, o1[3] = {0.f, 0.f, 0.f};
    for (int q = 0; q < 128; ++q) {
      const float w0 = Wup[q * 128 + u], w1 = Wup[128 * 128 + q * 128 + u];
      o0 += xs[q] * w0;
      o1[0] += xs[128 + 3 * q] * w1; o1[1] += xs[128 + 3 * q + 1] * w1; o1[2] += xs[128 + 3 * q + 2] * w1;
    }
    up[(size_t)a * 512 + u] = o0;
    up[(size_t)a * 512 + 128 + 3 * u] = o1[0];
    up[(size_t)a * 512 + 128 + 3 * u + 1] = o1[1];
    up[(size_t)a * 512 + 128 + 3 * u + 2] = o1[2];
    __syncthreads();
  }
  grid.sync();

  // ---- stage 2: per receiving atom
  for (int r = blockIdx.x; r < n; r += gridDim.x) {
    float acc[NMID];
#pragma unroll
    for (int k = 0; k < NMID; ++k) acc[k] = 0.f;
    for (int e0 = rowptr[r]; e0 < rowptr[r + 1]; e0 += MAX_DEG) {
      const int deg = min(MAX_DEG, rowptr[r + 1] - e0);
      // radial MLP layers 1-3 for all edges of the chunk, (edge, unit) pairs spread over the threads
      for (int t = u; t < deg * 64; t += 128) {
        const int e = t >> 6, j = t & 63;
        float z = 0.f;
        for (int i = 0; i < 8; ++i) z += efeat[(size_t)(e0 + e) * 8 + i] * W1[i * 64 + j];
        H[0][t] = silu_n(z);
      }
      for (int t = u; t < deg * 16; t += 128) Ysh[t] = sh[(size_t)e0 * 16 + t];
      __syncthreads();
      for (int t = u; t < deg * 64; t += 128) {
        const int e = t >> 6, j = t & 63;
        float z = 0.f;
        for (int i = 0; i < 64; ++i) z += H[0][e * 64 + i] * W2[i * 64 + j];
        H[1][t] = silu_n(z);
      }
      __syncthreads();
      for (int t = u; t < deg * 64; t += 128) {
        const int e = t >> 6, j = t & 63;
        float z = 0.f;
        for (int i = 0; i < 64; ++i) z += H[1][e * 64 + i] * W3[i * 64 + j];
        H[0][t] = silu_n(z);
      }
      __syncthreads();
      // per path: this channel's last-layer weight column, then the tensor product over the edges
      for (int p = 0; p < NPATHS; ++p) {
        float wcol[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) wcol[i] = W4[(size_t)i * (NPATHS * 128) + p * 128 + u];
        for (int e = 0; e < deg; ++e) {
          float w = 0.f;
#pragma unroll
          for (int i = 0; i < 64; ++i) w += H[0][e * 64 + i] * wcol[i];
          const int s = senders[e0 + e];
          const float a0[1] = {up[(size_t)s * 512 + u]};
          const float a1[3] = {up[(size_t)s * 512 + 128 + 3 * u], up[(size_t)s * 512 + 128 + 3 * u + 1],
                               up[(size_t)s * 512 + 128 + 3 * u + 2]};
          const float* Y = Ysh + e * 16;
          switch (p) {
@TP_CODE@
          }
        }
      }
      __syncthreads();
    }
    // output linear (already scaled by 1/avg_num_neighbors)
#pragma unroll
    for (int k = 0; k < NMID; ++k) agg[u * NMID + k] = acc[k];
    __syncthreads();
    float o[NOUT];
#pragma unroll
    for (int k = 0; k < NOUT; ++k) o[k] = 0.f;
@LIN_CODE@
    // write in e3nn mul_ir layout: 0e [128], 1o [128 x 3], 2e [128 x 5], 3o [128 x 7]
    float* orow = out + (size_t)r * (128 * NOUT);
    orow[u] = o[0];
    for (int k = 0; k < 3; ++k) orow[128 + 3 * u + k] = o[1 + k];
    for (int k = 0; k < 5; ++k) orow[512 + 5 * u + k] = o[4 + k];
    for (int k = 0; k < 7; ++k) orow[1152 + 7 * u + k] = o[9 + k];
    __syncthreads();
  }
}

torch::Tensor run(torch::Tensor x, torch::Tensor Wup, torch::Tensor rowptr, torch::Tensor senders,
                  torch::Tensor efeat, torch::Tensor sh, torch::Tensor W1, torch::Tensor W2, torch::Tensor W3,
                  torch::Tensor W4, torch::Tensor Wlin, int64_t grid) {
  const int n = x.size(0);
  auto up = torch::empty_like(x);
  auto out = torch::empty({n, 128 * NOUT}, x.options());
  const float* xp = x.data_ptr<float>(); const float* wup = Wup.data_ptr<float>(); float* upp = up.data_ptr<float>();
  const int* rp = rowptr.data_ptr<int>(); const int* sp = senders.data_ptr<int>();
  const float* ef = efeat.data_ptr<float>(); const float* shp = sh.data_ptr<float>();
  const float* w1 = W1.data_ptr<float>(); const float* w2 = W2.data_ptr<float>(); const float* w3 = W3.data_ptr<float>();
  const float* w4 = W4.data_ptr<float>(); const float* wl = Wlin.data_ptr<float>(); float* op = out.data_ptr<float>();
  int nn = n;
  void* args[] = {&xp, &wup, &upp, &rp, &sp, &ef, &shp, &w1, &w2, &w3, &w4, &wl, &op, &nn};
  cudaLaunchCooperativeKernel((void*)block_fwd, dim3((unsigned)grid), dim3(128), args, 0, at::cuda::getCurrentCUDAStream());
  return out;
}

int64_t max_grid() {
  int dev, sms, per_sm;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, block_fwd, 128, 0);
  return (int64_t)sms * per_sm;
}
"""


def load(spec: Spec, verbose=False):
    from torch.utils.cpp_extension import load_inline

    name = "mace_block_fwd_" + hashlib.sha1(spec.source.encode()).hexdigest()[:10]
    return load_inline(name=name, cpp_sources="torch::Tensor run(torch::Tensor x, torch::Tensor Wup, torch::Tensor rowptr, "
                       "torch::Tensor senders, torch::Tensor efeat, torch::Tensor sh, torch::Tensor W1, torch::Tensor W2, "
                       "torch::Tensor W3, torch::Tensor W4, torch::Tensor Wlin, int64_t grid);\nint64_t max_grid();",
                       cuda_sources="#include <ATen/cuda/CUDAContext.h>\n" + spec.source, functions=["run", "max_grid"],
                       extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"], verbose=verbose)
