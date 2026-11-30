"""Optimized SpMM implementation using Triton."""
import triton
import triton.language as tl


@triton.jit
def _spmm(ptr, col, weight, x, out, F: tl.constexpr, BLOCK_E: tl.constexpr,
          BLOCK_F: tl.constexpr):
    row = tl.program_id(0)
    feat = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)
    start = tl.load(ptr + row)
    end = tl.load(ptr + row + 1)
    acc = tl.zeros((BLOCK_F,), dtype=tl.float32)
    for base in range(start, end, BLOCK_E):
        ei = base + tl.arange(0, BLOCK_E)
        cols = tl.load(col + ei, mask=ei < end, other=0)
        w = tl.load(weight + ei, mask=ei < end, other=0.)
        xv = tl.load(x + cols[:, None] * F + feat[None, :], mask=(ei < end)[:, None] & (feat < F)[None, :], other=0.)
        acc += tl.sum(w[:, None] * xv, axis=0)
    tl.store(out + row * F + feat, acc, mask=feat < F)


def launch(inputs, outputs, shape):
    ptr, row, col, val, x = inputs
    _spmm[(shape["N"], triton.cdiv(shape["F"], 32))](ptr, col, val, x, outputs[0], shape["F"], 32, 32, num_warps=2)
