"""Source-selected OGB segmented reduction, exposed with the shared ddot ABI."""
import triton
import triton.language as tl


@triton.jit
def _seg_combine(lv, lr, rv, rr):
    return tl.where(lr == rr, lv + rv, rv), rr


@triton.jit
def _seg_pr_kernel(row, col, val, x, out, nnz, F,
                   CHUNK: tl.constexpr, BF: tl.constexpr):
    pid_e = tl.program_id(0)
    pid_f = tl.program_id(1)
    offs = pid_e.to(tl.int64) * CHUNK + tl.arange(0, CHUNK)
    m = offs < nnz
    f = pid_f * BF + tl.arange(0, BF)
    fm = f < F
    r = tl.load(row + offs, mask=m, other=-1)
    r_next = tl.load(row + offs + 1, mask=(offs + 1) < nnz, other=-1)
    c = tl.load(col + offs, mask=m, other=0)
    v = tl.load(val + offs, mask=m, other=0.0)
    xv = tl.load(x + c[:, None] * F + f[None, :], mask=m[:, None] & fm[None, :], other=0.0)
    p = v[:, None] * xv
    rb = tl.broadcast_to(r[:, None], (CHUNK, BF))
    s, _ = tl.associative_scan((p, rb), axis=0, combine_fn=_seg_combine)
    is_end = (r != r_next) | (tl.arange(0, CHUNK) == CHUNK - 1)
    msk = (m & is_end)[:, None] & fm[None, :]
    tl.atomic_add(out + r[:, None] * F + f[None, :], s, mask=msk, sem="relaxed")


def launch(inputs, outputs, shape):
    ptr, row, col, val, x = inputs
    out, = outputs
    out.zero_()
    grid = (triton.cdiv(shape["E"], 32), triton.cdiv(shape["F"], 32))
    _seg_pr_kernel[grid](row, col, val, x, out, shape["E"], shape["F"], CHUNK=32, BF=32, num_warps=4)
