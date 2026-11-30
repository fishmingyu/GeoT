"""Parameterised SpMM kernel families (Triton), the initial known-variant set.

They follow the variant axes GeoT's CUDA kernels explore, made explicit:

  csr_row  : row-split. A program owns ROWS rows x BF features and walks each
             row's nonzeros in chunks of BK. Best when degrees are uniform;
             load-imbalanced on power-law rows.
  seg_pr   : nnz-split + parallel segmented scan (GeoT "PR"). A program owns
             CHUNK consecutive nonzeros x BF features, does a segmented
             inclusive scan over the sorted row ids and atomically adds each
             segment's tail. Balanced regardless of degree skew.
  seg_sr   : nnz-split + serial segment walk (GeoT "SR"). A program walks
             GROUP consecutive nonzeros one at a time, accumulating in
             registers and flushing with an atomic add at each row boundary.

Index tensors are int64 (row ids for seg_*, rowptr for csr_row), values and X
are float32. Output is [n_rows, F] float32; seg_* need a zeroed output.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _csr_row_kernel(rowptr, col, val, x, out, n_rows, F,
                    ROWS: tl.constexpr, BK: tl.constexpr, BF: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_f = tl.program_id(1)
    f = pid_f * BF + tl.arange(0, BF)
    fm = f < F
    for i in tl.static_range(ROWS):
        r = pid_r * ROWS + i
        rv = r < n_rows
        start = tl.load(rowptr + r, mask=rv, other=0)
        end = tl.load(rowptr + r + 1, mask=rv, other=0)
        acc = tl.zeros((BF,), dtype=tl.float32)
        for k in range(start, end, BK):
            offs = k + tl.arange(0, BK)
            m = offs < end
            c = tl.load(col + offs, mask=m, other=0)
            v = tl.load(val + offs, mask=m, other=0.0)
            xv = tl.load(x + c[:, None] * F + f[None, :], mask=m[:, None] & fm[None, :], other=0.0)
            acc += tl.sum(v[:, None] * xv, axis=0)
        tl.store(out + r.to(tl.int64) * F + f, acc, mask=fm & rv)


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


@triton.jit
def _seg_sr_kernel(row, col, val, x, out, nnz, F,
                   GROUP: tl.constexpr, BF: tl.constexpr):
    pid_e = tl.program_id(0)
    pid_f = tl.program_id(1)
    f = pid_f * BF + tl.arange(0, BF)
    fm = f < F
    base = pid_e.to(tl.int64) * GROUP
    acc = tl.zeros((BF,), dtype=tl.float32)
    for i in range(GROUP):
        e = base + i
        ev = e < nnz
        r = tl.load(row + e, mask=ev, other=0)
        r_next = tl.load(row + e + 1, mask=(e + 1) < nnz, other=-1)
        c = tl.load(col + e, mask=ev, other=0)
        v = tl.load(val + e, mask=ev, other=0.0)
        acc += v * tl.load(x + c * F + f, mask=fm & ev, other=0.0)
        flush = (r != r_next) | (i == GROUP - 1)
        tl.atomic_add(out + r * F + f, acc, mask=fm & ev & flush, sem="relaxed")
        acc = tl.where(flush, tl.zeros_like(acc), acc)


def csr_row_spmm(rowptr, col, val, x, out, ROWS: int, BK: int, BF: int, num_warps: int = 4):
    n_rows, F = out.shape
    grid = (triton.cdiv(n_rows, ROWS), triton.cdiv(F, BF))
    _csr_row_kernel[grid](rowptr, col, val, x, out, n_rows, F, ROWS=ROWS, BK=BK, BF=BF,
                          num_warps=num_warps)
    return out


def seg_pr_spmm(row, col, val, x, out, CHUNK: int, BF: int, num_warps: int = 4):
    nnz = row.numel()
    F = out.shape[1]
    out.zero_()
    grid = (triton.cdiv(nnz, CHUNK), triton.cdiv(F, BF))
    _seg_pr_kernel[grid](row, col, val, x, out, nnz, F, CHUNK=CHUNK, BF=BF, num_warps=num_warps)
    return out


def seg_sr_spmm(row, col, val, x, out, GROUP: int, BF: int, num_warps: int = 1):
    nnz = row.numel()
    F = out.shape[1]
    out.zero_()
    grid = (triton.cdiv(nnz, GROUP), triton.cdiv(F, BF))
    _seg_sr_kernel[grid](row, col, val, x, out, nnz, F, GROUP=GROUP, BF=BF, num_warps=num_warps)
    return out


# --------------------------------------------------------------------------
# Block-sparse (BSR) SpMM on tensor cores, for graphs whose nonzeros cluster
# into dense blocks once nodes are ordered by locality (radius graphs of atoms
# sorted along a space-filling curve, like the cluster-pair lists of MD codes).
# Each nonzero BS x BS block multiplies a BS-row slice of X that is loaded once
# and reused by all BS output rows, instead of being gathered row by row.
# "tf32x3" splits fp32 operands into three TF32 products, which keeps fp32
# accuracy at tensor-core speed.

@triton.jit
def _bsr_kernel(brow_ptr, bcol, bval, x, out, n_rows, n_cols, F,
                BS: tl.constexpr, BF: tl.constexpr, PREC: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_f = tl.program_id(1)
    ii = tl.arange(0, BS)
    f = pid_f * BF + tl.arange(0, BF)
    fm = f < F
    start = tl.load(brow_ptr + pid_b)
    end = tl.load(brow_ptr + pid_b + 1)
    acc = tl.zeros((BS, BF), dtype=tl.float32)
    for k in range(start, end):
        c = tl.load(bcol + k)
        a = tl.load(bval + k.to(tl.int64) * BS * BS + ii[:, None] * BS + ii[None, :])
        xr = c * BS + ii
        xv = tl.load(x + xr[:, None].to(tl.int64) * F + f[None, :],
                     mask=(xr[:, None] < n_cols) & fm[None, :], other=0.0)
        acc += tl.dot(a, xv, input_precision=PREC)
    r = pid_b * BS + ii
    tl.store(out + r[:, None].to(tl.int64) * F + f[None, :], acc,
             mask=(r[:, None] < n_rows) & fm[None, :])


def to_bsr(rowptr, col, val, n_rows: int, n_cols: int, BS: int):
    """CSR (device tensors) -> BSR: (block_rowptr int32, block_col int32, dense blocks [nb, BS, BS])."""
    row = torch.repeat_interleave(torch.arange(n_rows, device=col.device), torch.diff(rowptr))
    nbc = triton.cdiv(n_cols, BS)
    key = (row // BS) * nbc + col // BS
    ukey, inv = torch.unique(key, sorted=True, return_inverse=True)
    blocks = torch.zeros(ukey.numel(), BS, BS, dtype=val.dtype, device=val.device)
    blocks[inv, row % BS, col % BS] = val
    brow = ukey // nbc
    nbr = triton.cdiv(n_rows, BS)
    bptr = torch.zeros(nbr + 1, dtype=torch.int64, device=col.device)
    bptr[1:] = torch.cumsum(torch.bincount(brow, minlength=nbr), 0)
    return bptr.to(torch.int32), (ukey % nbc).to(torch.int32), blocks


def bsr_spmm(bptr, bcol, blocks, x, out, BS: int, BF: int, prec: str = "tf32x3",
             num_warps: int = 4, num_stages: int = 3):
    n_rows, F = out.shape
    grid = (bptr.numel() - 1, triton.cdiv(F, BF))
    _bsr_kernel[grid](bptr, bcol, blocks, x, out, n_rows, x.shape[0], F,
                      BS=BS, BF=BF, PREC=prec, num_warps=num_warps, num_stages=num_stages)
    return out
