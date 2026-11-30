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


# --------------------------------------------------------------------------
# Degree-sorted row blocks, for skewed degree distributions. Rows are visited
# in order of decreasing degree, so the R rows of a program have similar
# lengths and a 2D [R, BK] tile of nonzeros is mostly full; no atomics.
# Rows longer than `heavy` nonzeros are split into fixed chunks handled by a
# second kernel that atomically adds partial sums (their outputs are zeroed
# first). The visiting order is a schedule only: results land in the
# original rows.

@triton.jit
def _rowblock_kernel(order, rowptr, col, val, x, out, n_light, F,
                     R: tl.constexpr, BK: tl.constexpr, BF: tl.constexpr):
    pid = tl.program_id(0)
    pid_f = tl.program_id(1)
    ridx = pid * R + tl.arange(0, R)
    rm = ridx < n_light
    rows = tl.load(order + ridx, mask=rm, other=0)
    start = tl.load(rowptr + rows, mask=rm, other=0)
    lens = tl.load(rowptr + rows + 1, mask=rm, other=0) - start
    f = pid_f * BF + tl.arange(0, BF)
    fm = f < F
    acc = tl.zeros((R, BF), dtype=tl.float32)
    for k in range(0, tl.max(lens, axis=0), BK):
        j = k + tl.arange(0, BK)
        m = (j[None, :] < lens[:, None]) & rm[:, None]
        e = start[:, None] + j[None, :]
        c = tl.load(col + e, mask=m, other=0)
        v = tl.load(val + e, mask=m, other=0.0)
        xv = tl.load(x + c[:, :, None] * F + f[None, None, :],
                     mask=m[:, :, None] & fm[None, None, :], other=0.0)
        acc += tl.sum(v[:, :, None] * xv, axis=1)
    tl.store(out + rows[:, None].to(tl.int64) * F + f[None, :], acc, mask=rm[:, None] & fm[None, :])


@triton.jit
def _heavy_chunk_kernel(chunk_row, chunk_start, chunk_end, col, val, x, out, F,
                        BK: tl.constexpr, BF: tl.constexpr):
    pid = tl.program_id(0)
    pid_f = tl.program_id(1)
    r = tl.load(chunk_row + pid)
    s = tl.load(chunk_start + pid)
    e = tl.load(chunk_end + pid)
    f = pid_f * BF + tl.arange(0, BF)
    fm = f < F
    acc = tl.zeros((BF,), dtype=tl.float32)
    for k in range(s, e, BK):
        idx = k + tl.arange(0, BK)
        m = idx < e
        c = tl.load(col + idx, mask=m, other=0)
        v = tl.load(val + idx, mask=m, other=0.0)
        xv = tl.load(x + c[:, None] * F + f[None, :], mask=m[:, None] & fm[None, :], other=0.0)
        acc += tl.sum(v[:, None] * xv, axis=0)
    tl.atomic_add(out + r.to(tl.int64) * F + f, acc, mask=fm, sem="relaxed")


def rowblock_plan(rowptr, heavy: int | None = None, chunk: int | None = None, window: int | None = None):
    """Visiting order of light rows and chunk lists of heavy rows.

    heavy: rows with more nonzeros are split into `chunk`-sized pieces. The
    default adapts to the graph, max(128, 4 x mean degree), so near-regular
    graphs (atoms) are never split while the long tail of skewed graphs is
    spread over many programs instead of a few straggling row blocks.
    window: sort by degree only within windows of this many consecutive rows
    (keeps the original row locality); None sorts globally.
    """
    deg = torch.diff(rowptr)
    n = deg.numel()
    if heavy is None:
        mean = float(rowptr[-1].item()) / max(n, 1)
        heavy = max(128, int(4 * mean))
    chunk = chunk or max(64, heavy // 2)
    rows = torch.arange(n, device=rowptr.device)
    light = deg <= heavy
    lrows, ldeg = rows[light], deg[light]
    if window:
        key = (lrows // window) * (heavy + 1) + (heavy - ldeg)  # window-major, then decreasing degree
        order = lrows[torch.argsort(key, stable=True)]
    else:
        order = lrows[torch.argsort(ldeg, descending=True, stable=True)]
    hrows = rows[~light]
    nch = (deg[~light] + chunk - 1) // chunk
    crow = torch.repeat_interleave(hrows, nch)
    first = torch.cumsum(nch, 0) - nch
    k = torch.arange(crow.numel(), device=rowptr.device) - torch.repeat_interleave(first, nch)
    cstart = rowptr[crow] + k * chunk
    cend = torch.minimum(cstart + chunk, rowptr[crow + 1])
    return order, hrows, crow, cstart, cend


def rowblock_spmm(plan, rowptr, col, val, x, out, R: int, BK: int, BF: int, num_warps: int = 4):
    order, hrows, crow, cstart, cend = plan
    F = out.shape[1]
    nf = triton.cdiv(F, BF)
    if order.numel():
        _rowblock_kernel[(triton.cdiv(order.numel(), R), nf)](
            order, rowptr, col, val, x, out, order.numel(), F, R=R, BK=BK, BF=BF, num_warps=num_warps)
    if crow.numel():
        out.index_fill_(0, hrows, 0.0)
        _heavy_chunk_kernel[(crow.numel(), nf)](crow, cstart, cend, col, val, x, out, F,
                                                BK=32, BF=BF, num_warps=4)
    return out
