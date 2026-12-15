"""FP32 CSR SpMM for Hopper GPUs."""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout

from .decision_audit import distinct


@triton.jit
def _prefetch_part(p, length: tl.constexpr, word: tl.constexpr,
                   parts: tl.constexpr, pid):
    # Bulk prefetch requires a 16-byte-aligned address and length.
    units: tl.constexpr = length // (16 // word)
    span: tl.constexpr = triton.cdiv(units, (parts if parts else 1))
    start = pid * span
    size = tl.maximum(0, tl.minimum(span, units - start)) * 16
    tl.inline_asm_elementwise(
        "{ .reg .pred issue; .reg .u32 t; mov.u32 t,%tid.x; "
        "setp.eq.u32 issue,t,0; setp.gt.and.u32 issue,$2,0,issue; "
        "@issue cp.async.bulk.prefetch.L2.global [$1],$2; mov.u32 $0,0; }",
        constraints="=r,l,r", args=[p + start * (16 // word), size],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _row_sum(col, val, x, e, valid, f, F: tl.constexpr):
    c = tl.load(col + e, valid, 0).to(tl.int32)
    w = tl.load(val + e, valid, 0.)
    xv = tl.load(x + c[:, :, None] * F + f[None, None, :],
                 valid[:, :, None] & (f < F)[None, None, :], 0.)
    return tl.sum(w[:, :, None] * xv, 1)


@triton.jit
def _short_rows(ptr, col, val, x, y, N: tl.constexpr, M: tl.constexpr,
                E: tl.constexpr, F: tl.constexpr, R: tl.constexpr,
                B: tl.constexpr, H: tl.constexpr, P: tl.constexpr):
    # P CTAs prefetch. Each remaining CTA reduces R rows, B edges at a time,
    # for H adjacent features.
    pid = tl.program_id(0)
    if pid < P:
        _prefetch_part(ptr, N + 1, 8, P, pid)
        _prefetch_part(col, E, 8, P, pid)
        _prefetch_part(val, E, 4, P, pid)
        _prefetch_part(x, (N if N < M else M) * F, 4, P, pid)
    else:
        nf: tl.constexpr = triton.cdiv(F, H)
        tile = pid - P
        if F >= 256:
            nr: tl.constexpr = triton.cdiv(N, R)
            r = tile % nr * R + tl.arange(0, R)
            f = tile // nr * H + tl.arange(0, H)
        else:
            r = tile // nf * R + tl.arange(0, R)
            f = tile % nf * H + tl.arange(0, H)
        if P == 0 and E % N != 0:
            # Stream hints for a wide feature matrix, one cache line per address.
            cache_f = (tile // triton.cdiv(N, R)) * H + tl.arange(0, H // 32) * 32
            address = x + r[:, None] * F + cache_f[None, :]
            valid = (r < M)[:, None] & (cache_f < F)[None, :]
            tl.inline_asm_elementwise(
                "{ .reg .pred q; setp.ne.u32 q,$2,0; @q prefetch.global.L2 [$1]; mov.u32 $0,0; }",
                constraints="=r,l,r", args=[address, valid.to(tl.int32)],
                dtype=tl.int32, is_pure=False, pack=1,
            )
        start = tl.load(ptr + r, r < N, 0).to(tl.int32)
        end = tl.load(ptr + r + 1, r < N, 0).to(tl.int32)
        e = start[:, None] + tl.arange(0, B)[None, :]
        if E % N == 0 and F >= 128:
            # An affine first load avoids a pointer dependency on fixed-degree rows.
            d: tl.constexpr = E // N
            j = tl.arange(0, B)[None, :]
            fixed = (r * d)[:, None] + j
            acc = _row_sum(col, val, x, fixed, (r < N)[:, None] & (j < d), f, F)
            mismatch = (start != r * d) | (end != (r + 1) * d)
            if tl.max(((r < N) & mismatch).to(tl.int32), 0):
                acc = _row_sum(col, val, x, e, e < end[:, None], f, F)
        else:
            acc = _row_sum(col, val, x, e, e < end[:, None], f, F)
        for off in range(B, tl.max(end - start, 0), B):
            acc += _row_sum(col, val, x, e + off, e + off < end[:, None], f, F)
        tl.store(y + r[:, None] * F + f[None, :], acc,
                 (r < N)[:, None] & (f < F)[None, :])


@triton.jit
def _prepare(y, row, col, val, size: tl.constexpr, E: tl.constexpr,
             F: tl.constexpr, parts: tl.constexpr, bounded: tl.constexpr):
    pid = tl.program_id(0)
    tl.extra.cuda.gdc_launch_dependents()
    if parts:
        if pid < parts:
            _prefetch_part(row, E, 8, parts, pid)
            _prefetch_part(col, E, 8, parts, pid)
            _prefetch_part(val, E, 4, parts, pid)
    i = pid * 1024 + tl.arange(0, 1024)
    if bounded:
        lo = tl.load(row).to(tl.int32) * F
        hi = (tl.load(row + E - 1).to(tl.int32) + 1) * F
        for off in range(0, hi - lo, tl.num_programs(0) * 1024):
            tl.store(y + lo + off + i, 0., lo + off + i < hi)
    else:
        tl.store(y + i, 0., i < size)


@gluon.jit
def _segmented_add(left_row, left_sum, right_row, right_sum):
    return right_row, gl.where(left_row == right_row, left_sum + right_sum, right_sum)


@gluon.jit
def _wait_for_init():
    gl.inline_asm_elementwise("griddepcontrol.wait; mov.u32 $0,0;",
                              constraints="=r", args=[], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _edges(row, col, val, x, y, N: gl.constexpr, E: gl.constexpr,
           F: gl.constexpr, G: gl.constexpr, B: gl.constexpr, H: gl.constexpr,
           layout: gl.constexpr, zero_block: gl.constexpr, cache: gl.constexpr):
    edge_layout: gl.constexpr = SliceLayout(2, layout)
    out_layout: gl.constexpr = SliceLayout(1, layout)
    group = gl.program_id(0) * G + gl.arange(0, G, layout=gl.constexpr(SliceLayout(1, edge_layout)))
    lane = gl.arange(0, B, layout=gl.constexpr(SliceLayout(0, edge_layout)))
    e = group[:, None] * B + lane[None, :]
    f = gl.program_id(1) * H + gl.arange(0, H, layout=gl.constexpr(SliceLayout(0, out_layout)))
    feature = gl.expand_dims(gl.expand_dims(f, 0), 1)
    r = gl.load(row + e, e < E, -1).to(gl.int32)
    next_row = gl.load(row + e + 1, e + 1 < E, -1).to(gl.int32)
    c = gl.load(col + e, e < E, 0).to(gl.int32)
    w = gl.load(val + e, e < E, 0.)
    values = gl.load(x + c[:, :, None] * F + feature,
                     (e < E)[:, :, None] & (feature < F), 0., cache_modifier=cache)
    products = w[:, :, None] * values
    if B >= 16 and not zero_block:
        # In long rows an entire edge group often has one destination.
        # Comparing the endpoints suffices because the CSR row IDs are sorted.
        start = group * B
        first = gl.load(row + start, start < E, -1).to(gl.int32)
        end = gl.minimum(start + B - 1, E - 1)
        final = gl.load(row + end, start < E, -1).to(gl.int32)
        if gl.min((first == final).to(gl.int32), 0):
            sums = gl.sum(products, 1)
            dest = gl.convert_layout(first, gl.constexpr(SliceLayout(1, out_layout)))
            _wait_for_init()
            gl.atomic_add(y + dest[:, None] * F + f[None, :], sums,
                          (dest >= 0)[:, None] & (f < F)[None, :], sem="relaxed")
            return
    keys = r[:, :, None] + gl.full((G, B, H), 0, gl.int32, layout=gl.constexpr(layout))
    _, acc = gl.associative_scan((keys, products), 1, _segmented_add)
    # Emit one sum for each row ending in the group and one for its final row.
    last = ((lane[None, :] == B - 1) | (r != next_row)) & (e < E)

    # The independent gathers can overlap the preceding initialization on Hopper.
    _wait_for_init()
    if zero_block:
        # _prepare cleared [lo, hi). Spread the empty prefix and suffix over
        # this grid so their stores can run alongside the sparse gathers.
        lo = gl.load(row).to(gl.int32) * F
        hi = (gl.load(row + E - 1).to(gl.int32) + 1) * F
        pid = gl.program_id(0) + gl.num_programs(0) * gl.program_id(1)
        zl: gl.constexpr = BlockedLayout([4], [32], [4], [0])
        z = pid * zero_block + gl.arange(0, zero_block, layout=gl.constexpr(zl))
        offset = gl.where(z < lo, z, z + (hi - lo))
        zeros = gl.full((zero_block,), 0, gl.float32, layout=gl.constexpr(zl))
        if pid * zero_block < N * F - (hi - lo):
            gl.store(y + offset, zeros, z < N * F - (hi - lo))
    gl.atomic_add(y + r[:, :, None] * F + feature, acc,
                  last[:, :, None] & (feature < F), sem="relaxed")


@triton.jit
def _strided(ptr, col, val, x, y, tiles: tl.constexpr, F: tl.constexpr, sp: tl.constexpr,
             sc: tl.constexpr, sv: tl.constexpr, sx0: tl.constexpr,
             sx1: tl.constexpr, sy0: tl.constexpr, sy1: tl.constexpr):
    nf: tl.constexpr = triton.cdiv(F, 32)
    for tile in range(tl.program_id(0).to(tl.int64), tiles, tl.num_programs(0)):
        r = tile // nf
        f = tile % nf * 32 + tl.arange(0, 32)
        start = tl.load(ptr + r * sp)
        end = tl.load(ptr + (r + 1) * sp)
        acc = tl.full((32,), 0, tl.float32)
        for base in range(start, end, 32):
            e = base + tl.arange(0, 32)
            c = tl.load(col + e * sc, e < end, 0)
            w = tl.load(val + e * sv, e < end, 0.)
            v = tl.load(x + c[:, None] * sx0 + f[None, :] * sx1,
                        (e < end)[:, None] & (f < F)[None, :], 0.)
            acc += tl.sum(w[:, None] * v, 0)
        tl.store(y + r * sy0 + f * sy1, acc, f < F)


# Only compiled code and launch dimensions are cached. Every invocation reads its inputs.
_plans = {}


def _make_plan(inputs, y, n, m, e, f, bypass):
    ptr, row, col, val, x = inputs
    # A small average degree and a compact column domain favor gathering by
    # row. The edge grid balances work independently of individual row lengths.
    if not bypass and distinct("D_1", n, m, e):
        width = triton.next_power_of_2(f)
        if n < 1024 or f >= 256:
            r, h = 4, min(width, 128)
        else:
            r, h = 8, min(width, 64)
        b = triton.next_power_of_2(max(8, triton.cdiv(e, n)))
        warps = max(1, min(4, r * h // 128)) if f <= 64 else 4
        p = min(128, max(16, triton.cdiv(min(n, m) * f * 4 + e * 12, 8192)))
        if f >= 256 and min(n, m) * f >= 2**19:
            p = 0
        if e % n == 0 and f >= 128:
            r, h, warps, p = 4, min(width, 128), 4, 0
        constants = n, m, e, f, r, b, h, p
        grid = (p + triton.cdiv(n, r) * triton.cdiv(f, h), 1, 1)
        run = _short_rows.warmup(ptr, col, val, x, y, *constants, grid=grid, num_warps=warps)[grid]

        def launch_rows(ptr, row, col, val, x, y):
            run(ptr, col, val, x, y, *constants)

        return launch_rows

    h = min(128, max(32, triton.next_power_of_2(f)))
    vector = 2 if h == 32 else 4
    feature_lanes = 16 if h == 32 else 8
    feature_warps = min(4, h // (vector * feature_lanes))
    g = 4 // feature_warps
    b = 8
    if e >= 256 * n or (e >= 32 * n and f >= 128 and e >= 2 * m):
        b = 32 if e >= 1024 * n and e >= 32768 else 16
    layout = BlockedLayout([1, 1, vector], [1, 32 // feature_lanes, feature_lanes],
                           [g, 1, feature_warps], [2, 1, 0])
    grid = (triton.cdiv(e, g * b), triton.cdiv(f, h), 1)
    bounded = n >= 8192 and e < 4 * n and 64 <= f <= 128
    zero_block = triton.next_power_of_2(triton.cdiv(n * f, grid[0] * grid[1])) if bounded else 0
    if zero_block > 8192:
        bounded = False
        zero_block = 0
    parts = min(128, max(4, triton.cdiv(e * 20, 8192))) if e > 8 * n or bounded else 0
    count = triton.cdiv(n * f, 1024)
    if bounded:
        count = min(count, max(256, triton.cdiv(e * f, 16 * 1024)))
    init_grid = (max(count, parts), 1, 1)
    init_args = n * f, e, f, parts, bounded
    cache = ".ca" if e >= 2 * m else ".cg"
    edge_args = n, e, f, g, b, h, layout, zero_block, cache
    init = _prepare.warmup(y, row, col, val, *init_args, grid=init_grid, num_warps=4)[init_grid]
    reduce = _edges.warmup(row, col, val, x, y, *edge_args, grid=grid,
                           num_warps=4, launch_pdl=True)[grid]

    def launch_edges(ptr, row, col, val, x, y):
        init(y, row, col, val, *init_args)
        reduce(row, col, val, x, y, *edge_args)

    return launch_edges


def launch(inputs, outputs, shape, *, bypass=False):
    ptr, row, col, val, x = inputs
    y, = outputs
    n, m, e, f = int(shape["N"]), int(shape["M"]), int(shape["E"]), int(shape["F"])
    if x.device.index != torch.cuda.current_device():
        with torch.cuda.device(x.device):
            return launch(inputs, outputs, shape, bypass=bypass)
    if not n or not f:
        return
    if not e:
        y.zero_()
        return
    aligned = not ((ptr.data_ptr() | row.data_ptr() | col.data_ptr() |
                    val.data_ptr() | x.data_ptr() | y.data_ptr()) & 15)
    if (not aligned or f > 2**22 or max(n * f, m * f, e) >= 2**30 or
            not all(t.is_contiguous() for t in (*inputs, y))):
        tiles = n * triton.cdiv(f, 32)
        _strided[(min(tiles, 2**20),)](
            ptr, col, val, x, y, tiles, f, ptr.stride(0), col.stride(0), val.stride(0),
            *x.stride(), *y.stride(), num_warps=4)
        return
    key = bypass, x.device.index, n, m, e, f
    plan = _plans.get(key)
    if plan is None:
        plan = _make_plan(inputs, y, n, m, e, f, bypass)
        _plans[key] = plan
    plan(ptr, row, col, val, x, y)
