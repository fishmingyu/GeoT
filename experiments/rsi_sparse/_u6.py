"""FP32 CSR SpMM for compact neighborhoods and irregular sparse matrices."""
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout

from .decision_audit import distinct


@triton.jit
def _row_sum(col, val, x, edges, end, features, F: tl.constexpr):
    live = edges < end[:, None]
    c = tl.load(col + edges, live, 0).to(tl.int32)
    w = tl.load(val + edges, live, 0.)
    v = tl.load(x + c[:, :, None] * F + features[None, None, :],
                live[:, :, None] & (features < F)[None, None, :], 0.)
    return tl.sum(w[:, :, None] * v, 1)


@triton.jit(do_not_specialize=["N", "E", "MEAN"])
def _row_tiles(ptr, col, val, x, y, N, F: tl.constexpr, R: tl.constexpr,
               K: tl.constexpr, B: tl.constexpr, E, MEAN):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    f0 = tl.program_id(1) * B
    features = f0 + tl.arange(0, B)

    # Adjacent output rows commonly reuse features near the diagonal.
    line = f0 + 32 * tl.arange(0, (B + 31) // 32)
    address = x + tl.minimum(rows, N - 1)[:, None] * F + tl.minimum(line, F - 1)[None, :]
    tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;",
                              constraints="=r,l", args=[address], dtype=tl.uint32,
                              is_pure=False, pack=1)

    # Estimate the edge offset for prefetch only. The row pointers below
    # determine the exact range for every load used in the product.
    center = (tl.program_id(0).to(tl.int64) * R * MEAN) >> 8
    neighbor = tl.minimum(tl.maximum(center + tl.arange(0, 4) * 16 - 32, 0), E - 1)
    tl.inline_asm_elementwise(
        "prefetch.global.L2 [$1]; prefetch.global.L2 [$2]; mov.u32 $0, 0;",
        constraints="=r,l,l", args=[(col + neighbor).to(tl.int64), (val + neighbor).to(tl.int64)],
        dtype=tl.uint32, is_pure=False, pack=1)

    start = tl.load(ptr + rows, rows < N, 0).to(tl.int32)
    end = tl.load(ptr + rows + 1, rows < N, 0).to(tl.int32)
    edges = start[:, None] + tl.arange(0, K)[None, :]
    total = _row_sum(col, val, x, edges, end, features, F)
    for offset in range(K, tl.max(end - start, 0), K):
        total += _row_sum(col, val, x, edges + offset, end, features, F)
    tl.store(y + rows[:, None] * F + features[None, :], total,
             (rows < N)[:, None] & (features < F)[None, :])


@triton.jit
def _pack_weights(pid, c, w, origin, valid):
    q = tl.arange(0, 512)
    shared = tl.inline_asm_elementwise(
        "{ .shared .align 16 .b32 csr_weights[1024]; mov.u32 $0, csr_weights; }",
        constraints="=r,r", args=[pid], dtype=tl.uint32, is_pure=False, pack=1)
    addresses = shared + tl.arange(0, 1024) * 4
    tl.inline_asm_elementwise(
        "st.shared.b32 [$1], 0; mov.u32 $0, 0;", constraints="=r,r", args=[addresses], dtype=tl.uint32, is_pure=False, pack=1)
    tl.debug_barrier()
    slot = shared + (q // 32 * 64 + tl.reshape(c, (512,)) - origin) * 4
    weights = tl.reshape(w, (512,))
    live = tl.reshape(valid, (512,)).to(tl.int32)
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.u32 p,$3,0; @p st.shared.f32 [$1],$2; mov.u32 $0,0; }",
        constraints="=r,r,f,r", args=[slot, weights, live],
        dtype=tl.uint32, is_pure=False, pack=1)
    tl.debug_barrier()
    return shared


@triton.jit
def _dense_panel(shared, x, origin, features, offset: tl.constexpr, N, F: tl.constexpr):
    r = tl.arange(0, 16)
    k = tl.arange(0, 16) + offset
    address = shared + (r[:, None] * 64 + k[None, :]) * 4
    a = tl.inline_asm_elementwise("ld.shared.f32 $0, [$1];", constraints="=f,r",
                                  args=[address], dtype=tl.float32, is_pure=False, pack=1)
    xc = origin + k
    b = tl.load(x + xc[:, None] * F + features[None, :],
                (xc < N)[:, None] & (features < F)[None, :], 0.)
    return tl.dot(a.to(tl.float64), b.to(tl.float64), out_dtype=tl.float64)


@triton.jit(do_not_specialize=["N"])
def _dense_rows(ptr, col, val, x, y, N, F: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    base = pid // tl.cdiv(F, B) * 16
    rows = base + tl.arange(0, 16)
    feat = pid % tl.cdiv(F, B) * B + tl.arange(0, B)
    lane = tl.arange(0, 32)
    start = tl.load(ptr + rows, rows < N, 0).to(tl.int32)
    end = tl.load(ptr + rows + 1, rows < N, 0).to(tl.int32)
    edges = start[:, None] + lane[None, :]
    valid = edges < end[:, None]
    c = tl.load(col + edges, valid, 0).to(tl.int32)
    prev = tl.load(col + edges - 1, valid & (lane[None, :] > 0), -1).to(tl.int32)
    origin = tl.minimum(tl.min(tl.where(valid, c, 2147483647)), N)
    span = tl.max(tl.where(valid, c, -1)) - origin
    # Compact, strictly increasing column indices can be scattered into a dense
    # tile without collisions.
    unordered = valid & (lane[None, :] > 0) & (c <= prev)
    compact = (span < 64) & (tl.max(unordered.to(tl.int32)) == 0) & (tl.max(end - start) <= 32)
    if compact:
        w = tl.load(val + edges, valid, 0.)
        packed = _pack_weights(pid, c, w, origin, valid)
        total = _dense_panel(packed, x, origin, feat, 0, N, F)
        for k in tl.static_range(1, 4):
            if span >= k * 16:
                total += _dense_panel(packed, x, origin, feat, k * 16, N, F)
        # An implicit zero can meet a nonfinite feature in a dense panel.
        # Evaluate such tiles directly from the sparse edges.
        compact = tl.max((total != total).to(tl.int32)) == 0
        if compact:
            tl.store(y + rows[:, None] * F + feat[None, :], total.to(tl.float32),
                     (rows < N)[:, None] & (feat < F)[None, :])
    if not compact:
        for pos in tl.static_range(0, 16, 4):
            dest = base + pos + tl.arange(0, 4)
            s = tl.load(ptr + dest, dest < N, 0).to(tl.int32)
            stop = tl.load(ptr + dest + 1, dest < N, 0).to(tl.int32)
            acc = tl.full((4, B), 0, tl.float32)
            for off in range(0, tl.max(stop - s, 0), 16):
                e = s[:, None] + off + tl.arange(0, 16)[None, :]
                acc += _row_sum(col, val, x, e, stop, feat, F)
            tl.store(y + dest[:, None] * F + feat[None, :], acc,
                     (dest < N)[:, None] & (feat < F)[None, :])


@gluon.jit
def _segmented_add(a, row_a, b, row_b):
    # CSR edges for each row form one contiguous run.
    return gl.where(row_a == row_b, a + b, b), row_b


@gluon.jit(do_not_specialize=["E"])
def _edge_tiles(row, col, val, x, y, E, F: gl.constexpr, G: gl.constexpr,
                K: gl.constexpr, B: gl.constexpr, L: gl.constexpr):
    # The innermost lanes read adjacent features. Edge groups stay balanced
    # even when a few CSR rows are much longer than the rest.
    ge: gl.constexpr = SliceLayout(2, L)
    ef: gl.constexpr = SliceLayout(0, L)
    pid = gl.program_id(0)
    tile = pid // gl.cdiv(F, B)
    group = tile * G + gl.arange(0, G, layout=gl.constexpr(SliceLayout(1, ge)))
    lane = gl.arange(0, K, layout=gl.constexpr(SliceLayout(0, ge)))
    edge = group[:, None] * K + lane[None, :]
    feat = pid % gl.cdiv(F, B) * B + gl.arange(0, B, layout=gl.constexpr(SliceLayout(0, ef)))
    f = gl.expand_dims(gl.expand_dims(feat, 0), 0)

    r = gl.load(row + edge, edge < E, -1).to(gl.int32)
    following = gl.load(row + edge + 1, edge + 1 < E, -1).to(gl.int32)
    c = gl.load(col + edge, edge < E, 0).to(gl.int32)
    w = gl.load(val + edge, edge < E, 0.)
    v = gl.load(x + c[:, :, None] * F + f, (edge < E)[:, :, None] & (f < F),
                0., cache_modifier=".cg")
    keys = r[:, :, None] + gl.full((G, K, B), 0, gl.int32, layout=gl.constexpr(L))
    sums, _ = gl.associative_scan((w[:, :, None] * v, keys), 1, _segmented_add)
    last = ((r != following) | (lane[None, :] == K - 1)) & (edge < E)
    gl.atomic_add(y + r[:, :, None] * F + f, sums, last[:, :, None] & (f < F),
                  sem="relaxed")


@triton.jit
def _clear_and_prefetch(x, y, XSIZE, YSIZE):
    pid = tl.program_id(0)
    line = (pid * 128 + tl.arange(0, 128)) * 32
    address = x + tl.minimum(line, XSIZE - 1)
    tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;",
                              constraints="=r,l", args=[address], dtype=tl.uint32,
                              is_pure=False, pack=1)
    for base in range(pid * 512, YSIZE, tl.num_programs(0) * 512):
        idx = base + tl.arange(0, 512)
        tl.store(y + idx, 0., idx < YSIZE)


@triton.jit
def _strided_rows(ptr, col, val, x, y, N, F: tl.constexpr, SP: tl.constexpr,
                  SC: tl.constexpr, SV: tl.constexpr, XM: tl.constexpr, XF: tl.constexpr,
                  YN: tl.constexpr, YF: tl.constexpr, B: tl.constexpr):
    tile = tl.program_id(1).to(tl.int64) * tl.num_programs(0) + tl.program_id(0)
    row = tile // tl.cdiv(F, B)
    feat = tile % tl.cdiv(F, B) * B + tl.arange(0, B)
    start = tl.load(ptr + row * SP, row < N, 0)
    end = tl.load(ptr + (row + 1) * SP, row < N, 0)
    total = tl.full((B,), 0, tl.float64)
    for base in range(start, end, 32):
        edge = base + tl.arange(0, 32)
        c = tl.load(col + edge * SC, edge < end, 0)
        w = tl.load(val + edge * SV, edge < end, 0.)
        v = tl.load(x + c[:, None] * XM + feat[None, :] * XF,
                    (edge < end)[:, None] & (feat < F)[None, :], 0.)
        total += tl.sum(w.to(tl.float64)[:, None] * v.to(tl.float64), 0)
    tl.store(y + row * YN + feat * YF, total.to(tl.float32), (row < N) & (feat < F))


# A compiled entry point takes the current tensors on every invocation.
_plans = {}


def _build(n, m, e, f, strides, ptr, row, col, val, x, y, bypass):
    if (strides or max(e, m * f, n * f) >= 2**31 - 4096 or f > 65535 * 128
            or e * triton.cdiv(f, 128) >= 2**34):
        b = min(triton.next_power_of_2(f), 64)
        tiles = n * triton.cdiv(f, b)
        bands = triton.cdiv(tiles, 2**31 - 1)
        grid = (triton.cdiv(tiles, bands), bands, 1)
        if not strides:
            strides = (ptr.stride(0), col.stride(0), val.stride(0), *x.stride(), *y.stride())
        spec = (n, f, *strides, b)
        run = _strided_rows[grid](ptr, col, val, x, y, *spec, num_warps=4)[grid]
        return lambda ptr, row, col, val, x, y: run(ptr, col, val, x, y, *spec)


    width = triton.next_power_of_2(f)
    if not bypass and distinct("U_6", n, m, e):
        if f >= 256 and n >= 1024 and e > 16 * n:
            b = 128
            grid = (triton.cdiv(n, 16) * triton.cdiv(f, b), 1, 1)
            spec = (n, f, b)
            run = _dense_rows[grid](ptr, col, val, x, y, *spec, num_warps=4)[grid]
            return lambda ptr, row, col, val, x, y: run(ptr, col, val, x, y, *spec)
        if e > 16 * n and f <= 128:
            r, b, warps = 2, min(width, 32), 1
        elif f <= 32:
            r, b, warps = 4, width, 1
        elif f <= 256:
            r, b, warps = 4, min(width, 64), 2
        else:
            r, b, warps = 4, 128, 4
        k = 16 if e <= 15 * n else 32
        grid = (triton.cdiv(n, r), triton.cdiv(f, b), 1)
        spec = (n, f, r, k, b, e, (e * 256 + n // 2) // n)
        run = _row_tiles[grid](ptr, col, val, x, y, *spec, num_warps=warps)[grid]
        return lambda ptr, row, col, val, x, y: run(ptr, col, val, x, y, *spec)

    # Pad the feature tile to the warp layout used by the segmented scan.
    b = max(32, min(width, 128))
    if f <= 32:
        g, k, group_warps, feature_lanes = 8, 4, 4, 8
    elif f <= 64:
        g, k, group_warps, feature_lanes = 4, 4, 4, 16
    else:
        g, k, group_warps, feature_lanes = 2, 4, 2, 16
    if e > 128 * n:
        k = 16 if f <= 32 else 8
    layout = BlockedLayout([1, 1, 4], [1, 32 // feature_lanes, feature_lanes],
                           [group_warps, 1, 4 // group_warps], [2, 1, 0])
    grid = (triton.cdiv(e, g * k) * triton.cdiv(f, b), 1, 1)
    spec = (e, f, g, k, b, layout)

    if f <= 32 and n <= m <= 2 * e and m * f <= 4 * 1024 * 1024:
        clear_grid = (triton.cdiv(m * f, 4096), 1, 1)
        dims = (m * f, n * f)
        init = _clear_and_prefetch[clear_grid](x, y, *dims, num_warps=4)[clear_grid]
        clear = lambda x, y: init(x, y, *dims)
    else:
        y.zero_()
        clear = lambda x, y: y.zero_()
    compute = _edge_tiles[grid](row, col, val, x, y, *spec, num_warps=4)[grid]

    def run(ptr, row, col, val, x, y):
        clear(x, y)
        compute(row, col, val, x, y, *spec)

    return run


def launch(inputs, outputs, shape, *, bypass=False):
    ptr, row, col, val, x = inputs
    y, = outputs
    n, m, e, f = shape["N"], shape["M"], shape["E"], shape["F"]
    if n == 0 or f == 0:
        return
    if e == 0:
        y.zero_()
        return
    strides = ()
    if not (ptr.is_contiguous() and row.is_contiguous() and col.is_contiguous()
            and val.is_contiguous() and x.is_contiguous() and y.is_contiguous()):
        strides = (ptr.stride(0), col.stride(0), val.stride(0), *x.stride(), *y.stride())
    key = (bypass, n, m, e, f, strides, x.device.index, ptr.data_ptr() % 16, row.data_ptr() % 16,
           col.data_ptr() % 16, val.data_ptr() % 16, x.data_ptr() % 16, y.data_ptr() % 16)
    run = _plans.get(key)
    if run is None:
        _plans[key] = _build(int(n), int(m), int(e), int(f), strides, ptr, row, col, val, x, y, bypass)
    else:
        run(ptr, row, col, val, x, y)
