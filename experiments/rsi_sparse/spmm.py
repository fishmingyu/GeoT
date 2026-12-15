"""Hopper implementation of the two SpMM program pairs used for deployment."""

import hashlib
from statistics import median

import torch

from . import _d1, _u6
from .decision_audit import check_shape, menu, redistribute_rows


PROGRAMS = {"U_6": _u6.launch, "D_1": _d1.launch}


def _inputs(ptr, col, val, x):
    if (
        ptr.ndim != 1
        or col.ndim != 1
        or val.shape != col.shape
        or x.ndim != 2
        or ptr.dtype != torch.int64
        or col.dtype != torch.int64
        or val.dtype != torch.float32
        or x.dtype != torch.float32
    ):
        raise ValueError("Expected int64 CSR indices, FP32 values and an FP32 matrix")
    if not x.is_cuda or any(
        t.device != x.device or not t.is_contiguous() or t.data_ptr() % 16 for t in (ptr, col, val, x)
    ):
        raise ValueError("Expected contiguous, 16-byte aligned tensors on one CUDA device")
    if torch.cuda.get_device_capability(x.device) != (9, 0):
        raise ValueError("These kernels target Hopper")
    n, m, e, f = ptr.numel() - 1, x.shape[0], col.numel(), x.shape[1]
    check_shape(n, m, e, f)
    if ptr[0] != 0 or ptr[-1] != e or (ptr[1:] < ptr[:-1]).any() or ((col < 0) | (col >= m)).any():
        raise ValueError("Invalid CSR indices")
    row = torch.repeat_interleave(torch.arange(n, device=x.device), ptr.diff(), output_size=e)
    return (ptr, row, col, val, x), dict(N=n, M=m, E=e, F=f)


def _build(name, inputs, shape):
    device = inputs[-1].device
    out = torch.empty((shape["N"], shape["F"]), device=device, dtype=torch.float32)
    launch = PROGRAMS[name.removesuffix("_alt")]
    bypass = name.endswith("_alt")

    def run():
        with torch.cuda.device(device):
            launch(inputs, (out,), shape, bypass=bypass)
        return out

    return run


def _probe(run, flush):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    flush.zero_()
    start.record()
    result = run()
    end.record()
    end.synchronize()
    return start.elapsed_time(end), result


def _flush_buffer(device):
    size = getattr(torch.cuda.get_device_properties(device), "L2_cache_size", 64 << 20)
    return torch.empty(max(2 * size, 8 << 20), device=device, dtype=torch.uint8)


def prepare(policy, ptr, col, val, x, *, mode="audit"):
    """Return (reusable callable, first result, winner, measured entries).

    Use the callable only with the bound tensors. It overwrites its output.
    """
    inputs, shape = _inputs(ptr, col, val, x)
    slots = menu(policy, shape["N"], shape["M"], shape["E"], shape["F"], mode=mode)
    if len(slots) == 1:
        run = _build(slots[0], inputs, shape)
        return run, run(), slots[0], slots
    with torch.cuda.device(x.device):
        flush = _flush_buffer(x.device)
        entries = [(name, _build(name, inputs, shape)) for name in slots]
        for _, run in entries:
            run()  # Compile both plans before selecting on a single timed call each.
        trials = []
        for name, run in entries:
            elapsed, result = _probe(run, flush)
            trials.append((elapsed, run, result, name))
        _, run, result, winner = min(trials, key=lambda trial: trial[0])
        return run, result, winner, slots


def calibrate(graph, ptr, col, m, widths, *, seeds=(0, 1, 2), panel="fit"):
    """Measure an original CSR pattern and its redistribution on the current GPU.

    ptr and col are one-dimensional CPU arrays. Each returned record can be
    written as a line of JSON. Only panel="fit" records may be used for fitting.
    """
    widths = tuple(widths)
    if not widths or len(set(widths)) != len(widths):
        raise ValueError("Expected one or more distinct feature widths")
    if len(set(seeds)) != 3 or len(seeds) != 3:
        raise ValueError("Expected three different seeds")
    redistributed = redistribute_rows(ptr, col, m)
    device = torch.device("cuda", torch.cuda.current_device())
    flush = _flush_buffer(device)
    records = []
    for tag, pattern in (("original", (ptr, col)), ("rows", redistributed)):
        p, c = [torch.as_tensor(a, dtype=torch.int64).contiguous() for a in pattern]
        digest = hashlib.sha256(torch.tensor([len(p), m], dtype=torch.int64).numpy().tobytes())
        digest.update(p.numpy().tobytes())
        digest.update(c.numpy().tobytes())
        p, c = p.to(device), c.to(device)
        for f in widths:
            check_shape(len(p) - 1, m, len(c), f)
            times = {k + suffix: [] for k in PROGRAMS for suffix in ("", "_alt")}
            for seed in seeds:
                rng = torch.Generator().manual_seed(seed)
                val = torch.rand(len(c), generator=rng, dtype=torch.float32).to(device)
                x = torch.randn(m, f, generator=rng, dtype=torch.float32).to(device)
                inputs, shape = _inputs(p, c, val, x)
                ref = torch.zeros((len(p) - 1, f), dtype=torch.float64, device=device)
                # Bound the size of the edge-by-feature temporary.
                for start in range(0, len(c), (1 << 22) // f):
                    part = slice(start, start + (1 << 22) // f)
                    ref.index_add_(0, inputs[1][part], val[part, None].double() * x[c[part]])
                ref = ref.float()
                for name in times:
                    run = _build(name, inputs, shape)
                    for _ in range(5):
                        run()
                    probe, out = _probe(run, flush)
                    torch.testing.assert_close(
                        out, ref, atol=1e-4 * max(1, ref.abs().max().item()), rtol=1e-4
                    )
                    steady = median(_probe(run, flush)[0] for _ in range(30))
                    times[name].append([probe, steady])
            records.append(
                dict(
                    panel=panel,
                    graph=graph,
                    tag=tag,
                    sha=digest.hexdigest(),
                    n=len(p) - 1,
                    m=m,
                    e=len(c),
                    width=f,
                    seeds=list(seeds),
                    times=times,
                )
            )
    return records
