"""Kernel timing protocol for GeoT v2.

Every number reported by the v2 experiments goes through `time_kernel`:
  * L2 is flushed before every timed repetition (a buffer of 2x L2 is zeroed),
  * a warmup phase runs first (also absorbs Triton / JIT compilation),
  * each repetition is bracketed by its own pair of CUDA events,
  * the reported statistic is the median over repetitions.

GPU clocks should be locked for publishable numbers (`nvidia-smi -lgc`, needs
root). `clock_status()` records whether they were, so every result file can
carry that bit.
"""
from __future__ import annotations

import statistics
import subprocess
from dataclasses import dataclass, field
from typing import Callable

import torch

_FLUSH_BUFS: dict[int, torch.Tensor] = {}


def _flush_buffer(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _FLUSH_BUFS.get(idx)
    if buf is None:
        l2 = getattr(torch.cuda.get_device_properties(idx), "L2_cache_size", 64 << 20)
        buf = torch.empty(max(2 * l2, 8 << 20), dtype=torch.uint8, device=f"cuda:{idx}")
        _FLUSH_BUFS[idx] = buf
    return buf


def flush_l2(device: torch.device | None = None) -> None:
    device = device or torch.device("cuda")
    _flush_buffer(device).zero_()


@dataclass
class Timing:
    median_ms: float
    p10_ms: float
    p90_ms: float
    reps: int
    samples_ms: list[float] = field(repr=False, default_factory=list)


def time_kernel(
    fn: Callable[[], object],
    *,
    warmup: int = 5,
    reps: int = 30,
    max_total_ms: float = 2000.0,
    flush: bool = True,
    device: torch.device | None = None,
    min_warmup_ms: float = 0.0,
) -> Timing:
    """Time a zero-argument callable that launches GPU work.

    `fn` must not allocate inputs or do host-side setup; build those once
    outside and close over them. `min_warmup_ms` keeps calling `fn` for that
    long before timing: the first measurement after the GPU idles can be
    30% slow while clocks ramp up. `reps` is capped so that a slow kernel does
    not exceed roughly `max_total_ms` of timed work.
    """
    device = device or torch.device("cuda")
    for _ in range(max(warmup, 1)):
        fn()
    torch.cuda.synchronize(device)
    if min_warmup_ms > 0:  # keep the GPU busy until clocks and caches settle
        import time as _time
        t_end = _time.monotonic() + min_warmup_ms / 1e3
        while _time.monotonic() < t_end:
            for _ in range(8):
                fn()
            torch.cuda.synchronize(device)

    # Estimate one call to cap the repetition count for slow kernels.
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    fn()
    e.record()
    torch.cuda.synchronize(device)
    est = max(s.elapsed_time(e), 1e-3)
    reps = max(3, min(reps, int(max_total_ms / est)))

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        if flush:
            flush_l2(device)
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize(device)
    samples = sorted(st.elapsed_time(en) for st, en in zip(starts, ends))
    q = statistics.quantiles(samples, n=10) if len(samples) >= 2 else samples * 9
    return Timing(
        median_ms=statistics.median(samples),
        p10_ms=q[0],
        p90_ms=q[-1],
        reps=reps,
        samples_ms=samples,
    )


def capture_graph(fn: Callable[[], object], warmup: int = 3):
    """Capture `fn` into a CUDA graph. Returns (graph, static_output).

    Raises if `fn` is not capturable (host syncs, data-dependent allocation).
    Serving engines run decode under CUDA graphs, so for decode-sized inputs
    graph replay is the realistic way to time a kernel: eager timing of a
    microsecond kernel mostly measures Python and launch overhead.
    """
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        out = fn()
    torch.cuda.synchronize()
    return g, out


def clock_status(device_index: int = 0) -> dict:
    """Report current / max SM clocks and whether they look locked."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                f"--id={device_index}",
                "--query-gpu=name,clocks.sm,clocks.max.sm,clocks.applications.graphics,clocks_throttle_reasons.active",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        name, sm, sm_max, app, throttle = [x.strip() for x in out.split(",")]
        return {
            "gpu": name,
            "sm_clock_mhz": sm,
            "sm_clock_max_mhz": sm_max,
            "app_clock_mhz": app,
            "throttle_reasons": throttle,
            # Locked clocks show up as the "applications clocks setting"
            # throttle bit or a fixed SM clock; we only record, never enforce.
            "note": "lock with `sudo nvidia-smi -lgc <f>,<f>` for paper numbers",
        }
    except Exception as exc:  # nvidia-smi missing or unexpected format
        return {"error": repr(exc)}
