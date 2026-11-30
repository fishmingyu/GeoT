"""Measured hardware ceilings for speed-of-light (roofline) fractions.

The fraction reported for a measurement is

    SOL fraction = max(bytes / peak_bandwidth, flops / peak_flops) / measured_time

with bytes and flops from `Workload.roofline`. 1.0 means the kernel runs at
the ceiling; the inverse is the most any kernel could still gain. Peaks are
measured on the device (device-to-device copy for bandwidth, a large GEMM for
FLOPs), not taken from the spec sheet.
"""
from __future__ import annotations

import torch

from .timing import time_kernel


def _copy_bandwidth(device: torch.device, nbytes: int) -> float:
    src = torch.empty(nbytes, dtype=torch.uint8, device=device)
    dst = torch.empty_like(src)
    t = time_kernel(lambda: dst.copy_(src), warmup=3, reps=20, flush=False, device=device).median_ms
    return 2 * nbytes / (t * 1e-3)  # read + write


def _gemm_flops(device: torch.device, dtype: torch.dtype, n: int = 8192) -> float:
    x = torch.randn(n, n, device=device, dtype=dtype)
    t = time_kernel(lambda: x @ x, warmup=3, reps=10, flush=False, device=device).median_ms
    return 2 * n ** 3 / (t * 1e-3)


def measure_peaks(device: str | torch.device = "cuda", copy_bytes: int = 4 << 30) -> dict:
    device = torch.device(device)
    out = {"hbm_bytes_per_s": _copy_bandwidth(device, copy_bytes),
           "bf16_flops": _gemm_flops(device, torch.bfloat16),
           "fp32_flops": _gemm_flops(device, torch.float32),
           "gpu": torch.cuda.get_device_name(device)}
    torch.cuda.empty_cache()
    return out


def sol_fraction(bytes_: float, flops: float, time_ms: float, peaks: dict, flops_key: str) -> float:
    sol_s = max(bytes_ / peaks["hbm_bytes_per_s"], flops / peaks[flops_key])
    return sol_s / (time_ms * 1e-3)
