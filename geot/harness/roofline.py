"""Measured hardware ceilings for speed-of-light (roofline) fractions.

The fraction reported for a measurement is

    SOL fraction = max(dram_bytes / HBM bandwidth, flops / peak flops) / measured_time

with the traffic model from `Workload.roofline`. 1.0 means the kernel runs at
the ceiling; the inverse is the most any kernel could still gain. For gathers
(SpMM) a second, no-reuse ceiling also charges every gathered row to L2
bandwidth. Peaks are measured on the device (device-to-device copy, an
L1-bypassing read of an L2-resident buffer, a large GEMM), not taken from the
spec sheet.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .timing import time_kernel


@triton.jit
def _l2_read_kernel(x, out, nblocks, PASSES: tl.constexpr, BLOCK: tl.constexpr):
    # Every pass reads a block another program read earlier, bypassing L1
    # (.cg), so a working set that fits in L2 is served from L2.
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(PASSES):
        b = (pid + i * 977) % nblocks
        acc += tl.load(x + b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK), cache_modifier=".cg")
    tl.store(out + pid * BLOCK + tl.arange(0, BLOCK), acc)


def l2_read_bandwidth(device: torch.device, working_set_bytes: int = 16 << 20,
                      block: int = 2048, passes: int = 64) -> float:
    """Read bandwidth (bytes/s) for a working set that fits in L2."""
    nblocks = working_set_bytes // 4 // block
    x = torch.randn(nblocks * block, device=device)
    progs = torch.cuda.get_device_properties(device).multi_processor_count * 16
    out = torch.empty(progs * block, device=device)
    t = time_kernel(lambda: _l2_read_kernel[(progs,)](x, out, nblocks, PASSES=passes, BLOCK=block, num_warps=8),
                    warmup=5, reps=20, flush=False, device=device).median_ms
    return progs * passes * block * 4 / (t * 1e-3)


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
           "l2_bytes_per_s": l2_read_bandwidth(device),
           "bf16_flops": _gemm_flops(device, torch.bfloat16),
           "fp32_flops": _gemm_flops(device, torch.float32),
           "gpu": torch.cuda.get_device_name(device)}
    torch.cuda.empty_cache()
    return out


def sol_fraction(model: dict, time_ms: float, peaks: dict, flops_key: str, reuse: bool = True) -> float:
    """Ceiling time / measured time. With reuse=False the model's `l2_bytes`
    (traffic without on-chip reuse) must also stream through L2."""
    sol_s = max(model["dram_bytes"] / peaks["hbm_bytes_per_s"], model["flops"] / peaks[flops_key])
    if not reuse and "l2_bytes" in model:
        sol_s = max(sol_s, model["l2_bytes"] / peaks["l2_bytes_per_s"])
    return sol_s / (time_ms * 1e-3)
