"""Detect other processes on the GPU being timed.

Two processes timing kernels on one GPU time-slice it and inflate each other's
numbers by an amount that depends on what the other one runs. The runner asks
NVML which other processes hold a context on the device before and after each
measurement, waits for the GPU to be free, and flags rows measured while it
was not.
"""
from __future__ import annotations

import os
import time

import torch

_NVML = None


def _handle(device: torch.device):
    global _NVML
    import pynvml

    if _NVML is None:
        pynvml.nvmlInit()
        _NVML = pynvml
    idx = device.index if device.index is not None else torch.cuda.current_device()
    uuid = str(torch.cuda.get_device_properties(idx).uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    return pynvml.nvmlDeviceGetHandleByUUID(uuid)


def other_gpu_processes(device: torch.device | None = None) -> list[int]:
    """PIDs of other processes with a compute or graphics context on `device` ([] if NVML is unavailable)."""
    device = device or torch.device("cuda")
    try:
        h = _handle(device)
        procs = list(_NVML.nvmlDeviceGetComputeRunningProcesses(h))
        procs += list(_NVML.nvmlDeviceGetGraphicsRunningProcesses(h))
    except Exception:
        return []
    me = os.getpid()
    return sorted({p.pid for p in procs if p.pid != me})


def wait_for_exclusive(device: torch.device | None = None, max_wait_s: float = 0.0,
                       poll_s: float = 2.0) -> list[int]:
    """Wait up to `max_wait_s` for no other process to be on the GPU; return those still there."""
    deadline = time.monotonic() + max_wait_s
    others = other_gpu_processes(device)
    while others and time.monotonic() < deadline:
        time.sleep(poll_s)
        others = other_gpu_processes(device)
    return others


class gpu_lease:
    """Hold an exclusive `flock` on a shared lock file while timing.

    Experiment scripts sharing a GPU agree on one lock file (E0 defaults to
    `results/gpu.lock`, or $GEOT_GPU_LOCK), so two timing runs never overlap;
    the NVML check above still catches processes that do not take the lock.
    """

    def __init__(self, path: str | os.PathLike | None):
        self.path = path
        self._f = None

    def __enter__(self):
        if self.path:
            import fcntl

            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            self._f = open(self.path, "a+")
            fcntl.flock(self._f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        if self._f is not None:
            import fcntl

            fcntl.flock(self._f, fcntl.LOCK_UN)
            self._f.close()
            self._f = None
        return False
