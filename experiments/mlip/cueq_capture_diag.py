"""Why the cuEquivariance MACE backends cannot be captured as a CUDA graph.

Warms the model up on a side stream, captures one energy evaluation on the
same stream, and reports the first dispatched operator that raises during
capture, with the capture status (driver API) before every operator.

    PYTHONPATH=<mace, e3nn, cuequivariance> python experiments/mlip/cueq_capture_diag.py \
        --rmd17 data/traces/graph_shift/sources --backend cueq_fused

For the CUDA API call that invalidates the capture, run the same command under
`nsys profile -t cuda,nvtx` and read `nsys stats --report cuda_api_trace`: the
first call after cudaStreamBeginCapture with a non-zero result.
"""
from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from baselines_mace import sweep  # noqa: E402
from profile_mace import batch_of, build  # noqa: E402

_drv = ctypes.CDLL("libcuda.so.1")


def capture_status(stream) -> int:
    """0: not capturing, 1: active, 2: invalidated (CUstreamCaptureStatus)."""
    st = ctypes.c_int(-1)
    rc = _drv.cuStreamIsCapturing(ctypes.c_void_p(stream.cuda_stream), ctypes.byref(st))
    return st.value if rc == 0 else -rc


class Probe(TorchDispatchMode):
    def __init__(self, stream):
        super().__init__()
        self.stream, self.n, self.first, self.prev = stream, 0, None, []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n += 1
        before = capture_status(self.stream)
        try:
            out = func(*args, **(kwargs or {}))
        except Exception as exc:
            if self.first is None:
                self.first = dict(op_index=self.n, op=str(func), status_before=before,
                                  error=str(exc).splitlines()[0][:200], previous=self.prev[-5:])
            raise
        after = capture_status(self.stream)
        if self.first is None and before == 1 and after != 1:
            self.first = dict(op_index=self.n, op=str(func), status_before=before, status_after=after, previous=self.prev[-5:])
        self.prev.append(str(func))
        return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rmd17", type=Path, required=True)
    p.add_argument("--backend", default="cueq_fused")
    p.add_argument("--input", default="aspirin_x32")
    a = p.parse_args(argv)
    dev = torch.device("cuda")
    model = build(a.backend, dev, 20.0)
    b = batch_of(sweep(a.rmd17)[a.input][1](), dev)
    fn = lambda: model(dict(b), training=False, compute_force=False)["energy"]  # noqa: E731
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    g, probe = torch.cuda.CUDAGraph(), Probe(s)
    try:
        with torch.cuda.graph(g, stream=s):
            with probe:
                fn()
        print("captured", a.backend, "ops", probe.n)
    except Exception as exc:  # noqa: BLE001
        print("capture failed:", type(exc).__name__, "after", probe.n, "ops")
        print("first failing operator:", probe.first)


if __name__ == "__main__":
    main()
