"""Trusted ddot task template. The exporter appends an integrity map of fit graphs."""
from functools import lru_cache
from pathlib import Path
import hashlib

import numpy as np
import torch


@lru_cache(maxsize=8)
def _structure(n, m, e):
    filename, sha = FIXTURES[(n, m, e)]
    path = Path(__file__).parent / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError("source graph fingerprint mismatch")
    with np.load(path, allow_pickle=False) as z:
        ptr = torch.from_numpy(z["rowptr"])
        col = torch.from_numpy(z["col"])
    row = torch.repeat_interleave(torch.arange(n), ptr.diff())
    return ptr, row, col


def make_inputs(shape, dtype, device, generator, buffers=None):
    n, m, e, f = (shape[k] for k in ("N", "M", "E", "F"))
    if buffers is None:
        buffers = (torch.empty(n+1, dtype=torch.int64, device=device),
                   torch.empty(e, dtype=torch.int64, device=device),
                   torch.empty(e, dtype=torch.int64, device=device),
                   torch.empty(e, dtype=dtype, device=device),
                   torch.empty((m, f), dtype=dtype, device=device))
    if torch.device(device).type != "meta":
        for dst, src in zip(buffers[:3], _structure(n, m, e)):
            dst.copy_(src)
        buffers[3].uniform_(generator=generator)
        buffers[4].normal_(generator=generator)
    return buffers


def reference(inputs, shape):
    ptr, row, col, val, x = inputs
    if x.is_meta:
        return (x.new_empty((shape["N"], shape["F"])),)
    out = torch.zeros((shape["N"], shape["F"]), device=x.device, dtype=torch.float64)
    chunk = max(1, (1 << 22) // shape["F"])
    for start in range(0, len(col), chunk):
        sl = slice(start, start+chunk)
        out.index_add_(0, row[sl], val[sl, None].double()*x[col[sl]].double())
    return (out.float(),)
