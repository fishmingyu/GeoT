"""Correctness checks against an FP32 reference."""
from __future__ import annotations

from dataclasses import dataclass

import torch

# (rtol, atol) per output dtype. Sparse reductions reorder sums, so even FP32
# variants need a small tolerance; low-precision variants get a looser one.
DEFAULT_TOL = {
    torch.float32: (1e-4, 1e-4),
    torch.float16: (2e-2, 2e-2),
    torch.bfloat16: (3e-2, 3e-2),
}


@dataclass
class Check:
    ok: bool
    max_abs_err: float
    max_rel_err: float
    msg: str = ""


def check_close(out: torch.Tensor, ref: torch.Tensor, rtol: float | None = None,
                atol: float | None = None) -> Check:
    if out is None:
        return Check(False, float("inf"), float("inf"), "variant returned None")
    if out.shape != ref.shape:
        return Check(False, float("inf"), float("inf"), f"shape {tuple(out.shape)} != {tuple(ref.shape)}")
    d_rtol, d_atol = DEFAULT_TOL.get(out.dtype, (1e-3, 1e-3))
    rtol = d_rtol if rtol is None else rtol
    atol = d_atol if atol is None else atol
    o = out.float()
    r = ref.float()
    if not torch.isfinite(o).all():
        return Check(False, float("inf"), float("inf"), "non-finite output")
    if not torch.isfinite(r).all():
        return Check(False, float("inf"), float("inf"), "non-finite reference")
    diff = (o - r).abs()
    max_abs = diff.max().item() if diff.numel() else 0.0
    # Scale-aware relative error: normalise by the reference magnitude so
    # near-zero outputs do not dominate.
    scale = r.abs().max().item() if r.numel() else 1.0
    max_rel = max_abs / max(scale, 1e-12)
    ok = bool(torch.all(diff <= atol * max(scale, 1.0) + rtol * r.abs()).item())
    return Check(ok, max_abs, max_rel)
