"""Gap-to-oracle metrics.

For an input x, the oracle is the fastest correct variant in the candidate set
K. A policy pi (a function from input to variant) has gap

    Gap_D(pi) = geomean_{x ~ D} t(pi(x), x) / min_{k in K} t(k, x) - 1

and we also report the p90 of the per-input ratio, because irregular kernels
tend to fail on tail inputs. A variant that is unavailable or incorrect on an
input counts as +inf there; a policy that picks it gets ratio = inf.

All functions take a timing table `T` of shape [n_inputs, n_variants] with
NaN/inf for missing or incorrect entries.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def _clean(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64).copy()
    T[~np.isfinite(T) | (T <= 0)] = np.inf
    return T


def oracle_times(T: np.ndarray, subset: Sequence[int] | None = None) -> np.ndarray:
    T = _clean(T)
    if subset is not None:
        T = T[:, list(subset)]
    return T.min(axis=1)


def ratios(choice_times: np.ndarray, oracle: np.ndarray) -> np.ndarray:
    choice_times = _clean(choice_times)
    return np.divide(choice_times, oracle, out=np.full_like(choice_times, np.inf),
                     where=np.isfinite(oracle) & (oracle > 0))


def summarize_ratios(r: np.ndarray) -> dict:
    r = np.asarray(r, dtype=np.float64)
    finite = np.isfinite(r)
    out = {
        "n": int(r.size),
        "fail_rate": float(1.0 - finite.mean()) if r.size else 0.0,
    }
    if finite.any():
        rf = r[finite]
        out["gap"] = float(np.exp(np.log(rf).mean()) - 1.0)
        out["p90_ratio"] = float(np.percentile(rf, 90))
        out["max_ratio"] = float(rf.max())
        out["within_5pct"] = float((r <= 1.05).mean())
    else:
        out.update(gap=float("inf"), p90_ratio=float("inf"), max_ratio=float("inf"), within_5pct=0.0)
    return out


def static_policy(T: np.ndarray, j: int, oracle: np.ndarray | None = None) -> dict:
    """Always run variant j."""
    T = _clean(T)
    oracle = oracle_times(T) if oracle is None else oracle
    return summarize_ratios(ratios(T[:, j], oracle))


def policy_from_choices(T: np.ndarray, choices: Sequence[int], oracle: np.ndarray | None = None) -> dict:
    """Run variant choices[i] on input i (e.g. a dispatcher's predictions)."""
    T = _clean(T)
    oracle = oracle_times(T) if oracle is None else oracle
    picked = T[np.arange(T.shape[0]), np.asarray(choices)]
    return summarize_ratios(ratios(picked, oracle))


def best_static(T: np.ndarray, candidates: Sequence[int] | None = None) -> tuple[int, dict]:
    """The single best fixed variant by gap (the lower bound in E0)."""
    T = _clean(T)
    oracle = oracle_times(T)
    candidates = range(T.shape[1]) if candidates is None else candidates
    best_j, best = -1, None
    for j in candidates:
        s = static_policy(T, j, oracle)
        key = (s["fail_rate"], s["gap"])
        if best is None or key < (best["fail_rate"], best["gap"]):
            best_j, best = j, s
    return best_j, best


def coverage(T: np.ndarray, subset: Sequence[int], eps: float = 0.05) -> float:
    """Fraction of inputs where the best of `subset` is within (1+eps) of the oracle."""
    T = _clean(T)
    full = T.min(axis=1)
    sub = T[:, list(subset)].min(axis=1)
    return float((ratios(sub, full) <= 1.0 + eps).mean())
