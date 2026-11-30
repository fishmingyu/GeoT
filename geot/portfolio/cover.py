"""Portfolio compression: pick K variants that cover the most inputs.

An input is covered by a set S if the best variant in S is within (1+eps)
of the oracle over all candidates. Greedy set cover adds, at each step, the
variant that covers the most still-uncovered inputs (ties broken by the
resulting gap). The curve over K answers RQ2 / E2: how many variants are
needed before 95% of inputs sit within 5% of the oracle.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..harness.metrics import _clean, ratios, summarize_ratios


@dataclass
class CoverStep:
    k: int
    added: int
    coverage: float
    gap: float        # gap of a perfect dispatcher restricted to the chosen set
    p90_ratio: float


def greedy_cover(T: np.ndarray, k_max: int = 16, eps: float = 0.05,
                 extend_to_budget: bool = False) -> list[CoverStep]:
    T = _clean(T)
    n, m = T.shape
    oracle = T.min(axis=1)
    ok = ratios(T, oracle[:, None]) <= 1.0 + eps
    chosen: list[int] = []
    covered = np.zeros(n, dtype=bool)
    best_in_set = np.full(n, np.inf)
    steps = []
    for k in range(1, min(k_max, m) + 1):
        best_j, best_key = -1, None
        for j in range(m):
            if j in chosen:
                continue
            gain = int((ok[:, j] & ~covered).sum())
            cand = np.minimum(best_in_set, T[:, j])
            s = summarize_ratios(ratios(cand, oracle))
            key = (-gain, s["fail_rate"], s["gap"])
            if best_key is None or key < best_key:
                best_j, best_key = j, key
        chosen.append(best_j)
        covered |= ok[:, best_j]
        best_in_set = np.minimum(best_in_set, T[:, best_j])
        s = summarize_ratios(ratios(best_in_set, oracle))
        steps.append(CoverStep(k, best_j, float(covered.mean()), s["gap"], s["p90_ratio"]))
        if covered.all() and not extend_to_budget:
            break
    return steps


def k_for_coverage(steps: list[CoverStep], target: float = 0.95) -> int | None:
    for s in steps:
        if s.coverage >= target:
            return s.k
    return None
