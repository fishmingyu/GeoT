"""Shallow decision trees fitted directly to per-input latency regret."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Node:
    variant: int
    feature: int = -1
    threshold: float = 0.
    left: "Node | None" = None
    right: "Node | None" = None

    def choose(self, x):
        node = self
        while node.feature >= 0:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.variant

    def cpp(self):
        if self.feature < 0:
            return str(self.variant)
        return f"(x[{self.feature}] <= {self.threshold.hex()} ? {self.left.cpp()} : {self.right.cpp()})"


def fit_regret_tree(X, times, candidates, max_depth=3, min_leaf=2):
    """Minimize failures first, then summed log regret, at each threshold split.

    For a fixed leaf the oracle log-latency term is constant across candidates
    that succeed on all its inputs. Frequencies are per input and each candidate
    retains its original table index throughout.
    """
    X = np.asarray(X, dtype=float)
    times = np.asarray(times, dtype=float)
    candidates = np.asarray(candidates, dtype=int)
    if X.ndim != 2 or len(X) != len(times) or not len(X) or not np.isfinite(X).all():
        raise ValueError("expected finite features aligned to a nonempty timing table")
    valid = np.isfinite(times) & (times > 0)
    oracle = np.where(valid, times, np.inf).min(axis=1)
    if not np.isfinite(oracle).all() or not len(candidates):
        raise ValueError("training requires an oracle for every input and a nonempty portfolio")
    failed = ~valid[:, candidates]
    log_cost = np.log(np.where(failed, 1., times[:, candidates] / oracle[:, None]))

    def leaf(rows):
        failures = failed[rows].sum(axis=0)
        regret = log_cost[rows].sum(axis=0)
        j = np.lexsort((candidates, regret, failures))[0]
        return (int(failures[j]), float(regret[j])), int(candidates[j])

    def build(rows, depth):
        best, variant = leaf(rows)
        split = None
        if depth < max_depth and len(rows) >= 2 * min_leaf:
            for feature, values in enumerate(X[rows].T):
                for threshold in np.unique(values)[:-1]:
                    mask = values <= threshold
                    if min(mask.sum(), (~mask).sum()) < min_leaf:
                        continue
                    left, right = rows[mask], rows[~mask]
                    lscore, _ = leaf(left)
                    rscore, _ = leaf(right)
                    score = (lscore[0] + rscore[0], lscore[1] + rscore[1])
                    if score[0] < best[0] or (score[0] == best[0] and score[1] < best[1] - 1e-12):
                        best, split = score, (feature, threshold, left, right)
        if split is None:
            return Node(variant)
        feature, threshold, left, right = split
        return Node(variant, feature, float(threshold), build(left, depth + 1), build(right, depth + 1))

    return build(np.arange(len(X)), 0)
