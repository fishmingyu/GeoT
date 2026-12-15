"""Use fixed-shape rank reversals to decide when to time competing SpMM paths."""

import math
from collections import defaultdict
from itertools import combinations
from statistics import median

import numpy as np


WIDTHS = (32, 64, 128, 256, 512)


def redistribute_rows(ptr, col, m):
    """Return another CSR pattern with the same dimensions and column counts.

    Values and reference outputs must be generated again for the new pattern.
    """
    ptr = np.asarray(ptr)
    col = np.asarray(col)
    if (
        ptr.ndim != 1
        or ptr.size < 2
        or col.ndim != 1
        or not col.size
        or ptr.dtype.kind != "i"
        or col.dtype.kind != "i"
        or ptr[0] != 0
        or ptr[-1] != len(col)
        or np.any(ptr[1:] < ptr[:-1])
        or col.min() < 0
        or col.max() >= m
    ):
        raise ValueError("Expected nonempty CSR with signed integer indices")
    n = len(ptr) - 1
    row = np.repeat(np.arange(n), np.diff(ptr))
    if np.any((row[1:] == row[:-1]) & (col[1:] <= col[:-1])):
        raise ValueError("Expected sorted, unique columns within each row")
    if n == m:
        # Concentrate one entry per distinct column in row zero.
        _, first = np.unique(col, return_index=True)
        row[first] = 0
    else:
        # Consecutive occurrences of a column go to distinct rows.
        row = np.arange(len(col)) % n
        col = np.sort(col)
    order = np.lexsort((col, row))
    return np.r_[0, np.bincount(row, minlength=n).cumsum()], col[order]


def valid(times):
    """Each round contains a one-call probe and a steady-state median in ms."""
    return (
        isinstance(times, (list, tuple))
        and len(times) == 3
        and all(
            isinstance(t, (list, tuple))
            and len(t) == 2
            and all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in t)
            for t in times
        )
    )


def medians(x, k):
    return [v[1] for v in x["times"][k]]


def latency(x, k):
    return median(medians(x, k))


def gm(values):
    return float(np.exp(np.log(values).mean()))


def validate(data):
    if not data or any(x["panel"] != "fit" for x in data):
        raise ValueError("Expected calibration inputs only")
    if len({(x["graph"], x["tag"], x["width"]) for x in data}) != len(data):
        raise ValueError("Duplicate calibration record")
    for x in data:
        if len(x["seeds"]) != 3 or len(set(x["seeds"])) != 3 or not x["sha"]:
            raise ValueError("Need a pattern digest and three distinct round seeds")
        check_shape(x["n"], x["m"], x["e"], x["width"])


def evidence(data, k):
    """Report reversals with strictly separated ranges of round medians."""
    validate(data)
    groups = defaultdict(list)
    for x in data:
        groups[x["graph"], x["n"], x["m"], x["e"], x["width"]].append(x)
    out = []
    for (graph, n, m, e, w), rows in sorted(groups.items()):
        for x, y in combinations(sorted(rows, key=lambda r: r["tag"]), 2):
            if x["sha"] == y["sha"]:
                continue
            if x["seeds"] != y["seeds"]:
                raise ValueError("The two patterns must share the same draws")
            for u, v in ((x, y), (y, x)):
                a = min(medians(u, k + "_alt")) / max(medians(u, k))
                b = min(medians(v, k)) / max(medians(v, k + "_alt"))
                if min(a, b) > 1:
                    # Worst endpoint slowdown for the better of the two fixed choices.
                    regret = min(
                        latency(v, k) / latency(v, k + "_alt"), latency(u, k + "_alt") / latency(u, k)
                    )
                    out.append(
                        dict(
                            graph=graph,
                            n=n,
                            m=m,
                            e=e,
                            width=w,
                            native=u["tag"],
                            alternate=v["tag"],
                            native_margin=a,
                            alternate_margin=b,
                            regret=regret,
                        )
                    )
    return out


def fit(data, programs):
    """Choose a program using the faster entry on each calibration example."""
    validate(data)
    scores = {}
    for k in programs:
        # The original D_3 entry previously failed correctness checks.
        if k == "D_3" or not all(valid(x["times"].get(name)) for x in data for name in (k, k + "_alt")):
            continue
        scores[k] = gm([min(latency(x, k), latency(x, k + "_alt")) for x in data])
    if not scores:
        raise ValueError("No valid pair of program entries")
    k = min(scores, key=scores.get)
    witnesses = evidence(data, k)
    return dict(
        program=k, score_ms=scores, widths=sorted({w["width"] for w in witnesses}), witnesses=witnesses
    )


def check_shape(n, m, e, f):
    if f not in WIDTHS or min(n, m, e) <= 0 or max(n * f, m * f, e) >= 2**30:
        raise ValueError("Outside the supported shapes")


def distinct(k, n, m, e):
    """True when bypassing the original host branch can change the launch."""
    if k == "U_6":
        return n == m and e <= 32 * n
    if k == "D_1":
        return 3 * n <= e <= 28 * n and m <= 8 * n
    if k == "U_1":
        return n == m and 3 * n < e <= 32 * n
    # For other recorded programs we cannot rule out a different launch.
    return True


def menu(policy, n, m, e, f, *, mode="audit"):
    check_shape(n, m, e, f)
    k = policy["program"]
    if mode == "native":
        return [k]
    if mode == "always":
        return [k, k + "_alt"]
    if mode not in ("audit", "distinct"):
        raise ValueError(mode)
    if (mode == "distinct" or f in policy["widths"]) and distinct(k, n, m, e):
        return [k, k + "_alt"]
    return [k]
