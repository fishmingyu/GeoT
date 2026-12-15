"""Replay decisions at a fixed reuse horizon using independent timing rounds."""

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .decision_audit import evidence, fit, gm, latency, menu, valid


def race(row, slots, horizon):
    """Return the winner, steady-state ms and projected total device ms."""
    if horizon < 1 or not slots or len(slots) != len(set(slots)):
        raise ValueError("Expected a positive call count and distinct entries")
    times = row["times"]
    if not all(valid(times.get(k)) for k in slots):
        raise ValueError(f"Missing or invalid timing for {slots}")
    win = min(slots, key=lambda k: times[k][0][0])
    steady = math.sqrt(times[win][1][1] * times[win][2][1])
    first = steady if len(slots) == 1 else sum(times[k][0][0] for k in slots)
    return win, steady, first + (horizon - 1) * steady


def greedy(train, entries, limit):
    """Add the entry minimizing geometric mean latency with the current list."""
    remaining = {k: np.array([latency(x, k) for x in train]) for k in entries}
    best = np.full(len(train), np.inf)
    selected = []
    for _ in range(min(limit, len(remaining))):
        k = min(remaining, key=lambda key: np.log(np.minimum(best, remaining[key])).mean())
        best = np.minimum(best, remaining.pop(k))
        selected.append(k)
    return selected


def paired_controls(train, test, programs, fallback, horizon):
    """Hold the native entry fixed and replace just the second probe.

    Rotate which round supplies the probe. Each rotation scores the winner
    on the other two rounds and pays for both probes even on duplicate paths.
    """
    results = {}
    for k in programs:
        witnesses = evidence(train, k)
        ratios = defaultdict(list)
        for x in test:
            times = x["times"]
            relative = []
            for i in range(3):
                rotated = {}
                for name in (k, k + "_alt", fallback):
                    rounds = times.get(name)
                    if not valid(rounds):
                        raise ValueError(f"Invalid paired timing for {name}")
                    rotated[name] = rounds[i:] + rounds[:i]
                row = {"times": rotated}
                reference = race(row, [k, fallback], horizon)[2]
                alternative = race(row, [k, k + "_alt"], horizon)[2]
                relative.append(reference / alternative)
            ratios[x["panel"]].append(relative)
        results[k] = dict(
            square_reversals=sum(
                w["n"] == w["m"] and {w["native"], w["alternate"]} == {"original", "rows"}
                for w in witnesses
            ),
            speedup_by_probe_round={
                panel: [gm(col) for col in zip(*rows)] for panel, rows in ratios.items()
            },
        )
    return results


def replay(records, programs, library=(), horizon=100, *, fallback=None):
    train = [x for x in records if x["panel"] == "fit"]
    test = [x for x in records if x["panel"] != "fit"]
    if not test or {x["sha"] for x in train}.intersection(x["sha"] for x in test):
        raise ValueError("Expected evaluation patterns disjoint from calibration")
    if len({(x["panel"], x["graph"], x["tag"], x["width"]) for x in test}) != len(test):
        raise ValueError("Duplicate evaluation record")
    policy = fit(train, programs)
    entries = [*programs, *(k + "_alt" for k in programs), *library]
    eligible = [k for k in entries if k != "D_3" and all(valid(x["times"].get(k)) for x in train)]
    ordered = greedy(train, eligible, 5)
    native_pool = [k for k in eligible if not k.endswith("_alt")]
    fixed = {"greedy2": ordered[:2]}
    if len(ordered) == 5:
        fixed["greedy5"] = ordered
    if len(native_pool) >= 2:
        fixed["no_bypass2"] = greedy(train, native_pool, 2)
    panels = defaultdict(list)
    for x in test:
        args = (x["n"], x["m"], x["e"], x["width"])
        menus = {
            mode: menu(policy, *args, mode=mode) for mode in ("audit", "native", "distinct", "always")
        }
        menus.update(fixed)
        costs = {key: race(x, slots, horizon)[2] for key, slots in menus.items()}
        costs["changed"] = menus["audit"] != menus["distinct"]
        panels[x["panel"]].append(costs)
    summary = {}
    for name, rows in panels.items():
        # Each matrix-width observation gets equal weight within the panel.
        ratios = {
            key: gm([r[key] / r["audit"] for r in rows])
            for key in rows[0]
            if key not in ("audit", "changed")
        }
        summary[name] = dict(
            inputs=len(rows), changed=sum(r["changed"] for r in rows), speedup_over=ratios
        )
    result = dict(policy=policy, calls=horizon, controls=fixed, panels=summary)
    if fallback is not None:
        if fallback not in library or fallback not in eligible:
            raise ValueError("Select a valid library entry as the fallback")
        result["fallback"] = fallback
        result["paired"] = paired_controls(train, test, policy["score_ms"], fallback, horizon)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="Timing records in JSONL or JSONL.gz format")
    parser.add_argument("--programs", nargs="+", default=["U_6", "D_1"])
    parser.add_argument("--library", nargs="+", default=[])
    parser.add_argument("--fallback", help="Library entry for the matched two-probe control")
    parser.add_argument("--calls", type=int, default=100)
    args = parser.parse_args()
    opener = gzip.open if args.records.suffix == ".gz" else open
    with opener(args.records, "rt") as f:
        records = [json.loads(line) for line in f]
    print(
        json.dumps(
            replay(records, args.programs, args.library, args.calls, fallback=args.fallback), indent=2
        )
    )


if __name__ == "__main__":
    main()
