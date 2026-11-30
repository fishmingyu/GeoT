"""Evaluate frozen operators against co-measured library and joint empirical oracles."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from analyze_graph_shift import panel
from geot.harness.metrics import ratios, summarize_ratios


def summarize(details, source_domain):
    records = []
    for (arm, oracle_set, domain), block in details.groupby(["arm", "oracle_set", "domain"]):
        result = summarize_ratios(block.ratio.to_numpy())
        units = block.unit.unique()
        reduced = [summarize_ratios(block.loc[block.unit != unit, "ratio"])["gap"]
                   for unit in units] if len(units) > 1 else [np.nan]
        records.append(dict(arm=arm, outcome=block.outcome.iloc[0], oracle_set=oracle_set,
                            domain=domain, units=len(units), **result,
                            ratio_to_shared_seed=1 + summarize_ratios(block.seed_ratio)["gap"],
                            min_drop_unit_gap=min(reduced), max_drop_unit_gap=max(reduced)))
    summary = pd.DataFrame(records)
    for _, rows in summary.groupby(["arm", "oracle_set"]):
        baseline = rows.loc[rows.domain == source_domain, "gap"].item()
        summary.loc[rows.index, "gap_difference_pp"] = 100 * (rows.gap - baseline)
        summary.loc[rows.index, "normalized_latency_ratio"] = (1 + rows.gap) / (1 + baseline)
    return summary


def analyze(table, protocol, frozen, out):
    features = [f for f in ("tokens", "batch", "feat_dim") if f in table]
    meta, times, names, rounds = panel(table, features=features)
    arms = frozen["candidates"]
    if len(rounds) != protocol["rounds"] or set(names) != set(protocol["library"]) | {a["name"] for a in arms}:
        raise ValueError("candidate panel mismatch")
    if table.groupby(["round", "input_id"]).tensor_seed.nunique().ne(1).any():
        raise ValueError("unequal tensor draws across candidate blocks")
    if table.get("contended", pd.Series(dtype=bool)).astype(str).str.lower().eq("true").any():
        raise ValueError("benchmark contains contested timings")
    source_domains = meta.loc[meta.split == "source_test", "source"].unique()
    if len(source_domains) != 1:
        raise ValueError("expected one independent source-test domain")
    out.mkdir(parents=True, exist_ok=True)
    library = [names.index(name) for name in protocol["library"]]
    # The shared seed and a source search retaining that exact code are the same policy.
    # Keep their independently timed duplicate runs as a measure of timing repeatability.
    representatives, canonical = {}, {}
    duplicate_rows = []
    for arm in arms:
        identity = json.dumps(arm["sha256"], sort_keys=True)
        representative = representatives.setdefault(identity, arm["name"])
        canonical[arm["name"]] = names.index(representative)
        if representative != arm["name"]:
            dup = meta.copy()
            dup["arm"], dup["identical_source"] = arm["name"], representative
            dup["repeat_ratio"] = ratios(times[:, names.index(arm["name"])], times[:, names.index(representative)])
            duplicate_rows.append(dup.reset_index())
    if duplicate_rows:
        pd.concat(duplicate_rows).to_csv(out / "duplicate_repeatability.csv", index=False)
    joint = library + list(dict.fromkeys(canonical.values()))
    groups = np.where(meta.split.eq("fit"), "source_fit", meta.source)
    all_rows = []
    for oracle_name, indices in [("library", library), ("joint", joint)]:
        oracle = times[:, indices].min(axis=1)
        for arm in arms:
            latency = times[:, canonical[arm["name"]]]
            block = meta.copy()
            block["domain"], block["arm"], block["outcome"] = groups, arm["name"], arm["outcome"]
            block["oracle_set"], block["oracle_ms"], block["policy_ms"] = oracle_name, oracle, latency
            block["ratio"] = ratios(latency, oracle)
            block["seed_ratio"] = ratios(latency, times[:, canonical["shared_seed"]])
            all_rows.append(block.reset_index())
    details = pd.concat(all_rows, ignore_index=True)
    details.to_csv(out / "per_input.csv", index=False)
    if "tokens" in meta:
        # 32 is the single common count in the prefill and decode panels.
        matched = details.loc[details.tokens == 32]
        summarize(matched, source_domains[0]).to_csv(out / "matched_32_tokens.csv", index=False)
    summary = summarize(details, source_domains[0])
    summary.to_csv(out / "summary.csv", index=False)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    frame = analyze(pd.read_csv(a.table), json.loads(a.protocol.read_text()), json.loads(a.frozen.read_text()), a.out)
    print(frame.to_string(index=False))
