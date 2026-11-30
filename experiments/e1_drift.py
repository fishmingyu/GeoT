"""E1 (proxy): how much does tuning on distribution A lose on distribution B?

The real E1 lets a kernel agent optimise on A and measures on B. This proxy
replaces the agent by a perfect autotuner over the known variants: it picks
the variant (or the K-variant portfolio) that is best on A's inputs and
evaluates it on B's. A real agent can specialise further than choosing among
existing variants, so this proxy tends to understate the drift loss.

Inputs are split by regex on the `source` column of an E0 table (use
`id:<regex>` to match `input_id` instead). Example:

    python experiments/e1_drift.py results/e0_spmm/table.csv \
        --pair 'ogb->crystal' --pair 'ogb->bipartite' --pair 'id:ogbn-products->crystal|radius'

Reported per pair (gap = geomean ratio to the per-input oracle - 1):
    gap_A        best static variant tuned on A, measured on A
    gap_B        the same variant measured on B
    gap_B_tuned  best static variant tuned on B (in-distribution reference)
    drift        gap_B - gap_A (the plan's gate: > 0.15 on two workloads)
    portfolio_*  the same for a K-variant greedy-cover portfolio with a
                 perfect dispatcher inside the portfolio
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geot.harness.metrics import _clean, best_static, oracle_times, ratios, summarize_ratios  # noqa: E402
from geot.harness.runner import to_matrix  # noqa: E402
from geot.portfolio import greedy_cover  # noqa: E402


def select(df: pd.DataFrame, spec: str) -> pd.Series:
    col, rx = ("input_id", spec[3:]) if spec.startswith("id:") else ("source", spec)
    return df[col].astype(str).str.contains(rx, regex=True)


def drift(df: pd.DataFrame, train: str, test: str, k: int = 4) -> dict:
    T, inputs, names = to_matrix(df)
    src = df.drop_duplicates("input_id").set_index("input_id")
    mA = select(src.loc[inputs].reset_index(), train).to_numpy()
    mB = select(src.loc[inputs].reset_index(), test).to_numpy() & ~mA
    if not mA.any() or not mB.any():
        raise ValueError(f"empty split: {train!r} -> {mA.sum()} inputs, {test!r} -> {mB.sum()} inputs")
    TA, TB = _clean(T[mA]), _clean(T[mB])
    jA, sA = best_static(TA)
    jB, sBt = best_static(TB)
    sB = summarize_ratios(ratios(TB[:, jA], oracle_times(TB)))

    def portfolio_gap(T_fit, T_eval):
        chosen = [s.added for s in greedy_cover(T_fit, k_max=k)]
        best = T_eval[:, chosen].min(axis=1)
        return chosen, summarize_ratios(ratios(best, oracle_times(T_eval)))

    pA, pgA = portfolio_gap(TA, TA)
    _, pgB = portfolio_gap(TA, TB)
    _, pgBt = portfolio_gap(TB, TB)
    return {
        "train": train, "test": test, "n_train": int(mA.sum()), "n_test": int(mB.sum()),
        "static_variant_A": names[jA], "static_variant_B": names[jB],
        "gap_A": sA["gap"], "gap_B": sB["gap"], "p90_B": sB["p90_ratio"], "fail_B": sB["fail_rate"],
        "gap_B_tuned": sBt["gap"], "drift": sB["gap"] - sA["gap"],
        "portfolio_k": k, "portfolio_A": [names[j] for j in pA],
        "portfolio_gap_A": pgA["gap"], "portfolio_gap_B": pgB["gap"], "portfolio_gap_B_tuned": pgBt["gap"],
        "portfolio_drift": pgB["gap"] - pgA["gap"],
    }


def to_markdown(rows: list[dict]) -> str:
    head = ("| A -> B | n | static on A | gap A | gap B | gap B (tuned on B) | drift | "
            f"K={rows[0]['portfolio_k']} portfolio: gap A / gap B / gap B tuned |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- |\n")
    body = "".join(
        f"| {r['train']} -> {r['test']} | {r['n_train']} / {r['n_test']} | {r['static_variant_A']} | "
        f"{r['gap_A']:.3f} | {r['gap_B']:.3f} | {r['gap_B_tuned']:.3f} | {r['drift']:+.3f} | "
        f"{r['portfolio_gap_A']:.3f} / {r['portfolio_gap_B']:.3f} / {r['portfolio_gap_B_tuned']:.3f} |\n"
        for r in rows)
    return head + body


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("table", help="E0 table.csv")
    p.add_argument("--pair", action="append", required=True, help="TRAIN_REGEX->TEST_REGEX")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--out", default=None, help="write JSON here (default: next to the table)")
    args = p.parse_args(argv)
    df = pd.read_csv(args.table)
    rows = []
    for pair in args.pair:
        train, test = pair.split("->")
        rows.append(drift(df, train, test, args.k))
    out = Path(args.out) if args.out else Path(args.table).with_name("e1_drift.json")
    out.write_text(json.dumps(rows, indent=2))
    print(to_markdown(rows))
    print(f"-> {out}")



if __name__ == "__main__":
    main()
