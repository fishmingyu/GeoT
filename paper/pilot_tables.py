"""Regenerate both synthetic pilot tables from the bundled input-by-candidate medians."""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from geot.harness.runner import to_matrix
from geot.harness.metrics import best_static, static_policy
from geot.portfolio import greedy_cover, k_for_coverage

SETTINGS = [
    ("SpMM", "spmm_small", "powerlaw", [("radius", "radius"), ("bipartite", "bipartite")]),
    ("MoE", "moe_syn", "synthetic/zipf0", [("synthetic/zipf0.8", "Zipf 0.8"), ("synthetic/zipf1.5", "Zipf 1.5")]),
    ("Decode", "attn_syn", "chat", [("agent", "agent lengths")]),
]


def build():
    pooled, transfer = [], []
    for op, key, fit, tests in SETTINGS:
        df = pd.read_csv(ROOT / "evidence" / f"e0_{key}.csv.gz")
        t, ids, _ = to_matrix(df)
        sources = df.drop_duplicates("input_id").set_index("input_id").loc[ids, "source"].to_numpy()
        _, stat = best_static(t)
        k = k_for_coverage(greedy_cover(t))
        pooled.append(f"{op} & {len(t)} & {t.shape[1]} & {100*stat['gap']:.1f} & {stat['p90_ratio']:.2f} & {k}")
        j, a = best_static(t[sources == fit])
        for test, label in tests:
            b = static_policy(t[sources == test], j)
            transfer.append(f"{op} & {label} & {100*a['gap']:.1f} & {100*b['gap']:.1f} & {100*(b['gap']-a['gap']):+.1f}")
    for label, rows in [("pooled", pooled), ("transfer", transfer)]:
        (ROOT / (label + ".tex")).write_text("".join(row + r" \\" + "\n" for row in rows))


if __name__ == "__main__":
    build()
