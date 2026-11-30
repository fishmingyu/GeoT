"""Paired graph control with common edge stream, dimensions, tensor draws and fixed source choice."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_graph_shift import panel


def analyze(table, source_policy, out):
    out.mkdir(parents=True,exist_ok=True)
    policy = next(p for p in source_policy if p["fold"] == "products_transfer")
    meta, t, names, _ = panel(table)
    metadata = table.drop_duplicates("input_id").set_index("input_id").loc[meta.index]
    if len(table["round"].unique()) != 3:
        raise ValueError("expected three measurement rounds")
    if table.groupby(["unit","feat_dim","round"]).tensor_seed.nunique().ne(1).any():
        raise ValueError("tensor draws differ within a paired comparison")
    policy_t = t[:,names.index(policy["fallback"])]
    oracle = t.min(axis=1)
    detail = metadata[["unit","feat_dim","treatment","deg_cv"]].copy()
    detail["oracle_ms"], detail["fixed_ms"] = oracle, policy_t
    detail["gap_ratio"] = policy_t/oracle
    detail["winner"] = np.asarray(names)[t.argmin(axis=1)]
    detail.to_csv(out/"per_input.csv",index_label="input_id")
    wide = detail.pivot(index=["unit","feat_dim"],columns="treatment",values=["gap_ratio","oracle_ms","fixed_ms","winner"])
    if wide.isna().any().any():
        raise ValueError("incomplete paired treatments")
    summaries = []
    for treatment in ["observed","permuted","balanced"]:
        group = detail.loc[detail.treatment.eq(treatment)]
        gmean = lambda v: np.exp(np.log(np.asarray(v,dtype=float)).mean())
        fixed = wide["fixed_ms"][treatment]/wide["fixed_ms"]["observed"]
        optimal = wide["oracle_ms"][treatment]/wide["oracle_ms"]["observed"]
        regret = wide["gap_ratio"][treatment]/wide["gap_ratio"]["observed"]
        drop_one = [gmean(regret[regret.index.get_level_values("unit") != g]) for g in group.unit.unique()]
        summaries.append(dict(treatment=treatment, inputs=len(group), source_policy=policy["fallback"],
                              gap_pct=100*(gmean(group.gap_ratio)-1), cooptimal_pct=100*(group.gap_ratio<=1.05).mean(),
                              fixed_latency_ratio=gmean(fixed), oracle_latency_ratio=gmean(optimal),
                              normalized_latency_ratio=gmean(regret), leave_unit_out_min=min(drop_one),
                              leave_unit_out_max=max(drop_one),
                              winner_changes=int((wide["winner"][treatment]!=wide["winner"]["observed"]).sum())))
    return pd.DataFrame(summaries)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("table",type=Path)
    p.add_argument("--policies",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=analyze(pd.read_csv(a.table),json.loads(a.policies.read_text()),a.out)
    result.to_csv(a.out/"summary.csv",index=False)
    print(result.to_string(index=False))
