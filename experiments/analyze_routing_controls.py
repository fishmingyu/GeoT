"""Score source-frozen MoE choice and paired grouping effects at fixed dense dimensions."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geot.harness.metrics import best_static, static_policy
from geot.harness.runner import to_matrix


def analyze(table, out):
    meta = table[["input_id","source","group","layer","grouping"]].drop_duplicates().set_index("input_id").sort_index()
    if not meta.index.is_unique or set(table.loc[table.status=="ok","timing_mode"]) != {"graph"}:
        raise ValueError("expected a consistent graph-replay panel")
    matrices = []
    names = sorted(table.variant.unique())
    for r, block in table.groupby("round",sort=True):
        t, ids, cols = to_matrix(block)
        if cols!=names or set(ids)!=set(meta.index) or len(block)!=len(ids)*len(cols):
            raise ValueError(f"incomplete round {r}")
        matrices.append(t[pd.Index(ids).get_indexer(meta.index)])
    T = np.stack(matrices)
    t = np.median(T,axis=0)
    t[~np.isfinite(T).all(axis=0)] = np.inf
    if not np.isfinite(t.min(axis=1)).all():
        raise ValueError("missing oracle")
    # Hold out whole document groups. Both groupings and every layer of a
    # held-out group are invisible during source fitting.
    fit = (meta.source=="chat") & (meta.grouping=="contiguous") & (meta.group<4)
    j, train = best_static(t[fit])
    test = (meta.source!="chat") | (meta.group>=4)
    scored = meta.loc[test].copy()
    scored["chosen_ms"] = t[test,j]
    scored["oracle_ms"] = t[test].min(axis=1)
    scored["ratio"] = scored.chosen_ms/scored.oracle_ms
    scored["winner"] = np.asarray(names)[t[test].argmin(axis=1)]
    stats = []
    for (domain,mode), d in scored.groupby(["source","grouping"]):
        idx = meta.index.get_indexer(d.index)
        stats.append(dict(domain=domain,grouping=mode,**static_policy(t[idx],j)))
    pairs = scored.pivot(index=["source","group","layer"],columns="grouping",values="chosen_ms")
    if pairs.isna().any().any():
        raise ValueError("unpaired groups")
    pairs["interleaved_over_contiguous"] = pairs.interleaved / pairs.contiguous
    out.mkdir(exist_ok=True,parents=True)
    scored.to_csv(out/"per_input.csv")
    pd.DataFrame(stats).to_csv(out/"summary.csv",index=False)
    pairs.to_csv(out/"paired.csv")
    info = dict(fit_ids=list(meta.index[fit]),chosen=names[j],fit_stats=train,
                rounds=len(T),inputs=len(t),candidates=names,panel_winners={
                k:int(v) for k,v in pd.Series(np.asarray(names)[t.argmin(axis=1)]).value_counts().items()})
    (out/"fit.json").write_text(json.dumps(info,indent=2))
    return info, pd.DataFrame(stats), pairs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("table",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    info, stats, pairs = analyze(pd.read_csv(args.table),args.out)
    print(info["chosen"],info["panel_winners"])
    print(stats[["domain","grouping","n","gap","within_5pct","fail_rate"]].round(4).to_string(index=False))
    print(pairs.interleaved_over_contiguous.groupby(level="source").apply(lambda a:np.exp(np.log(a).mean())))
