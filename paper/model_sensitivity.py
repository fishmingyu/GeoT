"""Compare the 30B source-selected policy with the primary library oracle using common timing anchors."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/"experiments")]
from analyze_graph_shift import panel
from geot.harness.metrics import ratios,summarize_ratios
import json


def analyze(primary,larger,protocol,out):
    features=[c for c in ("tokens","batch","feat_dim") if c in primary]
    meta,base,labels,primary_rounds=panel(primary,features=features)
    extra,measured,larger_labels,larger_rounds=panel(larger,features=features)
    if len(primary_rounds)!=3 or len(larger_rounds)!=3 or not meta.equals(extra):
        raise ValueError("expected the same inputs, metadata and three rounds in both measurement streams")
    keys=["input_id","round"]
    seeds=[table.drop_duplicates(keys).set_index(keys).sort_index().tensor_seed for table in [primary,larger]]
    if not seeds[0].equals(seeds[1]):
        raise ValueError("the larger arm used different tensor draws")
    candidate="ddot_30b"
    anchors=sorted(set(larger_labels)&set(labels))
    if len(anchors)<2 or "shared_seed" not in anchors:
        raise ValueError("expected a seed and independent library anchor")
    paired=np.stack([ratios(measured[:,larger_labels.index(k)],base[:,labels.index(k)]) for k in anchors],axis=1)
    paired[~np.isfinite(paired)]=np.nan
    correction=np.exp(np.nanmean(np.log(paired),axis=1))
    if not np.isfinite(correction).all():raise ValueError("no common valid anchor for an input")
    oracle=base[:,[labels.index(k) for k in protocol["library"]]].min(axis=1)
    cost=measured[:,larger_labels.index(candidate)]
    seed=measured[:,larger_labels.index("shared_seed")]
    by_input=meta.copy()
    by_input["domain"]=np.where(meta.split=="fit","source_fit",meta.source)
    by_input["raw_ratio"]=ratios(cost,oracle)
    by_input["anchor_adjusted_ratio"]=ratios(cost/correction,oracle)
    by_input["relative_to_same_stream_seed"]=ratios(cost,seed)
    for i,k in enumerate(anchors):
        by_input["anchor_"+k]=paired[:,i]
    out.mkdir(exist_ok=True,parents=True)
    by_input.to_csv(out/"per_input.csv")
    source=meta.loc[meta.split=="source_test","source"].unique()
    if len(source)!=1:raise ValueError("expected one reference domain")
    records=[]
    panels=[("all",by_input)]+([("T32",by_input[by_input.tokens==32])] if "tokens" in by_input else [])
    for block,inputs in panels:
        for mode in ("raw_ratio","anchor_adjusted_ratio","relative_to_same_stream_seed"):
            source_gap=summarize_ratios(inputs.loc[inputs.domain==source[0],mode].to_numpy())["gap"]
            for domain,d in inputs.groupby("domain"):
                stats=summarize_ratios(d[mode].to_numpy())
                records.append(dict(panel=block,mode=mode,domain=domain,**stats,
                                    gap_change_pp=100*(stats["gap"]-source_gap),
                                    normalized_latency=(1+stats["gap"])/(1+source_gap)))
    frame=pd.DataFrame(records)
    frame.to_csv(out/"summary.csv",index=False)
    return frame


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("workload",choices=["spmm","decode","moe"])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    src=HERE/"evidence"
    baseline=pd.read_csv(src/f"agent_{a.workload}.csv.gz")
    comparison=pd.read_csv(src/f"agent_{a.workload}_30b.csv.gz")
    protocol=json.loads((src/f"agent_{a.workload}_protocol.json").read_text())
    print(analyze(baseline,comparison,protocol,a.out).to_string(index=False))
