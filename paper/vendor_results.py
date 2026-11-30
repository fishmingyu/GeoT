"""Recompute sensitivity to the candidate universe from co-measured vendor panels."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/"experiments")]
from analyze_graph_shift import panel
from analyze_routing_controls import analyze as routing_analysis
from geot.harness.metrics import best_static, ratios, summarize_ratios


def graph(table,out):
    primary=json.loads((HERE/"evidence/graph_protocol.json").read_text())["candidates"]
    meta,t,names,_=panel(table)
    if set(primary)-set(names) or len(names)!=42:
        raise ValueError("expected all 28 prior candidates and 14 additions")
    base=[names.index(x) for x in primary]
    fit=meta.split=="fit"
    new,_=best_static(t[fit])
    old,_=best_static(t[fit],base)
    policies={"original_frozen":"tr_seg_pr_c32_f32","refit_original":names[old],"refit_expanded":names[new]}
    rows=[]
    for domain in ["ogbn-products","rel-f1","rmd17"]:
        mask=~fit & (meta.source==domain)
        original=t[mask][:,base].min(axis=1)
        expanded=t[mask].min(axis=1)
        for label,name in policies.items():
            chosen=t[mask,names.index(name)]
            for universe,oracle in [("28",original),("42",expanded)]:
                stats=summarize_ratios(ratios(chosen,oracle))
                rows.append(dict(domain=domain,policy=label,chosen=name,universe=universe,**stats,
                                 original_over_expanded_oracle=np.exp(np.log(original/expanded).mean())))
    pd.DataFrame(rows).to_csv(out/"graph_universe.csv",index=False)
    status=table.groupby(["variant","status"]).size().rename("records").reset_index()
    status.to_csv(out/"graph_correctness.csv",index=False)
    # Setup is amortized separately from repeated operator execution.
    setup=table[table.setup_ms.notna()].groupby("variant")[["setup_ms","format_bytes","workspace_bytes"]]
    setup.median().to_csv(out/"graph_format_setup_median.csv")
    return pd.DataFrame(rows)


def moe(table,out):
    expanded=routing_analysis(table,out/"moe_expanded")
    original_names=set(pd.read_csv(HERE/"evidence/routing_controls_v1.csv.gz",usecols=["variant"]).variant)
    if len(original_names)!=7 or set(table.variant)-original_names!={"deepgemm_bf16_masked","sglang_fused_experts"}:
        raise ValueError("unexpected candidate set")
    prior=routing_analysis(table[table.variant.isin(original_names)],out/"moe_original")
    rows=[]
    for tag,(fit,_,pairs) in [("7",prior),("9",expanded)]:
        subdir="moe_original" if tag=="7" else "moe_expanded"
        d=pd.read_csv(out/subdir/"per_input.csv")
        for domain,block in d.groupby("source"):
            change=pairs.loc[domain,"interleaved_over_contiguous"]
            rows.append(dict(universe=tag,domain=domain,chosen=fit["chosen"],
                             grouping_latency_ratio=np.exp(np.log(change).mean()),
                             **summarize_ratios(block.ratio)))
    result=pd.DataFrame(rows)
    result.to_csv(out/"moe_universe.csv",index=False)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operator",choices=["graph","moe"])
    p.add_argument("--out",type=Path,default=HERE.parent/"results/vendor_report")
    p.add_argument("--table",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    default=HERE/"evidence"/f"vendor_{a.operator}.csv.gz"
    f=graph if a.operator=="graph" else moe
    print(f(pd.read_csv(a.table or default),a.out).to_string(index=False))
