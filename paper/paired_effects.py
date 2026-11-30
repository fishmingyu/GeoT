"""Compare paired changes in fixed-policy and empirical-oracle latency."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/"experiments")]
from analyze_degree_control import analyze as degree_analysis
from analyze_routing_controls import analyze as routing_analysis
from analyze_graph_shift import panel
from geot.harness.metrics import best_static


def points(out):
    graph=pd.read_csv(HERE/"evidence/graph_shift_48.csv.gz")
    meta,t,names,_=panel(graph)
    j,_=best_static(t[meta.split=="fit"])
    degree=degree_analysis(pd.read_csv(HERE/"evidence/degree_control_48.csv.gz"),
                             [dict(fold="products_transfer",fallback=names[j])],out/"row")
    degree=degree[degree.treatment!="observed"].set_index("treatment")
    data=degree[["oracle_latency_ratio","fixed_latency_ratio"]].copy()
    routing_analysis(pd.read_csv(HERE/"evidence/routing_controls_v1.csv.gz"),out/"routing")
    frame=pd.read_csv(out/"routing/per_input.csv")
    pairs=frame.pivot(index=["source","group","layer"],columns="grouping",values=["oracle_ms","chosen_ms"])
    for source,group in pairs.groupby(level="source"):
        change=[np.exp(np.log(group[k].interleaved/group[k].contiguous).mean()) for k in ("oracle_ms","chosen_ms")]
        data.loc[source]=change
    data.index.name="intervention"
    data.to_csv(out/"paired_response.csv")
    return data


def draw(out):
    vals=points(out)
    fig,ax=plt.subplots(figsize=(3.35,2.7),layout="constrained")
    ax.plot([.74,1.62],[.74,1.62],color="0.55",linestyle="--",linewidth=.8)
    for group,marker,color,label in [(["balanced","permuted"],"s","#994530","CSR row lengths"),
                                     (["chat","code","math","multilingual"],"o","#205484","Expert assignments")]:
        p=vals.loc[group]
        ax.scatter(p.oracle_latency_ratio,p.fixed_latency_ratio,marker=marker,color=color,s=23,label=label,zorder=4)
    for key,label,offset in [("balanced","Balanced",(2,6)),("permuted","Permuted",(4,-11)),
                             ("code","Code / math",(4,-11)),("chat","Chat",(-22,5)),
                             ("multilingual","Multilingual",(-32,7))]:
        ax.annotate(label,tuple(vals.loc[key]),xytext=offset,textcoords="offset points",fontsize=7)
    ticks=[.8,1,1.2,1.4,1.6]
    ax.set(xlim=(.73,1.65),ylim=(.73,1.65),xticks=ticks,yticks=ticks,
           xlabel="Per-input oracle latency ratio",ylabel="Fixed-policy latency ratio")
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.legend(loc="lower right",frameon=False,fontsize=7)
    ax.spines[["right","top"]].set_visible(False)
    fig.savefig(HERE/"paired_effects.pdf")


if __name__=="__main__":
    draw(HERE.parent/"results/paired_effects")
