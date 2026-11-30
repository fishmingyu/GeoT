"""Plot how token grouping changes fixed-policy latency and selection headroom on held-out documents."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from experiments.analyze_routing_controls import analyze


def figure(out):
    analyze(pd.read_csv(HERE/"evidence/routing_controls_v1.csv.gz"),out)
    frame=pd.read_csv(out/"per_input.csv")
    pair=frame.pivot(index=["source","group","layer"],columns="grouping",values="chosen_ms")
    pair["log_change"]=np.log(pair.interleaved/pair.contiguous)
    interleaved=frame.loc[frame.grouping.eq("interleaved")].copy()
    interleaved["log_regret"]=np.log(interleaved.ratio)
    est=pair.log_change.groupby(["source","group"]).mean().to_frame().join(
        interleaved.groupby(["source","group"]).log_regret.mean())
    fig,ax=plt.subplots(figsize=(3.38,2.25),layout="constrained")
    colors=["#225486","#9b4533"]
    stats=[]
    for i,domain in enumerate(["chat","code","math","multilingual"]):
        values=est.loc[domain].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("missing paired group")
        for j,column in enumerate(["log_change","log_regret"]):
            data=values[:,j]
            delta=100*np.expm1(data.mean())
            # Exact delete-one-group range; groups, rather than token/layer
            # observations, are the independent resampling unit.
            leave=100*np.expm1((data.sum()-data)/(len(data)-1))
            pos=i+[-.11,.11][j]
            ax.vlines(pos,leave.min(),leave.max(),color=colors[j],linewidth=1.5)
            ax.scatter(pos,delta,marker=["o","s"][j],s=24,color=colors[j],
                       label=["Change in execution time","Gap to candidate oracle"][j] if i==0 else None)
            stats.append(dict(domain=domain,metric=column,n_groups=len(data),percent=delta,
                              leave_group_out_min=leave.min(),leave_group_out_max=leave.max()))
    ax.axhline(0,color="0.6",lw=.6)
    ax.set(xticks=range(4),xticklabels=["Chat","Code","Math","Multilingual"],ylabel="Percent",ylim=(-3,70))
    ax.tick_params(labelsize=8);ax.yaxis.label.set_size(8)
    ax.legend(frameon=False,fontsize=7,loc="upper left")
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(HERE/"routing_effect.pdf")
    pd.DataFrame(stats).to_csv(out/"group_sensitivity.csv",index=False)


if __name__=="__main__":
    figure(HERE.parent/"results/routing_figure")
