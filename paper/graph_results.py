"""Build measured-domain tables and figure from the released timing rows."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from experiments.analyze_graph_shift import analyze

DOMAINS = [("ogbn-products","OGB blocks"), ("rel-f1","Rel-F1"), ("rmd17","rMD17")]


def results(out):
    analyze(pd.read_csv(ROOT/"evidence/graph_shift_48.csv.gz"), out, 4)
    detail = pd.read_csv(out/"per_input.csv")
    summary = pd.read_csv(out/"summary.csv")
    cols = ["train_static","portfolio_oracle","regret_tree"]
    stat = summary[summary.fold == "products_transfer"].pivot(index="source", columns="policy", values="gap")
    rows = []
    for s, label in DOMAINS:
        sub = detail.query("source == @s and fold == 'products_transfer' and policy == 'train_static'")
        sensitivity = [100*np.expm1(np.log(sub.loc[sub.unit != u, "ratio"]).mean()) for u in sub.unit.unique()]
        rows.append(f"{label} & {len(sub)} & " + " & ".join(f"{100*stat.loc[s,c]:.1f}" for c in cols) +
                    f" & {sub.ratio.quantile(.9):.2f} & {min(sensitivity):.1f}--{max(sensitivity):.1f}")
    (ROOT/"graph_rows.tex").write_text("".join(r + r" \\" + "\n" for r in rows))
    other = summary[summary.fold.str.startswith("holdout_")].pivot(index="source",columns="policy",values="gap")
    keys = ["train_static","regret_tree","knn3","mlp16","range_fallback_tree","geot_v1","cusparse"]
    heldout_rows = [label + " & " + " & ".join(f"{100*other.loc[domain,key]:.1f}" for key in keys)
                    for domain,label in DOMAINS]
    (ROOT/"holdout_rows.tex").write_text("".join(row + r" \\" + "\n" for row in heldout_rows))
    curve = pd.read_csv(out/"coverage.csv").query("fold.str.startswith('mixed_fold')", engine="python")
    fig, ax = plt.subplots(figsize=(3.35, 2.05), layout="constrained")
    for (domain, label), marker, color in zip(DOMAINS,["o","s","^"],["#225486","#a63f31","#297144"]):
        subset = curve[curve.source==domain]
        weighted = subset.assign(hits=subset.n*subset.within_5pct).groupby("k")[["hits","n"]].sum()
        ax.plot(weighted.index,100*weighted.hits/weighted.n,label=label,
                color=color,marker=marker,ms=3,markevery=[0,1,3,7,11,15],lw=1.3)
    ax.axhline(95,color="0.45",ls=":",lw=1.)
    ax.set(xlim=(.8,16.2),ylim=(0,102),xlabel="Portfolio size",ylabel="Held-out coverage (%)",xticks=[1,4,8,12,16])
    ax.legend(loc="lower right",frameon=False,fontsize=7)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(ROOT/"graph_coverage.pdf")
    print(stat[cols].round(3))
    print(curve.assign(hits=curve.n*curve.within_5pct).groupby(['source','k']).agg({'n':'sum','hits':'sum'}).assign(cov=lambda a:a.hits/a.n).reset_index().query('k in [4,8,16]').to_string(index=False))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT.parent / "results/graph_shift_analysis")
    results(p.parse_args().out)
