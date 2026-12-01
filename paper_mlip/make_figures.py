"""Figures, table rows and numbers for paper_mlip/main.tex, computed from paper_mlip/evidence.

    python paper_mlip/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EV = HERE / "evidence"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # validated categorical slots 1-4 (light surface)
GRID = "#d9d9d9"
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.edgecolor": "#666666", "lines.linewidth": 1.5, "pdf.fonttype": 42})
NAMES = {"aspirin_x8": "aspirin x8", "aspirin_x32": "aspirin x32", "aspirin_x128": "aspirin x128", "water_300": "water",
         "water_3000": "water", "si_512": "Si", "si_4096": "Si"}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.5, which="both")
    ax.set_axisbelow(True)


def baselines():
    b = pd.read_csv(EV / "baselines.csv")
    b["best_ms"] = b[["eager_ms", "graph_ms"]].min(axis=1)
    return b


def main():
    numbers = {}
    step = pd.read_csv(EV / "step_final.csv").set_index("input")
    allstep = pd.concat([step, pd.read_csv(EV / "step_large.csv").set_index("input")])
    b = baselines()
    best = b.pivot_table(index="input", columns="backend", values="best_ms")
    eager = b.pivot_table(index="input", columns="backend", values="eager_ms")
    graph = b.pivot_table(index="input", columns="backend", values="graph_ms")
    busy = b.pivot_table(index="input", columns="backend", values="busy_ms")
    kern = b.pivot_table(index="input", columns="backend", values="kernels")
    atoms = b.drop_duplicates("input").set_index("input")["atoms"]
    best_any = best.min(axis=1)
    best_name = best.idxmin(axis=1)
    # ---- main table rows: correctness and step latency
    rows = []
    for inp in ["aspirin_x8", "aspirin_x32", "aspirin_x128", "water_300", "si_512", "water_3000", "si_4096"]:
        s = step.loc[inp]
        bb, bn = best_any[inp], best_name[inp]
        how = {"oeq_fused": "OEQ, graph", "e3nn": "e3nn, graph", "cueq": "cueq, eager", "cueq_fused": "fused cueq, eager"}[bn]
        rows.append(f"{NAMES[inp]} & {int(s.atoms):,} & {int(s.edges):,} & {s.force_err_vs_fp64:.1e} ({s.mace_fp32_force_err:.1e}) & "
                    f"{s.step_graph_ms:.2f} & {bb:.2f} ({how}) & {bb / s.step_graph_ms:.1f}$\\times$ \\\\")
        numbers[inp] = dict(atoms=int(s.atoms), step_ms=float(s.step_graph_ms), best_baseline_ms=float(bb), best_baseline=bn,
                            speedup=float(bb / s.step_graph_ms), force_err=float(s.force_err_vs_fp64))
    (HERE / "tab_step_rows.tex").write_text("\n".join(rows) + "\n")
    # ---- motivation rows: eager vs busy vs kernels at small sizes
    mot = []
    for inp in ["aspirin_x8", "aspirin_x32", "water_300", "si_512"]:
        mot.append(f"{NAMES[inp]} & {int(atoms[inp]):,} & {eager.loc[inp, 'cueq_fused']:.1f} & {busy.loc[inp, 'cueq_fused']:.2f} & "
                   f"{int(kern.loc[inp, 'cueq_fused'])} & {graph.loc[inp, 'oeq_fused']:.2f} & {graph.loc[inp, 'e3nn']:.2f} \\\\")
    (HERE / "tab_motivation_rows.tex").write_text("\n".join(mot) + "\n")
    # ---- figure: step latency vs atoms per structure class
    classes = [("molecules", ["aspirin_x8", "aspirin_x32", "aspirin_x128", "aspirin_x512"], "Molecule batches"),
               ("water", ["water_300", "water_3000", "water_9000", "water_30000"], "Liquid water"),
               ("crystal", ["si_512", "si_4096", "si_32768"], "Si crystal")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.9), layout="constrained", sharey=True)
    for ax, (_, inps, title) in zip(axes, classes):
        inps = [i for i in inps if i in atoms.index]
        x = atoms[inps].values
        for (col, label, ls, mk), color in zip([("e3nn", "e3nn + CUDA graph", "-", "s"), ("oeq_fused", "OEQ + CUDA graph", "-", "^"),
                                                ("cueq_fused", "fused cueq (eager)", "-", "D")], SERIES[1:]):
            y = best.loc[inps, col].values
            ax.plot(x, y, ls, color=color, marker=mk, ms=3.5, label=label)
        mine = [i for i in inps if i in allstep.index]
        ax.plot(atoms[mine].values, allstep.loc[mine, "step_graph_ms"].values, "-", color=SERIES[0], marker="o", ms=4,
                label="this work (2 launches)")
        ax.set(xscale="log", yscale="log", title=title, xlabel="Atoms")
        tidy(ax)
    axes[0].set_ylabel("Energy + forces (ms)")
    axes[0].legend(loc="lower right", frameon=False, handlelength=1.6)
    fig.savefig(HERE / "fig_step_latency.pdf")
    plt.close(fig)
    # ---- MD throughput table rows
    md_rows = []
    for c in (8, 32, 128):
        d = json.loads((EV / f"md_throughput_aspirin{c}.json").read_text())
        pv = d["providers"]
        bestb = min(pv[k]["ms_per_step"] for k in ("e3nn", "cueq_fused", "oeq_fused"))
        md_rows.append(f"{d['atoms']:,} & {pv['kernel']['ms_per_step']:.2f} ({pv['kernel']['ns_per_day']:.1f}) & "
                       f"{pv['e3nn']['ms_per_step']:.1f} & {pv['cueq_fused']['ms_per_step']:.1f} & {pv['oeq_fused']['ms_per_step']:.1f} & "
                       f"{bestb / pv['kernel']['ms_per_step']:.1f}$\\times$ & {pv['kernel']['drift_ev']:.1e} / {pv['oeq_fused']['drift_ev']:.1e} \\\\")
        numbers[f"md_{c}"] = dict(atoms=d["atoms"], kernel_ms=pv["kernel"]["ms_per_step"], ns_day=pv["kernel"]["ns_per_day"],
                                  speedup=bestb / pv["kernel"]["ms_per_step"])
    (HERE / "tab_md_rows.tex").write_text("\n".join(md_rows) + "\n")
    # ---- schedule sweep summary
    sw = pd.read_csv(EV / "schedule_sweep.csv")
    T = sw.pivot_table(index="input", columns=["chunk", "min_blocks"], values="ms")
    o = T.min(1)
    gaps = np.exp(np.log(T.div(o, axis=0)).mean(0)) - 1
    bst = gaps.idxmin()
    numbers["schedule"] = dict(best=list(map(int, bst)), best_gap=float(gaps.min()), worst_gap=float(gaps.max()),
                               max_loss=float((T[bst] / o - 1).max()), spread=[float(v) for v in (T.max(1) / o).agg(["min", "max"])],
                               n=int(len(sw)), contended=int(sw.contended.sum()))
    nve = json.loads((EV / "md_nve_aspirin8.json").read_text())
    numbers["nve"] = {k: nve[k] for k in ("kernel_drift_ev", "mace_drift_ev", "kernel_ms_per_step", "steps", "traj_dev_A_at")}
    fl = pd.read_csv(EV / "flops.csv").set_index("input")
    numbers["flops_672"] = float(fl.loc["aspirin_x32", "fwd_bwd_gflop_est"])
    large = pd.read_csv(EV / "step_large.csv").set_index("input")
    numbers["large"] = {i: dict(atoms=int(large.loc[i, "atoms"]), step_ms=float(large.loc[i, "step_graph_ms"]),
                                best_baseline_ms=float(best_any[i]), ratio=float(best_any[i] / large.loc[i, "step_graph_ms"]))
                        for i in large.index}
    (HERE / "numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print(json.dumps(numbers, indent=1)[:3000])


if __name__ == "__main__":
    main()
