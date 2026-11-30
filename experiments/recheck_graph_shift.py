"""Recheck the OGB -> molecular / relational SpMM transfer gaps with the full variant set.

The transfer study on branch codex-transfer-study (paper/) measures the gap
of a static policy chosen on six ogbn-products fit blocks, relative to the
per-input oracle over its 28 declared candidates, on source-test blocks and
on molecular (rMD17) and relational (RelBench rel-f1) targets. That candidate
set predates the degree-sorted row-block kernels. This script times all
current SpMM variants once on the same 36 graphs x 5 widths and reports, for
the 28 declared candidates and for the full set, the fit-selected static
policy and its gap per split and target domain.

    python experiments/recheck_graph_shift.py --graphs <dir with manifest.json and the .npz graphs> \
        --protocol paper/evidence/graph_protocol.json --out results/recheck_graph_shift
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geot.harness.exclusive import gpu_lease  # noqa: E402
from geot.harness.metrics import _clean, best_static, ratios, summarize_ratios  # noqa: E402
from geot.harness.runner import run_workload, to_matrix  # noqa: E402
from geot.traces.graphs import Graph  # noqa: E402
from geot.workloads.spmm import SpMMWorkload, records  # noqa: E402


def load_panel(root: Path):
    manifest = json.loads((root / "manifest.json").read_text())
    graphs, split = [], {}
    for e in manifest["graphs"]:
        z = np.load(root / e["path"])
        domain = "molecular" if e["name"].startswith("rmd17") else "relational" if e["name"].startswith("f1_") else "ogb"
        graphs.append(Graph(e["name"], domain, z["rowptr"].astype(np.int64), z["col"].astype(np.int64), int(z["n_cols"])))
        split[e["name"]] = e["split"] if domain == "ogb" else domain
    return graphs, split


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graphs", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True, help="graph_protocol.json with the declared candidates")
    p.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu-lock", default="results/gpu.lock")
    args = p.parse_args(argv)
    graphs, split = load_panel(args.graphs)
    declared = json.loads(args.protocol.read_text())["candidates"]
    args.out.mkdir(parents=True, exist_ok=True)
    with gpu_lease(args.gpu_lock or None):
        df = run_workload(SpMMWorkload(), records(graphs, tuple(args.widths)), reps=args.reps, exclusive_wait_s=900)
    df.to_csv(args.out / "table.csv", index=False)

    T, ids, names = to_matrix(df)
    T = _clean(T)
    graph_of = {r: r.rsplit("_F", 1)[0] for r in ids}
    part = np.array([split[graph_of[r]] for r in ids])
    sets = {"declared_28": [names.index(n) for n in declared if n in names], "all": list(range(len(names)))}
    missing = [n for n in declared if n not in names]
    report = {"n_inputs": len(ids), "declared_missing": missing, "sets": {}}
    full_oracle = T.min(1)
    for key, cols in sets.items():
        sub = T[:, cols]
        fit = part == "fit"
        j, _ = best_static(sub[fit])
        choice = names[cols[j]]
        rows = {}
        for d in ("fit", "source_test", "molecular", "relational"):
            m = part == d
            own = summarize_ratios(ratios(sub[m, j], sub[m].min(1)))
            vs_full = summarize_ratios(ratios(sub[m, j], full_oracle[m]))
            rows[d] = {"n": int(m.sum()), "gap_vs_own_oracle": own["gap"], "p90": own["p90_ratio"],
                       "gap_vs_full_oracle": vs_full["gap"]}
        report["sets"][key] = {"n_candidates": len(cols), "fit_selected": choice, "by_split": rows}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    for key, s in report["sets"].items():
        print(f"{key} ({s['n_candidates']} candidates), fit-selected {s['fit_selected']}:")
        for d, r in s["by_split"].items():
            print(f"   {d:12s} n={r['n']:3d} gap vs own oracle {r['gap_vs_own_oracle']:.3f} (p90 {r['p90']:.2f}), "
                  f"vs full oracle {r['gap_vs_full_oracle']:.3f}")


if __name__ == "__main__":
    main()
