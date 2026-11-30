"""Evaluate frozen source policies and group-held-out portfolios on graph timing panels."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geot.harness.metrics import best_static, ratios, summarize_ratios
from geot.harness.runner import to_matrix
from geot.portfolio import greedy_cover
from geot.portfolio.dispatch import fit_regret_tree

FEATURES = ["n_rows", "n_cols", "nnz", "feat_dim", "deg_mean", "deg_cv",
            "deg_max_over_mean", "empty_row_frac"]


def panel(table, features=FEATURES):
    """Require complete blocks and fail a candidate that failed any timed round."""
    meta_cols = ["input_id", "source", "split", "unit", *features]
    meta = table[meta_cols].drop_duplicates().set_index("input_id").sort_index()
    if not meta.index.is_unique:
        raise ValueError("input metadata changed across rounds")
    matrices = []
    names = sorted(table.variant.unique())
    for num, block in table.groupby("round", sort=True):
        if len(block) != len(meta)*len(names):
            raise ValueError(f"incomplete timing round {num}")
        t, ids, cols = to_matrix(block)
        if set(meta.index) != set(ids) or cols != names:
            raise ValueError("unaligned benchmark panels")
        matrices.append(t[pd.Index(ids).get_indexer(meta.index)])
    rounds = np.stack(matrices)
    t = np.median(rounds, axis=0)
    t[~np.isfinite(rounds).all(axis=0)] = np.inf
    if not np.isfinite(t.min(axis=1)).all():
        raise ValueError("oracle undefined for one or more inputs")
    return meta, t, names, rounds


def split_indices(meta):
    idx = np.arange(len(meta))
    yield "products_transfer", idx[meta.split == "fit"], idx[meta.split != "fit"]
    for domain in sorted(meta.source.unique()):
        yield "holdout_" + domain, idx[meta.source != domain], idx[meta.source == domain]
    # Every feature width and both cutoffs for a molecule stay on one side.
    # Cyclic assignment within each domain preserves domain representation.
    rng = np.random.default_rng(6101)
    folds = np.empty(len(meta), dtype=int)
    for s in sorted(meta.source.unique()):
        sel = meta.source == s
        units = rng.permutation(sorted(meta.loc[sel, "unit"].unique()))
        if len(units) < 3:
            raise ValueError("mixed-domain comparison requires at least three units per domain")
        assignment = {v: i % 3 for i, v in enumerate(units)}
        folds[sel] = meta.loc[sel, "unit"].map(assignment)
    for f in range(3):
        yield f"mixed_fold_{f}", idx[folds != f], idx[folds == f]


def score_fold(meta, t, names, train, test, budget, fold, rounds):
    x = meta[FEATURES].to_numpy()
    tx, vx = x[train], x[test]
    tt, vt = t[train], t[test]
    oracle = vt.min(axis=1)
    static, _ = best_static(tt)
    cover = greedy_cover(tt, k_max=16, extend_to_budget=True)
    subset = [s.added for s in cover[:budget]]
    labels = np.array(subset)[tt[:, subset].argmin(axis=1)]
    # Greedy threshold coverage may leave some train inputs with no executable
    # candidate. Include the train-selected fallback in that case.
    if not np.isfinite(tt[:, subset].min(axis=1)).all():
        if static not in subset:
            subset[-1] = static
        labels = np.array(subset)[tt[:, subset].argmin(axis=1)]
    if not np.isfinite(tt[:, subset].min(axis=1)).all():
        raise ValueError("portfolio has no executable kernel for some training input")
    tree = fit_regret_tree(tx, tt, subset)
    learned = np.array([tree.choose(row) for row in vx])
    outside = ((vx < tx.min(axis=0)) | (vx > tx.max(axis=0))).any(axis=1)
    policies = {
        "train_static": np.full(len(test), static),
        "regret_tree": learned,
        "range_fallback_tree": np.where(outside, static, learned),
        "portfolio_oracle": np.array(subset)[vt[:, subset].argmin(axis=1)],
        "geot_v1": np.full(len(test), names.index("geot_cuda_coo")),
        "cusparse": np.full(len(test), names.index("cusparse_csr")),
    }
    train_z = np.log1p(tx)
    scaler = StandardScaler().fit(train_z)
    z, zt = scaler.transform(train_z), scaler.transform(np.log1p(vx))
    classifiers = {"winner_tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=2, random_state=0),
                   "knn3": KNeighborsClassifier(n_neighbors=min(3, len(train))),
                   "mlp16": MLPClassifier(hidden_layer_sizes=(16,), solver="lbfgs", alpha=1.,
                                          max_iter=2500, random_state=0)}
    for key, clf in classifiers.items():
        policies[key] = clf.fit(z, labels).predict(zt) if len(np.unique(labels)) > 1 else np.repeat(labels[0], len(test))
    detail = []
    for k, choices in policies.items():
        picked = vt[np.arange(len(test)), choices]
        fr = meta.iloc[test][["source", "unit", "split"]].copy()
        fr["policy"], fr["fold"] = k, fold
        fr["chosen"] = np.array(names)[choices]
        fr["oracle_ms"], fr["policy_ms"] = oracle, picked
        fr["ratio"] = ratios(picked, oracle)
        fr["outside_fit_range"] = outside
        detail.append(fr.reset_index())
    curve = []
    for i in range(len(cover)):
        restricted = vt[:, [s.added for s in cover[:i + 1]]].min(axis=1)
        for source in meta.iloc[test].source.unique():
            mask = (meta.iloc[test].source == source).to_numpy()
            curve.append(dict(fold=fold, k=i+1, added=names[cover[i].added], source=source,
                              **summarize_ratios(ratios(restricted[mask], oracle[mask]))))
    # Cross-round selection diagnostic on test inputs. This intentionally uses
    # held-out timings as an empirical noise diagnostic, never as a policy.
    repeat = []
    if len(rounds) > 1:
        for i, val in enumerate(rounds):
            rest = np.delete(rounds, i, axis=0)
            choose_times = np.median(rest[:, test], axis=0)
            choose_times[~np.isfinite(rest[:, test]).all(axis=0)] = np.inf
            w = choose_times.argmin(axis=1)
            ratio = ratios(val[test, w], val[test].min(axis=1))
            for domain in sorted(meta.iloc[test].source.unique()):
                mask = (meta.iloc[test].source == domain).to_numpy()
                repeat.append(dict(fold=fold, heldout_round=i, source=domain,
                                   **summarize_ratios(ratio[mask])))
    record = dict(fold=fold, fit_ids=list(meta.index[train]), test_ids=list(meta.index[test]),
                  candidates=names, portfolio=[names[j] for j in subset],
                  features=FEATURES, cpp_tree=tree.cpp(), fallback=names[static],
                  lower=tx.min(axis=0).tolist(), upper=tx.max(axis=0).tolist())
    return pd.concat(detail), curve, repeat, record


def analyze(table, out, budget):
    meta, t, names, rounds = panel(table)
    out.mkdir(parents=True, exist_ok=True)
    rows, curves, repeats, policies = [], [], [], []
    for fold, train, test in split_indices(meta):
        detail, curve, repeat, policy = score_fold(meta, t, names, train, test, budget, fold, rounds)
        rows.append(detail)
        curves.extend(curve)
        repeats.extend(repeat)
        policies.append(policy)
    detail = pd.concat(rows, ignore_index=True)
    detail.to_csv(out / "per_input.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "coverage.csv", index=False)
    pd.DataFrame(repeats).to_csv(out / "repeat_oracle.csv", index=False)
    (out / "policies.json").write_text(json.dumps(policies, indent=2) + "\n")
    detail.loc[detail.fold.str.startswith("mixed_"), "fold"] = "mixed_cv"
    stats = [dict(fold=f, source=s, policy=p, **summarize_ratios(d.ratio.to_numpy()))
             for (f, s, p), d in detail.groupby(["fold", "source", "policy"])]
    pd.DataFrame(stats).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", type=int, default=4)
    args = p.parse_args()
    analyze(pd.read_csv(args.table), args.out, args.budget)
