"""Report paired single-answer accuracy, uncertainty, evidence coverage and token/tile density."""
import argparse
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(c for c in text if not unicodedata.category(c).startswith("P"))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def score(pred, answers):
    gold = {normalize(a) for a in answers} - {""}
    return bool(gold and normalize(pred) in gold)


def mentions_answer(pred, answers):
    words = " " + normalize(pred) + " "
    gold = {normalize(a) for a in answers} - {""}
    return any(" " + answer + " " in words for answer in gold)


def paired(delta, seed=12917):
    rng = np.random.default_rng(seed)
    means = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(1)
    return np.round(100 * np.quantile(means, [0.025, 0.975]), 2).tolist()


def analyze(folder, out):
    config = json.loads((folder / "protocol.json").read_text())
    arms = config["arms"]
    rows = []
    for f in folder.glob("*.json"):
        d = json.loads(f.read_text())
        if "arm" not in d:
            continue
        rows.append(
            dict(
                id=d["id"],
                arm=d["arm"],
                hit=score(d["text"], d["gold"]),
                mentions_gold=mentions_answer(d["text"], d["gold"]),
                prediction=d["text"],
                gold=json.dumps(d["gold"], ensure_ascii=False),
                question=d["question"],
                hit_cap=d["hit_cap"],
                covered=any(score(e, d["gold"]) for e in d["evidence_entities"]),
                length=d["length"],
                facts=d["facts"],
                logical_pairs=d["logical_pairs"],
                causal_pairs=d["causal_pairs"],
                active_tiles=d["active_tiles"],
                causal_tiles=d["causal_tiles"],
                ids_sha256=d["ids_sha256"],
            )
        )
    df = pd.DataFrame(rows)
    counts = df.pivot(index="id", columns="arm", values="hit")
    if (
        len(counts) != config["n"]
        or set(counts) != set(arms)
        or counts.isna().any().any()
    ):
        raise ValueError("incomplete paired panel")
    evidence = df[df.arm != "closed_book"]
    if not evidence.groupby("id").ids_sha256.nunique().eq(1).all():
        raise ValueError("unequal context")
    if (
        "rewired" in arms
        and not df[df.arm.isin(["incidence", "rewired"])]
        .groupby("id")
        .logical_pairs.nunique()
        .eq(1)
        .all()
    ):
        raise ValueError("density mismatch")
    df["logical_density"] = df.logical_pairs / df.causal_pairs
    df["tile_density"] = df.active_tiles / df.causal_tiles
    summary = {}
    for arm, g in df.groupby("arm"):
        summary[arm] = dict(
            hits=int(g.hit.sum()),
            n=len(g),
            accuracy=round(100 * g.hit.mean(), 2),
            mentions_gold=int(g.mentions_gold.sum()),
            median_density=round(100 * g.logical_density.median(), 3),
            weighted_density=round(
                100 * g.logical_pairs.sum() / g.causal_pairs.sum(), 3
            ),
            median_tiles=round(100 * g.tile_density.median(), 3),
            density_p10_p90=np.round(
                100 * g.logical_density.quantile([0.1, 0.9]), 3
            ).tolist(),
            median_tokens=g.length.median(),
            median_facts=g.facts.median(),
            hit_cap=int(g.hit_cap.sum()),
        )
    contrasts = {}
    comparisons = [(a, "dense") for a in arms if a != "dense"]
    if "rewired" in arms:
        comparisons.append(("incidence", "rewired"))
    for a, b in comparisons:
        d = counts[a].astype(int).to_numpy() - counts[b].astype(int).to_numpy()
        contrasts[f"{a}-{b}"] = dict(
            difference_pp=round(100 * d.mean(), 2),
            interval=paired(d),
            gains=int((d > 0).sum()),
            losses=int((d < 0).sum()),
        )
    dense = df[df.arm == "dense"].set_index("id").loc[counts.index]
    probes = {"answer_present": dense.covered}
    if "closed_book" in arms:
        probes["dense_hit_closed_book_miss"] = counts.dense & ~counts.closed_book
    subgroups = {}
    for name, selected in probes.items():
        subgroups[name] = dict(
            n=int(selected.sum()),
            hits={a: int(counts.loc[selected, a].sum()) for a in arms},
        )
    out.mkdir(exist_ok=True, parents=True)
    df.sort_values(["id", "arm"]).to_csv(
        out / "predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    result = dict(summary=summary, contrasts=contrasts, subgroups=subgroups)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    analyze(a.folder, a.out)
