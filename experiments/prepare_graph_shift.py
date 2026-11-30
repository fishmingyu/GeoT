"""Build the source-fit, source-test and shifted graph panels from pinned public data."""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geot.traces.measured_graphs import foreign_key_graph, molecular_batch, product_blocks

RMD17 = "https://raw.githubusercontent.com/andersx/rmd17-npz/4f6bb0a186822c90d47cd98b7a27991fe0b3173b/rmd17-npz"
RELBENCH = "https://huggingface.co/datasets/stanford-star/relbench-v1/resolve/21d7284df2a9621c71f21bc4a1a30b7e8effb8dd/rel-f1/db"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(out, ogb_root, seed):
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "sources"
    cache.mkdir(exist_ok=True)
    sources, graphs = {}, []

    def fetch(url):
        path = cache / url.rsplit("/", 1)[-1]
        if not path.exists():
            temp = path.with_suffix(".partial")
            urllib.request.urlretrieve(url, temp)
            temp.replace(path)
        sources[path.name] = {"url": url, "sha256": digest(path)}
        return path

    def save(g, split, unit, **detail):
        path = out / (g.name + ".npz")
        np.savez_compressed(path, rowptr=g.rowptr, col=g.col, n_cols=g.n_cols)
        graphs.append(dict(name=g.name, family=g.family, path=path.name, split=split,
                           unit=unit, n_rows=g.n_rows, n_cols=g.n_cols, nnz=g.nnz,
                           sha256=digest(path), **detail))

    sizes = [512, 2048, 8192] * 4
    raw = ogb_root / "ogbn_products/raw"
    sources["products"] = {"url": "https://ogb.stanford.edu/docs/nodeprop/#ogbn-products",
                           "raw_edge_sha256": digest(raw / "edge.csv.gz")}
    for i, (g, rows) in enumerate(product_blocks(raw, sizes, seed)):
        save(g, "fit" if i < len(sizes)//2 else "source_test", g.name,
             dest_ids_sha256=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest())

    for molecule in ("aspirin", "azobenzene", "ethanol", "naphthalene"):
        with np.load(fetch(f"{RMD17}/rmd17_{molecule}_train_01.npz")) as data:
            xyz = data["coords"]
        for start, frames in ((0, 32), (32, 256)):
            for cutoff in (5, 6):
                name = f"rmd17_{molecule}_{start}_{frames}_r{cutoff}"
                g = molecular_batch(name, xyz[start:start + frames], cutoff)
                save(g, "target_test", molecule, first_frame=start, n_frames=frames, cutoff=cutoff)

    # Aggregate child records onto their referenced driver/race/constructor.
    for child in ("results", "qualifying", "standings"):
        data = pd.read_parquet(fetch(f"{RELBENCH}/{child}.parquet"))
        for parent, key in (("drivers", "driverId"), ("races", "raceId"),
                            ("constructors", "constructorId")):
            if key in data:
                keys = pd.read_parquet(fetch(f"{RELBENCH}/{parent}.parquet"), columns=[key])
                g = foreign_key_graph(f"f1_{child}_to_{parent}", keys[key], data[key])
                save(g, "target_test", child, foreign_key=key)

    manifest = {"seed": seed, "sources": sources, "graphs": graphs}
    temp = out / "manifest.tmp"
    temp.write_text(json.dumps(manifest, indent=2) + "\n")
    temp.replace(out / "manifest.json")
    print(f"Wrote {len(graphs)} graphs to {out}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/traces/graph_shift"))
    p.add_argument("--ogb-root", type=Path, default=Path("data/ogb"))
    p.add_argument("--seed", type=int, default=2027)
    args = p.parse_args()
    prepare(args.out, args.ogb_root, args.seed)
