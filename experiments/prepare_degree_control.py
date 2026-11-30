"""Vary only row boundaries of held-out measured OGB blocks at fixed dimensions and edge stream."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def row_pointers(ptr, rng):
    degrees = np.diff(ptr)
    if len(degrees) == 0:
        raise ValueError("at least one row is required")
    mean, remainder = divmod(int(ptr[-1]), len(degrees))
    balanced = np.full(len(degrees), mean, dtype=ptr.dtype)
    balanced[:remainder] += 1
    for name, degree in [("observed", degrees), ("permuted", rng.permutation(degrees)),
                         ("balanced", balanced)]:
        yield name, np.concatenate((np.zeros(1, dtype=ptr.dtype), degree.cumsum(dtype=ptr.dtype)))


def make(manifest, out):
    source = json.loads(manifest.read_text())
    out.mkdir(parents=True, exist_ok=False)
    panel = []
    for i, entry in enumerate(source["graphs"]):
        if entry["family"] != "ogbn-products" or entry["split"] == "fit":
            continue
        file = manifest.parent / entry["path"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("unexpected input graph")
        with np.load(file) as z:
            rng = np.random.default_rng([53071, i])
            for name, ptr in row_pointers(z["rowptr"], rng):
                ident = entry["name"] + "_" + name
                dest = out / (ident + ".npz")
                np.savez_compressed(dest, rowptr=ptr, col=z["col"], n_cols=z["n_cols"])
                panel.append(dict(name=ident, family=entry["family"], split=entry["split"],
                                  unit=entry["unit"], path=dest.name, treatment=name, tensor_group=i,
                                  parent_sha256=entry["sha256"], sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    if not panel:
        raise ValueError("no held-out source inputs")
    (out/"manifest.json").write_text(json.dumps(dict(graphs=panel, seed=53071,
            source_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()),indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/traces/graph_shift/manifest.json"))
    p.add_argument("--out", type=Path, required=True)
    args=p.parse_args()
    make(args.manifest,args.out)
