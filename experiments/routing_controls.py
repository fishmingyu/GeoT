"""Contrast two token groupings at fixed shape using router decisions on the same documents.

Each group uses distinct documents. The anchor document contributes its first selected
token to both panels. Contiguous adds more tokens from that document, interleaved adds
one token from each other document. Both are teacher-forced trace projections.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def batches(offsets, tokens, seed):
    if tokens < 1 or offsets[0] != 0 or (np.diff(offsets) <= 0).any():
        raise ValueError("expected nonempty documents and a positive batch size")
    eligible = np.flatnonzero(np.diff(offsets) >= tokens)
    rng = np.random.default_rng(seed)
    order = rng.permutation(eligible)
    for index in range(0, len(order) - tokens + 1, tokens):
        docs = order[index:index + tokens]
        positions = rng.integers(offsets[docs], offsets[docs + 1])
        first = rng.integers(offsets[docs[0]], offsets[docs[0]+1]-tokens+1)
        positions[0] = first
        yield index // tokens, docs, np.arange(first, first + tokens), positions


def characterize(paths, out, tokens, seed):
    out.mkdir(parents=True, exist_ok=True)
    provenance, rows = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            offsets = z["doc_offsets"]
            e, k = meta["num_experts"], meta["top_k"]
            groups = list(batches(offsets, tokens, seed))
            if not groups:
                raise ValueError(f"{path}: too few eligible documents")
            layers = sorted(int(v[6:]) for v in z.files if v.startswith("layer_"))
            provenance.append(dict(domain=meta["domain"], dataset=meta["dataset"],
                                   model=meta.get("model_id"), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   tokens=int(offsets[-1]), n_docs=len(offsets)-1, n_layers=len(layers),
                                   eligible_docs=int((np.diff(offsets) >= tokens).sum()), groups=len(groups),
                                   experts=e, top_k=k))
            for layer in layers:
                ids = z[f"layer_{layer}"]
                if ids.shape != (offsets[-1], k) or ids.min() < 0 or ids.max() >= e:
                    raise ValueError(f"invalid layer {layer} routing in {path}")
                for g, docs, contiguous, interleaved in groups:
                    for mode, idx in (("contiguous", contiguous), ("interleaved", interleaved)):
                        counts = np.bincount(ids[idx].ravel(), minlength=e)
                        mean = tokens*k/e
                        rows.append(dict(domain=meta["domain"], group=g, layer=layer, mode=mode,
                                         active=int((counts > 0).sum()), cv=counts.std()/mean,
                                         max_over_mean=counts.max()/mean))
    df = pd.DataFrame(rows)
    if len(set(x["domain"] for x in provenance)) != len(paths):
        raise ValueError("duplicate trace domains")
    df.to_csv(out / "routing_by_group.csv.gz", index=False,
              compression={"method":"gzip", "mtime":0})
    doc = dict(tokens_per_call=tokens, seed=seed, traces=provenance)
    (out / "routing_protocol.json").write_text(json.dumps(doc, indent=2) + "\n")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--seed", type=int, default=731)
    args = p.parse_args()
    df = characterize(args.traces, args.out, args.tokens, args.seed)
    print(df.groupby(["domain", "mode"])[["active", "cv", "max_over_mean"]].mean().round(2))
