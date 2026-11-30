"""Select an answer-blind evidence panel from RoG-WebQSP's supplied Freebase subgraphs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

REV = "c0632533135a06f8c5d536b420deec5fcb5c58f3"
MODEL_REVISIONS = {
    "BAAI/bge-base-en-v1.5": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
}


def snapshot(name):
    if Path(name).is_dir():
        return Path(name).resolve()
    return Path(
        snapshot_download(
            name,
            revision=MODEL_REVISIONS.get(name),
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
        )
    )


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def embed(texts, model, tokenizer):
    outputs = []
    for start in range(0, len(texts), 64):
        batch = tokenizer(
            texts[start : start + 64],
            padding=True,
            truncation=True,
            max_length=96,
            return_tensors="pt",
        )
        with torch.inference_mode():
            vectors = model(**batch).last_hidden_state[:, 0].float()
            outputs.append(torch.nn.functional.normalize(vectors).numpy())
    return np.concatenate(outputs)


def retrieve(graph, entities, scores, maximum):
    triples = sorted(set(tuple(t) for t in graph))
    anchors = set(entities)
    neighbours = {}
    for h, r, t in triples:
        if h in anchors or t in anchors:
            for v in (h, t):
                neighbours[v] = max(neighbours.get(v, -1.0), scores[r])

    def priority(tr):
        h, r, t = tr
        if h in anchors or t in anchors:
            return scores[r] + 0.14
        via = max(neighbours.get(h, -1.0), neighbours.get(t, -1.0))
        return 0.70 * scores[r] + 0.30 * via if via >= 0 else scores[r] - 0.32

    return sorted(triples, key=lambda tr: (-priority(tr), tr))[:maximum]


def prepare(args):
    if args.download:
        if args.data.name != "data":
            raise ValueError("--download expects --data <work directory>/data")
        snapshot_download(
            "rmanluo/RoG-webqsp",
            repo_type="dataset",
            revision=REV,
            allow_patterns=[f"data/{args.split}-*.parquet"],
            local_dir=args.data.parent,
        )
    files = sorted(args.data.glob(args.split + "-*.parquet"))
    rows = []
    for path in files:
        ids = pq.read_table(path, columns=["id"]).column("id").to_pylist()
        rows.extend((key(f"GeoT.KGQA.v1:{i}"), path, j) for j, i in enumerate(ids))
    selected = sorted(rows)[: args.n]
    keep = defaultdict(set)
    for _, p, j in selected:
        keep[p].add(j)
    items = []
    for p, indices in keep.items():
        offset = 0
        for batch in pq.ParquetFile(p).iter_batches(batch_size=16):
            picked = [
                j - offset for j in sorted(indices) if offset <= j < offset + len(batch)
            ]
            if picked:
                items.extend(batch.take(picked).to_pylist())
            offset += len(batch)
    items.sort(key=lambda x: key("GeoT.KGQA.v1:" + x["id"]))
    if len(items) != args.n:
        raise ValueError("sample size mismatch")
    encoder = snapshot("BAAI/bge-base-en-v1.5")
    tok = AutoTokenizer.from_pretrained(encoder)
    model = AutoModel.from_pretrained(encoder).eval()
    rels = sorted({t[1] for item in items for t in item["graph"]})
    labels = [" ".join(dict.fromkeys(re.split(r"[._]+", r))) for r in rels]
    rv = embed(labels, model, tok)
    qv = embed(
        [
            "Represent this sentence for searching relevant passages: " + x["question"]
            for x in items
        ],
        model,
        tok,
    )
    records = []
    for row, sim in zip(items, qv @ rv.T):
        triples = retrieve(
            row["graph"], row["q_entity"], dict(zip(rels, sim)), args.facts
        )
        records.append(
            dict(
                id=row["id"],
                question=row["question"],
                topics=row["q_entity"],
                facts=triples,
                answers=row["answer"],
                n_source=len(row["graph"]),
            )
        )
    spec = dict(
        dataset="rmanluo/RoG-webqsp",
        revision=REV,
        split=args.split,
        sample=args.n,
        encoder=encoder.name,
        max_facts=args.facts,
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        records=records,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec, ensure_ascii=False) + "\n")
    print(f"{len(items)} questions and {len(rels)} relation names", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument(
        "--download",
        action="store_true",
        help="Fetch the pinned split into <work directory>/data",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["test", "validation"], required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--facts", type=int, default=160)
    prepare(p.parse_args())
