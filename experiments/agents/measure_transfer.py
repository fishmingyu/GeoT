"""Measure each frozen candidate in its own GPU process, in randomized round blocks."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exclusive_process import run_exclusive


def run(args):
    prior = json.loads(args.library.read_text())
    frozen = json.loads(args.frozen.read_text())
    names = prior["candidates"] + [c["name"] for c in frozen["candidates"]]
    if len(set(names)) != len(names):
        raise ValueError("candidate IDs must be unique")
    args.out.mkdir(parents=True, exist_ok=True)
    tables = []
    proc = Path(__file__).resolve().parents[1] / "bench_graph_shift.py"
    protocol = dict(library=prior["candidates"], frozen_sha256=hashlib.sha256(args.frozen.read_bytes()).hexdigest(),
                    manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    seed=prior["seed"], rounds=args.rounds, order_seed=43581, single_process_per_candidate=True)
    path = args.out / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("refusing to mix different evaluation protocols")
    path.write_text(json.dumps(protocol,indent=2)+"\n")
    for r in range(args.rounds):
        order = np.random.default_rng([protocol["order_seed"],r]).permutation(names)
        for name in order:
            folder = args.out / f"round_{r}" / name
            if not (folder/"table.csv").exists():
                cmd = [sys.executable,str(proc),"--manifest",str(args.manifest),"--frozen",str(args.frozen),
                       "--only",name,"--rounds","1","--first-round",str(r),"--out",str(folder),
                       "--seed",str(prior["seed"]),"--reps",str(prior["reps"]),"--warmup",str(prior["warmup"]),
                       "--feat",*map(str,prior["widths"])]
                # All trusted and generated variants receive a fresh interpreter and device context.
                env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
                run_exclusive(cmd,args.lock,env=env)
            tables.append(folder/"table.csv")
    table = pd.concat([pd.read_csv(p,keep_default_na=False) for p in tables],ignore_index=True)
    keys = ["round","input_id","variant"]
    if table.duplicated(keys).any() or table.groupby(["input_id","variant"]).size().ne(args.rounds).any():
        raise ValueError("incomplete candidate panel")
    if table.groupby(["input_id","round"]).tensor_seed.nunique().ne(1).any():
        raise ValueError("tensor draws differ across candidates")
    table.to_csv(args.out/"table.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=Path("data/traces/graph_shift/manifest.json"))
    p.add_argument("--library",type=Path,default=Path("paper/evidence/graph_protocol.json"))
    p.add_argument("--frozen",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--lock",type=Path,required=True,help="GPU lease shared with generation and other experiments")
    run(p.parse_args())
