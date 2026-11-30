"""Evaluate the larger-model sensitivity with frozen source selection and co-timed reference policies."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from continue_source import wait_for
from collect_search_evidence import collect
from exclusive_process import run_exclusive
from freeze_spmm import sha


def run(a):
    search = wait_for(a.search / "frozen.json")
    public = wait_for(a.public / "result.json")
    if public["success"]:
        raise ValueError("accepted public candidate requires a separate S4 verification")
    kernel = Path(search["winner"]) / "kernel.py"
    if search["sha256"] != {"kernel.py":sha(kernel)}:
        raise ValueError("source-selected artifact changed")
    a.bundle.mkdir(parents=True, exist_ok=True)
    manifest = a.bundle / "frozen.json"
    entry = dict(name="ddot_30b",path="ddot_30b.py",sha256=sha(kernel),source_us=search["source_us"],
                 outcome="generated" if sha(kernel) != sha(a.seed) else "retained seed")
    document = dict(task_digest=search["task_digest"],candidates=[entry],
                    public_result="no native acceptance; common seed fallback",public_sha256=sha(a.public/"result.json"))
    if manifest.exists() and json.loads(manifest.read_text()) != document:
        raise ValueError("recorded sensitivity study already uses another frozen candidate")
    (a.bundle / entry["path"]).write_bytes(kernel.read_bytes())
    manifest.write_text(json.dumps(document,indent=2)+"\n")
    collect(a.search,a.public,a.tasks,"products_spmm",a.bundle/"source_audit.json.gz")
    a.out.mkdir(parents=True,exist_ok=True)
    # Re-measure both known-library and source-trained anchors from the primary
    # study in each round. Every arm runs in a fresh process.
    primary = json.loads(a.primary.read_text())
    anchored = [*primary["candidates"][:2], entry]
    for e in primary["candidates"][:2]:
        (a.bundle/e["path"]).write_bytes((a.primary.parent/e["path"]).read_bytes())
    anchor_manifest = a.bundle / "with_anchors.json"
    anchor_manifest.write_text(json.dumps(dict(candidates=anchored),indent=2)+"\n")
    import numpy as np
    paths = []
    for r in range(3):
        names=np.random.default_rng([86402,r]).permutation(["shared_seed","ddot_spmm","ddot_30b","tr_seg_pr_c32_f32"])
        for name in names:
            folder=a.out/f"round_{r}"/name
            if not (folder/"table.csv").exists():
                command=[sys.executable,str(HERE.parent/"bench_graph_shift.py"),"--manifest",str(a.graphs),
                         "--frozen",str(anchor_manifest),"--only",name,"--rounds","1","--first-round",str(r),
                         "--out",str(folder)]
                run_exclusive(command,a.lock,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"))
            paths.append(folder/"table.csv")
    table=pd.concat([pd.read_csv(path,keep_default_na=False) for path in paths],ignore_index=True)
    if table.groupby(["round","input_id"]).tensor_seed.nunique().ne(1).any() or len(table)!=2160:
        raise ValueError("larger-model panel is incomplete")
    table.to_csv(a.out/"table.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("search","public","tasks","seed","graphs","primary","bundle","out","lock"):
        p.add_argument("--"+k,type=Path,required=True)
    run(p.parse_args())
