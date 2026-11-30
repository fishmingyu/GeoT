"""Measure a frozen 30B serving proposal alongside the common seed and an adaptive library anchor."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from collect_search_evidence import collect
from continue_source import digest,wait_for
from compare_device_code import compare
from exclusive_process import run_exclusive


def run(a):
    selection=wait_for(a.search/"frozen.json")
    seed_score=wait_for(a.seed_score)
    source=Path(selection["winner"]).resolve()
    if digest(source)!=selection["sha256"] or selection["task_digest"]!=seed_score["task_digest"]:
        raise ValueError("source artifact or fit panel changed")
    a.bundle.mkdir(parents=True,exist_ok=True)
    choices=[]
    for name,folder in [("shared_seed",a.seed),("ddot_30b",source)]:
        target=a.bundle/name
        target.mkdir(exist_ok=True)
        for f in folder.glob("*.py"):
            shutil.copyfile(f,target/f.name)
        choices.append(dict(name=name,path=name,sha256=digest(target),
                            outcome="seed" if name=="shared_seed" else "source-selected 30B"))
    manifest=a.bundle/"frozen.json"
    record=dict(task=a.task,task_digest=selection["task_digest"],candidates=choices)
    if manifest.exists() and json.loads(manifest.read_text())!=record:
        raise ValueError("refusing to change frozen source selection")
    manifest.write_text(json.dumps(record,indent=2)+"\n")
    collect(a.search,None,a.tasks,a.task,a.bundle/"source_audit.json.gz",a.seed_score)
    score=Path(selection["source_score"]).parent
    identity=compare(a.seed_score.parent,score,a.seed,source)
    (a.bundle/"execution_identity.json").write_text(json.dumps({"ddot_30b":identity},indent=2)+"\n")
    a.out.mkdir(parents=True,exist_ok=True)
    anchor="vllm_fused_experts_h100sxm_table" if a.task=="chat_moe" else "flashinfer_tc"
    arms=["shared_seed","ddot_30b",anchor]
    paths=[]
    for r in range(3):
        for arm in np.random.default_rng([68355,r]).permutation(arms):
            folder=a.out/f"round_{r}"/arm
            cmd=[sys.executable,str(a.driver),"--frozen",str(manifest),"--panel",str(a.panel),
                 "--out",str(a.out),"--only",arm,"--r",str(r),"--lock",str(a.lock)]
            run_exclusive(cmd,a.lock,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"))
            paths.extend(sorted(folder.glob("*.csv")))
    table=pd.concat([pd.read_csv(path,keep_default_na=False) for path in paths],ignore_index=True)
    expected_n=108 if a.task=="chat_moe" else 36
    if table.input_id.nunique()!=expected_n or len(table)!=expected_n*3*len(arms) or table.duplicated(["input_id","round","variant"]).any():
        raise ValueError("incomplete larger-model serving panel")
    table.to_csv(a.out/"table.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("search","seed","seed-score","tasks","panel","driver","bundle","out","lock"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--task",choices=["chat_moe","chat_decode"],required=True)
    run(p.parse_args())
