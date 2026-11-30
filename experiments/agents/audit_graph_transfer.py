"""Audit frozen SpMM on changed values at identical storage addresses and strict elementwise tolerances."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"experiments")]
from agents.frozen_spmm import FrozenSpMM
from bench_graph_shift import fingerprint
from exclusive_process import run_exclusive
from geot.traces.graphs import Graph
from geot.workloads.spmm import SpMMRecord


def audit(a):
    frozen=json.loads(a.frozen.read_text())
    a.out.mkdir(parents=True,exist_ok=True)
    if not a.only:
        # Identical fallback source receives the representative's audit.
        seen=set()
        for entry in frozen["candidates"]:
            if entry["sha256"] not in seen:
                run_exclusive([sys.executable,__file__,"--frozen",str(a.frozen),"--panel",str(a.panel),
                               "--out",str(a.out),"--lock",str(a.lock),"--only",entry["name"]],a.lock)
            seen.add(entry["sha256"])
        return
    w=FrozenSpMM(a.frozen,a.only)
    variant=next(v for v in w.variants() if v.name==a.only)
    counter=0
    rows=[]
    for info in json.loads(a.panel.read_text())["graphs"]:
        path=a.panel.parent/info["path"]
        if fingerprint(path)!=info["sha256"]:
            raise ValueError("graph digest mismatch")
        with np.load(path) as z:
            graph=Graph(info["name"],info["family"],z["rowptr"],z["col"],int(z["n_cols"]))
        for feat in (32,64,128,256,512):
            rec=SpMMRecord(graph,feat)
            inp=w.materialize(rec,torch.device("cuda"),seed=6312+counter)
            gen=torch.Generator(device="cuda").manual_seed(3091+counter)
            check=variant.build(inp)
            for trial in range(2):
                # Keep all pointers fixed, change both signs and magnitudes.
                inp.x.normal_(generator=gen)
                inp.val.uniform_(-1,1,generator=gen)
                tensors=(inp.rowptr,inp.row,inp.col,inp.val,inp.x)
                before=[x.clone() for x in tensors]
                expected=w.reference(inp)
                if trial:
                    out.fill_(float("nan"))
                out=check()
                err=(out-expected).abs()
                allowed=.0001+.0001*expected.abs()
                changed=any(not torch.equal(x,y) for x,y in zip(tensors,before))
                rows.append(dict(arm=a.only,input_id=rec.id,source=rec.source,split=info["split"],trial=trial,
                                 numerically_correct=bool((err<=allowed).all()),inputs_modified=changed,
                                 max_abs=float(err.max()),max_error_over_tolerance=float((err/allowed).max())))
            counter+=1
    pd.DataFrame(rows).to_csv(a.out/(a.only+".csv"),index=False)
    print(a.only,len(rows),"checked",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("frozen","panel","lock","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--only")
    audit(p.parse_args())
