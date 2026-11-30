"""Time co-located vendor, PyG and library controls on the measured graph panel."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench_graph_shift import GPUActivity,fingerprint
from vendor.spmm import VendorSpMM
from geot.harness.runner import run_workload
from geot.traces.graphs import Graph
from geot.workloads.spmm import SpMMRecord


def bench(a):
    if not (0<=a.section[0]<a.section[1]):
        raise ValueError("invalid panel section")
    a.out.mkdir(exist_ok=True,parents=True)
    work=VendorSpMM(a.lib.resolve(),include_library=not a.smoke)
    inputs=[]
    meta=json.loads(a.manifest.read_text())
    for entry in meta["graphs"]:
        p=a.manifest.parent/entry["path"]
        if fingerprint(p)!=entry["sha256"]:
            raise ValueError("graph fingerprint mismatch")
        with np.load(p) as z:
            graph=Graph(entry["name"],entry["family"],z["rowptr"],z["col"],int(z["n_cols"]))
        for f in (32,64,128,256,512):
            inputs.append((entry,SpMMRecord(graph,f)))
    files=[]
    gpu=GPUActivity(torch.cuda.current_device())
    for r in range(1 if a.smoke else 3):
        folder=a.out/f"round_{r}"
        folder.mkdir(exist_ok=True)
        order=[0,17,105] if a.smoke else np.random.default_rng([4181,r]).permutation(len(inputs))
        for i in order:
            if int(i)%a.section[1]!=a.section[0]:
                continue
            info,rec=inputs[i]
            dest=folder/(rec.id+".csv")
            files.append(dest)
            if dest.exists():continue
            seed=int(np.random.SeedSequence([4181,r,int(i)]).generate_state(1)[0])
            work.setup={}
            gpu.start()
            try:
                d=run_workload(work,[rec],seed=seed,reps=30,warmup=5,shuffle_variants=True,keep_samples=True)
            finally:
                clean=gpu.finish()
            if not clean or d.get("contended",pd.Series(dtype=bool)).eq(True).any():
                sys.exit(75)
            for key in ("setup_ms","format_bytes","workspace_bytes"):
                d[key]=d.variant.map({k:v[key] for k,v in work.setup.items()})
            d=d.assign(round=r,unit=info["unit"],split=info["split"],tensor_seed=seed,
                       sm_min_mhz=min(gpu.clocks),sm_max_mhz=max(gpu.clocks))
            tmp=dest.with_suffix(".partial")
            d.to_csv(tmp,index=False);tmp.replace(dest)
    table=pd.concat([pd.read_csv(f,keep_default_na=False) for f in files],ignore_index=True)
    table.to_csv(a.out/"table.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (a.out/"protocol.json").write_text(json.dumps(dict(manifest_sha256=fingerprint(a.manifest),
        shared_library_sha256=fingerprint(a.lib),section=a.section,seed=4181,reps=30,hardware=torch.cuda.get_device_name(),
        torch=torch.__version__,cuda=torch.version.cuda,rounds=1 if a.smoke else 3,
        format_setup_excluded=True,ell_fp64_dynamic_feature_cast_included=True,candidates=list(table.variant.unique())),indent=2)+"\n")
    print(table.groupby(["variant","status"]).size().to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=Path("data/traces/graph_shift/manifest.json"))
    p.add_argument("--lib",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--section",type=int,nargs=2,default=(0,1),metavar=("INDEX","TOTAL"))
    p.add_argument("--smoke",action="store_true")
    bench(p.parse_args())
