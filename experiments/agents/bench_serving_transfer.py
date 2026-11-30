"""Isolated correctness and CUDA Graph replay measurements for frozen complete serving operators."""
import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if Path("/usr/lib/x86_64-linux-gnu/libstdc++.so.6").exists():
    ctypes.CDLL("/usr/lib/x86_64-linux-gnu/libstdc++.so.6",mode=ctypes.RTLD_GLOBAL)
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"experiments")]
from bench_graph_shift import GPUActivity
from exclusive_process import run_exclusive
from geot.harness.runner import run_workload
from geot.traces.attn_lengths import DecodeRecord
from geot.traces.moe_routing import MoERecord
from geot.workloads.base import Variant
from geot.workloads.decode_attn import DecodeAttnWorkload
from geot.workloads.moe_gemm import MoEWorkload
from continue_source import digest


def selected(data,task):
    if task=="chat_decode":
        return data["records"]
    # Complete FFN. Preserve disjoint source and test documents across all token counts.
    # Fit is the exact ddot source set. Use four new groups in each evaluation domain.
    return [r for r in data["records"] if r["layer"] in (0,39) and
            ((r["split"]=="fit" and r["unit"] in ("chat_0","chat_1")) or
             (r["split"]!="fit" and int(r["unit"].split("_")[-1])>=4 and
              r["source"] in ("chat","code")))]


def load_gate(bundle,arm):
    path=bundle/arm["path"]
    if digest(path)!=arm["sha256"]:
        raise ValueError("frozen candidate changed")
    key="geot_serving_"+arm["name"]
    spec=importlib.util.spec_from_file_location(key,path/"kernel.py",submodule_search_locations=[str(path)])
    module=importlib.util.module_from_spec(spec)
    sys.modules[key]=module
    spec.loader.exec_module(module)
    return module.launch


def generated_variant(arm,launch,task):
    def build(inp):
        if task=="chat_decode":
            inputs=inp.q,inp.k_cache,inp.v_cache,inp.kv_lens,inp.block_table
            shape=dict(B=inp.batch,P=inp.k_cache.shape[0],W=inp.block_table.shape[1])
            out=torch.full_like(inp.q,float("nan"))
        else:
            inputs=inp.hidden,inp.w1,inp.w2,inp.topk_ids,inp.topk_weights
            counts=np.bincount(inp.rec.topk_ids.ravel(),minlength=256)
            shape=dict(T=inp.hidden.shape[0],C=int(counts.max()),A=int((counts>0).sum()),S=int(counts@counts))
            out=torch.full_like(inp.hidden,float("nan"))
        def run():
            launch(inputs,(out,),shape)
            return out
        return run
    return Variant(arm["name"],build,family="source_agent")


def bench_worker(a,data,frozen,base,recs):
    arm=next((r for r in frozen["candidates"] if r["name"]==a.only),None)
    if arm:
        v=generated_variant(arm,load_gate(a.frozen.parent,arm),frozen["task"])
        base.variants=lambda:[v]
    activity=GPUActivity(torch.cuda.current_device())
    out=a.out/f"round_{a.r}"/a.only
    out.mkdir(parents=True,exist_ok=True)
    for i in np.random.default_rng([34217,a.r]).permutation(len(recs)):
        info=recs[i]
        path=out/(info["input_id"]+".csv")
        if path.exists():
            continue
        if frozen["task"]=="chat_decode":
            rec=DecodeRecord(info["input_id"],info["source"],np.array(info["kv_lens"]))
        else:
            src=a.panel.parent/info["path"]
            if hashlib.sha256(src.read_bytes()).hexdigest()!=info["sha256"]:
                raise ValueError("trace digest mismatch")
            rec=MoERecord(info["input_id"],info["source"]+"/"+info["phase"],np.load(src),256,2048,512)
        seed=int(np.random.SeedSequence([34217,int(i),a.r]).generate_state(1)[0])
        activity.start()
        try:
            df=run_workload(base,[rec],variant_names=[a.only],seed=seed,cuda_graph="require",reps=30,
                            warmup=5,keep_samples=True)
        finally:
            exclusive=activity.finish()
        if not exclusive or df.get("contended",pd.Series(dtype=bool)).eq(True).any():
            sys.exit(75)
        if len(df)!=1:
            raise ValueError("unavailable candidate")
        df=df.assign(round=a.r,unit=info["unit"],split=info["split"],tensor_seed=seed,
                     sm_min_mhz=min(activity.clocks),sm_max_mhz=max(activity.clocks))
        tmp=path.with_suffix(".partial")
        df.to_csv(tmp,index=False)
        tmp.replace(path)


def run(a):
    frozen=json.loads(a.frozen.read_text())
    data=json.loads(a.panel.read_text())
    task=frozen["task"]
    recs=selected(data,task)
    base=DecodeAttnWorkload() if task=="chat_decode" else MoEWorkload()
    if a.only:
        bench_worker(a,data,frozen,base,recs)
        return
    library=[v.name for v in base.variants() if v.available()]
    names=library+[v["name"] for v in frozen["candidates"]]
    a.out.mkdir(parents=True,exist_ok=True)
    protocol=dict(task=task,library=library,seed=34217,rounds=a.rounds,mode="CUDA Graph required",
                  panel_sha256=hashlib.sha256(a.panel.read_bytes()).hexdigest(),
                  frozen_sha256=hashlib.sha256(a.frozen.read_bytes()).hexdigest(),n_inputs=len(recs))
    out=a.out/"protocol.json"
    if out.exists() and json.loads(out.read_text())!=protocol:
        raise ValueError("experiment definition changed")
    out.write_text(json.dumps(protocol,indent=2)+"\n")
    paths=[]
    for r in range(a.rounds):
        for name in np.random.default_rng([996114,r]).permutation(names):
            files=[a.out/f"round_{r}"/name/(v["input_id"]+".csv") for v in recs]
            if not all(f.exists() for f in files):
                cmd=[sys.executable,__file__,"--frozen",str(a.frozen),"--panel",str(a.panel),"--out",str(a.out),
                     "--only",name,"--r",str(r),"--lock",str(a.lock)]
                run_exclusive(cmd,a.lock)
            paths.extend(files)
    pd.concat([pd.read_csv(f,keep_default_na=False) for f in paths],ignore_index=True).to_csv(
        a.out/"table.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("frozen","panel","out","lock"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--only")
    p.add_argument("--r",type=int)
    run(p.parse_args())
