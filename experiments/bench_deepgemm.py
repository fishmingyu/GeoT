"""Evaluate same-precision DeepGEMM on the exact paired routing panel with a co-timed vLLM control."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ctypes.CDLL("/usr/lib/x86_64-linux-gnu/libstdc++.so.6",mode=ctypes.RTLD_GLOBAL)
import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench_graph_shift import GPUActivity
from bench_routing_controls import controls
from deepgemm_moe import variant
from geot.harness.runner import run_workload
from geot.workloads.moe_gemm import MoEWorkload
from geot.workloads.base import Variant


class Expanded(MoEWorkload):
    def __init__(self,sglang_model=None,include_library=False):
        super().__init__()
        self.sglang_model=sglang_model
        self.include_library=include_library

    def variants(self):
        table=next(v for v in super().variants() if v.name=="vllm_fused_experts_h100sxm_table")
        extra=[]
        if self.sglang_model:
            extra=[Variant("sglang_fused_experts",self.build_sglang,family="sglang")]
        return [*(super().variants() if self.include_library else [table]),variant(),*extra]

    def build_sglang(self,inp):
        from sglang.srt.layers.moe.fused_moe_triton.fused_moe import fused_experts
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.topk import StandardTopKOutput
        from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
        if not hasattr(self,"sglang_settings"):
            # The fused operator only reads the global deterministic-inference flag.
            # The upstream standalone mode bypasses unrelated server/model initialization.
            spec=json.loads((self.sglang_model/"config.json").read_text())["text_config"]
            dims=tuple(spec[k] for k in ("num_experts","num_experts_per_tok","hidden_size","moe_intermediate_size"))
            if dims!=(256,8,2048,512):
                raise ValueError("trace model dimensions do not match the routed FFN")
            self.sglang_settings=ServerArgs(model_path="dummy",device="cuda",
                                            moe_runner_backend="triton",disable_cuda_graph=False)
            set_global_server_args_for_scheduler(self.sglang_settings)
        cfg=MoeRunnerConfig(num_experts=256,num_local_experts=256,top_k=8,hidden_size=2048,
                            intermediate_size_per_partition=512,params_dtype=torch.bfloat16,inplace=False)
        topk=StandardTopKOutput(inp.topk_weights,inp.topk_ids,None)
        return lambda:fused_experts(inp.hidden,inp.w1,inp.w2,topk,cfg)


def main(a):
    if not (0<=a.section[0]<a.section[1]):
        raise ValueError("invalid panel section")
    paths=list(a.traces)
    records=controls(paths,32,8,731)
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    gpu=GPUActivity(torch.cuda.current_device())
    work=Expanded(a.sglang_model,include_library=not a.smoke)
    files=[]
    if a.smoke:
        records=records[:2]
    for r in range(1 if a.smoke else 3):
        folder=out/f"round_{r}"
        folder.mkdir(exist_ok=True)
        for i in np.random.default_rng([731,r]).permutation(len(records)):
            if int(i)%a.section[1]!=a.section[0]:
                continue
            rec,group,layer,mode=records[i]
            file=folder/(rec.id+".csv")
            files.append(file)
            if file.exists():
                continue
            seed=int(np.random.SeedSequence([731,group,layer,r]).generate_state(1)[0])
            gpu.start()
            try:
                df=run_workload(work,[rec],seed=seed,reps=30,warmup=5,cuda_graph="require",
                                keep_samples=True,shuffle_variants=True,verbose=2 if a.smoke else True)
            finally:
                exclusive=gpu.finish()
            if not exclusive or df.get("contended",pd.Series(dtype=bool)).eq(True).any():
                sys.exit(75)
            if a.smoke and not df.status.eq("ok").all():
                print(df[["variant","status"]].to_string(index=False),flush=True)
                raise RuntimeError("DeepGEMM setup failed smoke validation")
            df=df.assign(group=group,layer=layer,grouping=mode,round=r,tensor_seed=seed,
                         sm_min_mhz=min(gpu.clocks),sm_max_mhz=max(gpu.clocks))
            tmp=file.with_suffix(".partial")
            df.to_csv(tmp,index=False);tmp.replace(file)
    together=pd.concat([pd.read_csv(p,keep_default_na=False) for p in files],ignore_index=True)
    together.to_csv(out/"table.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    import deep_gemm
    src=Path(deep_gemm.__file__).resolve().parents[1]
    (out/"protocol.json").write_text(json.dumps(dict(package=deep_gemm.__version__,
        revision=subprocess.check_output(["git","-C",str(src),"rev-parse","HEAD"],text=True).strip(),
        seed=731,section=a.section,tokens=32,reps=30,cuda_graph="require",hardware=torch.cuda.get_device_name(),
        sglang_configured=a.sglang_model is not None,
        sglang_global_args="standalone operator, deterministic inference off" if a.sglang_model else None,
        config_sha256=hashlib.sha256((a.sglang_model/"config.json").read_bytes()).hexdigest() if a.sglang_model else None,
        traces={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--section",type=int,nargs=2,default=(0,1),metavar=("INDEX","TOTAL"))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--sglang-model",type=Path)
    main(p.parse_args())
