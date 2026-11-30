"""Validate a candidate on the disclosed source fixtures against an independent PyTorch reference."""
import fcntl
import math
import os
import sys
import time
from pathlib import Path

import pynvml
import torch
import yaml

TASK = os.environ["GEOT_TASK"]
sys.path.insert(0, "/source/tasks/" + TASK)
sys.path.append("/source/commonseed")
sys.path.append("/source")
from kernel import kernel_function
import kernel as candidate_module
if Path(candidate_module.__file__).resolve().parent != Path(__file__).resolve().parent:
    raise RuntimeError("candidate module must resolve to the native worker directory")
from ref import make_inputs, reference
from commonseed.kernel import launch as seed_launch


def time_call(fn):
    for _ in range(3):
        fn()
    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(9)]
    for a,b in events:
        a.record()
        fn()
        b.record()
    torch.cuda.synchronize()
    return sorted(a.elapsed_time(b) for a,b in events)[4]


def check():
    spec=yaml.safe_load(Path("/source/tasks",TASK,"task.yaml").read_text())
    dtype={"bf16":torch.bfloat16,"fp32":torch.float32}[spec["dtype"]]
    gen=torch.Generator(device="cuda").manual_seed(333)
    ratios=[]
    for shape in spec["shapes"]["full"]:
        args=make_inputs(shape,dtype,"cuda",gen)
        expected,=reference(args,shape)
        output=torch.full_like(expected,float("nan"))
        extra=(shape["C"],) if TASK=="chat_moe" else ()
        kernel_function(*args,output,*extra)
        tol=spec["tolerance"]
        torch.testing.assert_close(output,expected,rtol=tol["rtol"],atol=tol["atol"])
        a=time_call(lambda:seed_launch(args,(output,),shape))
        b=time_call(lambda:kernel_function(*args,output,*extra))
        ratios.append(math.log(b/a))
    ratio=math.exp(sum(ratios)/len(ratios))
    print(f"Source latency relative to shared seed: {ratio:.4f}",flush=True)
    if ratio>1:
        raise RuntimeError("source candidate slower than seed")


if __name__=="__main__":
    with open("/source/gpu.lock","a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        pynvml.nvmlInit()
        gpu=pynvml.nvmlDeviceGetHandleByIndex(0)
        # This interpreter has not yet created a CUDA context.
        while pynvml.nvmlDeviceGetComputeRunningProcesses(gpu):
            time.sleep(1)
        check()
