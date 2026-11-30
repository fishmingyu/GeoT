"""Evaluate a source proposal through ddot, retaining S4 evidence and failed outcomes."""
import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def score(args):
    # CPU-only generation and device evaluation are separate subprocesses.
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    sys.path.insert(0,str(args.ddot.resolve()))
    from experiments.lib.compare import require_idle, run_environment, submit_wait
    from ddot.client import Client
    from ddot.interactive import managed_evaluator
    from ddot.tasks import load_task, read_candidate

    task = args.task
    _, _, digest = load_task(args.tasks.resolve(),task)
    args.out.mkdir(parents=True, exist_ok=False)
    folder=args.out.resolve()
    _, files=read_candidate(args.candidate,task=task)
    config=dict(tasks=str(args.tasks.resolve()),data=str(folder/"evaluator"),gpu=0,
                compile_workers=1,worker_reuse="job",buffer_cache_mib=0,reference_cache_entries=8,
                max_loaded_artifacts=4)
    lock_path = args.ddot/"runs/baseline-gpu.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        # External measurements can share this workstation. Use ddot's own
        # busy-GPU check before the source evaluator starts.
        import subprocess
        while subprocess.check_output(["nvidia-smi","-i","0","--query-compute-apps=pid",
                                       "--format=csv,noheader"],text=True).strip():
            time.sleep(3)
        require_idle(0,False)
        with run_environment(folder,folder.name), managed_evaluator(config,folder) as url, Client(url) as client:
            result = submit_wait(client,dict(task=task,files=files,task_digest=digest,
                                 s3_screen=False,stop_after="S4"),candidate_failures=True)
    result["task_digest"]=digest
    result["source_sha256"]={k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}
    (folder/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["status"],result.get("s4_validated"),len(result.get("latency_us",{})),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("ddot","tasks","candidate","out"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--task",default="products_spmm")
    score(p.parse_args())
