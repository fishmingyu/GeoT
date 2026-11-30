"""Continue a source-only three-call search using ddot S4 feedback and exact-code deduplication."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import geometric_mean

HERE=Path(__file__).resolve().parent


def digest(path):
    return {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(path.glob("*.py"))}


def cost(score,expected):
    times=score.get("latency_us") or {}
    if score.get("s4_validated") is True and set(times)==expected:
        return geometric_mean(times.values())
    return float("inf")


def wait_for(path):
    while not path.exists():
        time.sleep(3)
    return json.loads(path.read_text())


def run(a):
    root=a.root
    seed=wait_for(a.seed_score)
    if not seed["s4_validated"]:
        raise ValueError("shared seed requires valid S4 timings")
    expected=set(seed["latency_us"])
    options=[(cost(seed,expected),a.seed,a.seed_score)]
    seen={tuple(digest(a.seed).items()):a.seed_score}
    feedback=a.seed_score
    duplicate=False
    history=[]
    for i in range(1,4):
        out=root/f"proposal_{i:02}"
        best=min(options,key=lambda x:x[0])
        if i==1 and a.pending_first:
            while not (out/"proposal.json").exists() or "format_ok" not in json.loads((out/"proposal.json").read_text()):
                time.sleep(3)
            if json.loads((out/"proposal.json").read_text())["format_ok"]:
                while not (out/"candidate/kernel.py").exists():
                    time.sleep(1)
        if not (out/"completion.txt").exists():
            if out.exists():
                raise ValueError(f"incomplete generation at {out}")
            cmd=[sys.executable,str(HERE/"source_proposal.py"),"--ddot",str(a.ddot),"--model",str(a.model),
                 "--tasks",str(a.tasks),"--task",a.task,"--parent",str(best[1]/"kernel.py"),"--out",str(out),
                 "--device",a.device]
            if i>1:
                cmd+=["--feedback",str(feedback)]
            if a.description:
                cmd+=["--description",str(a.description)]
            if duplicate:
                cmd.append("--duplicate")
            for helper in a.seed.glob("*.py"):
                if helper.name!="kernel.py":
                    cmd+=["--helper",str(helper)]
            if a.device=="cuda":
                import fcntl
                with (a.ddot/"runs/baseline-gpu.lock").open("a+") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    while subprocess.check_output(["nvidia-smi","-i","0","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip():
                        time.sleep(2)
                    subprocess.run(cmd,check=True)
            else:
                subprocess.run(cmd,check=True)
        cand=out/"candidate"
        if not cand.exists():
            feedback=out/"format_failure.json"
            feedback.write_text(json.dumps(dict(task_digest=seed["task_digest"],status="format_failure",
                                                s4_validated=False,error="No parseable kernel.py was returned.")))
            duplicate=False
            history.append(dict(call=i,format_ok=False))
            continue
        fingerprint=tuple(digest(cand).items())
        duplicate=fingerprint in seen
        if duplicate:
            result_path=seen[fingerprint]
        else:
            score_dir=root/f"score_{i:02}"
            result_path=score_dir/"result.json"
            if not score_dir.exists():
                cmd=[sys.executable,str(HERE/"score_source.py"),"--ddot",str(a.ddot),"--task",a.task,
                     "--tasks",str(a.tasks),"--candidate",str(cand),"--out",str(score_dir)]
                subprocess.run(cmd,check=True)
            wait_for(result_path)
            seen[fingerprint]=result_path
        score=wait_for(result_path)
        if score["task_digest"]!=seed["task_digest"]:
            raise ValueError("source task changed during search")
        latency=cost(score,expected)
        options.append((latency,cand,result_path))
        feedback=result_path
        history.append(dict(call=i,format_ok=True,disposition="cached" if duplicate else "evaluated",
                            sources=dict(fingerprint),score=str(result_path),status=score["status"],
                            relative_source_latency=latency/options[0][0] if latency<float("inf") else None))
        # Duplicate wording is accurate only when it matches the next parent.
        duplicate=duplicate and digest(min(options,key=lambda x:x[0])[1])==digest(cand)
    score,winner,source=min(options,key=lambda x:x[0])
    summary=dict(task_digest=seed["task_digest"],history=history,winner=str(winner),source_score=str(source),
                 source_us=score,relative_source_latency=score/options[0][0],sha256=digest(winner))
    (root/"frozen.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","ddot","model","tasks","seed","seed-score"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--task",required=True)
    p.add_argument("--pending-first",action="store_true")
    p.add_argument("--description",type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    run(p.parse_args())
