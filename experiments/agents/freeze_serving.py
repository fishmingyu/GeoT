"""Freeze source-trained serving candidates, recording native failures, S4 scores and shared helpers."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from statistics import geometric_mean

from continue_source import digest, wait_for


def freeze(args):
    source=wait_for(args.search/"frozen.json")
    native=wait_for(args.public/"result.json")
    seed=wait_for(args.seed_score)
    expected=set(seed["latency_us"])
    if not seed["s4_validated"] or seed["task_digest"] != source["task_digest"]:
        raise ValueError("search and baseline must share a validated source task")
    selected=Path(source["winner"])
    if digest(selected)!=source["sha256"]:
        raise ValueError("source winner changed after selection")
    arms=[("shared_seed",args.seed,"seed",geometric_mean(seed["latency_us"].values())),
          ("ddot",selected,"retained seed" if digest(selected)==digest(args.seed) else "generated",source["source_us"])]
    public_source=args.seed
    outcome="native failure; seed fallback"
    public_us=arms[0][-1]
    if native["success"]:
        folder=args.search/"public_candidate"
        folder.mkdir(exist_ok=True)
        code=native["kernel_code"].replace("from packing import","from .packing import")
        launch="\n\ndef launch(inputs, outputs, shape):\n    kernel_function(*inputs, outputs[0]"
        launch+=', shape["C"])\n' if args.task=="chat_moe" else ')\n'
        (folder/"kernel.py").write_text(code+launch)
        for helper in args.seed.glob("*.py"):
            if helper.name!="kernel.py":
                shutil.copyfile(helper,folder/helper.name)
        score_folder=args.search/"public_score"
        if not score_folder.exists():
            subprocess.run([sys.executable,str(Path(__file__).with_name("score_source.py")),
                            "--tasks",str(args.tasks),"--task",args.task,"--ddot",str(args.ddot),
                            "--candidate",str(folder),"--out",str(score_folder)],check=True)
        score=wait_for(score_folder/"result.json")
        if score["s4_validated"] and score["task_digest"]==source["task_digest"] and set(score["latency_us"])==expected:
            public_source=folder
            outcome="native accepted and S4 correct"
            public_us=geometric_mean(score["latency_us"].values())
        else:
            outcome="native accepted, S4 failure; seed fallback"
    arms.append(("kernelagent",public_source,outcome,public_us))
    args.out.mkdir(parents=True,exist_ok=False)
    entries=[]
    for name,folder,status,latency in arms:
        target=args.out/name
        target.mkdir()
        for f in folder.glob("*.py"):
            shutil.copyfile(f,target/f.name)
        entries.append(dict(name=name,path=name,sha256=digest(target),outcome=status,source_us=latency))
    doc=dict(task=args.task,task_digest=source["task_digest"],candidates=entries,
             ddot_calls=source["history"],public_success=native["success"])
    (args.out/"frozen.json").write_text(json.dumps(doc,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ddot","search","public","tasks","seed","seed-score","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--task",required=True)
    freeze(p.parse_args())
