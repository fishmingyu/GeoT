"""Archive immutable source study inputs, raw completions, S4 outcomes and public worker logs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def collect(search,public,tasks,task,destination,seed_score=None):
    frozen=json.loads((search/"frozen.json").read_text())
    def content(path):
        if path.suffix==".json":
            return json.loads(path.read_text())
        return path.read_text()
    audit={"selection":frozen,"ddot":{},"native":{},"source_task":{}}
    for d in sorted(search.glob("proposal_*")):
        audit["ddot"][d.name]={str(p.relative_to(d)):content(p) for p in sorted(d.rglob("*"))
                               if p.is_file() and p.suffix in (".json",".txt",".py")}
    for d in sorted(search.iterdir()):
        if d.is_dir() and (d/"result.json").exists():
            audit["ddot"][d.name]=json.loads((d/"result.json").read_text())
    native_paths=[] if public is None else [*public.glob("call_*/*.json"),*public.glob("*revision"),public/"result.json",
                  *public.glob("session/*/seed_*.py"),*public.glob("session/*/test_*.py"),
                  *public.glob("session/*/workers/*/*.log")]
    for p in native_paths:
        audit["native"][str(p.relative_to(public))]=content(p)
    if seed_score is not None:
        audit["source_seed_score"]=content(seed_score)
    src=tasks/task
    for p in sorted(src.iterdir()):
        if p.is_file():
            audit["source_task"][p.name]=content(p) if p.suffix in (".py",".yaml") else hashlib.sha256(p.read_bytes()).hexdigest()
    data=json.dumps(audit,indent=1).encode()
    destination.write_bytes(gzip.compress(data,mtime=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("search","tasks","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--public",type=Path)
    p.add_argument("--seed-score",type=Path)
    p.add_argument("--task",required=True)
    a=p.parse_args()
    collect(a.search,a.public,a.tasks,a.task,a.out,a.seed_score)
