"""Share the device between studies while timing all vendor and library candidates per input."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

from exclusive_process import run_exclusive


def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    paths=[]
    config=None
    for section in range(a.sections):
        folder=a.out/f"section_{section}"
        path=folder/"table.csv.gz"
        if not path.exists() or not (folder/"protocol.json").exists():
            run_exclusive([sys.executable,a.benchmark,*a.arguments,"--section",str(section),str(a.sections),
                           "--out",str(folder)],a.lock)
        current=json.loads((folder/"protocol.json").read_text())
        if current.pop("section")!=[section,a.sections]:
            raise ValueError("wrong section")
        if "candidates" in current:
            current["candidates"]=sorted(current["candidates"])
        if config is not None and current!=config:
            raise ValueError("vendor benchmark configuration changed between sections")
        config=current
        paths.append(path)
    rows=pd.concat([pd.read_csv(p,keep_default_na=False) for p in paths],ignore_index=True)
    keys=["round","input_id","variant"]
    if rows.duplicated(keys).any() or rows.groupby(["input_id","variant"]).size().ne(3).any():
        raise ValueError("incomplete timing rounds")
    if rows.input_id.nunique()!=a.inputs or len(rows)!=3*a.inputs*rows.variant.nunique():
        raise ValueError("incomplete input panel")
    config.update(sections=a.sections,inputs=a.inputs,candidates=sorted(rows.variant.unique()))
    (a.out/"protocol.json").write_text(json.dumps(config,indent=2)+"\n")
    rows.to_csv(a.out/"table.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print(rows.groupby(["variant","status"]).size(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--inputs",type=int,required=True)
    p.add_argument("--sections",type=int,default=16)
    p.add_argument("--lock",type=Path,required=True)
    p.add_argument("benchmark")
    p.add_argument("arguments",nargs=argparse.REMAINDER)
    run(p.parse_args())
