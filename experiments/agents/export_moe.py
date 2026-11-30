"""Export document-disjoint chat-prefill source traces for the full routed FFN task."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import yaml


def export(panel,root):
    data=json.loads(panel.read_text())
    target=root/"chat_moe"
    target.mkdir(parents=True,exist_ok=False)
    fit={}
    for rec in data["records"]:
        # Two independent chat groups, two separated model layers, three token counts.
        if rec["split"]!="fit" or rec["unit"] not in {"chat_0","chat_1"} or rec["layer"] not in (0,39):
            continue
        assert rec["source"]=="chat" and rec["phase"]=="prefill"
        raw=panel.parent/rec["path"]
        if hashlib.sha256(raw.read_bytes()).hexdigest()!=rec["sha256"]:
            raise ValueError("unexpected router fixture")
        ids=np.load(raw,allow_pickle=False)
        counts=np.bincount(ids.ravel(),minlength=256)
        key=(len(ids),int(counts.max()),int((counts>0).sum()),int(counts@counts))
        if key in fit:
            raise ValueError("ambiguous fixture metadata")
        shutil.copyfile(raw,target/raw.name)
        fit[key]=(raw.name,rec["sha256"])
    keys=["T","C","A","S"]
    shapes=[dict(zip(keys,k)) for k in fit]
    spec=dict(name=target.name,interface="python_launch",interface_version="python_launch_v1_tensors",
              entry="launch",arch="sm_90a",shape_keys=keys,num_inputs=5,kernel_language="triton",
              dtype="bf16",tolerance=dict(atol=.02,rtol=.05),shapes=dict(small=shapes[:1],full=shapes),
              seeds=3,timing=dict(warmup=5,iters_quick=10,iters_full=30))
    (target/"task.yaml").write_text(yaml.safe_dump(spec,sort_keys=False))
    (target/"ref.py").write_text(Path(__file__).with_name("moe_reference.py").read_text()+"\nFIT = "+repr(fit)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    export(a.panel,a.out)
