"""Export only independent ShareGPT fit streams to the source-side ddot evaluator."""
import argparse
import json
from pathlib import Path

import yaml


def export(panel, root):
    data=json.loads(panel.read_text())
    target=root/"chat_decode"
    target.mkdir(parents=True,exist_ok=False)
    shapes, fit={}, {}
    for r in data["records"]:
        if r["split"]!="fit":
            continue
        if r["source"]!="sharegpt":
            raise ValueError("unexpected fit domain")
        lens=r["kv_lens"]
        pages=[(n+15)//16 for n in lens]
        key=len(lens),sum(pages),max(pages)
        if key in fit and fit[key]!=lens:
            raise ValueError("source fixture has ambiguous dimensions")
        fit[key]=lens
        shapes[key]=dict(zip(("B","P","W"),key))
    full=list(shapes.values())
    spec=dict(name=target.name,interface="python_launch",interface_version="python_launch_v1_tensors",
        entry="launch",arch="sm_90a",shape_keys=["B","P","W"],num_inputs=5,kernel_language="triton",
        dtype="bf16",tolerance=dict(rtol=.02,atol=.01),shapes=dict(small=full[:2],full=full),seeds=3,
        timing=dict(warmup=5,iters_quick=10,iters_full=30))
    (target/"task.yaml").write_text(yaml.safe_dump(spec,sort_keys=False))
    template=Path(__file__).with_name("decode_reference.py").read_text()
    (target/"ref.py").write_text(template+"\nFIT = "+repr(fit)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    export(a.panel,a.out)
