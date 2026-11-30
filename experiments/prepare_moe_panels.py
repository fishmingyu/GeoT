"""Create source-fit and document-disjoint deployment full-FFN invocations at real router IDs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def prepare(paths, out):
    out.mkdir(parents=True,exist_ok=False)
    panel=[]
    for path in sorted(paths):
        with np.load(path) as trace:
            info=json.loads(str(trace["meta"]))
            source=info["domain"]
            offsets=trace["doc_offsets"]
            rng=np.random.default_rng(11871)
            docs=rng.permutation(np.flatnonzero(np.diff(offsets)>=32))
            groups=[docs[i:i+32] for i in range(0,256,32)]
            layers=[trace[f"layer_{n}"] for n in (0,19,39)]
            for g,group in enumerate(groups):
                if len(group)!=32:
                    raise ValueError("insufficient documents")
                # A common anchor gives a contiguous 256-token prefill chunk.
                anchors=[d for d in group if offsets[d+1]-offsets[d]>=256]
                if not anchors:
                    raise ValueError("insufficient anchor length")
                anchor=anchors[0]
                base=rng.integers(offsets[anchor],offsets[anchor+1]-255)
                order=np.concatenate(([anchor],group[group!=anchor]))
                steps=np.array([rng.integers(offsets[d],offsets[d+1]) for d in order])
                steps[0]=base
                for l,ids in zip((0,19,39),layers):
                    for phase,indices in [("prefill",np.arange(base,base+256)),("decode",steps)]:
                        for tokens in ((32,128,256) if phase=="prefill" else (1,8,32)):
                            if source=="chat" and g<4 and phase=="decode":
                                continue
                            split=("fit" if source=="chat" and g<4 else
                                   "source_test" if source=="chat" and phase=="prefill" else "target")
                            name=f"{source}_{g}_{l}_{phase}_{tokens}"
                            arr=ids[indices[:tokens]].astype(np.int16)
                            f=out/(name+".npy");np.save(f,arr,allow_pickle=False)
                            panel.append(dict(input_id=name,source=source,phase=phase,split=split,
                                unit=f"{source}_{g}",layer=l,tokens=tokens,documents=group.tolist(),
                                path=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        print(source,flush=True)
    provenance={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (out/"panel.json").write_text(json.dumps(dict(trace_sha256=provenance,seed=11871,records=panel),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    prepare(a.paths,a.out)
