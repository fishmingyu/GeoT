"""Reconstruct disjoint conversation-level fit, source-test and coding-trajectory panels."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geot.traces.attn_lengths import _history_requests, records_from_requests


def prepare(chat, swe, tokenizer, out, groups=4):
    out.mkdir(parents=True,exist_ok=False)
    tok=AutoTokenizer.from_pretrained(tokenizer,local_files_only=True)
    with chat.open() as f:
        dialogs=json.load(f)
    chat_turns=[[(m.get("from"), m.get("value") or "") for m in d.get("conversations",[])] for d in dialogs]
    trajectories=pd.read_parquet(swe,columns=["trajectory"])["trajectory"]
    swe_turns=[[(m.get("role"),m.get("text") or m.get("system_prompt") or "") for m in t] for t in trajectories]
    rng=np.random.default_rng(62821)
    records=[]
    for source, dialogs, roles, splits in [
        ("sharegpt",chat_turns,{"assistant","gpt"},["fit","source_test"]),
        ("swe-agent",swe_turns,{"assistant","ai"},["target"])]:
        count=groups*len(splits)
        # Draw bounded numbers of documents before tokenization and split all
        # turns of a conversation together. Each group simulates its own stream.
        indices=rng.permutation(len(dialogs))[:min(len(dialogs),count*96)]
        for index,docs in enumerate(np.array_split(indices,count)):
            split=splits[index//groups]
            unit=f"{source}_{split}_{index%groups}"
            requests=_history_requests([dialogs[i] for i in docs],tok,roles)
            seqs=records_from_requests(requests,source,n_records=3,max_batch=32,
                                       max_kv_tokens=2_000_000,batch_caps=[1,8,32],seed=117+index)
            if len(seqs)!=3:
                raise ValueError(f"insufficient snapshots for {unit}")
            for rec in seqs:
                records.append(dict(input_id=f"{unit}_{rec.id}",source=source,split=split,unit=unit,
                                    documents=docs.tolist(),kv_lens=rec.kv_lens.tolist()))
    params=dict(seed=62821,docs_per_group_cap=96,groups=groups,chat_sha256=hashlib.file_digest(chat.open("rb"),"sha256").hexdigest(),
                swe_sha256=hashlib.file_digest(swe.open("rb"),"sha256").hexdigest(),tokenizer_revision=tokenizer.name,
                hq=16,hkv=2,head_dim=256,page_size=16,records=records)
    (out/"panel.json").write_text(json.dumps(params,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("chat","swe","tokenizer","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    prepare(a.chat,a.swe,a.tokenizer,a.out)
