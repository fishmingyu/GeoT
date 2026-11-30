"""Greedy, token-capped completion from a local HF snapshot on the CPU."""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def complete(messages, snapshot, limit, device):
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
                                                dtype=torch.bfloat16, device_map={"":device}).eval()
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
    start = time.perf_counter()
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=limit, do_sample=False, pad_token_id=tok.eos_token_id)
    new = ids[0,inputs.input_ids.shape[1]:]
    return dict(content=tok.decode(new,skip_special_tokens=True),prompt_tokens=inputs.input_ids.shape[1],
                completion_tokens=len(new),inference_seconds=time.perf_counter()-start,device=device)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot",type=Path)
    p.add_argument("messages",type=Path)
    p.add_argument("reply",type=Path)
    p.add_argument("--limit",type=int,default=1536)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=p.parse_args()
    args.reply.write_text(json.dumps(complete(json.loads(args.messages.read_text()),args.snapshot,args.limit,args.device)))
