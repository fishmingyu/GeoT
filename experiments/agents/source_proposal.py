"""One local source-only proposal using ddot's public prompt and parser.

The model only receives the fit-panel dimensions, operator contract, parent code and
optional feedback from a completed source-side ddot job. The plain-text prompt,
completion, revision and token counts are retained even for a malformed proposal.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


def generate(args):
    sys.path.insert(0, str(args.ddot.resolve()))
    from experiments.rl_e2e.eval_profile import parse, prompt
    from ddot.tasks import load_task
    spec, _, digest = load_task(args.tasks.resolve(), args.task)
    interface = (args.ddot/"src/ddot/evaluator/contracts/python_launch.md").read_text()
    description = ("Implement weighted graph SpMM on an NVIDIA H100 PCIe. Inputs are contiguous tensors "
               "(rowptr int64 [N+1], sorted row ids int64 [E], column ids int64 [E], weights fp32 [E], "
               "features fp32 [M,F]). For every row r, write the weighted sum of the corresponding "
               "feature rows into outputs[0] (fp32 [N,F]). Values and features vary across calls.")
    if args.description:
        description = args.description.read_text()
    context = (description + "\nOnly the fit shapes below are available. The policy objective is geometric-mean "
               "latency across those shapes, conditional on complete numerical correctness.\n" +
               yaml.safe_dump(spec.shapes.model_dump(),sort_keys=False))
    if args.feedback:
        res = json.loads(args.feedback.read_text())
        if res.get("task_digest") != digest:
            raise ValueError("feedback belongs to another source task")
        context += "\nSource-panel evaluation of the preceding proposal (the parent below is the best correct source implementation so far):\n" + json.dumps(
            {k: res.get(k) for k in ("s4_validated","status","exit_reason","error","latency_us")})
    if args.duplicate:
        context += ("\nYour preceding proposal repeated the parent byte-for-byte. It received "
                    "the same source score. Use this remaining call to try a different implementation.")
    parent = args.parent.read_text()
    messages = prompt(dict(context=context,contract=dict(instructions=interface)), {"kernel.py":parent})
    args.out.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    (args.out/"prompt.json").write_text(json.dumps(messages,indent=2))
    meta = dict(model_revision=args.model.resolve().name, task_digest=digest,
                ddot_revision=subprocess.check_output(["git","-C",str(args.ddot),"rev-parse","HEAD"],text=True).strip(),
                parent_sha256=hashlib.sha256(parent.encode()).hexdigest(),
                decoding="greedy", max_new_tokens=args.limit, model_config_sha256=hashlib.sha256(
                    (args.model/"config.json").read_bytes()).hexdigest(), device=args.device, dtype="bfloat16")
    (args.out/"proposal.json").write_text(json.dumps(meta,indent=2))
    model = AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.bfloat16,
                                                device_map={"":args.device}).eval()
    inputs = tok(text,return_tensors="pt",add_special_tokens=False).to(args.device)
    started = time.perf_counter()
    with torch.inference_mode():
        ids = model.generate(**inputs,max_new_tokens=args.limit,do_sample=False,
                             pad_token_id=tok.eos_token_id)
    new = ids[0,inputs.input_ids.shape[1]:]
    response = tok.decode(new,skip_special_tokens=True)
    (args.out/"completion.txt").write_text(response)
    files = parse(response,"python_launch")
    meta.update(prompt_tokens=inputs.input_ids.shape[1],completion_tokens=len(new),
                inference_seconds=time.perf_counter()-started,format_ok=bool(files and set(files)=={"kernel.py"}))
    (args.out/"proposal.json").write_text(json.dumps(meta,indent=2))
    if meta["format_ok"]:
        candidate = args.out/"candidate"
        candidate.mkdir()
        (candidate/"kernel.py").write_text(files["kernel.py"])
        for helper in args.helper:
            if helper.name=="kernel.py" or helper.suffix!=".py":
                raise ValueError("invalid common helper name")
            (candidate/helper.name).write_bytes(helper.read_bytes())
    print(json.dumps(meta),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ddot",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--tasks",type=Path,required=True)
    p.add_argument("--task", default="products_spmm")
    p.add_argument("--description",type=Path)
    p.add_argument("--helper",type=Path,action="append",default=[])
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--feedback",type=Path)
    p.add_argument("--duplicate",action="store_true")
    p.add_argument("--limit",type=int,default=1536)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--out",type=Path,required=True)
    generate(p.parse_args())
