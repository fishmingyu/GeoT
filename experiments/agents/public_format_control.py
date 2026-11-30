"""Retest already-generated SpMM code after only code-block selection or argument adaptation."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def evaluate(a):
    a.out.mkdir(parents=True,exist_ok=True)
    response=json.loads(a.reply.read_text())["content"]
    blocks=response.split("```")[1::2]
    chosen=None
    for block in blocks:
        source=block.removeprefix("python").strip()+"\n"
        try:
            parsed=ast.parse(source)
        except SyntaxError:
            continue
        if any(isinstance(node,ast.FunctionDef) and node.name=="kernel_function" for node in parsed.body):
            chosen=source
            break
    if chosen is None:
        raise ValueError("no parseable code block contains the requested entry point")
    fn=next(n for n in ast.parse(chosen).body if isinstance(n,ast.FunctionDef) and n.name=="kernel_function")
    arguments=[v.arg for v in fn.args.args]
    full=["ptr","row","col","val","x","out"]
    if arguments not in (full,["ptr","col","val","x","out"]):
        raise ValueError("only the redundant CSR row-index argument may be omitted")
    adaptation="kernel_function(*inputs, outputs[0])" if arguments==full else "kernel_function(inputs[0], inputs[2], inputs[3], inputs[4], outputs[0])"
    folder=a.out/"candidate"
    folder.mkdir(exist_ok=True)
    (folder/"kernel.py").write_text(chosen+"\ndef launch(inputs, outputs, shape):\n    "+adaptation+"\n")
    (a.out/"control.json").write_text(json.dumps(dict(reply_sha256=hashlib.sha256(a.reply.read_bytes()).hexdigest(),
        block_sha256=hashlib.sha256(chosen.encode()).hexdigest(),arguments=arguments,adapter=adaptation),indent=2)+"\n")
    if not (a.out/"score/result.json").exists():
        subprocess.run([sys.executable,str(Path(__file__).with_name("score_source.py")),"--ddot",str(a.ddot),
                        "--tasks",str(a.tasks),"--task","products_spmm","--candidate",str(folder),"--out",str(a.out/"score")],check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("reply","out","ddot","tasks"):
        p.add_argument("--"+key,type=Path,required=True)
    evaluate(p.parse_args())
