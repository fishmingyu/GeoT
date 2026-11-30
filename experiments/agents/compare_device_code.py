"""Compare source-task Triton device programs independently of paths and debug information."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess


def kernels(score):
    groups={}
    section_pattern=re.compile(r"^\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+[\da-fA-F]+\s+([\da-fA-F]+)\s+([\da-fA-F]+)")
    for cubin in sorted((score/"runtime-cache/triton").glob("*/*.cubin")):
        data=cubin.read_bytes()
        sections={}
        headers=subprocess.run(["readelf","-SW",str(cubin)],capture_output=True,text=True,check=True).stdout
        for line in headers.splitlines():
            match=section_pattern.match(line)
            if match is None:
                continue
            name,kind,offset,size=match.groups()
            if name.startswith((".text.",".nv.constant",".nv.shared")):
                first,length=int(offset,16),int(size,16)
                content=None if kind=="NOBITS" else hashlib.sha256(data[first:first+length]).hexdigest()
                sections[name]=[length,content]
        if not any(k.startswith(".text.") for k in sections):
            raise ValueError(f"missing machine instructions in {cubin}")
        meta=json.loads(cubin.with_suffix(".json").read_text())
        resources={k:v for k,v in meta.items() if k in ["target","num_warps","num_ctas","cluster_dims","shared",
                    "tmem_size","global_scratch_size","global_scratch_align","profile_scratch_size","profile_scratch_align"]}
        groups.setdefault(cubin.stem,[]).append(dict(sections=sections,resources=resources))
    if not groups:
        raise ValueError("no compiled Triton programs")
    return {name:sorted(items,key=lambda v:json.dumps(v,sort_keys=True)) for name,items in groups.items()}


def driver(source):
    result={}
    for f in sorted(source.glob("*.py")):
        module=ast.parse(f.read_text())
        # Triton kernels are covered by the code-section comparison. The remaining
        # Python nodes determine grids, argument selection, helper calls and allocations.
        kept=[]
        for node in module.body:
            if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):
                continue
            if isinstance(node,ast.FunctionDef) and any(ast.unparse(d)=="triton.jit" for d in node.decorator_list):
                continue
            kept.append(node)
        tree=ast.Module(body=kept,type_ignores=[])
        result[f.name]=hashlib.sha256(ast.dump(tree).encode()).hexdigest()
    return result


def compare(seed_score,score,seed_source,source):
    seed,candidate=kernels(seed_score),kernels(score)
    a,b=driver(seed_source),driver(source)
    return dict(same_device_sections=seed==candidate,same_host_ast=a==b,seed_host=a,candidate_host=b,
                seed_programs=seed,candidate_programs=candidate)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("seed-score","score","seed-source","source","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    report=compare(a.seed_score,a.score,a.seed_source,a.source)
    a.out.write_text(json.dumps(report,indent=2)+"\n")
    print("machine code and launch metadata:",report["same_device_sections"],"host code:",report["same_host_ast"])
