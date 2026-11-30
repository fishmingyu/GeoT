"""Export a standalone ddot source task. Only fit-domain fixtures enter the bundle."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml


def export(manifest_path, root):
    if root.exists():
        raise FileExistsError(f"expected a new task root: {root}")
    data = json.loads(manifest_path.read_text())
    inputs = [g for g in data["graphs"] if g["family"] == "ogbn-products" and g["split"] == "fit"]
    if not inputs:
        raise ValueError("no OGB products fit graphs")
    root.mkdir(parents=True)
    task = root / "products_spmm"
    task.mkdir()
    shapes, fixtures = [], {}
    for graph in inputs:
        n, m, e = graph["n_rows"], graph["n_cols"], graph["nnz"]
        src = manifest_path.parent / graph["path"]
        if hashlib.sha256(src.read_bytes()).hexdigest() != graph["sha256"]:
            raise ValueError("graph digest mismatch")
        if (n, m, e) in fixtures:
            raise ValueError("shape metadata cannot uniquely identify this source fixture")
        shutil.copyfile(src, task / src.name)
        fixtures[n, m, e] = (src.name, graph["sha256"])
        for f in (32, 64, 128, 256, 512):
            shapes.append(dict(N=n, M=m, E=e, F=f))
    spec = dict(name=task.name, interface="python_launch", interface_version="python_launch_v1_tensors",
                entry="launch", arch="sm_90a", shape_keys=["N","M","E","F"], num_inputs=5,
                kernel_language="triton", dtype="fp32", tolerance=dict(atol=1e-4,rtol=1e-4),
                shapes=dict(small=shapes[:2],full=shapes), seeds=3,
                timing=dict(warmup=5,iters_quick=10,iters_full=30))
    (task / "task.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    template = Path(__file__).with_name("spmm_reference.py").read_text()
    (task / "ref.py").write_text(template + "\n\nFIXTURES = " + repr(fixtures) + "\n")
    print(task)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/traces/graph_shift/manifest.json"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    export(a.manifest, a.out)
