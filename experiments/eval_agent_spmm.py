"""Evaluate frozen agent-generated SpMM kernels against the full E0 panel.

Each frozen file defines `launch(inputs, outputs, shape)` with
inputs = (rowptr, row, col, val, x), outputs = [out] and shape = {"N", "F", ...}
(the task format of the agent search). They are wrapped as extra variants of
the SpMM workload and timed in the same run as every built-in variant, with
the same correctness check, timing protocol and GPU exclusivity, on the same
96 inputs as E0. The report compares each agent kernel with the agents'
common seed, the libraries (cuSPARSE, GeoT CUDA, PyG), the degree-sorted row
blocks, and the oracle over the built-in variants.

    python experiments/eval_agent_spmm.py \
        --kernel seed=experiments/agent_kernels/seed_row_split.py \
        --kernel ddot_7b=experiments/agent_kernels/ddot_qwen25coder7b.py \
        --kernel ddot_30b=experiments/agent_kernels/ddot_qwen3coder30b.py \
        --out results/agent_spmm
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geot.harness.exclusive import gpu_lease  # noqa: E402
from geot.harness.metrics import _clean, static_policy  # noqa: E402
from geot.harness.runner import run_workload, to_matrix  # noqa: E402
from geot.traces import graphs as G  # noqa: E402
from geot.workloads.base import Variant  # noqa: E402
from geot.workloads.spmm import SpMMWorkload, records  # noqa: E402


def load_kernel(name: str, path: Path) -> Variant:
    spec = importlib.util.spec_from_file_location(f"agent_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def build(inp):
        out = torch.empty(inp.n_rows, inp.feat_dim, device=inp.x.device)
        shape = {"N": inp.n_rows, "F": inp.feat_dim, "M": inp.x.shape[0], "nnz": inp.col.numel()}
        args = (inp.rowptr, inp.row, inp.col, inp.val, inp.x)

        def run():
            mod.launch(args, [out], shape)
            return out
        return run
    return Variant(f"agent_{name}", build, family="agent", requires=("triton",),
                   params={"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})


class AgentSpMM(SpMMWorkload):
    def __init__(self, extra):
        self.extra = extra

    def variants(self):
        return super().variants() + self.extra


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kernel", action="append", required=True, help="NAME=PATH of a frozen launch() file")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--gpu-lock", default="results/gpu.lock")
    args = p.parse_args(argv)
    extra = [load_kernel(*k.split("=", 1)[0:1], Path(k.split("=", 1)[1])) for k in args.kernel]
    gs = G.default_suite("small") + [G.load_ogb("ogbn-arxiv"), G.load_ogb("ogbn-products")]
    gs += [G.crystal_radius_graph("Si", 64_000, 5.0), G.crystal_radius_graph("Cu", 32_000, 5.0),
           G.crystal_radius_graph("Fe", 54_000, 6.0), G.crystal_radius_graph("NaCl", 64_000, 6.0),
           G.water_box_graph(20_000, 5.0)]
    recs = records(gs, (32, 64, 128, 256))
    args.out.mkdir(parents=True, exist_ok=True)
    with gpu_lease(args.gpu_lock or None):
        df = run_workload(AgentSpMM(extra), recs, reps=args.reps, exclusive_wait_s=900)
    df.to_csv(args.out / "table.csv", index=False)

    T, ids, names = to_matrix(df)
    T = _clean(T)
    src = df.drop_duplicates("input_id").set_index("input_id").loc[ids]
    builtin = [j for j, n in enumerate(names) if not n.startswith("agent_")]
    rowblock = [j for j, n in enumerate(names) if n.startswith("tr_rowblock")]
    libs = {"cusparse_csr": "cuSPARSE", "geot_cuda_coo": "GeoT CUDA COO", "pyg_torch_sparse": "PyG torch_sparse"}
    oracle = T[:, builtin].min(1)
    rb = T[:, rowblock].min(1)
    summary = {"n_inputs": len(ids), "kernels": {v.name: v.params for v in extra}, "by_family": {}, "overall": {}}

    def gaps(mask):
        o = oracle[mask]
        out = {}
        for v in extra:
            j = names.index(v.name)
            s = static_policy(T[mask][:, [j]], 0, o)
            ok = df[(df.variant == v.name) & df.input_id.isin(np.array(ids)[mask])]
            out[v.name] = {"gap_vs_builtin_oracle": s["gap"], "p90": s["p90_ratio"], "fail_rate": s["fail_rate"],
                           "correct": int((ok.status == "ok").sum()), "of": int(len(ok)),
                           "speedup_vs_seed": float(np.exp(np.mean(np.log(T[mask, names.index("agent_seed")] / T[mask, j]))))
                           if "agent_seed" in names and v.name != "agent_seed" else None,
                           "beats_rowblocks_on": int((T[mask, j] < rb[mask]).sum())}
        for lib, label in libs.items():
            out[label] = {"gap_vs_builtin_oracle": static_policy(T[mask][:, [names.index(lib)]], 0, o)["gap"]}
        out["row blocks (best config per input)"] = {"gap_vs_builtin_oracle": float(np.exp(np.mean(np.log(rb[mask] / o))) - 1)}
        return out

    summary["overall"] = gaps(np.ones(len(ids), bool))
    for fam in sorted(src.source.unique()):
        summary["by_family"][fam] = gaps((src.source == fam).to_numpy())
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["overall"], indent=1))
    for fam, d in summary["by_family"].items():
        print(fam, {k: round(v["gap_vs_builtin_oracle"], 3) for k, v in d.items()})


if __name__ == "__main__":
    main()
