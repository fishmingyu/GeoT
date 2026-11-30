"""Replay equal-shape routing panels under CUDA Graph, paired over features and weights."""
import argparse
import ctypes
import hashlib
import json
import sys
from pathlib import Path

# FlashInfer/vLLM JIT extension dependency on this host.
lib = Path("/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
if lib.exists():
    ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_graph_shift import GPUActivity
from routing_controls import batches
from geot.harness.runner import run_workload
from geot.traces.moe_routing import MoERecord
from geot.workloads.moe_gemm import MoEWorkload


def controls(paths, tokens, groups, seed):
    records = []
    for path in sorted(paths):
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            domain = meta["domain"]
            panel = list(batches(z["doc_offsets"], tokens, seed))[:groups]
            if len(panel) < groups:
                raise ValueError(f"{domain} only has {len(panel)} disjoint groups")
            layer_ids = sorted(int(v[6:]) for v in z.files if v.startswith("layer_"))
            for layer in (layer_ids[0], layer_ids[(len(layer_ids)-1)//2], layer_ids[-1]):
                ids = z[f"layer_{layer}"]
                for g, docs, contiguous, interleaved in panel:
                    for mode, index in (("contiguous", contiguous), ("interleaved", interleaved)):
                        name = f"{domain}_G{g}_L{layer}_{mode}_T{tokens}"
                        rec = MoERecord(name, domain, ids[index].astype(np.int64), meta["num_experts"],
                                        meta["hidden"], meta["intermediate"])
                        records.append((rec, g, layer, mode))
    return records


def main(args):
    records = controls(args.traces, args.tokens, args.groups, args.seed)
    w = MoEWorkload()
    activity = GPUActivity(torch.cuda.current_device())
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    config = {"seed": args.seed, "n_per_domain": args.groups, "tokens": args.tokens,
              "reps": args.reps, "warmup": 5, "timing_mode": "require_graph",
              "traces": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.traces},
              "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "candidates": [v.name for v in w.variants() if v.available()]}
    config_path = out / "protocol.json"
    if config_path.exists() and config != json.loads(config_path.read_text()):
        raise ValueError("protocol changed: choose a fresh output directory")
    config_path.write_text(json.dumps(config, indent=2))
    for r in range(args.rounds):
        target = out / f"round_{r}"
        target.mkdir(exist_ok=True)
        for i in np.random.default_rng([args.seed, r]).permutation(len(records)):
            rec, g, layer, mode = records[i]
            dest = target / (rec.id + ".csv")
            if dest.exists():
                continue
            # Same random dense inputs for both groupings and all domains.
            seed = int(np.random.SeedSequence([args.seed, g, layer, r]).generate_state(1)[0])
            while True:
                activity.start()
                try:
                    df = run_workload(w, [rec], seed=seed, reps=args.reps, warmup=5,
                                      cuda_graph="require", keep_samples=True, shuffle_variants=True)
                finally:
                    clean = activity.finish()
                if clean:
                    break
                print("Overlap detected: repeating", rec.id, flush=True)
            df = df.assign(group=g, layer=layer, grouping=mode, round=r, tensor_seed=seed,
                           sm_min_mhz=min(activity.clocks), sm_max_mhz=max(activity.clocks))
            temp = dest.with_suffix(".partial")
            df.to_csv(temp, index=False)
            temp.replace(dest)
    files = [out / f"round_{r}" / (rec.id + ".csv") for r in range(args.rounds) for rec, *_ in records]
    pd.concat([pd.read_csv(p, keep_default_na=False) for p in files], ignore_index=True).to_csv(out / "table.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--groups", type=int, default=8)
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--reps", type=int, default=30)
    main(p.parse_args())
