"""Measure the public graph panels, shuffling input and candidate order each round."""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pynvml as nv
import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geot.harness.runner import run_workload
from geot.harness.timing import clock_status
from geot.traces.graphs import Graph
from geot.workloads.spmm import SpMMRecord, SpMMWorkload


class GPUActivity:
    def __init__(self, device):
        nv.nvmlInit()
        self.handle = nv.nvmlDeviceGetHandleByUUID(str(torch.cuda.get_device_properties(device).uuid))
        self.stop = threading.Event()
        self.busy = False
        self.clocks = []

    def other_processes(self):
        return [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
                if p.pid != os.getpid()]

    def monitor(self):
        while not self.stop.is_set():
            self.busy |= bool(self.other_processes())
            self.clocks.append(nv.nvmlDeviceGetClockInfo(self.handle, nv.NVML_CLOCK_SM))
            self.stop.wait(0.2)

    def start(self):
        while self.other_processes():
            time.sleep(3)
        self.busy = False
        self.clocks = []
        self.stop.clear()
        self.thread = threading.Thread(target=self.monitor)
        self.thread.start()

    def finish(self):
        self.stop.set()
        self.thread.join()
        return not (self.busy or self.other_processes())


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def benchmark(args):
    manifest = json.loads(args.manifest.read_text())
    inputs = []
    for entry in manifest["graphs"]:
        path = args.manifest.parent / entry["path"]
        if fingerprint(path) != entry["sha256"]:
            raise ValueError(f"graph digest mismatch in {path}")
        with np.load(path) as data:
            g = Graph(entry["name"], entry["family"], data["rowptr"], data["col"], int(data["n_cols"]))
        for width in args.feat:
            inputs.append((SpMMRecord(g, width), entry))
    if args.frozen:
        from agents.frozen_spmm import FrozenSpMM
        w = FrozenSpMM(args.frozen, args.only)
    else:
        w = SpMMWorkload()
    activity = GPUActivity(torch.cuda.current_device())
    args.out.mkdir(parents=True, exist_ok=True)
    config_path = args.out / "protocol.json"
    config = dict(manifest_sha256=fingerprint(args.manifest), widths=args.feat,
                  seed=args.seed, reps=args.reps, warmup=args.warmup,
                  gpu=nv.nvmlDeviceGetUUID(activity.handle), hardware=torch.cuda.get_device_name(),
                  torch=torch.__version__, triton=triton.__version__, cuda=torch.version.cuda,
                  candidates=[v.name for v in w.variants() if v.available()])
    config["rounds"] = args.rounds
    config["first_round"] = args.first_round
    if args.only:
        if args.only not in config["candidates"]:
            raise ValueError(f"requested implementation is unavailable: {args.only}")
        config["candidates"] = [args.only]
    if args.frozen:
        config["frozen_sha256"] = fingerprint(args.frozen)
    extension = Path("geot/_C.so")
    if extension.exists():
        config["extension_sha256"] = fingerprint(extension)
    sources = [Path(__file__), *Path("geot/harness").glob("*.py"),
               *Path("geot/workloads/spmm").glob("*.py")]
    config["implementation"] = {p.name if p.is_absolute() else str(p): fingerprint(p) for p in sources}
    if config_path.exists() and config != json.loads(config_path.read_text()):
        raise ValueError("protocol changed: choose a fresh output directory")
    config_path.write_text(json.dumps(config, indent=2))
    round_numbers = range(args.first_round, args.first_round + args.rounds)
    for r in round_numbers:
        folder = args.out / f"round_{r}"
        folder.mkdir(exist_ok=True)
        order = np.random.default_rng([args.seed, r]).permutation(len(inputs))
        for i in order:
            rec, info = inputs[i]
            path = folder / (rec.id + ".csv")
            if path.exists():
                continue
            tensor_index = info.get("tensor_group")
            if tensor_index is None:
                tensor_index = int(i)
            else:
                tensor_index = tensor_index * len(args.feat) + args.feat.index(rec.feat_dim)
            tensor_seed = int(np.random.SeedSequence([args.seed, r, tensor_index]).generate_state(1)[0])
            while True:
                activity.start()
                try:
                    df = run_workload(w, [rec], variant_names=[args.only] if args.only else None,
                                      seed=tensor_seed, reps=args.reps, warmup=args.warmup,
                                      shuffle_variants=True, keep_samples=True)
                finally:
                    uncontended = activity.finish()
                if uncontended and not df.get("contended", pd.Series(dtype=bool)).eq(True).any():
                    break
                print("Discarding record due to overlapping GPU process", rec.id, flush=True)
            df["round"] = r
            df["tensor_seed"] = tensor_seed
            df["split"] = info["split"]
            df["unit"] = info["unit"]
            if "treatment" in info:
                df["treatment"] = info["treatment"]
            df["sm_min_mhz"] = min(activity.clocks)
            df["sm_max_mhz"] = max(activity.clocks)
            temp = path.with_suffix(".partial")
            df.to_csv(temp, index=False)
            temp.replace(path)
    paths = [args.out / f"round_{r}" / (rec.id + ".csv") for r in round_numbers for rec, _ in inputs]
    table = pd.concat([pd.read_csv(path, keep_default_na=False) for path in paths], ignore_index=True)
    table.to_csv(args.out / "table.csv", index=False)
    (args.out / "clock.json").write_text(json.dumps(clock_status(), indent=2))
    print(f"Completed {len(table)} input-variant measurements", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/traces/graph_shift/manifest.json"))
    p.add_argument("--frozen", type=Path, help="include hash-checked, source-selected agent implementations")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=4181)
    p.add_argument("--feat", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--first-round", type=int, default=0)
    p.add_argument("--only", help="time one candidate in this process")
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    benchmark(p.parse_args())
