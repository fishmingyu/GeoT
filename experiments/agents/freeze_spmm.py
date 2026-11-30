"""Freeze the common seed and two source-only agent choices before timing deployment panels."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geom_latency(result, shape_ids):
    times = result.get("latency_us", {})
    if (result.get("s4_validated") is not True or result.get("status") != "done"
            or set(times) != set(shape_ids)
            or any(not math.isfinite(t) or t <= 0 for t in times.values())):
        return None
    return math.exp(mean(math.log(t) for t in times.values()))


def freeze(args):
    cal = json.loads(args.calibration.read_text())
    shapes = cal["workload_ids"]
    shared = geom_latency(cal["initial_result"], shapes)
    if shared is None or cal["seed"]["files"]["kernel.py"] != args.seed.read_text():
        raise ValueError("calibrated seed mismatch")
    def checked_score(path):
        result = json.loads(path.read_text())
        if result["task_digest"] != cal["task_digest"]:
            raise ValueError("different source tasks")
        return geom_latency(result, shapes)
    eligible = [(shared, args.seed, "seed")]
    history = []
    for label, kernel_path, score_path in args.ddot:
        kernel, result = Path(kernel_path), Path(score_path)
        latency = checked_score(result)
        history.append(dict(proposal=label, sha256=sha(kernel), source_us=latency))
        if latency is not None:
            eligible.append((latency, kernel, label))
    cost, kernel, winner = min(eligible, key=lambda x: x[0])
    jobs = [("shared_seed", args.seed, shared, "seed"),
            ("ddot_spmm", kernel, cost, winner)]
    native = json.loads(args.public_result.read_text())
    if native["success"] and args.public_kernel and args.public_score:
        public_us = checked_score(args.public_score)
        if public_us is None:
            jobs.append(("kernelagent_spmm", args.seed, shared, "S4 failure; seed fallback"))
        else:
            jobs.append(("kernelagent_spmm", args.public_kernel, public_us, "accepted"))
    elif not native["success"]:
        jobs.append(("kernelagent_spmm", args.seed, shared, "no native acceptance; seed fallback"))
    else:
        raise ValueError("native winner requires independent S4 verification")
    args.out.mkdir(parents=True, exist_ok=False)
    frozen = []
    for name, path, latency, outcome in jobs:
        dest = args.out / f"{name}.py"
        dest.write_bytes(path.read_bytes())
        frozen.append(dict(name=name, path=dest.name, sha256=sha(dest), source_us=latency,
                           relative_source_latency=latency/shared, outcome=outcome))
    manifest = dict(task_digest=cal["task_digest"], shape_ids=shapes, candidates=frozen,
                    ddot_attempts=history, native_result_sha256=sha(args.public_result))
    (args.out/"frozen.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("calibration", "seed", "public-result", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--ddot", action="append", nargs=3, metavar=("LABEL","KERNEL","SCORE"), required=True)
    p.add_argument("--public-kernel", type=Path)
    p.add_argument("--public-score", type=Path)
    freeze(p.parse_args())
