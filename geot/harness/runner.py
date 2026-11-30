"""Run every variant of a workload over a set of records.

Produces a long-form table (one row per input x variant) with the timing,
correctness and dispatcher features. `to_matrix` pivots it into the
[n_inputs, n_variants] array that `geot.harness.metrics` consumes; incorrect
or failed entries become +inf there.
"""
from __future__ import annotations

import gc
import math
import time
import traceback
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from .correctness import check_close
from .exclusive import other_gpu_processes, wait_for_exclusive
from .timing import capture_graph, time_kernel


def run_workload(
    workload,
    records: Iterable[Any],
    variant_names: Sequence[str] | None = None,
    device: str | torch.device = "cuda",
    seed: int = 0,
    warmup: int = 5,
    reps: int = 30,
    verbose: bool = True,
    cuda_graph: str = "off",
    shuffle_variants: bool = False,
    keep_samples: bool = False,
    exclusive_wait_s: float = 0.0,
):
    """Return a long-form pandas DataFrame, one row per (input, variant).

    cuda_graph: "off" times eager calls; "prefer" times CUDA-graph replay and
    falls back to eager for variants that cannot be captured (the row's
    `timing_mode` says which); "require" marks uncapturable variants as
    failed. Graph replay output is checked against the reference too.

    Every measurement records whether another process held a context on the
    GPU before or after it (`contended`, `other_pids`). With
    `exclusive_wait_s > 0` the runner waits up to that long for the GPU to be
    free before timing, and retries a contended measurement up to twice.
    """
    assert cuda_graph in ("off", "prefer", "require"), cuda_graph
    import pandas as pd

    device = torch.device(device)
    variants = [v for v in workload.variants() if v.available()]
    if variant_names is not None:
        wanted = set(variant_names)
        variants = [v for v in variants if v.name in wanted]
    rows = []
    rng = np.random.default_rng(seed)
    for i, rec in enumerate(records):
        rid = workload.record_id(rec)
        feats = workload.features(rec)
        t0 = time.time()
        inp = workload.materialize(rec, device, seed=seed + i)
        ref = workload.reference(inp)
        order = rng.permutation(len(variants)) if shuffle_variants else range(len(variants))
        for j in order:
            v = variants[j]
            row = {"input_id": rid, "source": workload.record_source(rec), "variant": v.name,
                   "family": v.family, **feats}
            if not v.applicable(inp):
                rows.append({**row, "time_ms": math.inf, "p90_ms": math.inf, "correct": False,
                             "status": "unsupported"})
                continue
            try:
                fn = v.build(inp)
                out = fn()
                torch.cuda.synchronize(device)
                rtol, atol = workload.tolerance(inp, v)
                chk = check_close(out, ref, rtol, atol)
                del out
                if not chk.ok:
                    rows.append({**row, "time_ms": math.inf, "p90_ms": math.inf, "correct": False,
                                 "max_abs_err": chk.max_abs_err, "max_rel_err": chk.max_rel_err,
                                 "status": f"wrong {chk.msg}".strip()})
                    continue
                mode, timed, graph_err = "eager", fn, ""
                if cuda_graph != "off":
                    try:
                        graph, static_out = capture_graph(fn)
                        graph.replay()
                        torch.cuda.synchronize(device)
                        gchk = check_close(static_out, ref, rtol, atol)
                        if not gchk.ok:
                            raise RuntimeError(f"graph replay output wrong {gchk.msg}".strip())
                        mode, timed = "graph", graph.replay
                    except Exception as exc:
                        graph_err = f"{type(exc).__name__}: {str(exc).splitlines()[0][:120] if str(exc) else ''}"
                        torch.cuda.synchronize(device)
                        if cuda_graph == "require":
                            rows.append({**row, "time_ms": math.inf, "p90_ms": math.inf, "correct": True,
                                         "status": f"no_graph {graph_err}", "timing_mode": "none"})
                            continue
                for _attempt in range(3):
                    before = wait_for_exclusive(device, exclusive_wait_s)
                    t = time_kernel(timed, warmup=warmup, reps=reps, device=device)
                    after = other_gpu_processes(device)
                    others = sorted(set(before) | set(after))
                    if not others or exclusive_wait_s <= 0:
                        break
                rows.append({**row, "time_ms": t.median_ms, "p90_ms": t.p90_ms, "correct": True,
                             "contended": bool(others), "other_pids": ",".join(map(str, others)),
                             **({"samples_ms": t.samples_ms} if keep_samples else {}),
                             "max_abs_err": chk.max_abs_err, "max_rel_err": chk.max_rel_err,
                             "status": "ok", "timing_mode": mode, "graph_error": graph_err})
            except torch.cuda.OutOfMemoryError:
                rows.append({**row, "time_ms": math.inf, "p90_ms": math.inf, "correct": False,
                             "status": "oom"})
            except Exception as exc:  # unsupported shape, compile failure, ...
                msg = f"error {type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}"
                if verbose > 1:
                    traceback.print_exc()
                rows.append({**row, "time_ms": math.inf, "p90_ms": math.inf, "correct": False,
                             "status": msg})
            finally:
                fn = timed = graph = static_out = None
                torch.cuda.empty_cache()
        del inp, ref
        gc.collect()
        torch.cuda.empty_cache()
        if verbose:
            done = [r for r in rows if r["input_id"] == rid]
            ok = [r for r in done if r["status"] == "ok"]
            best = min(ok, key=lambda r: r["time_ms"]) if ok else None
            best_s = f"best={best['variant']} {best['time_ms']:.4f}ms" if best else "no correct variant"
            print(f"[{i}] {rid}: {len(ok)}/{len(done)} ok, {best_s} ({time.time() - t0:.1f}s)", flush=True)
    return pd.DataFrame(rows)


def to_matrix(df) -> tuple[np.ndarray, list[str], list[str]]:
    """Long table -> (T [n_inputs, n_variants], input_ids, variant_names)."""
    from .metrics import _clean

    valid = df["time_ms"].astype(float)
    if "status" in df:
        valid = valid.where(df["status"] == "ok", np.inf)
    if "correct" in df:
        valid = valid.where(df["correct"] == True, np.inf)
    piv = df.assign(time_ms=valid).pivot(index="input_id", columns="variant", values="time_ms")
    piv = piv.reindex(index=list(dict.fromkeys(df["input_id"])))
    return _clean(piv.to_numpy()), list(piv.index), list(piv.columns)
