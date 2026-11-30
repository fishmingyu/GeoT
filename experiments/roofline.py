"""How close is the best known kernel to the hardware ceiling?

For each E0 table, every correct measurement is converted to a speed-of-light
fraction (see geot/harness/roofline.py) using the workload's byte / FLOP model
and peaks measured on this GPU. The per-input oracle's fraction says how much
headroom any new kernel could still find; a library's fraction says how far
that library is from the ceiling.

    python experiments/roofline.py results/v2/e0_spmm/table.csv results/v2/e0_moe/table.csv \
        results/v2/e0_attn/table.csv --peaks results/v2/peaks.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geot.harness.roofline import sol_fraction  # noqa: E402
from geot.workloads import get_workload  # noqa: E402

# workload -> (detecting column, FLOP peak used, extra grouping column, baselines to report)
SPEC = {
    "spmm": ("nnz", "fp32_flops", None, ["cusparse_csr", "pyg_torch_sparse", "geot_cuda_coo"]),
    "moe": ("assignments", "bf16_flops", "tokens", ["vllm_fused_experts", "vllm_fused_experts_h100sxm_table"]),
    "attn": ("kv_total", "bf16_flops", "batch", ["flashinfer_tc", "vllm_fa3"]),
}


def load_peaks(path: Path | None) -> dict:
    if path and path.exists():
        return json.loads(path.read_text())
    from geot.harness.roofline import measure_peaks
    peaks = measure_peaks()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(peaks, indent=2))
    return peaks


def analyze(table: Path, peaks: dict) -> dict:
    df = pd.read_csv(table, keep_default_na=False)
    name = next(w for w, (col, *_rest) in SPEC.items() if col in df.columns)
    _, flops_key, by, baselines = SPEC[name]
    w = get_workload(name)
    ok = df[df["status"] == "ok"].copy()
    models = [w.roofline(r) for r in ok.to_dict("records")]
    t = ok["time_ms"].astype(float).to_numpy()
    ok["sol_frac"] = [sol_fraction(m, ti, peaks, flops_key) for m, ti in zip(models, t)]
    ok["sol_frac_noreuse"] = [sol_fraction(m, ti, peaks, flops_key, reuse=False) for m, ti in zip(models, t)]
    has_l2 = any("l2_bytes" in m for m in models)
    best = ok.loc[ok.groupby("input_id")["time_ms"].idxmin()]
    if name == "moe":
        best = best.assign(source=best["source"].str.split("/").str[1])  # phase
    keys = ["source"] + ([by] if by else [])
    rows = []
    for key, g in best.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        row = {"group": " / ".join(f"{k}={v:g}" if isinstance(v, float) else str(v) for k, v in zip(keys, key)),
               "n": len(g), "oracle_sol_p10": float(g.sol_frac.quantile(0.1)),
               "oracle_sol_p50": float(g.sol_frac.median()), "oracle_sol_p90": float(g.sol_frac.quantile(0.9))}
        if has_l2:
            row["oracle_noreuse_p50"] = float(g.sol_frac_noreuse.median())
        ids = set(g["input_id"])
        for b in baselines:
            sb = ok[(ok.variant == b) & ok.input_id.isin(ids)]
            row[f"{b}_sol_p50"] = float(sb.sol_frac.median()) if len(sb) else float("nan")
        rows.append(row)
    return {"workload": name, "table": str(table), "flops_peak": flops_key, "groups": rows,
            "oracle_sol_p50_all": float(best.sol_frac.median()),
            "oracle_noreuse_p50_all": float(best.sol_frac_noreuse.median()) if has_l2 else None}


def to_markdown(res: dict) -> str:
    rows = res["groups"]
    base = [k for k in rows[0] if k.endswith("_sol_p50") and not k.startswith("oracle")]
    l2 = "oracle_noreuse_p50" in rows[0]
    head = ("| group | n | oracle p10 / p50 / p90 | " + ("oracle vs. no-reuse ceiling p50 | " if l2 else "")
            + " | ".join(b[:-8] + " p50" for b in base) + " |\n")
    head += "| --- " * (3 + l2 + len(base)) + "|\n"
    body = "".join(
        f"| {r['group']} | {r['n']} | {r['oracle_sol_p10']:.2f} / {r['oracle_sol_p50']:.2f} / {r['oracle_sol_p90']:.2f} | "
        + (f"{r['oracle_noreuse_p50']:.2f} | " if l2 else "")
        + " | ".join(f"{r[b]:.2f}" for b in base) + " |\n" for r in rows)
    return f"**{res['workload']}** (fraction of speed of light; 1.0 = at the ceiling)\n\n" + head + body


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tables", nargs="+")
    p.add_argument("--peaks", default=None, help="JSON of measured peaks (measured and saved if missing)")
    p.add_argument("--out", default=None, help="write all results as JSON here")
    args = p.parse_args(argv)
    peaks = load_peaks(Path(args.peaks) if args.peaks else None)
    print(f"peaks: HBM {peaks['hbm_bytes_per_s'] / 1e12:.2f} TB/s, L2 {peaks['l2_bytes_per_s'] / 1e12:.2f} TB/s, "
          f"bf16 {peaks['bf16_flops'] / 1e12:.0f} TFLOPS, "
          f"fp32 {peaks['fp32_flops'] / 1e12:.0f} TFLOPS on {peaks.get('gpu', '?')}\n")
    results = [analyze(Path(t), peaks) for t in args.tables]
    for r in results:
        print(to_markdown(r))
    if args.out:
        Path(args.out).write_text(json.dumps({"peaks": peaks, "results": results}, indent=2))


if __name__ == "__main__":
    main()
