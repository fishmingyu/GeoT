"""Bundle the measurement rows behind paper_mlip/ from local result directories.

  baselines.csv              experiments/mlip/baselines_mace.py (e3nn, cueq, fused cueq) + --backends oeq_fused
  step_final.csv             experiments/mlip/megakernel/check_step.py (energy + forces, final kernels)
  step_large.csv             the same with --no-check on 9,000-32,768 atoms (timing only)
  forward_v0.csv             experiments/mlip/megakernel/check_full.py (energy only)
  md_throughput_*.json       experiments/mlip/megakernel/md_nve.py --providers kernel e3nn cueq_fused oeq_fused
  md_nve_aspirin8.json       experiments/mlip/megakernel/md_nve.py (2,000-step NVE run)
  schedule_sweep.csv         experiments/mlip/megakernel/schedule_sweep.py
  flops.csv                  experiments/mlip/flops_mace.py
  conv_schedules.csv         experiments/mlip/conv_schedules.py

    python paper_mlip/prepare_evidence.py --results results/mlip
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results/mlip"))
    a = p.parse_args()
    ev, r = HERE / "evidence", a.results
    ev.mkdir(exist_ok=True)
    base = pd.concat([pd.read_csv(r / "baselines_mace/baselines.csv"), pd.read_csv(r / "baselines_mace_oeq/baselines.csv")])
    base.to_csv(ev / "baselines.csv", index=False)
    for src, dst in [("megakernel/check_step_final.csv", "step_final.csv"), ("megakernel/check_step_large.csv", "step_large.csv"), ("megakernel/check_full_v0.csv", "forward_v0.csv"),
                     ("megakernel/schedule_sweep.csv", "schedule_sweep.csv"), ("flops_mace.csv", "flops.csv"),
                     ("conv_schedules/conv_schedules.csv", "conv_schedules.csv"), ("megakernel/md_nve_aspirin8.json", "md_nve_aspirin8.json")]:
        shutil.copy(r / src, ev / dst)
    for c in (8, 32, 128):
        shutil.copy(r / f"megakernel/md_throughput_aspirin{c}.json", ev / f"md_throughput_aspirin{c}.json")
    print(sorted(x.name for x in ev.iterdir()))


if __name__ == "__main__":
    main()
