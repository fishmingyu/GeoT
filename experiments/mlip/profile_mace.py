"""Feasibility: where does a MACE force evaluation spend GPU time, and does the best backend depend on the structure?

MACE's interaction block gathers source-node features per edge, applies a
channel-wise equivariant tensor product with the edge spherical harmonics
and radial weights, and scatter-sums the messages to the destination atoms.
MACE 0.3.17 offers three implementations of that block:

  e3nn        gather + e3nn tensor product + torch scatter_sum;
  cueq        gather + cuEquivariance channel-wise tensor product + scatter_sum;
  cueq_fused  one cuEquivariance segmented polynomial with input / output
              indices (gather, tensor product and scatter fused).

The model is MACE-OFF23-medium shaped with random weights (r_max 5 A, 8
Bessel functions, l_max 3, 2 interactions, hidden 128x0e+128x1o,
correlation 3); the cost depends on shapes, not on trained values. Inputs
span the structure classes MLIP workloads mix: batches of small molecules
(rMD17 frames), periodic crystals (Si diamond, Cu fcc) and liquid water.
For every input and backend the script times energy + forces (forward and
autograd backward, the per-step cost of molecular dynamics) and, for the
unfused backends, splits GPU kernel time into graph indexing (gather,
scatter, index_add), GEMM, cuEquivariance kernels and the rest.

    PYTHONPATH=<mace, e3nn, cuequivariance> python experiments/mlip/profile_mace.py \
        --rmd17 data/traces/graph_shift/sources --out results/mlip/profile_mace
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

Z = [1, 6, 7, 8, 14, 29]                                  # H C N O Si Cu
CATS = [("graph indexing", ("index_select", "indexselect", "index_add", "indexfunc", "scatter", "gather")),
        ("cuequivariance", ("cuequivariance", "segmented", "tensor_product", "uniform_1d", "cueq", "kernel_naive",
                            "polynomial", "batch_linear", "fused_tp")),
        ("gemm", ("gemm", "xmma", "cutlass", "sm90", "sm80", "ampere", "hopper", "matmul"))]


# ----------------------------------------------------------------------------- structures
def molecules(src: Path, name: str, frames: int, seed: int = 0):
    import ase

    z = np.load(src / f"rmd17_{name}_train_01.npz")
    idx = np.random.default_rng(seed).choice(len(z["coords"]), frames, replace=False)
    return [ase.Atoms(numbers=z["nuclear_charges"], positions=z["coords"][i]) for i in idx]


def crystal(kind: str, reps: int, seed: int = 0):
    from ase.build import bulk

    a = bulk("Si", "diamond", a=5.43, cubic=True) if kind == "Si" else bulk("Cu", "fcc", a=3.61, cubic=True)
    a = a.repeat((reps, reps, reps))
    a.positions += np.random.default_rng(seed).normal(0, 0.05, a.positions.shape)
    return [a]


def water(n_mol: int, seed: int = 0):
    """Liquid water at about 1 g/cm^3: molecules on a jittered cubic grid with random orientations."""
    import ase
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(seed)
    box = (n_mol / 0.0334) ** (1 / 3)
    k = int(np.ceil(n_mol ** (1 / 3)))
    grid = (np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3)[:n_mol] + 0.5) * box / k
    oh = 0.9572
    ang = np.deg2rad(104.52)
    local = np.array([[0, 0, 0], [oh, 0, 0], [oh * np.cos(ang), oh * np.sin(ang), 0]])
    pos, num = [], []
    for c in grid:
        r = Rotation.random(random_state=rng.integers(1 << 31)).as_matrix()
        pos.append(c + rng.normal(0, 0.2, 3) + local @ r.T)
        num += [8, 1, 1]
    return [ase.Atoms(numbers=num, positions=np.concatenate(pos), cell=[box] * 3, pbc=True)]


def inputs(src: Path):
    return {"aspirin_x32": molecules(src, "aspirin", 32), "aspirin_x256": molecules(src, "aspirin", 256),
            "ethanol_x256": molecules(src, "ethanol", 256), "si_4k": crystal("Si", 8), "si_32k": crystal("Si", 16),
            "cu_4k": crystal("Cu", 10), "water_3k": water(1000), "water_30k": water(10000)}


# ----------------------------------------------------------------------------- model and data
def build(backend: str, device, avg_neighbors: float):
    from e3nn import o3
    from mace import modules
    from mace.modules.wrapper_ops import CuEquivarianceConfig, OEQConfig

    torch.manual_seed(0)
    cueq, oeq = None, None
    if backend == "oeq_fused":                                # OpenEquivariance fused conv with atomic scatter
        oeq = OEQConfig(enabled=True, optimize_channelwise=True, conv_fusion="atomic")
        if not oeq.enabled:
            raise RuntimeError("openequivariance is not importable")
    if backend.startswith("cueq"):
        cueq = CuEquivarianceConfig(enabled=True, layout="ir_mul", group="O3_e3nn", optimize_all=True,
                                    conv_fusion=backend == "cueq_fused")
    block = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
    model = modules.MACE(r_max=5.0, num_bessel=8, num_polynomial_cutoff=5, max_ell=3, interaction_cls=block,
                         interaction_cls_first=block, num_interactions=2, num_elements=len(Z),
                         hidden_irreps=o3.Irreps("128x0e+128x1o"), MLP_irreps=o3.Irreps("16x0e"),
                         atomic_energies=np.zeros(len(Z)), avg_num_neighbors=avg_neighbors, atomic_numbers=Z,
                         correlation=3, gate=torch.nn.functional.silu, cueq_config=cueq,
                         **({"oeq_config": oeq} if oeq is not None else {}))
    return model.to(device).float().eval()


def batch_of(atoms_list, device):
    from mace import data, tools
    from mace.tools import torch_geometric

    table = tools.AtomicNumberTable(Z)
    ds = [data.AtomicData.from_config(data.config_from_atoms(a), z_table=table, cutoff=5.0) for a in atoms_list]
    b = next(iter(torch_geometric.dataloader.DataLoader(ds, batch_size=len(ds), shuffle=False)))
    return b.to(device).to_dict()


def categorize(name: str) -> str:
    low = name.lower()
    for cat, keys in CATS:
        if any(k in low for k in keys):
            return cat
    return "other"


def breakdown(fn, reps=5):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    cats, kernels = {}, {}
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", 0) or getattr(e, "self_cuda_time_total", 0)
        if t <= 0 or getattr(e, "device_type", None) is None:
            continue
        if str(e.device_type) not in ("DeviceType.CUDA", "cuda"):
            continue
        cats[categorize(e.key)] = cats.get(categorize(e.key), 0) + t
        kernels[e.key] = kernels.get(e.key, 0) + t
    total = sum(cats.values())
    top = sorted(kernels.items(), key=lambda kv: -kv[1])[:8]
    return {k: v / total for k, v in cats.items()}, [(k[:90], round(v / total, 3)) for k, v in top]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rmd17", type=Path, required=True)
    p.add_argument("--backends", nargs="+", default=["e3nn", "cueq", "cueq_fused"])
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu-lock", default="results/gpu.lock")
    args = p.parse_args(argv)
    from geot.harness.exclusive import gpu_lease, wait_for_exclusive
    from geot.harness.timing import time_kernel

    dev = torch.device("cuda")
    structures = inputs(args.rmd17)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with gpu_lease(args.gpu_lock or None):
        wait_for_exclusive(dev, 1800)
        batches = {k: batch_of(v, dev) for k, v in structures.items()}
        for name, b in batches.items():
            n_atoms, n_edges = int(b["positions"].shape[0]), int(b["edge_index"].shape[1])
            print(f"{name}: {n_atoms} atoms, {n_edges} edges, {n_edges / n_atoms:.1f} neighbours/atom", flush=True)
        for backend in args.backends:
            try:
                model = build(backend, dev, 20.0)
            except Exception as exc:  # noqa: BLE001
                print(f"{backend}: cannot build ({type(exc).__name__}: {exc})", flush=True)
                continue
            for name, b in batches.items():
                fn = lambda: model(dict(b), training=False, compute_force=True)  # noqa: E731
                try:
                    out = fn()
                    assert torch.isfinite(out["forces"]).all()
                    t = time_kernel(fn, warmup=3, reps=args.reps, min_warmup_ms=200, flush=False)
                    cats, top = breakdown(fn) if backend != "cueq_fused" or name == "water_30k" else ({}, [])
                except Exception as exc:  # noqa: BLE001
                    print(f"{backend} {name}: failed ({type(exc).__name__}: {str(exc)[:200]})", flush=True)
                    continue
                n_atoms, n_edges = int(b["positions"].shape[0]), int(b["edge_index"].shape[1])
                row = dict(backend=backend, input=name, atoms=n_atoms, edges=n_edges, ms=t.median_ms,
                           us_per_atom=1e3 * t.median_ms / n_atoms, **{f"share_{k.replace(' ', '_')}": round(v, 3) for k, v in cats.items()})
                rows.append(row)
                print(json.dumps(row), flush=True)
                if top:
                    print("   top kernels:", top[:5], flush=True)
            model = None
            torch.cuda.empty_cache()
    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "profile.csv", index=False)
    print(df.pivot(index="input", columns="backend", values="ms").round(2).to_string())


if __name__ == "__main__":
    main()
