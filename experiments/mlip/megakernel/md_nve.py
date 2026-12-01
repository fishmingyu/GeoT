"""End-to-end NVE molecular dynamics with the generated MACE kernels, against MACE's own forces.

A batch of isolated molecules (rMD17 frames) is integrated with velocity
Verlet entirely on the GPU: per step the neighbour list is rebuilt from the
precomputed intra-molecular pair list (pairs within r_max, receiver-sorted
CSR), energies and forces come either from the two generated kernel launches
or from MACE's e3nn model with autograd, and positions / velocities are
updated. Reports the total-energy drift of both force providers over the run
(energy conservation is a direct check that the forces are the gradient of
the energy), the deviation between the two trajectories, and the wall time
per MD step.

    PYTHONPATH=<mace, e3nn> python experiments/mlip/megakernel/md_nve.py \
        --rmd17 data/traces/graph_shift/sources --molecule aspirin --copies 8 --steps 2000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2])]
from codegen_step import STEP_ORDER, WEIGHT_ORDER, build_step_spec, load_step  # noqa: E402
from profile_mace import Z, batch_of, build  # noqa: E402


class System:
    def __init__(self, src: Path, molecule: str, copies: int, r_max: float, dev, seed=0):
        from ase.data import atomic_masses

        z = np.load(src / f"rmd17_{molecule}_train_01.npz")
        rng = np.random.default_rng(seed)
        frames = rng.choice(len(z["coords"]), copies, replace=False)
        nat = len(z["nuclear_charges"])
        pos = np.concatenate([z["coords"][f] + 50.0 * i for i, f in enumerate(frames)])   # far apart: no inter-molecular edges
        self.n = nat * copies
        self.pos = torch.tensor(pos, dtype=torch.float64, device=dev)
        numbers = np.tile(z["nuclear_charges"], copies)
        self.mass = torch.tensor(atomic_masses[numbers], dtype=torch.float64, device=dev)[:, None]
        self.elem = torch.tensor([Z.index(int(k)) for k in numbers], dtype=torch.int32, device=dev)
        self.batch = torch.repeat_interleave(torch.arange(copies, device=dev), nat).int()
        self.n_graphs = copies
        # all ordered intra-molecular pairs, sorted by (receiver, sender)
        a, b = np.meshgrid(np.arange(nat), np.arange(nat), indexing="ij")
        keep = a != b
        rcv = np.concatenate([a[keep] + i * nat for i in range(copies)])
        snd = np.concatenate([b[keep] + i * nat for i in range(copies)])
        order = np.lexsort((snd, rcv))
        self.prcv = torch.tensor(rcv[order], device=dev)
        self.psnd = torch.tensor(snd[order], device=dev)
        self.r_max = r_max
        import ase

        atoms = [ase.Atoms(numbers=z["nuclear_charges"], positions=pos[i * nat:(i + 1) * nat]) for i in range(copies)]
        self.template = batch_of(atoms, dev)          # MACE's own batch for the same molecules; edges replaced per step

    def graph(self, pos):
        d = pos[self.prcv] - pos[self.psnd]
        m = d.norm(dim=1) < self.r_max
        rcv, snd = self.prcv[m], self.psnd[m]
        rowptr = torch.zeros(self.n + 1, dtype=torch.int32, device=pos.device)
        rowptr[1:] = torch.cumsum(torch.bincount(rcv, minlength=self.n), 0).int()
        return rcv, snd, rowptr


def kernel_forces(ext, W, WB, sysm, pos, gf, gb):
    rcv, snd, rowptr = sysm.graph(pos)
    p32 = pos.float().contiguous()
    shift = torch.zeros(snd.shape[0], 3, device=pos.device)
    out = ext.forward(p32, shift, rowptr, snd.int().contiguous(), sysm.elem, sysm.batch, sysm.n_graphs, W, min(gf, sysm.n))
    f = ext.backward(p32, shift, rowptr, snd.int().contiguous(), sysm.elem, list(out[1:]), WB, min(gb, sysm.n),
                     torch.empty(0, dtype=torch.int64, device=pos.device))
    return out[0].double().sum(), f.double()


def mace_forces(model, sysm, pos):
    rcv, snd, _ = sysm.graph(pos)
    data = dict(sysm.template)
    data["positions"] = pos.float().clone()
    data["edge_index"] = torch.stack([snd, rcv])
    data["shifts"] = torch.zeros(snd.shape[0], 3, device=pos.device)
    data["unit_shifts"] = torch.zeros(snd.shape[0], 3, device=pos.device)
    out = model(data, training=False, compute_force=True)
    return out["energy"].double().sum(), out["forces"].detach().double()


def run(force_fn, sysm, steps, dt_fs, seed=1):
    from ase import units

    dt = dt_fs * units.fs
    g = torch.Generator(device=sysm.pos.device).manual_seed(seed)
    kT = 300 * units.kB
    v = torch.randn(sysm.n, 3, generator=g, device=sysm.pos.device, dtype=torch.float64) * torch.sqrt(kT / sysm.mass)
    pos = sysm.pos.clone()
    e, f = force_fn(pos)
    energies, traj = [], []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(steps):
        v = v + 0.5 * dt * f / sysm.mass
        pos = pos + dt * v
        e, f = force_fn(pos)
        v = v + 0.5 * dt * f / sysm.mass
        if s % 10 == 0:
            energies.append(float(e + 0.5 * (sysm.mass * v * v).sum()))
            traj.append(pos.clone())
    torch.cuda.synchronize()
    return np.array(energies), torch.stack(traj), (time.perf_counter() - t0) / steps * 1e3


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rmd17", type=Path, required=True)
    p.add_argument("--molecule", default="aspirin")
    p.add_argument("--copies", type=int, default=8)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--dt", type=float, default=0.5, help="fs")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = build("e3nn", dev, 20.0)
    spec = build_step_spec(model)
    ext = load_step(spec)
    W = [spec.tensors[k].to(dev) for k in WEIGHT_ORDER]
    WB = [spec.tensors[k].to(dev) for k in STEP_ORDER]
    gf, gb = int(ext.max_grid()), int(ext.max_grid_bwd())
    sysm = System(args.rmd17, args.molecule, args.copies, float(model.r_max), dev)
    e_k, tr_k, ms_k = run(lambda x: kernel_forces(ext, W, WB, sysm, x, gf, gb), sysm, args.steps, args.dt)
    e_m, tr_m, ms_m = run(lambda x: mace_forces(model, sysm, x), sysm, args.steps, args.dt)
    res = dict(atoms=sysm.n, steps=args.steps, dt_fs=args.dt,
               kernel_drift_ev=float(np.abs(e_k - e_k[0]).max()), mace_drift_ev=float(np.abs(e_m - e_m[0]).max()),
               kernel_ms_per_step=ms_k, mace_e3nn_ms_per_step=ms_m,
               max_traj_dev_A=float((tr_k - tr_m).norm(dim=-1).max()),
               traj_dev_A_at=[float((tr_k[i] - tr_m[i]).norm(dim=-1).max()) for i in (0, len(tr_k) // 4, len(tr_k) // 2, -1)])
    print(json.dumps(res, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(res, kernel_energy=e_k.tolist(), mace_energy=e_m.tolist()), indent=1))


if __name__ == "__main__":
    main()
