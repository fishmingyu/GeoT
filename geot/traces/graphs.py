"""Graph sources for the SpMM / segment-reduce workload.

Three families, chosen to span degree distributions:
  * power-law  : OGB citation / product graphs (`load_ogb`) and a Chung-Lu
                 generator with a tunable exponent (`powerlaw_graph`);
  * near-regular: radius graphs over atomic positions with a 5-6 A cutoff
                 (`radius_graph`), the scientific-graph case for the grant;
  * skewed bipartite: rectangular relational graphs, RelBench-like
                 (`bipartite_graph`).

Everything returns a `Graph` in CSR (rows = destination nodes, sorted), so the
SpMM computes out[r] = sum_{e in row r} val[e] * X[col[e]].
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Graph:
    name: str
    family: str
    rowptr: np.ndarray  # int64 [n_rows + 1]
    col: np.ndarray     # int64 [nnz]
    n_cols: int
    coords: np.ndarray | None = field(default=None, repr=False)  # [n, 3] for atomistic graphs

    @property
    def n_rows(self) -> int:
        return int(self.rowptr.size - 1)

    @property
    def nnz(self) -> int:
        return int(self.col.size)

    def degrees(self) -> np.ndarray:
        return np.diff(self.rowptr)


def from_coo(name: str, family: str, row: np.ndarray, col: np.ndarray, n_rows: int, n_cols: int,
             dedup: bool = True) -> Graph:
    row = np.asarray(row, dtype=np.int64)
    col = np.asarray(col, dtype=np.int64)
    if dedup and row.size:
        key = row * n_cols + col
        key = np.unique(key)
        row, col = key // n_cols, key % n_cols
    else:
        order = np.lexsort((col, row))
        row, col = row[order], col[order]
    rowptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.add.at(rowptr, row + 1, 1)
    np.cumsum(rowptr, out=rowptr)
    return Graph(name, family, rowptr, col, n_cols)


def powerlaw_graph(n: int, avg_deg: float, exponent: float = 2.1, seed: int = 0,
                   max_deg_frac: float = 0.05) -> Graph:
    """Chung-Lu graph whose expected degrees follow a power law P(d) ~ d^-exponent."""
    rng = np.random.default_rng(seed)
    w = (rng.pareto(exponent - 1.0, n) + 1.0)
    w = np.minimum(w, max_deg_frac * n)
    w *= avg_deg * n / w.sum()
    m = int(avg_deg * n)
    p = w / w.sum()
    row = rng.choice(n, size=m, p=p)
    col = rng.choice(n, size=m, p=p)
    return from_coo(f"powerlaw_n{n}_d{avg_deg:g}_a{exponent:g}_s{seed}", "powerlaw", row, col, n, n)


def radius_graph(n_atoms: int, cutoff: float = 5.0, density: float = 0.08, seed: int = 0,
                 positions: np.ndarray | None = None, box: np.ndarray | None = None,
                 periodic: bool = True, name: str | None = None) -> Graph:
    """Radius graph over atoms (all pairs within `cutoff` A, both directions, no self loops).

    With `positions`/`box` given this builds the graph for a real structure
    (e.g. a frame from an MLIP dataset); otherwise atoms are placed uniformly
    in a periodic cube at `density` atoms / A^3 (0.05-0.1 covers liquids and
    most solids), which gives near-uniform degrees around
    4/3 * pi * cutoff^3 * density.
    """
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    if positions is None:
        side = (n_atoms / density) ** (1.0 / 3.0)
        box = np.full(3, side)
        positions = rng.random((n_atoms, 3)) * box
    positions = np.asarray(positions, dtype=np.float64)
    n = positions.shape[0]
    if periodic and box is not None:
        tree = cKDTree(np.mod(positions, box), boxsize=box)
    else:
        tree = cKDTree(positions)
    pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
    row = np.concatenate([pairs[:, 0], pairs[:, 1]])
    col = np.concatenate([pairs[:, 1], pairs[:, 0]])
    name = name or f"radius_n{n}_r{cutoff:g}_rho{density:g}_s{seed}"
    g = from_coo(name, "radius", row, col, n, n)
    g.coords = np.mod(positions, box) if (periodic and box is not None) else positions
    return g


# Periodic structures of the kind MLIP molecular dynamics runs on:
# (ASE bulk name, crystal structure, lattice constant A, cubic cell).
CRYSTALS = {
    "Si": ("Si", "diamond", 5.43),
    "Cu": ("Cu", "fcc", 3.61),
    "Fe": ("Fe", "bcc", 2.87),
    "NaCl": ("NaCl", "rocksalt", 5.64),
}


def crystal_radius_graph(material: str, n_atoms: int = 32_000, cutoff: float = 5.0,
                         rattle: float = 0.1, seed: int = 0) -> Graph:
    """Radius graph of a thermally rattled crystal supercell (needs `ase`).

    `rattle` is the Gaussian displacement std in A (~0.1 A is room-temperature
    MD). Neighbours use ASE's periodic neighbour list, as MLIP codes do.
    """
    from ase.build import bulk
    from ase.neighborlist import neighbor_list

    name, structure, a = CRYSTALS[material]
    unit = bulk(name, structure, a=a, cubic=True)
    rep = max(1, round((n_atoms / len(unit)) ** (1.0 / 3.0)))
    atoms = unit.repeat((rep, rep, rep))
    atoms.rattle(stdev=rattle, seed=seed)
    i, j = neighbor_list("ij", atoms, cutoff)
    n = len(atoms)
    g = from_coo(f"crystal_{material}_n{n}_r{cutoff:g}", "crystal", i, j, n, n)
    g.coords = atoms.get_positions(wrap=True)
    return g


def water_box_graph(n_molecules: int = 10_000, cutoff: float = 5.0, seed: int = 0) -> Graph:
    """Radius graph of a liquid-water box at 1 g/cm^3 (random molecular orientations)."""
    rng = np.random.default_rng(seed)
    side = (n_molecules / 0.0334) ** (1.0 / 3.0)  # 0.0334 molecules / A^3
    centers = rng.random((n_molecules, 3)) * side
    oh, ang = 0.9572, np.deg2rad(104.52)
    local = np.array([[0, 0, 0], [oh, 0, 0], [oh * np.cos(ang), oh * np.sin(ang), 0]])
    q = rng.normal(size=(n_molecules, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    rot = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], 1)
    pos = (centers[:, None, :] + np.einsum("nij,aj->nai", rot, local)).reshape(-1, 3)
    return radius_graph(pos.shape[0], cutoff, positions=pos, box=np.full(3, side),
                        name=f"water_n{pos.shape[0]}_r{cutoff:g}")


def morton_order(coords: np.ndarray, bits: int = 10) -> np.ndarray:
    """Permutation that sorts points along a 3D Morton (Z-order) curve."""
    c = np.asarray(coords, dtype=np.float64)
    lo, hi = c.min(axis=0), c.max(axis=0)
    q = ((c - lo) / np.maximum(hi - lo, 1e-12) * ((1 << bits) - 1)).astype(np.uint64)
    code = np.zeros(len(c), dtype=np.uint64)
    for b in range(bits):
        for d in range(3):
            code |= ((q[:, d] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + d)
    return np.argsort(code, kind="stable")


def permute(g: Graph, perm: np.ndarray, suffix: str = "perm") -> Graph:
    """Relabel a square graph: new node i is old node perm[i] (rows and columns)."""
    assert g.n_rows == g.n_cols, "permute() relabels square graphs"
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size)
    row = np.repeat(np.arange(g.n_rows), g.degrees())
    out = from_coo(f"{g.name}_{suffix}", g.family, inv[row], inv[g.col], g.n_rows, g.n_cols)
    out.coords = None if g.coords is None else g.coords[perm]
    return out


def spatial_order(g: Graph) -> Graph:
    """The graph with atoms renumbered along a Morton curve (what MD codes do periodically)."""
    if g.coords is None:
        raise ValueError(f"{g.name} has no coordinates")
    return permute(g, morton_order(g.coords), "morton")


def bipartite_graph(n_rows: int, n_cols: int, avg_deg: float, row_exponent: float = 1.8,
                    col_exponent: float = 2.5, seed: int = 0) -> Graph:
    """Rectangular graph with heavy-tailed row and column degrees (RelBench-like)."""
    rng = np.random.default_rng(seed)
    wr = rng.pareto(row_exponent - 1.0, n_rows) + 1.0
    wc = rng.pareto(col_exponent - 1.0, n_cols) + 1.0
    m = int(avg_deg * n_rows)
    row = rng.choice(n_rows, size=m, p=wr / wr.sum())
    col = rng.choice(n_cols, size=m, p=wc / wc.sum())
    return from_coo(f"bipartite_{n_rows}x{n_cols}_d{avg_deg:g}_s{seed}", "bipartite", row, col,
                    n_rows, n_cols)


def load_ogb(name: str, root: str = "data/ogb", symmetric: bool = True,
             add_self_loops: bool = True) -> Graph:
    """Load an OGB node-property graph from its raw edge list. Rows are destinations.

    Reads `raw/edge.csv.gz` directly (downloading through `ogb` on first use),
    which avoids OGB's pickled cache that newer `torch.load` refuses. As in
    the usual GNN setup (PyG `ToUndirected` + `add_self_loops`) the graph is
    symmetrised and gets self loops.
    """
    import pandas as pd
    from pathlib import Path

    raw = Path(root) / name.replace("-", "_") / "raw"
    if not (raw / "edge.csv.gz").exists():
        from ogb.nodeproppred import NodePropPredDataset
        try:
            NodePropPredDataset(name=name, root=root)
        except Exception:
            if not (raw / "edge.csv.gz").exists():  # processing may fail; raw files are enough
                raise
    edges = pd.read_csv(raw / "edge.csv.gz", header=None, dtype=np.int64).to_numpy()
    n = int(pd.read_csv(raw / "num-node-list.csv.gz", header=None)[0][0])
    src, dst = edges[:, 0], edges[:, 1]
    if symmetric:
        src, dst = np.concatenate([src, dst]), np.concatenate([dst, src])
    if add_self_loops:
        loops = np.arange(n, dtype=np.int64)
        src = np.concatenate([src, loops])
        dst = np.concatenate([dst, loops])
    return from_coo(name, "ogb", dst, src, n, n)


def subgraph(g: Graph, n_rows: int, seed: int = 0) -> Graph:
    """Random row subset (keeps all columns): a cheap way to make sub-batches of huge graphs."""
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(g.n_rows, size=min(n_rows, g.n_rows), replace=False))
    deg = g.degrees()[rows]
    rowptr = np.zeros(rows.size + 1, dtype=np.int64)
    np.cumsum(deg, out=rowptr[1:])
    col = np.concatenate([g.col[g.rowptr[r]:g.rowptr[r + 1]] for r in rows]) if rows.size else g.col[:0]
    return Graph(f"{g.name}_sub{rows.size}_s{seed}", g.family, rowptr, col, g.n_cols)


def default_suite(scale: str = "small", seed: int = 0) -> list[Graph]:
    """A synthetic suite covering the three families; `scale` sets the sizes."""
    n = {"tiny": 4_000, "small": 100_000, "medium": 1_000_000}[scale]
    out = []
    for i, (deg, a) in enumerate([(8, 2.1), (32, 2.1), (16, 1.8), (64, 2.5)]):
        out.append(powerlaw_graph(n, deg, a, seed=seed + i))
    for i, (r, rho) in enumerate([(5.0, 0.05), (5.0, 0.1), (6.0, 0.08)]):
        out.append(radius_graph(n // 4, cutoff=r, density=rho, seed=seed + i))
    for i, (deg, ar) in enumerate([(4, 1.6), (24, 2.0)]):
        out.append(bipartite_graph(n, n // 4, deg, row_exponent=ar, seed=seed + i))
    return out
