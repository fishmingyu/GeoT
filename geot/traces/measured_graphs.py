"""CSR fixtures derived from measured molecular trajectories and relational tables."""
from pathlib import Path

import numpy as np
import pandas as pd

from .graphs import Graph, from_coo


def molecular_batch(name: str, xyz: np.ndarray, cutoff: float) -> Graph:
    """Disjoint union of nonperiodic molecular frames, positions in angstrom."""
    if xyz.ndim != 3 or xyz.shape[2] != 3 or not np.isfinite(xyz).all() or cutoff <= 0:
        raise ValueError("expected finite [frames, atoms, 3] coordinates and positive cutoff")
    _, n, _ = xyz.shape
    # No edges between frames. Bound temporary storage for large trajectories.
    rows, cols = [], []
    for start in range(0, len(xyz), 64):
        pos = xyz[start:start + 64]
        delta = pos[:, :, None, :] - pos[:, None, :, :]
        mask = np.einsum("bijk,bijk->bij", delta, delta) <= cutoff ** 2
        mask[:, np.arange(n), np.arange(n)] = False
        frame, row, col = np.nonzero(mask)
        base = (frame + start) * n
        rows.append(base + row)
        cols.append(base + col)
    return from_coo(name, "rmd17", np.concatenate(rows), np.concatenate(cols),
                    len(xyz) * n, len(xyz) * n, dedup=False)


def foreign_key_graph(name: str, parent_ids: pd.Series, child_fk: pd.Series) -> Graph:
    """One incoming edge per non-null FK, with isolated parent/child rows retained."""
    keys = pd.Index(parent_ids)
    if not keys.is_unique or keys.hasnans:
        raise ValueError("invalid parent keys")
    valid = child_fk.notna()
    parent = keys.get_indexer(child_fk[valid])
    if np.any(parent < 0):
        raise ValueError(f"{name}: unresolved foreign key")
    return from_coo(name, "rel-f1", parent, np.flatnonzero(valid), len(keys), len(child_fk))


def product_blocks(raw: Path, block_sizes: list[int], seed: int):
    """Disjoint target rows, complete in-neighborhood, compact sorted source IDs.

    The OGB products raw edge list stores each undirected pair once. Mirror its
    official inverse-edge setting, add one self-loop per sampled destination
    and coalesce duplicates as in the GeoT OGB loader.
    """
    n = int(pd.read_csv(raw / "num-node-list.csv.gz", header=None).iat[0, 0])
    chosen = np.random.default_rng(seed).choice(n, size=sum(block_sizes), replace=False)
    boundaries = np.cumsum([0, *block_sizes])
    groups = [np.sort(chosen[lo:hi]) for lo, hi in zip(boundaries[:-1], boundaries[1:])]
    nodes = np.concatenate(groups)
    row_of = np.full(n, -1, dtype=np.int64)
    row_of[nodes] = np.arange(len(nodes))
    rows, cols = [np.arange(len(nodes))], [nodes]
    for edge in pd.read_csv(raw / "edge.csv.gz", header=None, chunksize=1_000_000):
        src, dst = edge.to_numpy().T
        for source, dest in ((src, dst), (dst, src)):
            local = row_of[dest]
            keep = local >= 0
            rows.append(local[keep])
            cols.append(source[keep])
    row, col = np.concatenate(rows), np.concatenate(cols)
    for i, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        keep = (row >= lo) & (row < hi)
        src_ids, compact = np.unique(col[keep], return_inverse=True)
        name = f"products_s{seed}_block{i}_n{hi-lo}"
        yield from_coo(name, "ogbn-products", row[keep]-lo, compact, hi-lo, len(src_ids)), groups[i]
