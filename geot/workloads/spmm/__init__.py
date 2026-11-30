"""Graph SpMM / segment reduce: out[r] = sum_{e in row r} val[e] * X[col[e]].

The anchor workload. Inputs vary in degree distribution (power-law,
near-regular radius graphs, skewed bipartite), nnz, and feature width F.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..base import Variant, Workload
from ...traces.graphs import Graph
from . import triton_kernels as tk


@dataclass
class SpMMRecord:
    graph: Graph
    feat_dim: int

    @property
    def id(self) -> str:
        return f"{self.graph.name}_F{self.feat_dim}"

    @property
    def source(self) -> str:
        return self.graph.family


@dataclass
class SpMMInput:
    rec: SpMMRecord
    rowptr: torch.Tensor   # int64 [n_rows+1]
    row: torch.Tensor      # int64 [nnz], sorted
    col: torch.Tensor      # int64 [nnz]
    val: torch.Tensor      # fp32 [nnz]
    x: torch.Tensor        # fp32 [n_cols, F]
    n_rows: int

    @property
    def feat_dim(self) -> int:
        return self.x.shape[1]


def records(graphs, feat_dims=(32, 64, 128, 256)) -> list[SpMMRecord]:
    return [SpMMRecord(g, f) for g in graphs for f in feat_dims]


_BSR_STATS: dict = {}


def bsr_fill(g: Graph, BS: int) -> tuple[int, float]:
    """(number of nonzero BS x BS blocks, fraction of their entries that are nonzeros); cached per graph."""
    key = (g.name, g.nnz, BS)
    if key not in _BSR_STATS:
        row = np.repeat(np.arange(g.n_rows, dtype=np.int64), g.degrees())
        nbc = -(-g.n_cols // BS)
        nb = int(np.unique((row // BS) * nbc + g.col // BS).size)
        _BSR_STATS[key] = (nb, g.nnz / max(nb * BS * BS, 1))
    return _BSR_STATS[key]


def _next_pow2(n: int) -> int:
    return 1 << max(0, (n - 1).bit_length())


class SpMMWorkload(Workload):
    name = "spmm"

    def materialize(self, rec: SpMMRecord, device, seed: int = 0) -> SpMMInput:
        g = rec.graph
        gen = torch.Generator(device="cpu").manual_seed(seed)
        rowptr = torch.from_numpy(g.rowptr).to(device)
        col = torch.from_numpy(g.col).to(device)
        row = torch.repeat_interleave(torch.arange(g.n_rows, device=device),
                                      torch.diff(rowptr))
        val = torch.rand(g.nnz, generator=gen).to(device)
        x = torch.randn(g.n_cols, rec.feat_dim, generator=gen).to(device)
        return SpMMInput(rec, rowptr, row, col, val, x, g.n_rows)

    def reference(self, inp: SpMMInput) -> torch.Tensor:
        # float64 accumulation in edge chunks so huge graphs fit in memory.
        out = torch.zeros(inp.n_rows, inp.feat_dim, dtype=torch.float64, device=inp.x.device)
        chunk = max(1, (1 << 27) // max(inp.feat_dim, 1))
        xd = inp.x.double()
        for s in range(0, inp.col.numel(), chunk):
            e = slice(s, s + chunk)
            out.index_add_(0, inp.row[e], xd[inp.col[e]] * inp.val[e, None].double())
        return out.float()

    def features(self, rec: SpMMRecord) -> dict[str, float]:
        g = rec.graph
        deg = g.degrees().astype(np.float64)
        mean = deg.mean() if deg.size else 0.0
        return {
            "n_rows": float(g.n_rows),
            "n_cols": float(g.n_cols),
            "nnz": float(g.nnz),
            "feat_dim": float(rec.feat_dim),
            "deg_mean": float(mean),
            "deg_cv": float(deg.std() / mean) if mean > 0 else 0.0,
            "deg_max_over_mean": float(deg.max() / mean) if mean > 0 else 0.0,
            "empty_row_frac": float((deg == 0).mean()) if deg.size else 0.0,
        }

    def roofline(self, f: dict) -> dict:
        # DRAM: col (int64) + val (fp32) per nonzero, rowptr (int64), X read
        # once, out written once (fp32). Reading X once assumes perfect reuse
        # of gathered rows. Without on-chip reuse every nonzero pulls its X
        # row (F x fp32) through L2 at best.
        F, nnz = f["feat_dim"], f["nnz"]
        dram = nnz * 12 + (f["n_rows"] + 1) * 8 + (f["n_cols"] + f["n_rows"]) * F * 4
        return {"dram_bytes": dram, "flops": 2.0 * nnz * F, "l2_bytes": nnz * F * 4.0}

    def variants(self) -> list[Variant]:
        vs: list[Variant] = []

        # --- library baselines -------------------------------------------
        def build_cusparse(inp: SpMMInput):
            a = torch.sparse_csr_tensor(inp.rowptr, inp.col, inp.val,
                                        (inp.n_rows, inp.x.shape[0]))
            x = inp.x
            return lambda: torch.sparse.mm(a, x)
        vs.append(Variant("cusparse_csr", build_cusparse, family="cusparse"))

        def build_index_add(inp: SpMMInput):
            out = torch.empty(inp.n_rows, inp.feat_dim, device=inp.x.device)
            row, col, val, x = inp.row, inp.col, inp.val, inp.x

            def run():
                out.zero_()
                return out.index_add_(0, row, x[col] * val[:, None])
            return run
        vs.append(Variant("torch_index_add", build_index_add, family="torch",
                          supports=lambda i: i.col.numel() * i.feat_dim < (1 << 31)))

        # GeoT v1 CUDA ops (rule-dispatched inside the extension).
        def _geot_ok() -> bool:
            try:
                import geot
                return bool(geot.HAS_C_EXT)
            except Exception:
                return False

        def build_geot_coo(inp: SpMMInput):
            src_idx, dst_idx, val, x, n = inp.col, inp.row, inp.val, inp.x, inp.n_rows

            def run():
                o = torch.ops.geot.gather_weight_scatter_impl(src_idx, dst_idx, val, x)
                if o.shape[0] < n:  # op sizes its output by the last row id
                    o = torch.cat([o, o.new_zeros(n - o.shape[0], o.shape[1])])
                return o
            return run

        def build_geot_csr(inp: SpMMInput):
            rp = inp.rowptr.to(torch.int32)
            ci = inp.col.to(torch.int32)
            val, x, n = inp.val, inp.x, inp.n_rows
            return lambda: torch.ops.geot.csr_gws_impl(rp, ci, val, x)[:n]

        if _geot_ok():
            vs.append(Variant("geot_cuda_coo", build_geot_coo, family="geot"))
            vs.append(Variant("geot_cuda_csr", build_geot_csr, family="geot",
                              supports=lambda i: i.col.numel() < (1 << 31)))

        # torch_scatter / pyg-lib if present in the environment.
        def build_torch_scatter(inp: SpMMInput):
            from torch_scatter import segment_csr
            rowptr, col, val, x = inp.rowptr, inp.col, inp.val, inp.x
            return lambda: segment_csr(x[col] * val[:, None], rowptr, reduce="sum")
        # PyG's SparseTensor SpMM (torch_sparse CSR kernel), the path PyG GNN layers take.
        def build_torch_sparse(inp: SpMMInput):
            from torch_sparse import SparseTensor, matmul
            a = SparseTensor(rowptr=inp.rowptr, col=inp.col, value=inp.val,
                             sparse_sizes=(inp.n_rows, inp.x.shape[0]), is_sorted=True)
            x = inp.x
            return lambda: matmul(a, x, reduce="sum")
        vs.append(Variant("pyg_torch_sparse", build_torch_sparse, family="pyg",
                          requires=("torch_sparse",)))

        vs.append(Variant("torch_scatter_segment_csr", build_torch_scatter, family="pyg",
                          requires=("torch_scatter",),
                          supports=lambda i: i.col.numel() * i.feat_dim < (1 << 31)))

        # --- Triton families (GeoT design axes) -------------------------
        for rows in (1, 4):
            for bk in (16, 64):
                for bf in (32, 64, 128):
                    vs.append(self._csr_row_variant(rows, bk, bf))
        for chunk in (32, 128, 256):
            for bf in (32, 64):
                vs.append(self._seg_pr_variant(chunk, bf))
        for group in (8, 32, 128):
            for bf in (32, 64):
                vs.append(self._seg_sr_variant(group, bf))
        for bs in (16, 32):
            for bf in (32, 64, 128):
                vs.append(self._bsr_variant(bs, bf))
        for r, bk in ((16, 8), (16, 16), (8, 16)):
            for bf in (32, 64, 128):
                vs.append(self._rowblock_variant(r, bk, bf))
        for r, bk, bf in ((16, 8, 32), (16, 16, 32), (8, 16, 128)):  # degree sort within 4096-row windows
            vs.append(self._rowblock_variant(r, bk, bf, window=4096))
        return vs

    @staticmethod
    def _bf_ok(bf):
        return lambda i: bf <= max(32, _next_pow2(i.feat_dim))

    def _csr_row_variant(self, rows, bk, bf) -> Variant:
        def build(inp: SpMMInput):
            out = torch.empty(inp.n_rows, inp.feat_dim, device=inp.x.device)
            nw = 4 if bk * bf >= 4096 else 2
            return lambda: tk.csr_row_spmm(inp.rowptr, inp.col, inp.val, inp.x, out,
                                           ROWS=rows, BK=bk, BF=bf, num_warps=nw)
        return Variant(f"tr_csr_row_r{rows}_k{bk}_f{bf}", build, family="triton:csr_row",
                       requires=("triton",), supports=self._bf_ok(bf),
                       params={"rows": rows, "bk": bk, "bf": bf})

    def _seg_pr_variant(self, chunk, bf) -> Variant:
        def build(inp: SpMMInput):
            out = torch.empty(inp.n_rows, inp.feat_dim, device=inp.x.device)
            nw = 8 if chunk * bf >= 8192 else 4
            return lambda: tk.seg_pr_spmm(inp.row, inp.col, inp.val, inp.x, out,
                                          CHUNK=chunk, BF=bf, num_warps=nw)
        return Variant(f"tr_seg_pr_c{chunk}_f{bf}", build, family="triton:seg_pr",
                       requires=("triton",), supports=self._bf_ok(bf),
                       params={"chunk": chunk, "bf": bf})

    def _rowblock_variant(self, r, bk, bf, window=None) -> Variant:
        def build(inp: SpMMInput):
            plan = tk.rowblock_plan(inp.rowptr, window=window)
            out = torch.empty(inp.n_rows, inp.feat_dim, device=inp.x.device)
            nw = 8 if r * bk * bf >= 8192 else 4
            return lambda: tk.rowblock_spmm(plan, inp.rowptr, inp.col, inp.val, inp.x, out,
                                            R=r, BK=bk, BF=bf, num_warps=nw)
        tag = f"_w{window // 1024}k" if window else ""
        return Variant(f"tr_rowblock{tag}_r{r}_k{bk}_f{bf}", build, family="triton:rowblock",
                       requires=("triton",), supports=self._bf_ok(bf),
                       params={"rows": r, "bk": bk, "bf": bf, "heavy": "max(128, 4 x mean degree)",
                               "window": window})

    def _bsr_variant(self, bs, bf, min_fill=0.05, max_bytes=4 << 30) -> Variant:
        def supports(inp: SpMMInput) -> bool:
            if bf > max(32, _next_pow2(inp.feat_dim)):
                return False
            nb, fill = bsr_fill(inp.rec.graph, bs)
            return fill >= min_fill and nb * bs * bs * 4 <= max_bytes

        def build(inp: SpMMInput):
            bptr, bcol, blocks = tk.to_bsr(inp.rowptr, inp.col, inp.val, inp.n_rows, inp.x.shape[0], bs)
            out = torch.empty(inp.n_rows, inp.feat_dim, device=inp.x.device)
            return lambda: tk.bsr_spmm(bptr, bcol, blocks, inp.x, out, BS=bs, BF=bf)
        return Variant(f"tr_bsr{bs}_f{bf}", build, family="triton:bsr_tc", requires=("triton",),
                       supports=supports, params={"bs": bs, "bf": bf, "precision": "tf32x3"})

    def _seg_sr_variant(self, group, bf) -> Variant:
        def build(inp: SpMMInput):
            out = torch.empty(inp.n_rows, inp.feat_dim, device=inp.x.device)
            return lambda: tk.seg_sr_spmm(inp.row, inp.col, inp.val, inp.x, out,
                                          GROUP=group, BF=bf, num_warps=max(1, bf // 32))
        return Variant(f"tr_seg_sr_g{group}_f{bf}", build, family="triton:seg_sr",
                       requires=("triton",), supports=self._bf_ok(bf),
                       params={"group": group, "bf": bf})
