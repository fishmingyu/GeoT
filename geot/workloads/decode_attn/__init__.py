"""Batched decode attention over a paged KV cache (varlen).

One query token per request, GQA, KV in pages of `page_size` tokens scattered
through a shared cache. What varies is the KV-length distribution inside a
batch, which decides how work should be split (split-KV or not) and whether a
tensor-core path pays off. FlashInfer already adapts to it with a
plan/run scheduler, so this workload calibrates against expert design.

Variants time the `run` call only; per-step host planning (FlashInfer
`plan`) happens in `build`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..base import Variant, Workload
from ...traces.attn_lengths import DecodeRecord


@dataclass
class DecodeInput:
    rec: DecodeRecord
    q: torch.Tensor           # bf16 [B, Hq, D]
    k_cache: torch.Tensor     # bf16 [P, page, Hkv, D]
    v_cache: torch.Tensor     # bf16 [P, page, Hkv, D]
    kv_lens: torch.Tensor     # int32 [B]
    page_indptr: torch.Tensor # int32 [B+1]
    page_ids: torch.Tensor    # int32 [sum pages]
    block_table: torch.Tensor # int32 [B, max_pages]

    @property
    def batch(self) -> int:
        return self.q.shape[0]


class DecodeAttnWorkload(Workload):
    name = "decode_attn"

    def __init__(self, dtype: torch.dtype = torch.bfloat16):
        self.dtype = dtype
        self._workspace = None

    def materialize(self, rec: DecodeRecord, device, seed: int = 0) -> DecodeInput:
        g = torch.Generator(device=device).manual_seed(seed)
        ps = rec.page_size
        lens = np.asarray(rec.kv_lens, dtype=np.int64)
        n_pages = (lens + ps - 1) // ps
        P = int(n_pages.sum())
        perm = torch.randperm(P, device=device, generator=g).to(torch.int32)  # fragmented cache
        indptr = torch.zeros(lens.size + 1, dtype=torch.int32)
        indptr[1:] = torch.from_numpy(np.cumsum(n_pages)).to(torch.int32)
        indptr = indptr.to(device)
        max_pages = int(n_pages.max())
        bt = torch.zeros(lens.size, max_pages, dtype=torch.int32, device=device)
        for b in range(lens.size):
            s, e = int(indptr[b]), int(indptr[b + 1])
            bt[b, : e - s] = perm[s:e]
        shape = (P, ps, rec.num_kv_heads, rec.head_dim)
        k = torch.randn(shape, device=device, generator=g).to(self.dtype)
        v = torch.randn(shape, device=device, generator=g).to(self.dtype)
        q = torch.randn(lens.size, rec.num_q_heads, rec.head_dim, device=device, generator=g).to(self.dtype)
        kv_lens = torch.from_numpy(lens).to(device=device, dtype=torch.int32)
        return DecodeInput(rec, q, k, v, kv_lens, indptr, perm, bt)

    def reference(self, inp: DecodeInput) -> torch.Tensor:
        rec = inp.rec
        hq, hkv, d = rec.num_q_heads, rec.num_kv_heads, rec.head_dim
        grp = hq // hkv
        out = torch.empty(inp.batch, hq, d, device=inp.q.device)
        scale = 1.0 / math.sqrt(d)
        lens = inp.kv_lens.tolist()
        indptr = inp.page_indptr.tolist()
        for b in range(inp.batch):
            pages = inp.page_ids[indptr[b]:indptr[b + 1]].long()
            k = inp.k_cache[pages].reshape(-1, hkv, d)[: lens[b]].float()   # [L, Hkv, D]
            v = inp.v_cache[pages].reshape(-1, hkv, d)[: lens[b]].float()
            q = inp.q[b].float().view(hkv, grp, d)
            s = torch.einsum("hgd,lhd->hgl", q, k) * scale
            p = torch.softmax(s, dim=-1)
            out[b] = torch.einsum("hgl,lhd->hgd", p, v).reshape(hq, d)
        return out

    def features(self, rec: DecodeRecord) -> dict[str, float]:
        L = np.asarray(rec.kv_lens, dtype=np.float64)
        return {
            "batch": float(L.size),
            "kv_mean": float(L.mean()),
            "kv_cv": float(L.std() / L.mean()) if L.mean() > 0 else 0.0,
            "kv_max": float(L.max()),
            "kv_total": float(L.sum()),
            "gqa_ratio": float(rec.num_q_heads // rec.num_kv_heads),
            "kv_heads": float(rec.num_kv_heads),
            "head_dim": float(rec.head_dim),
        }

    def roofline(self, f: dict) -> dict:
        # bf16 K and V of every cached token read once; q / out are negligible.
        hkv, d = f.get("kv_heads", 2.0), f.get("head_dim", 256.0)
        q_heads = hkv * f["gqa_ratio"]
        bytes_ = f["kv_total"] * hkv * d * 2 * 2 + f["batch"] * q_heads * d * 2 * 2
        return {"dram_bytes": bytes_, "flops": 4.0 * f["kv_total"] * q_heads * d}

    def tolerance(self, inp, variant):
        return (2e-2, 1e-2)

    def _ws(self, device):
        if self._workspace is None:
            self._workspace = torch.empty(256 << 20, dtype=torch.uint8, device=device)
        return self._workspace

    def variants(self) -> list[Variant]:
        vs: list[Variant] = []

        def build_flashinfer(tensor_cores: bool, split: bool):
            def build(inp: DecodeInput):
                import flashinfer
                rec = inp.rec
                w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                    self._ws(inp.q.device), "NHD", use_tensor_cores=tensor_cores)
                last = (inp.kv_lens - 1) % rec.page_size + 1
                w.plan(inp.page_indptr, inp.page_ids, last.to(torch.int32),
                       rec.num_q_heads, rec.num_kv_heads, rec.head_dim, rec.page_size,
                       q_data_type=self.dtype, kv_data_type=self.dtype,
                       disable_split_kv=not split)
                q, kv = inp.q, (inp.k_cache, inp.v_cache)
                return lambda: w.run(q, kv)
            return build

        for tc in (False, True):
            for split in (True, False):
                name = f"flashinfer{'_tc' if tc else ''}{'' if split else '_nosplit'}"
                vs.append(Variant(name, build_flashinfer(tc, split), family="flashinfer",
                                  requires=("flashinfer",), params={"tensor_cores": tc, "split_kv": split}))

        def build_vllm_fa(version: int, num_splits: int):
            def build(inp: DecodeInput):
                from vllm.vllm_flash_attn import flash_attn_varlen_func
                B = inp.batch
                cu_q = torch.arange(B + 1, device=inp.q.device, dtype=torch.int32)
                max_k = int(inp.kv_lens.max())
                q, k, v, lens, bt = inp.q, inp.k_cache, inp.v_cache, inp.kv_lens, inp.block_table
                return lambda: flash_attn_varlen_func(
                    q, k, v, max_seqlen_q=1, cu_seqlens_q=cu_q, max_seqlen_k=max_k,
                    seqused_k=lens, block_table=bt, causal=True, fa_version=version,
                    num_splits=num_splits)
            return build

        def _fa_ok(version):
            def ok(inp):
                try:
                    from vllm.vllm_flash_attn import is_fa_version_supported
                    return is_fa_version_supported(version)
                except Exception:
                    return version == 2
            return ok

        for ver in (2, 3):
            for ns in (0, 1):
                name = f"vllm_fa{ver}{'' if ns == 0 else '_nosplit'}"
                vs.append(Variant(name, build_vllm_fa(ver, ns), family="flash_attn",
                                  requires=("vllm",), supports=_fa_ok(ver),
                                  params={"fa_version": ver, "num_splits": ns}))
        return vs
