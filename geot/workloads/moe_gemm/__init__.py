"""MoE expert FFN (grouped GEMM): the routed part of a MoE layer.

out[t] = sum_j w[t, j] * W2[e] @ (silu(W1g[e] @ x[t]) * (W1u[e] @ x[t])),  e = ids[t, j]

Same contract as vLLM's `fused_experts(hidden, w1, w2, topk_weights, topk_ids)`
with w1 = [E, 2I, H] (gate rows first, then up) and w2 = [E, H, I]. What varies
across inputs is the per-expert token count, set by the routing distribution
and by the phase (prefill M is orders of magnitude above decode M).

Default shapes are Qwen3.5-35B-A3B's routed experts (E=256, top-8, H=2048,
I=512); its shared expert is a dense FFN and not part of this op.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..base import Variant, Workload
from ...traces.moe_routing import MoERecord


@dataclass
class MoEInput:
    rec: MoERecord
    hidden: torch.Tensor        # bf16 [T, H]
    w1: torch.Tensor            # bf16 [E, 2I, H]
    w2: torch.Tensor            # bf16 [E, H, I]
    topk_ids: torch.Tensor      # int32 [T, k]
    topk_weights: torch.Tensor  # fp32 [T, k]


# vLLM Triton fused_moe configs spanning small-M (decode) to large-M (prefill).
VLLM_CONFIGS = {
    "m16_n64_k128": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
    "m32_n64_k64": {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 4},
    "m64_n128_k64": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 16, "num_warps": 4, "num_stages": 3},
    "m128_n128_k64": {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 16, "num_warps": 8, "num_stages": 3},
}


def _vllm_table_path(inp: "MoEInput", device_name: str) -> str:
    import vllm.model_executor.layers.fused_moe as fm
    E, _, N = inp.w2.shape
    return os.path.join(os.path.dirname(fm.__file__), "configs",
                        f"E={E},N={N},device_name={device_name}.json")


class MoEWorkload(Workload):
    name = "moe_gemm"

    def __init__(self, dtype: torch.dtype = torch.bfloat16):
        self.dtype = dtype
        self._weights: dict = {}

    def _get_weights(self, E, H, I, device):
        key = (E, H, I, str(device))
        if key not in self._weights:
            self._weights.clear()
            g = torch.Generator(device=device).manual_seed(1234)
            w1 = (torch.randn(E, 2 * I, H, device=device, generator=g) / H ** 0.5).to(self.dtype)
            w2 = (torch.randn(E, H, I, device=device, generator=g) / I ** 0.5).to(self.dtype)
            self._weights[key] = (w1, w2)
        return self._weights[key]

    def materialize(self, rec: MoERecord, device, seed: int = 0) -> MoEInput:
        T, k = rec.topk_ids.shape
        w1, w2 = self._get_weights(rec.num_experts, rec.hidden, rec.intermediate, device)
        g = torch.Generator(device=device).manual_seed(seed)
        hidden = torch.randn(T, rec.hidden, device=device, generator=g).to(self.dtype)
        wts = torch.rand(T, k, device=device, generator=g) + 0.1
        wts = wts / wts.sum(dim=1, keepdim=True)
        ids = torch.from_numpy(rec.topk_ids).to(device=device, dtype=torch.int32)
        return MoEInput(rec, hidden, w1, w2, ids, wts)

    def reference(self, inp: MoEInput) -> torch.Tensor:
        T, k = inp.topk_ids.shape
        E = inp.w1.shape[0]
        flat = inp.topk_ids.flatten().long()
        tok = torch.arange(T, device=flat.device).repeat_interleave(k)
        wts = inp.topk_weights.flatten()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=E).cpu().tolist()
        x = inp.hidden.float()
        out = torch.zeros(T, inp.hidden.shape[1], device=x.device)
        s = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            idx = order[s:s + c]
            s += c
            t = tok[idx]
            h = x[t] @ inp.w1[e].float().T
            gate, up = h.chunk(2, dim=-1)
            y = (F.silu(gate) * up) @ inp.w2[e].float().T
            out.index_add_(0, t, y * wts[idx, None])
        return out

    def features(self, rec: MoERecord) -> dict[str, float]:
        T, k = rec.topk_ids.shape
        counts = np.bincount(rec.topk_ids.ravel(), minlength=rec.num_experts).astype(np.float64)
        mean = counts.mean()
        return {
            "tokens": float(T),
            "top_k": float(k),
            "num_experts": float(rec.num_experts),
            "assignments": float(T * k),
            "count_cv": float(counts.std() / mean) if mean > 0 else 0.0,
            "max_load_ratio": float(counts.max() / mean) if mean > 0 else 0.0,
            "active_experts": float((counts > 0).sum()),
            "max_count": float(counts.max()),
            "hidden": float(rec.hidden),
            "intermediate": float(rec.intermediate),
        }

    def roofline(self, f: dict) -> dict:
        # bf16: weights of every active expert read once (w1: 2I x H, w2: H x I),
        # hidden read, intermediate written and read, output written.
        H, I = f.get("hidden", 2048.0), f.get("intermediate", 512.0)
        A = f["assignments"]
        bytes_ = f["active_experts"] * 3 * H * I * 2 + f["tokens"] * H * 2 * 2 + A * (2 * I + H) * 2 * 2
        return {"dram_bytes": bytes_, "flops": 2.0 * A * 3 * H * I}

    def tolerance(self, inp, variant):
        return (5e-2, 2e-2)

    def variants(self) -> list[Variant]:
        vs: list[Variant] = []

        def build_vllm(cfg_name=None):
            def build(inp: MoEInput):
                from vllm.model_executor.layers.fused_moe import fused_experts, override_config
                args = (inp.hidden, inp.w1, inp.w2, inp.topk_weights, inp.topk_ids)
                if cfg_name is None:
                    return lambda: fused_experts(*args)
                cfg = VLLM_CONFIGS[cfg_name]

                def run():
                    with override_config(cfg):
                        return fused_experts(*args)
                return run
            return build

        vs.append(Variant("vllm_fused_experts", build_vllm(), family="vllm", requires=("vllm",)))

        def build_vllm_table(device_name: str):
            # vLLM's per-device tuned table (keyed by token count M), applied
            # explicitly: vLLM only looks up the table of the GPU it runs on.
            # The tables come from benchmarks/kernels/benchmark_moe.py, which
            # tunes on random-normal gating logits, i.e. near-uniform routing.
            def build(inp: MoEInput):
                import json

                from vllm.model_executor.layers.fused_moe import fused_experts, override_config
                with open(_vllm_table_path(inp, device_name)) as f:
                    table = {int(m): c for m, c in json.load(f).items()}
                M = inp.topk_ids.shape[0]
                cfg = table[min(table, key=lambda m: abs(m - M))]
                args = (inp.hidden, inp.w1, inp.w2, inp.topk_weights, inp.topk_ids)

                def run():
                    with override_config(cfg):
                        return fused_experts(*args)
                return run
            return build

        sxm = "NVIDIA_H100_80GB_HBM3"
        vs.append(Variant("vllm_fused_experts_h100sxm_table", build_vllm_table(sxm), family="vllm",
                          requires=("vllm",),
                          supports=lambda i: os.path.exists(_vllm_table_path(i, sxm))))
        for name in VLLM_CONFIGS:
            vs.append(Variant(f"vllm_fused_experts_{name}", build_vllm(name), family="vllm:cfg",
                              requires=("vllm",), params=VLLM_CONFIGS[name]))

        def build_grouped_mm(inp: MoEInput):
            T, k = inp.topk_ids.shape
            E = inp.w1.shape[0]
            w1t = inp.w1.transpose(1, 2)   # [E, H, 2I] column-major view
            w2t = inp.w2.transpose(1, 2)   # [E, I, H]
            hidden, ids, wts = inp.hidden, inp.topk_ids, inp.topk_weights
            tok_base = torch.arange(T, device=hidden.device).repeat_interleave(k)
            ones = torch.ones(T * k, dtype=torch.int32, device=hidden.device)
            counts = torch.empty(E, dtype=torch.int32, device=hidden.device)

            def run():
                # No host syncs (torch.bincount syncs on CUDA), so this is graph-capturable.
                flat = ids.flatten()
                order = torch.argsort(flat, stable=True)
                counts.zero_().index_add_(0, flat, ones)
                offs = torch.cumsum(counts, 0, dtype=torch.int32)
                tok = tok_base[order]
                h = torch._grouped_mm(hidden[tok], w1t, offs=offs)
                gate, up = h.chunk(2, dim=-1)
                y = torch._grouped_mm(F.silu(gate) * up, w2t, offs=offs)
                y = y.float() * wts.flatten()[order, None]
                return torch.zeros(T, hidden.shape[1], device=hidden.device).index_add_(0, tok, y)
            return run

        vs.append(Variant("torch_grouped_mm", build_grouped_mm, family="cutlass",
                          supports=lambda i: hasattr(torch, "_grouped_mm")
                          and torch.cuda.get_device_capability()[0] >= 9))
        return vs
