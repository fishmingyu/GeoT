"""Unit-routed decode attention: summaries, routing, and a gather kernel.

A long KV cache is cut into units of U consecutive tokens. Each unit is
summarised once by a segment reduction of its keys (mean key per KV head,
stored in the cache dtype). At every decode step a query scores all unit
summaries (max over the query heads that share a KV head), keeps the top-k
units, and attends to their tokens plus always-on ranges (the first `sink`
and last `recent` tokens).

`routed_decode_attention` gathers K / V rows of the selected tokens in tiles
of BT tokens and runs the dot products on tensor cores, so the unit size
only changes index arithmetic, not tile shapes. The token list of each
(sequence, KV head) is split across programs (flash-decoding style) and the
partial softmax states are merged at the end.

Layout: q [B, Hq, D]; k, v [B, L, Hkv, D] (contiguous cache); Hq = G x Hkv.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


def unit_summaries(k: torch.Tensor, unit: int) -> torch.Tensor:
    """Mean key of every unit: k [B, L, Hkv, D] -> [B, Hkv, L // unit, D] (cache dtype)."""
    B, L, H, D = k.shape
    n = L // unit
    return k[:, : n * unit].view(B, n, unit, H, D).float().mean(2).to(k.dtype).transpose(1, 2).contiguous()


def route_units(q: torch.Tensor, summ: torch.Tensor, k_units: int) -> torch.Tensor:
    """Top-k unit ids per (sequence, KV head): q [B, Hq, D], summ [B, Hkv, N, D] -> [B, Hkv, k] int32."""
    B, Hq, D = q.shape
    H = summ.shape[1]
    qg = q.view(B, H, Hq // H, D)
    scores = torch.matmul(qg, summ.transpose(-1, -2)).amax(2)        # [B, Hkv, N]
    return scores.topk(k_units, dim=-1, sorted=False).indices.to(torch.int32)


@triton.jit
def _routed_attn_kernel(q, k, v, units, part_o, part_m, part_l,
                        L, n_sel, sink, recent, scale,
                        stride_kb, stride_kl, stride_kh,
                        H: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
                        U: tl.constexpr, BT: tl.constexpr, TILES_PER_SPLIT: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    dd = tl.arange(0, D)
    gg = tl.arange(0, GP)
    gm = gg < G
    qv = tl.load(q + (b * H * G + h * G + gg)[:, None] * D + dd[None, :], mask=gm[:, None], other=0.0)
    n_always = sink + recent
    total = n_always + n_sel * U
    m_i = tl.full((GP,), float("-inf"), tl.float32)
    l_i = tl.zeros((GP,), tl.float32)
    acc = tl.zeros((GP, D), tl.float32)
    base = s * TILES_PER_SPLIT * BT
    for t in range(TILES_PER_SPLIT):
        p = base + t * BT + tl.arange(0, BT)                     # virtual positions
        valid = p < total
        a = p - n_always                                         # position among selected tokens
        is_sel = a >= 0
        u = tl.load(units + (b * H + h) * n_sel + a // U, mask=valid & is_sel, other=0)
        tok = tl.where(is_sel, u * U + a % U, tl.where(p < sink, p, L - recent + (p - sink)))
        off = b.to(tl.int64) * stride_kb + tok.to(tl.int64) * stride_kl + h * stride_kh
        kt = tl.load(k + off[:, None] + dd[None, :], mask=valid[:, None], other=0.0)
        vt = tl.load(v + off[:, None] + dd[None, :], mask=valid[:, None], other=0.0)
        sc = tl.dot(qv, tl.trans(kt)) * scale                   # [GP, BT]
        sc = tl.where(valid[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        pexp = tl.exp(sc - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(pexp, 1)
        acc = acc * alpha[:, None] + tl.dot(pexp.to(vt.dtype), vt)
        m_i = m_new
    o = ((b * H + h) * tl.num_programs(2) + s) * GP
    tl.store(part_o + (o + gg)[:, None] * D + dd[None, :], acc)
    tl.store(part_m + o + gg, m_i)
    tl.store(part_l + o + gg, l_i)


@triton.jit
def _merge_kernel(part_o, part_m, part_l, out, S, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr):
    bh = tl.program_id(0)
    gg = tl.arange(0, GP)
    dd = tl.arange(0, D)
    m = tl.full((GP,), float("-inf"), tl.float32)
    for s in range(S):
        m = tl.maximum(m, tl.load(part_m + (bh * S + s) * GP + gg))
    l_sum = tl.zeros((GP,), tl.float32)
    acc = tl.zeros((GP, D), tl.float32)
    for s in range(S):
        w = tl.exp(tl.load(part_m + (bh * S + s) * GP + gg) - m)
        l_sum += w * tl.load(part_l + (bh * S + s) * GP + gg)
        acc += w[:, None] * tl.load(part_o + ((bh * S + s) * GP + gg)[:, None] * D + dd[None, :])
    o = acc / l_sum[:, None]
    tl.store(out + (bh * G + gg)[:, None] * D + dd[None, :], o.to(out.dtype.element_ty), mask=(gg < G)[:, None])


def routed_decode_attention(q, k, v, units, unit: int, sink: int = 64, recent: int = 64,
                            block_tokens: int | None = None, splits: int | None = None,
                            num_warps: int | None = None, num_stages: int = 3, programs_per_sm: int = 2):
    """Attention of q over the always-on tokens and the tokens of `units` [B, Hkv, n_sel].

    Defaults come from a sweep on H100 PCIe (experiments/seg_routing/tune_routed_kernel.py):
    128-token tiles with 8 warps when there are few (sequence, KV head) pairs, else
    32-token tiles with 4 warps; 3 pipeline stages; about 2 programs per SM.
    """
    B, Hq, D = q.shape
    _, L, H, _ = k.shape
    if block_tokens is None:
        block_tokens = 128 if B * H < 32 else 32
    if num_warps is None:
        num_warps = 8 if block_tokens >= 128 else 4
    G = Hq // H
    GP = max(16, triton.next_power_of_2(G))
    n_sel = units.shape[-1]
    total = sink + recent + n_sel * unit
    n_tiles = triton.cdiv(total, block_tokens)
    if splits is None:  # enough programs to fill the GPU
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        splits = max(1, min(n_tiles, triton.cdiv(programs_per_sm * sms, B * H)))
    tiles_per_split = triton.cdiv(n_tiles, splits)
    splits = triton.cdiv(n_tiles, tiles_per_split)
    part_o = torch.empty(B, H, splits, GP, D, device=q.device, dtype=torch.float32)
    part_m = torch.empty(B, H, splits, GP, device=q.device, dtype=torch.float32)
    part_l = torch.empty(B, H, splits, GP, device=q.device, dtype=torch.float32)
    _routed_attn_kernel[(B, H, splits)](
        q, k, v, units, part_o, part_m, part_l, L, n_sel, sink, recent, 1.0 / math.sqrt(D),
        k.stride(0), k.stride(1), k.stride(2), H=H, G=G, GP=GP, D=D, U=unit, BT=block_tokens,
        TILES_PER_SPLIT=tiles_per_split, num_warps=num_warps, num_stages=num_stages)
    out = torch.empty(B, Hq, D, device=q.device, dtype=q.dtype)
    _merge_kernel[(B * H,)](part_o, part_m, part_l, out, splits, G=G, GP=GP, D=D, num_warps=4)
    return out


def reference_routed_attention(q, k, v, units, unit: int, sink: int = 64, recent: int = 64):
    """Plain PyTorch version of `routed_decode_attention` (fp32), for tests."""
    B, Hq, D = q.shape
    _, L, H, _ = k.shape
    G = Hq // H
    out = torch.empty(B, Hq, D, device=q.device)
    for b in range(B):
        for h in range(H):
            sel = (units[b, h].long()[:, None] * unit + torch.arange(unit, device=q.device)).flatten()
            tok = torch.cat([torch.arange(sink, device=q.device), torch.arange(L - recent, L, device=q.device), sel])
            kk, vv = k[b, tok, h].float(), v[b, tok, h].float()
            qq = q[b, h * G:(h + 1) * G].float()
            p = torch.softmax(qq @ kk.T / math.sqrt(D), dim=-1)
            out[b, h * G:(h + 1) * G] = p @ vv
    return out
