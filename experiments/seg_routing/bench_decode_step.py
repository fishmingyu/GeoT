"""End-to-end decode-step time of a Qwen3.5-9B-shaped model: dense vs. routed attention.

The serving stacks on this machine cannot run Qwen3.5 (vLLM 0.11 lacks it;
transformers falls back to PyTorch reference kernels for Gated DeltaNet and
grows the KV cache by concatenation), so this builds the decode step from
the real layer shapes with random bf16 weights and times it as one CUDA
graph:

  32 layers: 24 Gated DeltaNet (qkv / z / a / b projections, depthwise conv
  state, gated delta-rule update of a [B, 32, 128, 128] fp32 state, gated
  RMS norm, out projection) and 8 full-attention layers (gated q / k / v
  projections, q / k RMS norm, KV-cache write, attention, o projection),
  each followed by a 4096 -> 12288 -> 4096 SwiGLU MLP; final norm and the
  248,320-way LM head.

Attention arms: FlashInfer tensor-core decode over the whole cache (dense),
`geot.routing` with U-token units at a KV budget (unit summaries built once
per context), and no attention at all (a floor for everything else). The
delta-rule state update is written with several PyTorch ops and moves the
state more often than a fused kernel would, which makes the non-attention
part slower and the routed speedups conservative. RoPE is omitted.

    python experiments/seg_routing/bench_decode_step.py --out results/seg_routing/decode_step
"""
from __future__ import annotations

import ctypes
import os

_SYS_STDCXX = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
if os.path.exists(_SYS_STDCXX):
    try:
        ctypes.CDLL(_SYS_STDCXX, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from geot.harness.exclusive import gpu_lease, wait_for_exclusive  # noqa: E402
from geot.harness.timing import capture_graph, clock_status, time_kernel  # noqa: E402
from geot.routing import route_units, routed_decode_attention  # noqa: E402

HID, INTER, VOCAB, LAYERS = 4096, 12288, 248320, 32
AH, AKV, AD = 16, 4, 256                  # full attention: query heads, KV heads, head dim
LK, LV, LKD, LVD = 16, 32, 128, 128       # Gated DeltaNet: key heads, value heads, key / value head dims


def rms(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


class Model:
    def __init__(self, B, L, dev, dtype=torch.bfloat16):
        g = torch.Generator(device=dev).manual_seed(0)
        r = lambda *s: (torch.randn(*s, device=dev, generator=g) * 0.02).to(dtype)
        self.B, self.L = B, L
        self.layers = []
        for i in range(LAYERS):
            mlp = dict(n2=torch.ones(HID, device=dev, dtype=dtype), wg=r(INTER, HID), wu=r(INTER, HID), wd=r(HID, INTER))
            if i % 4 == 3:  # full attention
                lay = dict(kind="attn", n1=torch.ones(HID, device=dev, dtype=dtype), wq=r(2 * AH * AD, HID),
                           wk=r(AKV * AD, HID), wv=r(AKV * AD, HID), wo=r(HID, AH * AD),
                           qn=torch.ones(AD, device=dev, dtype=dtype), kn=torch.ones(AD, device=dev, dtype=dtype),
                           kc=torch.randn(B, L, AKV, AD, device=dev, generator=g).to(dtype),
                           vc=torch.randn(B, L, AKV, AD, device=dev, generator=g).to(dtype))
            else:           # Gated DeltaNet
                cq = 2 * LK * LKD + LV * LVD
                lay = dict(kind="gdn", n1=torch.ones(HID, device=dev, dtype=dtype), wqkv=r(cq, HID), wz=r(LV * LVD, HID),
                           wa=r(LV, HID), wb=r(LV, HID), conv=r(cq, 4), alog=torch.zeros(LV, device=dev),
                           dtb=torch.zeros(LV, device=dev), norm=torch.ones(LVD, device=dev, dtype=dtype),
                           wo=r(HID, LV * LVD), cstate=torch.zeros(B, cq, 4, device=dev, dtype=dtype),
                           state=torch.zeros(B, LV, LKD, LVD, device=dev))
            lay.update(mlp)
            self.layers.append(lay)
        self.nf = torch.ones(HID, device=dev, dtype=dtype)
        self.head = r(VOCAB, HID)
        self.x = r(B, HID)
        self.pos = L - 1  # each step rewrites the last cache slot

    def gdn(self, lay, h):
        B = self.B
        qkv = h @ lay["wqkv"].T
        st = lay["cstate"]
        st.copy_(torch.cat([st[..., 1:], qkv[..., None]], -1))      # shift in the new input
        qkv = F.silu((st * lay["conv"]).sum(-1))
        q, k, v = qkv.split([LK * LKD, LK * LKD, LV * LVD], -1)
        q = F.normalize(q.view(B, LK, LKD).float(), dim=-1).repeat_interleave(LV // LK, 1)
        k = F.normalize(k.view(B, LK, LKD).float(), dim=-1).repeat_interleave(LV // LK, 1)
        v = v.view(B, LV, LVD).float()
        beta = torch.sigmoid((h @ lay["wb"].T).float())
        decay = torch.exp(-torch.exp(lay["alog"]) * F.softplus((h @ lay["wa"].T).float() + lay["dtb"]))
        S = lay["state"]
        S.mul_(decay[..., None, None])
        err = v - torch.einsum("bhkv,bhk->bhv", S, k)
        S.add_(torch.einsum("bhk,bhv->bhkv", k, beta[..., None] * err))
        o = torch.einsum("bhkv,bhk->bhv", S, q).to(h.dtype)
        z = (h @ lay["wz"].T).view(B, LV, LVD)
        o = rms(o, lay["norm"]) * F.silu(z)
        return o.reshape(B, -1) @ lay["wo"].T

    def attn(self, lay, h, mode):
        B = self.B
        qg = (h @ lay["wq"].T).view(B, AH, 2 * AD)
        q, gate = qg[..., :AD], qg[..., AD:]
        q = rms(q, lay["qn"])
        k = rms((h @ lay["wk"].T).view(B, AKV, AD), lay["kn"])
        v = (h @ lay["wv"].T).view(B, AKV, AD)
        lay["kc"][:, self.pos] = k
        lay["vc"][:, self.pos] = v
        if mode == "none":
            o = q
        elif mode == "dense":
            n_pages = self.L // 16
            o = lay["fi"].run(q.contiguous(), (lay["kc"].view(B * n_pages, 16, AKV, AD), lay["vc"].view(B * n_pages, 16, AKV, AD)))
        else:
            unit, n_sel = mode
            units = route_units(q.contiguous(), lay["summ"], n_sel)
            o = routed_decode_attention(q.contiguous(), lay["kc"], lay["vc"], units, unit)
        o = o * torch.sigmoid(gate)
        return o.reshape(B, -1) @ lay["wo"].T

    def step(self, mode):
        x = self.x
        for lay in self.layers:
            h = rms(x, lay["n1"])
            x = x + (self.gdn(lay, h) if lay["kind"] == "gdn" else self.attn(lay, h, mode))
            h = rms(x, lay["n2"])
            x = x + (F.silu(h @ lay["wg"].T) * (h @ lay["wu"].T)) @ lay["wd"].T
        return rms(x, self.nf) @ self.head.T


def run_config(B, L, args, dev):
    import flashinfer

    m = Model(B, L, dev)
    ws = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    n_pages = L // 16
    for lay in m.layers:
        if lay["kind"] == "attn":
            w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", use_tensor_cores=True)
            w.plan(torch.arange(0, (B + 1) * n_pages, n_pages, device=dev, dtype=torch.int32),
                   torch.arange(B * n_pages, device=dev, dtype=torch.int32),
                   torch.full((B,), 16, device=dev, dtype=torch.int32), AH, AKV, AD, 16,
                   q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
            lay["fi"] = w
    times = {}
    for arm in ["none", "dense"] + args.arms:
        mode = arm
        if "@" in arm:
            unit, budget = arm.split("@")
            unit, budget = int(unit), float(budget)
            for lay in m.layers:
                if lay["kind"] == "attn":
                    kc = lay["kc"]
                    lay["summ"] = kc.view(B, L // unit, unit, AKV, AD).float().mean(2).to(kc.dtype).transpose(1, 2).contiguous()
            mode = (unit, max(1, int(budget * L) // unit))
        g, _ = capture_graph(lambda: m.step(mode))
        times[arm] = time_kernel(g.replay, warmup=3, reps=args.reps, min_warmup_ms=200, flush=False).median_ms
        g = None
        torch.cuda.empty_cache()
    row = dict(batch=B, context=L, none_ms=times["none"], dense_ms=times["dense"],
               attention_share_dense=(times["dense"] - times["none"]) / times["dense"])
    for arm in args.arms:
        row[f"{arm}_ms"] = times[arm]
        row[f"{arm}_speedup"] = times["dense"] / times[arm]
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="+", default=["1x8192", "1x131072", "8x32768", "8x131072", "32x8192", "32x32768"],
                   help="BATCHxCONTEXT")
    p.add_argument("--arms", nargs="+", default=["16@0.05", "4@0.02", "64@0.1"], help="UNIT@BUDGET")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu-lock", default="results/gpu.lock")
    args = p.parse_args(argv)

    dev = torch.device("cuda")
    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    with gpu_lease(args.gpu_lock or None):
        wait_for_exclusive(dev, 600)
        for cfg in args.configs:
            B, L = map(int, cfg.split("x"))
            row = run_config(B, L, args, dev)
            rows.append(row)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            torch.cuda.empty_cache()
    (args.out / "decode_step.json").write_text(json.dumps({"rows": rows, "clock": clock_status()}, indent=1))


if __name__ == "__main__":
    main()
