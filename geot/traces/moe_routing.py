"""MoE routing traces.

`collect_routing` runs a Hugging Face MoE model over text and records, for
every MoE layer, the top-k expert ids of every token (forward hooks on the
router linear). Routing must come from real text: random tokens collapse the
router and leave a large share of experts idle in some layers.

`records_from_trace` slices a trace into per-kernel-call records:
  * prefill: a contiguous chunk of `batch_tokens` tokens (chunked prefill);
  * decode : one token from each of `batch_tokens` different documents,
             approximating `batch_tokens` concurrent sequences each emitting
             one token (teacher-forced routing as a proxy for generated text).

Trace file (.npz): `layer_<i>` int16 [n_tokens, top_k] for each recorded
layer, `doc_offsets` int64 [n_docs + 1], and a JSON `meta` string.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass
class MoERecord:
    id: str
    source: str            # e.g. "code/prefill", "synthetic/zipf1.2"
    topk_ids: np.ndarray   # int [T, k]
    num_experts: int
    hidden: int
    intermediate: int


# Routed-expert FFN shapes: (num_experts, top_k, hidden, moe_intermediate).
# Shared experts (Qwen3.5) are a dense FFN outside the grouped GEMM.
MODEL_SHAPES = {
    "Qwen/Qwen3.5-35B-A3B": (256, 8, 2048, 512),
    "Qwen/Qwen3-30B-A3B": (128, 8, 2048, 768),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": (128, 8, 2048, 768),
    "openai/gpt-oss-20b": (32, 4, 2880, 2880),
}
DEFAULT_MODEL = "Qwen/Qwen3.5-35B-A3B"


def _text_config(config):
    return getattr(config, "text_config", None) or config


def _find_routers(model, num_experts: int):
    """Router modules: `*.mlp.gate` / `*.router` whose weight is [num_experts, hidden].

    Covers nn.Linear routers (Qwen3-MoE) and top-k router modules that return
    (logits, scores, indices) (Qwen3.5-MoE, transformers >= 5).
    """
    found = []
    for name, mod in model.named_modules():
        if not (name.endswith(".gate") or name.endswith(".router")):
            continue
        w = getattr(mod, "weight", None)
        if w is not None and w.dim() == 2 and w.shape[0] == num_experts:
            found.append((name, mod))
    return found


def collect_routing(model, tokenizer, texts: Iterable[str], out_path: str, top_k: int | None = None,
                    max_tokens_per_doc: int = 2048, layers: Sequence[int] | None = None,
                    meta: dict | None = None, device: str = "cuda",
                    max_total_tokens: int | None = None) -> dict:
    """Record top-k expert ids per token per MoE layer for `texts` (stops after `max_total_tokens`)."""
    import torch

    cfg = _text_config(model.config)
    num_experts = getattr(cfg, "num_experts", None) or getattr(cfg, "num_local_experts")
    top_k = top_k or getattr(cfg, "num_experts_per_tok")
    routers = _find_routers(model, num_experts)
    if not routers:
        raise RuntimeError("no router modules found (expected `*.gate` with a [num_experts, hidden] weight)")
    if layers is not None:
        routers = [routers[i] for i in layers]
    buf: dict[str, list[np.ndarray]] = {n: [] for n, _ in routers}

    def make_hook(name):
        def hook(_mod, _inp, out):
            if isinstance(out, tuple) and len(out) >= 3 and not out[-1].is_floating_point():
                ids = out[-1]  # the router's own selection
            else:
                logits = out[0] if isinstance(out, tuple) else out
                ids = torch.topk(logits.float().reshape(-1, logits.shape[-1]), top_k, dim=-1).indices
            buf[name].append(ids.reshape(-1, top_k).to(torch.int16).cpu().numpy())
        return hook

    handles = [m.register_forward_hook(make_hook(n)) for n, m in routers]
    offsets = [0]
    try:
        with torch.inference_mode():
            for text in texts:
                enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens_per_doc)
                ids = enc["input_ids"].to(device)
                if ids.shape[1] < 2:
                    continue
                model(input_ids=ids, use_cache=False)
                offsets.append(offsets[-1] + ids.shape[1])
                if max_total_tokens and offsets[-1] >= max_total_tokens:
                    break
    finally:
        for h in handles:
            h.remove()

    arrays = {f"layer_{i}": np.concatenate(buf[n]) for i, (n, _) in enumerate(routers)}
    info = {
        "model": getattr(model.config, "_name_or_path", ""),
        "num_experts": int(num_experts),
        "top_k": int(top_k),
        "hidden": int(cfg.hidden_size),
        "intermediate": int(getattr(cfg, "moe_intermediate_size", getattr(cfg, "intermediate_size", 0))),
        "router_modules": [n for n, _ in routers],
        **(meta or {}),
    }
    np.savez_compressed(out_path, doc_offsets=np.asarray(offsets, dtype=np.int64),
                        meta=json.dumps(info), **arrays)
    return info


def load_trace(path: str) -> tuple[dict, dict[int, np.ndarray], np.ndarray]:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    layers = {int(k.split("_")[1]): z[k] for k in z.files if k.startswith("layer_")}
    return meta, layers, z["doc_offsets"]


def records_from_trace(path: str, batch_tokens: Sequence[int], phase: str = "prefill",
                       layers: Sequence[int] | None = None, per_setting: int = 4, seed: int = 0,
                       domain: str | None = None) -> list[MoERecord]:
    meta, layer_ids, offsets = load_trace(path)
    rng = np.random.default_rng(seed)
    domain = domain or meta.get("domain", "trace")
    layers = sorted(layer_ids) if layers is None else layers
    n_docs = offsets.size - 1
    out = []
    for L in layers:
        ids = layer_ids[L]
        for B in batch_tokens:
            for j in range(per_setting):
                if phase == "prefill":
                    if ids.shape[0] < B:
                        continue
                    s = int(rng.integers(0, ids.shape[0] - B + 1))
                    sel = ids[s:s + B]
                else:  # decode: one token per document
                    docs = rng.choice(n_docs, size=B, replace=n_docs < B)
                    lo, hi = offsets[docs], offsets[docs + 1]
                    sel = ids[lo + (rng.random(B) * (hi - lo)).astype(np.int64)]
                out.append(MoERecord(
                    id=f"{domain}_{phase}_L{L}_T{B}_{j}", source=f"{domain}/{phase}",
                    topk_ids=sel.astype(np.int64), num_experts=meta["num_experts"],
                    hidden=meta["hidden"], intermediate=meta["intermediate"]))
    return out


def synthetic_routing(T: int, num_experts: int, top_k: int, zipf_s: float = 1.0,
                      seed: int = 0) -> np.ndarray:
    """Top-k ids with Zipf(s) expert popularity (s=0 uniform; larger = more skew).

    Uses Gumbel top-k on log-popularity, so each token gets k distinct experts.
    """
    rng = np.random.default_rng(seed)
    pop = 1.0 / np.arange(1, num_experts + 1) ** zipf_s
    pop = pop[rng.permutation(num_experts)]
    g = np.log(pop)[None, :] + rng.gumbel(size=(T, num_experts))
    return np.argpartition(-g, top_k - 1, axis=1)[:, :top_k].astype(np.int64)


def synthetic_records(model: str = DEFAULT_MODEL, tokens: Sequence[int] = (1, 16, 64, 256, 1024, 4096),
                      zipf: Sequence[float] = (0.0, 0.8, 1.5), seed: int = 0) -> list[MoERecord]:
    E, k, H, I = MODEL_SHAPES[model]
    out = []
    for T in tokens:
        for s in zipf:
            ids = synthetic_routing(T, E, k, s, seed=seed + T)
            out.append(MoERecord(f"syn_T{T}_zipf{s:g}", f"synthetic/zipf{s:g}", ids, E, H, I))
    return out
