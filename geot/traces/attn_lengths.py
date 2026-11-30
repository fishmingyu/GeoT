"""Decode-attention KV-length traces.

A decode batch is described by the KV length of every running request. We
rebuild these from per-request (prompt_len, output_len) pairs with a small
continuous-batching simulator (FCFS admission under a batch-size and KV-token
budget, one token per running request per step), then snapshot steps.

Request sources:
  * `sharegpt_requests`  : ShareGPT-format JSON (chat; each assistant turn is a
                           request whose prompt is the conversation so far);
  * `swe_agent_requests` : SWE-agent trajectories (nebius/SWE-agent-trajectories;
                           each model step is a request whose prompt is the
                           whole history so far, so prompts grow long);
  * `jsonl_requests`     : any JSONL with prompt/output lengths or texts;
  * `synthetic_requests` : lognormal fits for "chat" and "agent".

Token counts use the given tokenizer, else ~4 characters per token.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class DecodeRecord:
    id: str
    source: str
    kv_lens: np.ndarray      # int [B]
    num_q_heads: int = 16
    num_kv_heads: int = 2
    head_dim: int = 256
    page_size: int = 16


# Full-attention layer shapes: (num_q_heads, num_kv_heads, head_dim). Qwen3.5
# interleaves 3 Gated-DeltaNet layers per full-attention layer; only the latter
# has a KV cache whose length varies per request.
MODEL_ATTN_SHAPES = {
    "Qwen/Qwen3.5-35B-A3B": (16, 2, 256),
    "Qwen/Qwen3-30B-A3B": (32, 4, 128),
    "meta-llama/Llama-3.1-8B": (32, 8, 128),
}
DEFAULT_MODEL = "Qwen/Qwen3.5-35B-A3B"


def simulate_continuous_batching(requests: Sequence[tuple[int, int]], max_batch: int = 256,
                                 max_kv_tokens: int = 2_000_000, snapshot_every: int = 16,
                                 max_steps: int = 200_000, steady_only: bool = True) -> list[np.ndarray]:
    """Return KV-length vectors of running requests at every `snapshot_every` decode steps.

    With `steady_only`, only steps where requests are still waiting are kept:
    the drain at the end of a finite trace (a few long stragglers) is not
    representative of a loaded server.
    """
    if min(max_batch, max_kv_tokens, snapshot_every, max_steps) < 1:
        raise ValueError("batch size, KV capacity, sampling period and horizon must be positive")
    queue = [(int(p), max(1, int(o))) for p, o in requests]
    if any(p < 1 or p + o > max_kv_tokens for p, o in queue):
        raise ValueError("request cannot fit the KV capacity or has an empty prompt")
    queue.reverse()
    kv: list[int] = []
    left: list[int] = []
    snaps = []
    for step in range(max_steps):
        # Reserve the complete known trajectory for each admitted request.
        reserved = sum(kv) + sum(left)
        while queue and len(kv) < max_batch:
            p, o = queue[-1]
            if reserved + p + o > max_kv_tokens:
                break
            queue.pop()
            kv.append(p)
            left.append(o)
            reserved += p + o
        if not kv:
            break
        if steady_only and not queue:
            break
        if step % snapshot_every == 0:
            snaps.append(np.asarray(kv, dtype=np.int64))
        # decode one token for everyone
        kv = [k + 1 for k in kv]
        left = [l - 1 for l in left]
        keep = [i for i, l in enumerate(left) if l > 0]
        kv = [kv[i] for i in keep]
        left = [left[i] for i in keep]
    return snaps


def synthetic_requests(kind: str, n: int, seed: int = 0) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    if kind == "chat":
        p = np.clip(rng.lognormal(np.log(300), 1.0, n), 4, 8192)
        o = np.clip(rng.lognormal(np.log(250), 0.8, n), 1, 4096)
    elif kind == "agent":
        p = np.clip(rng.lognormal(np.log(20_000), 0.6, n), 1024, 131_072)
        o = np.clip(rng.lognormal(np.log(300), 0.7, n), 1, 4096)
    else:
        raise KeyError(kind)
    return list(zip(p.astype(int), o.astype(int)))


def _count(text: str, tokenizer) -> int:
    return _count_many([text], tokenizer)[0]


def _count_many(texts: list[str], tokenizer) -> list[int]:
    if tokenizer is None:
        return [max(1, len(t) // 4) for t in texts]  # ~4 chars / token
    ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
    return [max(1, len(x)) for x in ids]


def _history_requests(convs: list[list[tuple[str, str]]], tokenizer, model_roles: set[str],
                      ) -> list[tuple[int, int]]:
    """Conversations of (role, text) -> one request per model turn: (history tokens, turn tokens)."""
    flat = [t for c in convs for _, t in c]
    lens = iter(_count_many(flat, tokenizer))
    out = []
    for conv in convs:
        hist = 0
        for role, _ in conv:
            n = next(lens)
            if role in model_roles and hist > 0:
                out.append((hist, n))
            hist += n
    return out


def sharegpt_requests(path: str, tokenizer=None, limit: int | None = 5000, seed: int = 0
                      ) -> list[tuple[int, int]]:
    """Each assistant turn -> (prompt incl. history, output) lengths, from `limit` conversations."""
    with open(path) as f:
        data = json.load(f)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(data))[:limit] if limit else range(len(data))
    convs = []
    for i in idx:
        turns = [(t.get("from"), t.get("value") or "") for t in data[i].get("conversations", [])]
        if any(r in ("gpt", "assistant") for r, _ in turns):
            convs.append(turns)
    return _history_requests(convs, tokenizer, {"gpt", "assistant"})


def swe_agent_requests(path: str, tokenizer=None, limit: int | None = 1000, seed: int = 0
                       ) -> list[tuple[int, int]]:
    """SWE-agent trajectories (parquet with a `trajectory` column of role/text messages)."""
    import pandas as pd

    df = pd.read_parquet(path, columns=["trajectory"])
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=seed)
    convs = []
    for traj in df["trajectory"]:
        convs.append([(m.get("role"), m.get("text") or m.get("system_prompt") or "") for m in traj])
    return _history_requests(convs, tokenizer, {"ai", "assistant"})


def jsonl_requests(path: str, tokenizer=None, prompt_key: str = "prompt",
                   output_key: str = "output") -> list[tuple[int, int]]:
    """JSONL rows with either integer `<key>_len` fields or text fields."""
    out = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            p = row.get(f"{prompt_key}_len") or _count(row[prompt_key], tokenizer)
            o = row.get(f"{output_key}_len") or _count(row[output_key], tokenizer)
            out.append((int(p), int(o)))
    return out


def records_from_requests(requests, source: str, n_records: int = 16, model: str = DEFAULT_MODEL,
                          max_batch: int = 256, max_kv_tokens: int = 2_000_000, page_size: int = 16,
                          seed: int = 0, batch_caps: Sequence[int] | None = None) -> list[DecodeRecord]:
    """Snapshots of a simulated serving run; optionally sub-sample batch sizes to `batch_caps`."""
    hq, hkv, d = MODEL_ATTN_SHAPES[model]
    rng = np.random.default_rng(seed)
    # Arrival order: requests of one conversation / trajectory are spread out
    # in time on a real server, so shuffle before FCFS admission.
    requests = [requests[i] for i in rng.permutation(len(requests))]
    snaps = simulate_continuous_batching(requests, max_batch=max_batch, max_kv_tokens=max_kv_tokens)
    if not snaps:
        return []
    pick = rng.choice(len(snaps), size=min(n_records, len(snaps)), replace=False)
    out = []
    for j, i in enumerate(sorted(pick)):
        kv = snaps[i]
        if batch_caps:
            cap = int(batch_caps[j % len(batch_caps)])
            if kv.size > cap:
                kv = rng.choice(kv, size=cap, replace=False)
        out.append(DecodeRecord(f"{source}_step{i}_B{kv.size}", source, kv.astype(np.int64),
                                hq, hkv, d, page_size))
    return out
