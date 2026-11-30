"""Does segment-routed decode attention keep KGQA accuracy? (training-free)

Prefill runs dense over all prompt tokens but the last. At every
full-attention layer the prefill keys of the evidence are summarised per
segment by a segment reduction (mean key per segment and KV head, stored in
the cache dtype), once. The last prompt token is then fed as the first decode
step, so the first answer token is already produced under routing (short
KGQA answers would otherwise hide most of the effect). Each decode step scores the
segment summaries with its query (max over the query heads of a KV head),
keeps the best segments under a token budget, and attends only to them plus
the always-on context (instruction prefix, question, generation prompt and
the tokens generated so far). Selection is per KV head. The restriction is
applied as an attention mask, so this measures accuracy only; a kernel that
reads just the selected KV is the follow-up.

Arms: dense; exact token top-k (scores every key, so it saves nothing, but
bounds what any router could keep); fixed blocks of 4 / 6 / 8 / 16 / 64 / 128
tokens (64-128 is the granularity of existing block-sparse routers) and the
semantic partitions (fields, facts), all routed by mean-key summaries.

The summary is exact-match centred: per arm and budget, and paired
per-question comparisons (block4 vs block16 / 64 / 128, fields vs block6,
token top-k vs block4) with the questions only one side answers and a paired
bootstrap interval, overall and on questions whose dense answer has at least
two tokens.

    PYTHONPATH=<transformers>=5> python experiments/seg_routing/routed_decode.py \
        --model-path <Qwen3.5-9B snapshot> --n 256 --out results/seg_routing/decode_webqsp_qwen35_9b
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import string
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mass_recall import build_prompt, load_questions, semantic_partitions  # noqa: E402

CTX: dict = {}


def routed_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    layer = module.layer_idx
    if query.shape[2] > 1:  # prefill: dense, and summarise evidence segments once
        if CTX.get("summarise"):
            lo, hi = CTX["evidence"]
            ke = key[0, :, lo:hi].float()                      # [Hkv, E, D]
            summ = {}
            for name, (seg_id, n_seg) in CTX["partitions"].items():
                H, E, D = ke.shape
                tot = torch.zeros(H, n_seg, D, device=ke.device).scatter_add_(1, seg_id.view(1, E, 1).expand(H, E, D), ke)
                cnt = torch.bincount(seg_id, minlength=n_seg).clamp_min(1).view(1, n_seg, 1)
                summ[name] = (tot / cnt).to(key.dtype)
            CTX["summaries"][layer] = summ
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)

    arm = CTX["arm"]
    if arm == "dense":
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    lo, hi = CTX["evidence"]
    L = key.shape[2]
    hkv = key.shape[1]
    groups = query.shape[1] // hkv
    qg = query[0, :, 0].float().view(hkv, groups, -1)          # [Hkv, G, D]
    budget = CTX["budget_tokens"]
    allowed = torch.ones(hkv, L, dtype=torch.bool, device=key.device)
    allowed[:, lo:hi] = False
    if arm == "token_topk":
        s = torch.einsum("hgd,hnd->hgn", qg, key[0, :, lo:hi].float()).amax(1)   # [Hkv, E]
        top = s.topk(min(budget, hi - lo), dim=-1).indices
        allowed[:, lo:hi].scatter_(1, top, True)
    else:
        seg_id, n_seg = CTX["partitions"][arm]
        length = CTX["seg_len"][arm]
        score = torch.einsum("hgd,hsd->hgs", qg, CTX["summaries"][layer][arm].float()).amax(1)  # [Hkv, S]
        order = torch.argsort(score, dim=-1, descending=True)
        # whole segments, best first, while they fit in the budget
        cum = torch.cumsum(length[order], dim=-1)
        keep = torch.zeros_like(score, dtype=torch.bool).scatter_(1, order, cum <= budget)
        allowed[:, lo:hi] = keep.gather(1, seg_id.view(1, -1).expand(hkv, -1))
    mask = torch.zeros(1, hkv * groups, 1, L, dtype=query.dtype, device=query.device)
    mask.masked_fill_(~allowed.repeat_interleave(groups, 0)[None, :, None, :], float("-inf"))
    return sdpa_attention_forward(module, query, key, value, mask, scaling=scaling, dropout=dropout, **kwargs)


_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(c for c in s if c not in string.punctuation)
    return " ".join(_ARTICLES.sub(" ", s).split())


def score(pred: str, golds) -> dict:
    p = normalize(pred.strip().split("\n")[0])
    g = [normalize(x) for x in golds]
    return {"exact": any(p == x for x in g if x), "contains": any(x and x in p for x in g)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--max-facts", type=int, default=160)
    ap.add_argument("--cap", type=int, default=3072)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--arms", nargs="+", default=["token_topk", "fields", "facts", "block4", "block6", "block8",
                                                   "block16", "block64", "block128"])
    ap.add_argument("--new-tokens", type=int, default=24)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu-lock", default="results/gpu.lock")
    args = ap.parse_args(argv)

    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
    from geot.harness.exclusive import gpu_lease

    AttentionInterface.register("seg_routed", routed_attention)
    tok = AutoTokenizer.from_pretrained(args.model_path)
    stops = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    questions = load_questions(args.n, args.max_facts)
    args.out.mkdir(parents=True, exist_ok=True)
    runs = [("dense", None)] + [(a, b) for a in args.arms for b in args.budgets]
    rows = []
    with gpu_lease(args.gpu_lock or None):
        model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16,
                                                     attn_implementation="seg_routed", device_map="cuda").eval()
        dev = model.device
        t0 = time.time()
        for qi, rec in enumerate(questions):
            ids, facts = build_prompt(rec, tok, args.cap)
            if len(facts) < 4:
                continue
            lo, hi = facts[0]["line"][0], facts[-1]["line"][1]
            parts = semantic_partitions(facts, lo, hi)
            for b in (4, 6, 8, 16, 64, 128):
                bid = np.arange(lo, hi) // b
                parts[f"block{b}"] = (bid - bid[0], int(bid[-1] - bid[0]) + 1)
            CTX.update(evidence=(lo, hi), summaries={}, summarise=True,
                       partitions={k: (torch.from_numpy(v[0]).to(dev), v[1]) for k, v in parts.items()},
                       seg_len={k: torch.bincount(torch.from_numpy(v[0]).to(dev), minlength=v[1]) for k, v in parts.items()})
            with torch.inference_mode():
                pre = model(input_ids=torch.tensor([ids[:-1]], device=dev), use_cache=True)
            CTX["summarise"] = False
            cache0 = pre.past_key_values
            del pre
            for arm, budget in runs:
                CTX["arm"] = arm
                CTX["budget_tokens"] = int(round((budget or 1.0) * (hi - lo)))
                cache = copy.deepcopy(cache0)
                nxt, feed = None, ids[-1]       # the last prompt token is the first routed step
                out_ids = []
                with torch.inference_mode():
                    for step in range(args.new_tokens + 1):
                        o = model(input_ids=torch.tensor([[feed]], device=dev), past_key_values=cache, use_cache=True)
                        cache = o.past_key_values
                        nxt = int(o.logits[0, -1].argmax())
                        if nxt in stops or step == args.new_tokens:
                            break
                        out_ids.append(nxt)
                        feed = nxt
                text = tok.decode(out_ids, skip_special_tokens=True)
                rows.append({"id": rec["id"], "arm": arm, "budget": budget, "evidence_tokens": hi - lo,
                             "prediction": text, "n_tokens": len(out_ids), "answers": rec["answers"],
                             **score(text, rec["answers"])})
            if (qi + 1) % 16 == 0:
                print(f"{qi + 1}/{len(questions)} ({time.time() - t0:.0f}s)", flush=True)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_json(args.out / "predictions.jsonl", orient="records", lines=True, force_ascii=False)
    summary = summarize(df)
    summary["model"] = args.model_id
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


PAIRS = [("block4", "block16"), ("block4", "block64"), ("block4", "block128"), ("fields", "block6"),
         ("token_topk", "block4"), ("block16", "block64")]


def _paired(a, b, rng, n_boot=4000):
    """Exact-match comparison of two arms on the same questions."""
    d = a.astype(float) - b.astype(float)
    boot = [rng.choice(d, d.size).mean() for _ in range(n_boot)] if d.size else [0.0]
    return {"n": int(d.size), "a_exact": float(a.mean()) if d.size else 0.0, "b_exact": float(b.mean()) if d.size else 0.0,
            "diff": float(d.mean()) if d.size else 0.0, "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "only_a": int(((a == 1) & (b == 0)).sum()), "only_b": int(((a == 0) & (b == 1)).sum())}


def summarize(df) -> dict:
    rng = np.random.default_rng(0)
    dense = df[df.arm == "dense"].set_index("id")
    multi = dense.index[dense.n_tokens >= 2]
    out = {"n_questions": int(dense.shape[0]), "n_multi_token": int(len(multi)),
           "dense": {"exact": float(dense.exact.mean()), "contains": float(dense.contains.mean())},
           "arms": {}, "pairs": {}}
    table = {}
    for (arm, budget), g in df[df.arm != "dense"].groupby(["arm", "budget"]):
        g = g.set_index("id").loc[dense.index]
        table[(arm, budget)] = g
        out["arms"][f"{arm}@{budget:g}"] = {
            "exact": float(g.exact.mean()), "contains": float(g.contains.mean()),
            "vs_dense_exact": _paired(g.exact.to_numpy(), dense.exact.to_numpy(), rng),
            "same_answer_as_dense": float((g.prediction == dense.prediction).mean())}
    for budget in sorted({b for _, b in table}):
        for a, b in PAIRS:
            if (a, budget) in table and (b, budget) in table:
                A, B = table[(a, budget)], table[(b, budget)]
                out["pairs"][f"{a} vs {b} @{budget:g}"] = {
                    "all": _paired(A.exact.to_numpy(), B.exact.to_numpy(), rng),
                    "multi_token": _paired(A.loc[multi].exact.to_numpy(), B.loc[multi].exact.to_numpy(), rng)}
    return out


if __name__ == "__main__":
    main()
