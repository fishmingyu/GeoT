"""Can semantic segments route attention better than fixed blocks? (training-free)

Block-sparse attention routers (MoBA, NSA, InfLLM-v2, Quest) score fixed blocks
of 64-128 tokens and attend only to the best ones. This script asks whether
variable-length *semantic* segments, here the triples of a serialized
knowledge-graph context, make better routing units at the same KV budget.

For each question it runs a frozen model on a KGQA prompt and, at every
full-attention layer, records for the last prompt position (the one that
emits the first answer token):
  * the true attention mass on every key (averaged over the query heads that
    share each KV head, since KV is read per KV head);
  * router scores for every segment of every partition: fixed blocks of
    4-128 tokens, and three semantic partitions of the evidence:
      facts     one segment per triple line;
      fields    head / relation / tail of each triple;
      entities  every mention of one entity, across all triples, is ONE
                segment (non-contiguous, so only a gather can fetch it), and
                each triple's relation text is its own segment. Each segment's keys are
    summarised by a segment reduction (mean key, and elementwise min / max
    for a Quest-style upper bound) and scored against the query.

The prefix (instruction) and suffix (question + generation prompt) are
always attended. For a budget of f x (evidence tokens) we report the share of
the evidence's attention mass that each selection keeps:
  token oracle   best possible token-level selection (upper bound);
  <unit> oracle  best possible selection of whole units of that partition;
  <unit> mean / quest  what a training-free router picks from key summaries.

    PYTHONPATH=<transformers>=5> python experiments/seg_routing/mass_recall.py \
        --model-path <Qwen3.5-9B snapshot> --n 256 --out results/seg_routing/webqsp_qwen35_9b
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

BLOCKS = (4, 6, 8, 16, 32, 64, 128)
BUDGETS = (0.02, 0.05, 0.1, 0.2, 0.3)
CTX: dict = {}  # per-prompt segment layout, read by the probe; probe results are appended here


# ----------------------------------------------------------------------------- data
def _h(*parts) -> bytes:
    return hashlib.sha256("\0".join(map(str, parts)).encode()).digest()


def load_questions(n: int, max_facts: int, seed: str = "seg-routing"):
    """RoG-WebQSP test questions (hash-selected) with up to `max_facts` triples
    taken from the 1-hop then 2-hop neighbourhood of the topic entities. The
    gold answers play no part in selection or ordering."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    files = ["data/test-00000-of-00002-9ee8d68f7d951e1f.parquet", "data/test-00001-of-00002-773a7b8213e159f5.parquet"]
    df = pd.concat([pd.read_parquet(hf_hub_download("rmanluo/RoG-webqsp", f, repo_type="dataset")) for f in files])
    df = df.iloc[np.argsort([_h(seed, i) for i in df["id"]])].head(n)
    out = []
    for _, r in df.iterrows():
        topics = set(r["q_entity"])
        triples = [tuple(map(str, t)) for t in r["graph"]]
        hop1 = [t for t in triples if t[0] in topics or t[2] in topics]
        near = topics | {x for t in hop1 for x in (t[0], t[2])}
        hop2 = [t for t in triples if t not in hop1 and (t[0] in near or t[2] in near)]
        ranked = sorted(hop1, key=lambda t: _h(r["id"], *t)) + sorted(hop2, key=lambda t: _h(r["id"], *t))
        facts = sorted(dict.fromkeys(ranked[:max_facts]), key=lambda t: _h("order", r["id"], *t))
        out.append({"id": r["id"], "question": r["question"], "answers": list(map(str, r["answer"])),
                    "topics": sorted(topics), "facts": facts})
    return out


def build_prompt(rec, tok, cap: int):
    """Chat prompt with one 'subject | relation | object' line per fact.
    Returns token ids and, per fact, the token spans of the line, the head,
    the relation part and the tail, plus the head / tail entity strings."""
    marker = "\x00EVIDENCE\x00"
    msg = ("Give one short answer to the question. Output only the answer.\n"
           "Facts (subject | relation | object):\n" + marker + "\nQuestion: " + rec["question"])
    kw = dict(tokenize=False, add_generation_prompt=True)
    try:
        text = tok.apply_chat_template([{"role": "user", "content": msg}], enable_thinking=False, **kw)
    except TypeError:
        text = tok.apply_chat_template([{"role": "user", "content": msg}], **kw)
    prefix, suffix = text.split(marker)
    budget = cap - len(tok(prefix + suffix, add_special_tokens=False).input_ids) - 8
    lines, kept = [], []
    for h, r, t in rec["facts"]:
        s = f"{h} | {r.replace('_', ' ')} | {t}\n"
        n = len(tok(s, add_special_tokens=False).input_ids)
        if n > budget:
            break
        lines.append(s)
        kept.append((h, t))
        budget -= n
    char_spans, pos = [], len(prefix)
    for s, (h, t) in zip(lines, kept):
        # line, head, relation part (" | rel | "), tail incl. newline
        char_spans.append(((pos, pos + len(s)), (pos, pos + len(h)), (pos + len(h), pos + len(s) - len(t) - 1),
                           (pos + len(s) - len(t) - 1, pos + len(s))))
        pos += len(s)
    enc = tok(prefix + "".join(lines) + suffix, return_offsets_mapping=True, add_special_tokens=False)
    mid = np.array([(a + b - 1) // 2 for a, b in enc.offset_mapping])
    tspan = lambda ab: tuple(int(x) for x in np.searchsorted(mid, list(ab)))
    facts = []
    for (line, hd, rel, tl), (h, t) in zip(char_spans, kept):
        L = tspan(line)
        if L[1] > L[0]:
            facts.append({"line": L, "head": tspan(hd), "rel": tspan(rel), "tail": tspan(tl), "h": h, "t": t})
    return enc.input_ids, facts


def semantic_partitions(facts, lo, hi):
    """Segment id of every evidence token under the facts / fields / entities partitions."""
    n = hi - lo
    fact = np.full(n, -1, np.int64)
    field = np.full(n, -1, np.int64)
    ent = np.full(n, -1, np.int64)
    names: dict = {}
    for j, f in enumerate(facts):
        a, b = f["line"]
        fact[a - lo:b - lo] = j
        for k, part in enumerate(("head", "rel", "tail")):
            x, y = f[part]
            field[x - lo:y - lo] = 3 * j + k
    n_ent_base = len(facts)  # relation segments first (one per fact), entities after
    for j, f in enumerate(facts):
        x, y = f["rel"]
        ent[x - lo:y - lo] = j
        for part, key in (("head", "h"), ("tail", "t")):
            x, y = f[part]
            ent[x - lo:y - lo] = n_ent_base + names.setdefault(f[key], len(names))
    out = {}
    for name, seg in (("facts", fact), ("fields", field), ("entities", ent)):
        seg = np.maximum.accumulate(seg)  # stray tokens join the segment before them
        seg[seg < 0] = 0
        uniq, seg = np.unique(seg, return_inverse=True)
        out[name] = (seg.astype(np.int64), len(uniq))
    return out


# ----------------------------------------------------------------------------- probe
def _segment_summaries(k: torch.Tensor, seg_id: torch.Tensor, n_seg: int):
    """k [H, L, D], seg_id [L] in [0, n_seg) -> mean, min, max per segment, each [H, n_seg, D]."""
    H, L, D = k.shape
    idx = seg_id.view(1, L, 1).expand(H, L, D)
    kf = k.float()
    total = torch.zeros(H, n_seg, D, device=k.device).scatter_add_(1, idx, kf)
    count = torch.bincount(seg_id, minlength=n_seg).clamp_min(1).view(1, n_seg, 1)
    kmin = torch.full((H, n_seg, D), float("inf"), device=k.device).scatter_reduce_(1, idx, kf, "amin")
    kmax = torch.full((H, n_seg, D), float("-inf"), device=k.device).scatter_reduce_(1, idx, kf, "amax")
    return total / count, kmin, kmax


def seg_probe(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    out = sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    if not CTX.get("active"):
        return out
    q = query[0, :, -1].float()                       # [Hq, D], post-norm, post-RoPE
    k = key[0]                                         # [Hkv, N, D]
    hkv, groups = k.shape[0], q.shape[0] // k.shape[0]
    qg = q.view(hkv, groups, -1)                       # [Hkv, G, D]
    probs = torch.softmax(torch.einsum("hgd,hnd->hgn", qg, k.float()) * scaling, dim=-1)
    rec = {"mass": probs.mean(1).cpu()}                # [Hkv, N]
    lo, hi = CTX["evidence"]
    ke = k[:, lo:hi]
    for name, (seg_id, n_seg) in CTX["partitions"].items():
        mean, kmin, kmax = _segment_summaries(ke, seg_id, n_seg)
        s_mean = torch.einsum("hgd,hsd->hgs", qg, mean).amax(1)
        s_quest = torch.maximum(qg[:, :, None, :] * kmin[:, None], qg[:, :, None, :] * kmax[:, None]).sum(-1).amax(1)
        rec[name] = (s_mean.cpu(), s_quest.cpu())
    CTX["records"].append((module.layer_idx, rec))
    return out


# ----------------------------------------------------------------------------- selection
def _greedy(order, length, budget):
    chosen, used = [], 0
    for s in order:
        if used + length[s] <= budget:
            chosen.append(s)
            used += length[s]
    return chosen


def recall_rows(mass, lo, hi, partitions, scores, budgets):
    """Evidence-mass recall of every method at every budget, for one (layer, KV head)."""
    ev = mass[lo:hi].astype(np.float64)
    total = ev.sum()
    if total <= 0:
        return None
    out = {}
    n_ev = hi - lo
    srt = np.sort(ev)[::-1]
    for f in budgets:
        B = int(round(f * n_ev))
        out[("token oracle", f)] = srt[:B].sum() / total
        for name, (seg_id, n_seg) in partitions.items():
            m = np.bincount(seg_id, weights=ev, minlength=n_seg)
            ln = np.bincount(seg_id, minlength=n_seg)
            dens = m / np.maximum(ln, 1)
            out[(f"{name} oracle", f)] = m[_greedy(np.argsort(-dens), ln, B)].sum() / total
            s_mean, s_quest = scores[name]
            out[(f"{name} mean", f)] = m[_greedy(np.argsort(-s_mean), ln, B)].sum() / total
            out[(f"{name} quest", f)] = m[_greedy(np.argsort(-s_quest), ln, B)].sum() / total
    return out, 1.0 - total / mass.sum()


# ----------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", required=True)
    p.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--max-facts", type=int, default=160)
    p.add_argument("--cap", type=int, default=3072)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu-lock", default="results/gpu.lock")
    args = p.parse_args(argv)

    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
    from geot.harness.exclusive import gpu_lease

    AttentionInterface.register("seg_probe", seg_probe)
    tok = AutoTokenizer.from_pretrained(args.model_path)
    questions = load_questions(args.n, args.max_facts)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, layout = [], []
    with gpu_lease(args.gpu_lock or None):
        model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16,
                                                     attn_implementation="seg_probe", device_map="cuda").eval()
        t0 = time.time()
        for qi, rec in enumerate(questions):
            ids, facts = build_prompt(rec, tok, args.cap)
            if len(facts) < 4:
                continue
            spans = [f["line"] for f in facts]
            lo, hi = spans[0][0], spans[-1][1]
            dev = model.device
            partitions = {name: (torch.from_numpy(seg).to(dev), n) for name, (seg, n) in semantic_partitions(facts, lo, hi).items()}
            for b in BLOCKS:
                bid = torch.arange(lo, hi) // b
                partitions[f"block{b}"] = ((bid - bid[0]).to(dev), int(bid[-1] - bid[0]) + 1)
            CTX.update(active=True, evidence=(lo, hi), partitions=partitions, records=[])
            with torch.inference_mode():
                model(input_ids=torch.tensor([ids], device=dev), use_cache=False)
            CTX["active"] = False
            parts_np = {k: (v[0].cpu().numpy(), v[1]) for k, v in partitions.items()}
            layout.append({"id": rec["id"], "tokens": len(ids), "evidence": [lo, hi], "facts": len(spans),
                           "mean_fact_tokens": (hi - lo) / len(spans),
                           "segments": {k: int(v[1]) for k, v in parts_np.items()}})
            for layer, r in CTX["records"]:
                mass = r["mass"].numpy()
                for h in range(mass.shape[0]):
                    sc = {k: (r[k][0][h].numpy(), r[k][1][h].numpy()) for k in parts_np}
                    res = recall_rows(mass[h], lo, hi, parts_np, sc, BUDGETS)
                    if res is None:
                        continue
                    rec_map, always_share = res
                    for (method, f), v in rec_map.items():
                        rows.append({"id": rec["id"], "layer": layer, "kv_head": h, "method": method,
                                     "budget": f, "evidence_recall": v, "always_on_mass": always_share})
            if (qi + 1) % 16 == 0:
                print(f"{qi + 1}/{len(questions)} ({time.time() - t0:.0f}s)", flush=True)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "recall.csv.gz", index=False)
    (args.out / "layout.json").write_text(json.dumps(layout, indent=1))
    table = df.groupby(["method", "budget"]).evidence_recall.mean().unstack("budget")
    order = ["token oracle"] + [f"{u} {m}" for u in ("entities", "fields", "facts") + tuple(f"block{b}" for b in BLOCKS)
                                for m in ("oracle", "mean", "quest")]
    table = table.reindex([o for o in order if o in table.index])
    summary = {"model": args.model_id, "n_questions": len(layout), "budgets": list(BUDGETS),
               "mean_tokens": float(np.mean([x["tokens"] for x in layout])),
               "mean_fact_tokens": float(np.mean([x["mean_fact_tokens"] for x in layout])),
               "mean_tokens_per_segment": {k: float(np.mean([(x["evidence"][1] - x["evidence"][0]) / x["segments"][k]
                                                             for x in layout])) for k in layout[0]["segments"]},
               "always_on_mass_mean": float(df.drop_duplicates(["id", "layer", "kv_head"]).always_on_mass.mean()),
               "evidence_recall": {m: {str(b): float(v) for b, v in row.items()} for m, row in table.iterrows()}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{summary['n_questions']} questions, mean {summary['mean_tokens']:.0f} tokens, "
          f"{summary['mean_fact_tokens']:.1f} tokens per fact, always-on share of attention "
          f"{summary['always_on_mass_mean']:.2f}")
    print("evidence attention mass kept (rows: method, columns: budget as a fraction of evidence tokens)")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
