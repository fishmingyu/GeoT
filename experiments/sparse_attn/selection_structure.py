"""How stable and how contiguous are block-sparse attention selections, and does that depend on the task?

Trained block-sparse attention (InfLLM-v2 in MiniCPM4, CSA in DeepSeek-V4,
CSA2 with cross-layer index reuse in DeepSeek-V4.1-Flash) compresses keys by
a segment reduction, scores the compressed keys with the current query and
attends to the top-k blocks. Whether a kernel can reuse a previous selection
(from the previous decode step, the previous layer or another head), and
whether selected blocks are contiguous enough to read as runs, depends on the
input. This probe measures those properties on real queries and keys.

The model is Qwen3.5-9B (8 full-attention layers, 16 query heads, 4 KV heads,
head dim 256), which is not trained with sparse attention, so the selection
rule is applied training-free:

  compressed keys   mean of K over windows of 32 tokens with stride 16;
  window scores     softmax of q . c / sqrt(d) over the windows, summed over
                    the query heads that share the KV head (per-head
                    selection) or over all query heads (shared selection);
  block scores      max over the windows that overlap each 64-token block;
  selection         top-64 blocks, always including block 0 and the two
                    most recent blocks (InfLLM-v2 defaults).

Contexts are exactly --length tokens from four task types: SWE-agent
trajectories (agent), concatenated ShareGPT conversations (chat), HotpotQA
paragraphs with distractors from other questions followed by a question
(multidoc), and serialized WebQSP knowledge-graph triples followed by a
question (kg). The last --positions prompt positions act as teacher-forced
decode steps.

    PYTHONPATH=<transformers>=5> python experiments/sparse_attn/selection_structure.py \
        --model-path <Qwen3.5-9B snapshot> --out results/sparse_attn/selection_qwen35_9b
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

KERNEL, STRIDE, BLOCK, TOPK, INIT, LOCAL = 32, 16, 64, 64, 1, 2
HUB = [Path.home() / ".cache/huggingface/hub", Path("/mnt/conda/huggingface/hub")]
CTX: dict = {"active": False}


def _find(pattern: str) -> list[str]:
    out = []
    for h in HUB:
        out += sorted(glob.glob(str(h / pattern)))
    return out


# ----------------------------------------------------------------------------- contexts
def agent_texts(tok, n, length, seed):
    import pandas as pd

    df = pd.read_parquet(_find("datasets--nebius--SWE-agent-trajectories/snapshots/*/data/train-00000-*.parquet")[0],
                         columns=["trajectory"]).sample(frac=1.0, random_state=seed)
    role = {"system": "system", "user": "user", "ai": "assistant", "assistant": "assistant"}
    for traj in df.trajectory:
        msgs = [{"role": role.get(m.get("role"), "user"), "content": m.get("text") or m.get("system_prompt") or ""}
                for m in traj]
        yield tok.apply_chat_template(msgs, tokenize=False)


def chat_texts(tok, n, length, seed):
    data = json.load(open(_find("datasets--anon8231489123--ShareGPT_Vicuna_unfiltered/snapshots/*/ShareGPT_V3_unfiltered_cleaned_split.json")[0]))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(data))
    msgs, used = [], 0
    for i in order:
        conv = data[i].get("conversations") or []
        for m in conv:
            msgs.append({"role": "user" if m.get("from") == "human" else "assistant", "content": m.get("value", "")})
        used += sum(len(m.get("value", "")) for m in conv)
        if used > 6 * length:            # enough characters for one context
            yield tok.apply_chat_template(msgs, tokenize=False)
            msgs, used = [], 0


def multidoc_texts(tok, n, length, seed):
    import pandas as pd

    df = pd.read_parquet(_find("datasets--hotpot_qa/snapshots/*/distractor/validation-*.parquet")[0]).sample(frac=1.0, random_state=seed)
    rows = list(df.itertuples())
    for i, target in enumerate(rows):
        paras = []
        for r in [target] + rows[i + 1:i + 40]:
            for title, sents in zip(r.context["title"], r.context["sentences"]):
                paras.append(f"## {title}\n{''.join(sents)}")
        rng = np.random.default_rng([seed, i])
        rng.shuffle(paras)
        q = f"Question: {target.question}\nAnswer using the documents above."
        yield tok.apply_chat_template([{"role": "user", "content": "\n\n".join(paras) + "\n\n" + q}],
                                      tokenize=False, add_generation_prompt=True), q


def kg_texts(tok, n, length, seed):
    import pandas as pd

    files = _find("datasets--rmanluo--RoG-webqsp/snapshots/*/data/test-*.parquet")
    df = pd.concat([pd.read_parquet(f) for f in files]).sample(frac=1.0, random_state=seed)
    for r in df.itertuples():
        triples = "\n".join(f"({h}, {rel}, {t})" for h, rel, t in r.graph)
        q = f"Question: {r.question}\nAnswer using the knowledge graph triples above."
        yield tok.apply_chat_template([{"role": "user", "content": triples + "\n\n" + q}],
                                      tokenize=False, add_generation_prompt=True), q


def contexts(domain, tok, n, length, seed=0):
    """Token-id lists of exactly `length` tokens. For QA domains the question is kept at the end."""
    gen = {"agent": agent_texts, "chat": chat_texts, "multidoc": multidoc_texts, "kg": kg_texts}[domain](tok, n, length, seed)
    out = []
    for item in gen:
        if isinstance(item, tuple):
            text, q = item
            ids = tok(text, add_special_tokens=False).input_ids
            tail = len(tok(q, add_special_tokens=False).input_ids) + 16
            if len(ids) < length:
                continue
            ids = ids[:length - tail] + ids[-tail:]
        else:
            ids = tok(item, add_special_tokens=False).input_ids
            if len(ids) < length:
                continue
            ids = ids[:length]
        out.append(ids)
        if len(out) == n:
            break
    return out


# ----------------------------------------------------------------------------- selection
def block_scores(q, k, positions, scale):
    """q: [Hq, P, D] (fp32), k: [Hkv, N, D]. Returns window-probability block scores [Hq, P, n_blocks]."""
    hkv, n, d = k.shape
    n_win = (n - KERNEL) // STRIDE + 1
    win = k.float().unfold(1, KERNEL, STRIDE).mean(-1)                    # [Hkv, n_win, D]
    g = q.shape[0] // hkv
    logits = torch.einsum("hgpd,hwd->hgpw", q.view(hkv, g, *q.shape[1:]), win) * scale
    end = torch.arange(n_win, device=k.device) * STRIDE + KERNEL - 1        # last token of each window
    logits = logits.masked_fill(end[None, None, None, :] > positions[None, None, :, None], float("-inf"))
    prob = torch.softmax(logits, -1).reshape(q.shape[0], q.shape[1], n_win)
    n_blocks = (n + BLOCK - 1) // BLOCK
    per_block = BLOCK // STRIDE
    pad = n_blocks * per_block + 1 - n_win                                  # windows overlapping block b: [4b-1, 4b+3]
    padded = torch.nn.functional.pad(prob, (1, max(pad, 0)), value=0.0)[..., :n_blocks * per_block + 1]
    idx = torch.arange(n_blocks, device=k.device)[:, None] * per_block + torch.arange(per_block + 1, device=k.device)
    return padded[..., idx].amax(-1)                                        # [Hq, P, n_blocks]


def select(scores, positions):
    """scores: [S, P, n_blocks] -> boolean [S, P, n_blocks] with TOPK blocks per row."""
    s, p, nb = scores.shape
    cur = positions // BLOCK
    b = torch.arange(nb, device=scores.device)
    scores = scores.masked_fill(b[None, None, :] > cur[None, :, None], float("-inf"))
    forced = (b[None, :] < INIT) | ((b[None, :] <= cur[:, None]) & (b[None, :] > cur[:, None] - LOCAL))
    scores = torch.where(forced[None], torch.full_like(scores, float("inf")), scores)
    top = scores.topk(min(TOPK, nb), -1).indices
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top, True)
    return mask & (b[None, None, :] <= cur[None, :, None])


def overlap(a, b):
    return (a & b).sum(-1).float() / a.sum(-1).clamp(min=1).float()


def runs(mask):
    edges = mask[..., 1:] & ~mask[..., :-1]
    return (edges.sum(-1) + mask[..., 0].long()).float()


def probe(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    out = sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    if not CTX["active"]:
        return out
    with torch.no_grad():
        P = CTX["positions"]
        n = key.shape[2]
        pos = torch.arange(n - P, n, device=key.device)
        q = query[0, :, -P:].float()                                       # [Hq, P, D]
        k = key[0]                                                         # [Hkv, N, D]
        hkv = k.shape[0]
        g = q.shape[0] // hkv
        sc = block_scores(q, k, pos, scaling)                              # [Hq, P, nb]
        per_head = select(sc.view(hkv, g, P, -1).sum(1), pos)              # [Hkv, P, nb]
        shared = select(sc.sum(0, keepdim=True), pos)[0]                   # [P, nb]
        # true attention mass per KV head (mean over its query heads) on each block
        logits = torch.einsum("hgpd,hnd->hgpn", q.view(hkv, g, P, -1), k.float()) * scaling
        causal = torch.arange(n, device=k.device)[None, :] > pos[:, None]
        mass = torch.softmax(logits.masked_fill(causal[None, None], float("-inf")), -1).mean(1)   # [Hkv, P, N]
        nb = per_head.shape[-1]
        mass_b = torch.nn.functional.pad(mass, (0, nb * BLOCK - n)).view(hkv, P, nb, BLOCK).sum(-1)
        rec = dict(layer=module.layer_idx, per_head=per_head.cpu(), shared=shared.cpu(), mass=mass_b.cpu())
        if CTX.get("dump"):
            # per query head and block: log-sum-exp of the logits, what a block-sparse kernel sees
            masked = logits.masked_fill(causal[None, None], float("-inf"))
            padded = torch.nn.functional.pad(masked, (0, nb * BLOCK - n), value=float("-inf"))
            rec["lse"] = padded.view(hkv, g, P, nb, BLOCK).logsumexp(-1).half().cpu()   # [Hkv, G, P, nb]
            rec["q"] = q.view(hkv, g, P, -1).half().cpu()                                  # [Hkv, G, P, D]
        CTX["records"].append(rec)
    return out


def summarize(domain, cid, records):
    rows = []
    layers = sorted({r["layer"] for r in records})
    by_layer = {r["layer"]: r for r in records}
    for li, layer in enumerate(layers):
        r = by_layer[layer]
        ph, sh, mass = r["per_head"], r["shared"], r["mass"]               # [H,P,nb], [P,nb], [H,P,nb]
        hkv, P, _ = ph.shape
        step_ph = overlap(ph[:, 1:], ph[:, :-1]).mean().item()
        step_sh = overlap(sh[1:], sh[:-1]).mean().item()
        heads = [overlap(ph[a], ph[b]).mean().item() for a in range(hkv) for b in range(a + 1, hkv)]
        prev = by_layer[layers[li - 1]] if li else None
        layer_sh = overlap(sh, prev["shared"]).mean().item() if prev else float("nan")
        layer_ph = overlap(ph, prev["per_head"]).mean().item() if prev else float("nan")
        recall_ph = (mass * ph).sum(-1).mean().item()
        recall_sh = (mass * sh[None]).sum(-1).mean().item()
        # recall when step t reuses the selection made `age` steps earlier, and when a layer reuses
        # the previous full-attention layer's shared selection (CSA2-style cross-layer reuse)
        aged = {f"recall_age{a}": (mass[:, a:] * ph[:, :-a]).sum(-1).mean().item() for a in (1, 2, 4, 8, 16) if a < P}
        recall_prev_layer = (mass * prev["shared"][None]).sum(-1).mean().item() if prev else float("nan")
        oracle = mass.topk(TOPK, -1).values.sum(-1).mean().item()
        rows.append(dict(domain=domain, context=cid, layer=layer, step_reuse=step_ph, step_reuse_shared=step_sh,
                         layer_reuse_shared=layer_sh, layer_reuse_per_head=layer_ph, head_agreement=float(np.mean(heads)),
                         runs_per_head=runs(ph).mean().item(), runs_shared=runs(sh).mean().item(),
                         recall_per_head=recall_ph, recall_shared=recall_sh, recall_prev_layer=recall_prev_layer,
                         recall_block_oracle=oracle, **aged))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", required=True)
    p.add_argument("--domains", nargs="+", default=["agent", "chat", "multidoc", "kg"])
    p.add_argument("--n", type=int, default=12, help="contexts per domain")
    p.add_argument("--length", type=int, default=16384)
    p.add_argument("--positions", type=int, default=32)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu-lock", default="results/gpu.lock")
    p.add_argument("--dump-steps", action="store_true", help="save per-step block log-sum-exp and selections")
    args = p.parse_args(argv)

    import pandas as pd
    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
    from geot.harness.exclusive import gpu_lease, wait_for_exclusive

    AttentionInterface.register("sel_probe", probe)
    tok = AutoTokenizer.from_pretrained(args.model_path)
    ctxs = {d: contexts(d, tok, args.n, args.length) for d in args.domains}
    print({d: len(v) for d, v in ctxs.items()}, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, sel = [], {}
    with gpu_lease(args.gpu_lock or None):
        wait_for_exclusive(torch.device("cuda"), 600)
        model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16,
                                                     attn_implementation="sel_probe", device_map="cuda").eval()
        t0 = time.time()
        for d, items in ctxs.items():
            for ci, ids in enumerate(items):
                CTX.update(active=True, positions=args.positions, records=[], dump=args.dump_steps)
                with torch.inference_mode():
                    model(input_ids=torch.tensor([ids], device=model.device), use_cache=False, logits_to_keep=1)
                CTX["active"] = False
                rows += summarize(d, ci, CTX["records"])
                if args.dump_steps:
                    (args.out / "steps").mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(args.out / "steps" / f"{d}_{ci}.npz", **{
                        f"L{r['layer']}_{key}": r[key].numpy() for r in CTX["records"] for key in ("lse", "per_head", "q")})
                for r in CTX["records"]:
                    sel[f"{d}/{ci}/L{r['layer']}/per_head"] = r["per_head"].numpy()
                    sel[f"{d}/{ci}/L{r['layer']}/shared"] = r["shared"].numpy()
                print(f"{d} {ci + 1}/{len(items)} ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "per_layer.csv", index=False)
    np.savez_compressed(args.out / "selections.npz", **sel)
    meta = dict(model=args.model_path, length=args.length, positions=args.positions, n=args.n,
                rule=dict(kernel=KERNEL, stride=STRIDE, block=BLOCK, topk=TOPK, init=INIT, local=LOCAL))
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    cols = ["step_reuse", "step_reuse_shared", "layer_reuse_shared", "head_agreement", "runs_per_head",
            "recall_per_head", "recall_shared", "recall_prev_layer", "recall_age1", "recall_age4", "recall_age16", "recall_block_oracle"]
    print(df.groupby("domain")[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
