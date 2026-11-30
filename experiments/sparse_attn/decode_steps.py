"""Record block-sparse selections at real decode steps (the model's own greedy generation).

`selection_structure.py` treats the last prompt positions as decode steps,
but on agent and chat contexts those positions are usually tool output or
user text, which a deployed model never generates. This script instead cuts
every context right before an assistant turn (agent, chat) or keeps it
ending with the generation prompt after the question (multidoc, kg), lets
the model generate --steps tokens greedily, and at every generated token and
full-attention layer stores what the reuse-policy simulation needs: the
per-block log-sum-exp of the attention logits for every query head, the
fresh per-KV-head selection (same training-free InfLLM-v2 rule) and the
query vectors. Prompt and generated token ids are saved too.

    PYTHONPATH=<transformers>=5> python experiments/sparse_attn/decode_steps.py \
        --model-path <Qwen3.5-9B snapshot> --out results/sparse_attn/decode_qwen35_9b_16k
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from selection_structure import (BLOCK, INIT, KERNEL, LOCAL, STRIDE, TOPK, _find,  # noqa: E402
                                 block_scores, contexts, select)

CTX: dict = {"active": False}


def turn_prompts(domain, tok, n, length, seed=0):
    """Agent / chat contexts cut at an assistant-turn boundary, between 0.75 x length and length tokens."""
    import pandas as pd

    if domain == "agent":
        df = pd.read_parquet(_find("datasets--nebius--SWE-agent-trajectories/snapshots/*/data/train-00000-*.parquet")[0],
                             columns=["trajectory"]).sample(frac=1.0, random_state=seed)
        role = {"system": "system", "user": "user", "ai": "assistant", "assistant": "assistant"}
        convs = [[{"role": role.get(m.get("role"), "user"), "content": m.get("text") or m.get("system_prompt") or ""}
                  for m in traj] for traj in df.trajectory]
    else:
        data = json.load(open(_find("datasets--anon8231489123--ShareGPT_Vicuna_unfiltered/snapshots/*/ShareGPT_V3_unfiltered_cleaned_split.json")[0]))
        order = np.random.default_rng(seed).permutation(len(data))
        convs, cur, chars = [], [], 0
        for i in order:                                                    # concatenate conversations into long sessions
            for m in data[i].get("conversations") or []:
                cur.append({"role": "user" if m.get("from") == "human" else "assistant", "content": m.get("value", "")})
                chars += len(m.get("value", ""))
            if chars > 6 * length:
                convs.append(cur)
                cur, chars = [], 0
    start = tok.convert_tokens_to_ids("<|im_start|>")
    head = tok("<|im_start|>assistant\n", add_special_tokens=False).input_ids
    out = []
    for msgs in convs:
        if sum(len(m["content"]) for m in msgs) < 2 * length:            # too short to reach 0.75 x length tokens
            continue
        ids = tok(tok.apply_chat_template(msgs, tokenize=False), add_special_tokens=False).input_ids
        # assistant-turn boundaries: positions of "<|im_start|>assistant\n"; prompt = everything through that header
        cuts = [i + len(head) for i, t in enumerate(ids) if t == start and ids[i:i + len(head)] == head and i > 0]
        cuts = [c for c in cuts if 0.75 * length <= c <= length]
        if cuts:
            out.append(ids[:cuts[-1]])
        if len(out) == n:
            break
    return out


def probe(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    out = sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    if not CTX["active"] or query.shape[2] != 1:                           # only generated tokens
        return out
    with torch.no_grad():
        n = key.shape[2]
        pos = torch.tensor([n - 1], device=key.device)
        q = query[0, :, -1:].float()                                       # [Hq, 1, D]
        k = key[0]
        hkv = k.shape[0]
        g = q.shape[0] // hkv
        sc = block_scores(q, k, pos, scaling)
        per_head = select(sc.view(hkv, g, 1, -1).sum(1), pos)[:, 0]        # [Hkv, nb]
        logits = torch.einsum("hgd,hnd->hgn", q[:, 0].view(hkv, g, -1), k.float()) * scaling
        nb = per_head.shape[-1]
        lse = torch.nn.functional.pad(logits, (0, nb * BLOCK - n), value=float("-inf")).view(hkv, g, nb, BLOCK).logsumexp(-1)
        CTX["steps"].setdefault(module.layer_idx, []).append(
            (n - 1, lse.half().cpu(), per_head.cpu(), q[:, 0].view(hkv, g, -1).half().cpu()))
    return out


def stack(steps, nb_max):
    pos = np.array([s[0] for s in steps])
    lse = np.full((steps[0][1].shape[0], steps[0][1].shape[1], len(steps), nb_max), -np.inf, np.float16)
    sel = np.zeros((steps[0][2].shape[0], len(steps), nb_max), bool)
    for t, (_, l, s, _) in enumerate(steps):
        lse[:, :, t, :l.shape[-1]] = l.numpy()
        sel[:, t, :s.shape[-1]] = s.numpy()
    q = np.stack([s[3].numpy() for s in steps], 2)                         # [Hkv, G, P, D]
    return pos, lse, sel, q


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", required=True)
    p.add_argument("--domains", nargs="+", default=["agent", "chat", "multidoc", "kg"])
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--length", type=int, default=16384)
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu-lock", default="results/gpu.lock")
    args = p.parse_args(argv)

    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
    from geot.harness.exclusive import gpu_lease

    AttentionInterface.register("decode_probe", probe)
    tok = AutoTokenizer.from_pretrained(args.model_path)
    prompts = {d: (turn_prompts(d, tok, args.n, args.length) if d in ("agent", "chat")
                   else contexts(d, tok, args.n, args.length)) for d in args.domains}
    print({d: [len(x) for x in v] for d, v in prompts.items()}, flush=True)
    (args.out / "steps").mkdir(parents=True, exist_ok=True)
    with gpu_lease(args.gpu_lock or None):
        # data collection only (no timing), so other GPU tenants are tolerated
        model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16,
                                                     attn_implementation="decode_probe", device_map="cuda").eval()
        t0 = time.time()
        for d, items in prompts.items():
            for ci, ids in enumerate(items):
                CTX.update(active=True, steps={})
                with torch.inference_mode():
                    gen = model.generate(torch.tensor([ids], device=model.device), max_new_tokens=args.steps + 1,
                                         min_new_tokens=args.steps + 1, do_sample=False)
                CTX["active"] = False
                new = gen[0, len(ids):].tolist()
                nb_max = (len(ids) + args.steps + 1 + BLOCK - 1) // BLOCK
                arrays = {"prompt_ids": np.array(ids, np.int32), "generated_ids": np.array(new, np.int32)}
                for layer, steps in CTX["steps"].items():
                    pos, lse, sel, q = stack(steps[:args.steps], nb_max)
                    arrays.update({f"L{layer}_pos": pos, f"L{layer}_lse": lse, f"L{layer}_per_head": sel, f"L{layer}_q": q})
                np.savez_compressed(args.out / "steps" / f"{d}_{ci}.npz", **arrays)
                print(f"{d} {ci + 1}/{len(items)} prompt {len(ids)} ({time.time() - t0:.0f} s): "
                      f"{tok.decode(new[:24])!r}", flush=True)
    meta = dict(model=args.model_path, length=args.length, steps=args.steps, n=args.n, decode=True,
                rule=dict(kernel=KERNEL, stride=STRIDE, block=BLOCK, topk=TOPK, init=INIT, local=LOCAL))
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
