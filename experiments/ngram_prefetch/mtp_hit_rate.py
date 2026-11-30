"""How often does the multi-token-prediction head name the token two steps ahead?

N-gram embedding tables (Qwen3.8-Flash-Next at layer 2, DeepSeek Engram)
are indexed by the n-grams ending at the current token, so the rows for
token t+2 are known only once t+2 is sampled, and the read must finish before
layer 2 of that step. The MTP head, run after step t, already predicts token
t+2 from the hidden state at t and the embedding of token t+1. If the true
token is among its top-k candidates, the rows for all k candidates can be
fetched during step t+1, a full decode step ahead of the deadline.

This script measures the top-k hit rate of Qwen3.5-9B's own MTP head
(15 `mtp.*` tensors: pre-fc norms, fc, one full-attention decoder layer,
final norm; the LM head is shared) on the model's greedy decode steps
recorded by `experiments/sparse_attn/decode_steps.py`: prompt + generated
ids are teacher-forced through the main model, the MTP layer runs causally
over fc([norm(embed(x[j+1])), norm(h[j])]) and predicts x[j+2], and hits
are counted where x[j+2] is a generated token.

    PYTHONPATH=<transformers>=5> python experiments/ngram_prefetch/mtp_hit_rate.py \
        --model-path <Qwen3.5-9B snapshot> --steps results/sparse_attn/decode_qwen35_9b_16k/steps \
        --out results/ngram_prefetch/mtp_hit_qwen35_9b
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
KS = (1, 2, 4, 8, 16)


class MTP(torch.nn.Module):
    def __init__(self, cfg, model_path, device, order="embed_first", pos_shift=0):
        super().__init__()
        from safetensors import safe_open
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm

        H = cfg.hidden_size
        full = cfg.layer_types.index("full_attention")
        self.layer = Qwen3_5DecoderLayer(cfg, full)
        self.fc = torch.nn.Linear(2 * H, H, bias=False)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(H, eps=cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(H, eps=cfg.rms_norm_eps)
        self.norm = Qwen3_5RMSNorm(H, eps=cfg.rms_norm_eps)
        index = json.loads((Path(model_path) / "model.safetensors.index.json").read_text())["weight_map"]
        state = {}
        for key, fname in index.items():
            if key.startswith("mtp."):
                with safe_open(str(Path(model_path) / fname), "pt") as f:
                    state[key[4:].replace("layers.0.", "layer.")] = f.get_tensor(key)
        missing, unexpected = self.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise ValueError(f"MTP weights do not match: missing {missing}, unexpected {unexpected}")
        self.order, self.pos_shift = order, pos_shift
        self.to(device=device, dtype=torch.bfloat16).eval()

    def forward(self, h, next_embeds, rotary):
        e, hh = self.pre_fc_norm_embedding(next_embeds), self.pre_fc_norm_hidden(h)
        x = self.fc(torch.cat([e, hh] if self.order == "embed_first" else [hh, e], -1))
        T = x.shape[1]
        pos = (torch.arange(T, device=x.device) + self.pos_shift)[None]
        pe = rotary(x, pos[None].expand(3, 1, -1))
        out = self.layer(x, position_embeddings=pe, attention_mask=None, position_ids=pos)
        return self.norm(out)


def parts(model):
    """(text model, embedding, lm_head, rotary) for Qwen3.5 checkpoints loaded as causal LMs."""
    text = model.model.language_model if hasattr(model.model, "language_model") else model.model
    return text, text.embed_tokens, model.lm_head, text.rotary_emb


def hits(model, mtp, ids, start):
    """Top-k hit indicators for targets x[j+2], j >= start - 1 (targets in the generated region)."""
    text, embed, head, rotary = parts(model)
    x = torch.tensor([ids], device=model.device)
    with torch.inference_mode():
        h = text(input_ids=x).last_hidden_state                             # final-norm hidden states
        out = mtp(h[:, :-1], embed(x[:, 1:]), rotary)                     # predicts x[j+2] at j
        lo = start - 1
        logits = head(out[0, lo:len(ids) - 2]).float()
        target = x[0, lo + 2:]
        top = logits.topk(max(KS), -1).indices
        rank_hit = (top == target[:, None])
    return {k: rank_hit[:, :k].any(-1).cpu().numpy() for k in KS}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", required=True)
    p.add_argument("--steps", type=Path, required=True, help="directory of decode_steps.py npz dumps")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu-lock", default="results/gpu.lock")
    args = p.parse_args(argv)
    import pandas as pd
    from transformers import AutoModelForCausalLM
    from geot.harness.exclusive import gpu_lease

    files = sorted(args.steps.glob("*.npz"))
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with gpu_lease(args.gpu_lock or None):                                 # data collection, no timing
        model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa", device_map="cuda").eval()
        cfg = parts(model)[0].config
        # the concatenation order and the MTP layer's positions are not documented in the checkpoint:
        # pick the variant with the highest top-1 hit rate on the first context and report all four
        z = np.load(files[0])
        ids = np.concatenate([z["prompt_ids"], z["generated_ids"]]).tolist()
        variants = {}
        for order in ("embed_first", "hidden_first"):
            for shift in (0, 1):
                mtp = MTP(cfg, args.model_path, model.device, order, shift)
                variants[(order, shift)] = float(hits(model, mtp, ids, len(z["prompt_ids"]))[1].mean())
                del mtp
        order, shift = max(variants, key=variants.get)
        print("variant top-1 on the first context:", variants, "-> using", (order, shift), flush=True)
        mtp = MTP(cfg, args.model_path, model.device, order, shift)
        t0 = time.time()
        for f in files:
            domain, ctx = f.stem.rsplit("_", 1)
            z = np.load(f)
            ids = np.concatenate([z["prompt_ids"], z["generated_ids"]]).tolist()
            hk = hits(model, mtp, ids, len(z["prompt_ids"]))
            rows.append(dict(domain=domain, ctx=int(ctx), steps=len(hk[1]), **{f"top{k}": float(v.mean()) for k, v in hk.items()}))
            print(f"{f.stem}: " + " ".join(f"top{k} {v.mean():.2f}" for k, v in hk.items()) + f" ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "mtp_hits.csv", index=False)
    (args.out / "meta.json").write_text(json.dumps(dict(model=args.model_path, variant=[order, shift],
                                                        variant_top1={f"{o}/{s}": v for (o, s), v in variants.items()}), indent=1))
    print(df.groupby("domain")[[f"top{k}" for k in KS]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
