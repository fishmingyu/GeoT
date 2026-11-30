"""Dump per-layer MoE routing (top-k expert ids per token) for one text domain.

Built-in domains (all wrapped in the model's chat template, as a served
instruct model would see them):
    code          BigCodeBench v0.1.4   prompt -> canonical solution
    math          GSM8K train           question -> worked answer
    chat          ShareGPT V3           multi-turn conversations
    multilingual  Aya dataset           non-English instruction -> response

    python experiments/collect_moe_routing.py --domain code \
        --out data/traces/qwen35_35b_a3b_code.npz

Qwen3.5-MoE needs transformers >= 5 (the experiment scripts only need it
here); point PYTHONPATH at such an install if the main environment pins 4.x.
The trace feeds `experiments/e0_oracle.py moe --trace ...`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DOMAINS = {
    "code": ("bigcode/bigcodebench", "data/v0.1.4-00000-of-00001.parquet"),
    "math": ("openai/gsm8k", "main/train-00000-of-00001.parquet"),
    "chat": ("anon8231489123/ShareGPT_Vicuna_unfiltered", "ShareGPT_V3_unfiltered_cleaned_split.json"),
    "multilingual": ("CohereForAI/aya_dataset", "data/train-00000-of-00001.parquet"),
}


def conversations(domain: str, n: int, seed: int):
    """Yield lists of {"role", "content"} messages for a built-in domain."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    repo, fname = DOMAINS[domain]
    path = hf_hub_download(repo, fname, repo_type="dataset")
    rng = random.Random(seed)
    if domain == "chat":
        with open(path) as f:
            data = json.load(f)
        rng.shuffle(data)
        role = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant"}
        out = 0
        for conv in data:
            msgs = [{"role": role[t["from"]], "content": t["value"]}
                    for t in conv.get("conversations", []) if t.get("from") in role and t.get("value")]
            if len(msgs) >= 2 and msgs[0]["role"] == "user":
                yield msgs
                out += 1
                if out >= n:
                    return
        return
    df = pd.read_parquet(path)
    if domain == "multilingual":
        df = df[df["language"] != "English"]
    df = df.sample(frac=1.0, random_state=seed)
    cols = {"code": ("complete_prompt", "canonical_solution"),
            "math": ("question", "answer"),
            "multilingual": ("inputs", "targets")}[domain]
    for _, row in df.head(n).iterrows():
        yield [{"role": "user", "content": str(row[cols[0]])},
               {"role": "assistant", "content": str(row[cols[1]])}]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B", help="HF id (recorded in the trace)")
    p.add_argument("--model-path", default=None, help="local snapshot dir to load instead of the hub id")
    p.add_argument("--domain", required=True, choices=sorted(DOMAINS))
    p.add_argument("--n-docs", type=int, default=2000)
    p.add_argument("--max-tokens", type=int, default=2048, help="per document")
    p.add_argument("--max-total-tokens", type=int, default=150_000, help="per domain")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from geot.traces.moe_routing import collect_routing

    src = args.model_path or args.model
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    def texts():
        for msgs in conversations(args.domain, args.n_docs, args.seed):
            yield tok.apply_chat_template(msgs, tokenize=False)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    info = collect_routing(model, tok, texts(), args.out, max_tokens_per_doc=args.max_tokens,
                           max_total_tokens=args.max_total_tokens,
                           meta={"domain": args.domain, "dataset": DOMAINS[args.domain][0],
                                 "model_id": args.model, "chat_template": True})
    print(json.dumps(info, indent=2), flush=True)
    os._exit(0)  # skip interpreter teardown of dataset/tokenizer threads


if __name__ == "__main__":
    main()
