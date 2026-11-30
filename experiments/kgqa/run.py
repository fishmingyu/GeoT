"""Evaluate frozen-model KGQA with FlexAttention prefill and identical dense cached decoding."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention.flex_attention import create_block_mask
from transformers import AutoModelForCausalLM, AutoTokenizer

from masks import ARMS, density, mask, prepare_prompt
from prepare import snapshot


def flex_mask(matrices, width, device):
    batch = len(matrices)
    padded = np.zeros((batch, width, width), dtype=bool)
    for i, m in enumerate(matrices):
        n = len(m)
        padded[i, :n, :n] = m
        pad = np.arange(n, width)
        padded[i, pad, pad] = True
    lookup = torch.from_numpy(padded).to(device)

    def allowed(b, h, q, k):
        return lookup[b, q, k]

    return create_block_mask(
        allowed, batch, None, width, width, device=str(device), BLOCK_SIZE=128
    )


@torch.inference_mode()
def generate(model, tok, prompts, matrices, maximum, verify=False):
    dev = model.device
    lengths = torch.tensor([len(p.ids) for p in prompts], device=dev)
    batch = len(prompts)
    width = ((max(len(p.ids) for p in prompts) + 127) // 128) * 128
    inputs = torch.full((batch, width), tok.pad_token_id, dtype=torch.long, device=dev)
    for i, p in enumerate(prompts):
        inputs[i, : len(p.ids)] = torch.tensor(p.ids, device=dev)
    bm = flex_mask(matrices, width, dev)
    model.config._attn_implementation = "flex_attention"
    out = model.model(
        input_ids=inputs, attention_mask={"full_attention": bm}, use_cache=True
    )
    last = out.last_hidden_state[torch.arange(batch, device=dev), lengths - 1]
    logits = model.lm_head(last).float()
    cache = out.past_key_values
    del out
    model.config._attn_implementation = "sdpa"
    checks = []
    reference_caches = []
    if verify:
        for i, m in enumerate(matrices):
            n = len(m)
            bias = torch.zeros((1, 1, n, n), dtype=model.dtype, device=dev)
            bias.masked_fill_(~torch.tensor(m, device=dev), float("-inf"))
            ref = model.model(
                input_ids=inputs[i : i + 1, :n],
                attention_mask={"full_attention": bias},
                use_cache=True,
            )
            reference_caches.append(ref.past_key_values)
            ref_logits = model.lm_head(ref.last_hidden_state[0, -1]).float()
            cosine = float(
                torch.nn.functional.cosine_similarity(logits[i], ref_logits, dim=0)
            )
            same = bool(logits[i].argmax() == ref_logits.argmax())
            checks.append(dict(cosine=cosine, same_top1=same, decode=[]))
            if cosine < 0.995:
                raise RuntimeError(f"Flex/explicit SDPA mismatch: {cosine}")
    next_id = logits.argmax(-1)
    sequences = []
    done = torch.zeros(batch, dtype=torch.bool, device=dev)
    stops = set([tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")])
    padding = torch.arange(width, device=dev)[None, :] >= lengths[:, None]
    for step in range(maximum):
        sequences.append(next_id)
        for stop in stops:
            done |= next_id == stop
        if done.all() or step + 1 == maximum:
            break
        add = torch.zeros(
            (batch, 1, 1, width + step + 1), device=dev, dtype=model.dtype
        )
        add[..., :width].masked_fill_(padding[:, None, None, :], float("-inf"))
        out = model.model(
            input_ids=next_id[:, None],
            position_ids=(lengths + step)[:, None],
            past_key_values=cache,
            attention_mask={"full_attention": add},
            use_cache=True,
        )
        decode_logits = model.lm_head(out.last_hidden_state[:, -1]).float()
        if verify and step < 2:
            for i, ref_cache in enumerate(reference_caches):
                ref = model.model(
                    input_ids=next_id[i : i + 1, None],
                    past_key_values=ref_cache,
                    use_cache=True,
                )
                reference_caches[i] = ref.past_key_values
                ref_logits = model.lm_head(ref.last_hidden_state[0, -1]).float()
                cosine = float(
                    torch.nn.functional.cosine_similarity(
                        decode_logits[i], ref_logits, dim=0
                    )
                )
                same = bool(decode_logits[i].argmax() == ref_logits.argmax())
                checks[i]["decode"].append(dict(cosine=cosine, same_top1=same))
                if cosine < 0.995:
                    raise RuntimeError(f"cached decode mismatch: {cosine}")
        next_id = decode_logits.argmax(-1)
        cache = out.past_key_values
    answers = []
    for sequence in torch.stack(sequences, 1).tolist():
        stop = next((j for j, t in enumerate(sequence) if t in stops), len(sequence))
        answers.append(
            dict(
                text=tok.decode(sequence[:stop], skip_special_tokens=True),
                tokens=stop,
                hit_cap=stop == maximum,
            )
        )
    return answers, checks


def run(a):
    path = snapshot(a.model)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cuda:0"},
    ).eval()
    source = json.loads(a.panel.read_text())["records"]
    if a.limit:
        source = source[: a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    config = dict(
        model=a.model,
        revision=path.name,
        panel_sha256=hashlib.sha256(a.panel.read_bytes()).hexdigest(),
        cap=a.cap,
        max_new_tokens=a.new_tokens,
        batch=a.batch,
        arms=a.arms,
        n=len(source),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        verify=a.verify,
    )
    manifest = a.out / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("run definition changed")
    manifest.write_text(json.dumps(config, indent=2) + "\n")
    prepared = {r["id"]: prepare_prompt(r, tok, a.cap) for r in source}
    for arm in a.arms:
        rows = [r for r in source if not (a.out / f'{r["id"]}.{arm}.json').exists()]
        records = {
            r["id"]: (
                prepare_prompt(r, tok, a.cap, closed=True)
                if arm == "closed_book"
                else prepared[r["id"]]
            )
            for r in rows
        }
        rows.sort(key=lambda r: len(records[r["id"]].ids))
        for pos in range(0, len(rows), a.batch):
            group = rows[pos : pos + a.batch]
            prompts = [records[r["id"]] for r in group]
            masks = [mask(p, arm, r["id"]) for p, r in zip(prompts, group)]
            start = time.monotonic()
            answers, checks = generate(
                model, tok, prompts, masks, a.new_tokens, a.verify
            )
            for j, (r, p, m, ans) in enumerate(zip(group, prompts, masks, answers)):
                info = dict(
                    id=r["id"],
                    arm=arm,
                    question=r["question"],
                    gold=r["answers"],
                    facts=len(p.facts),
                    evidence_entities=sorted(
                        {v for f in p.facts for v in (f[0], f[2])}
                    ),
                    ids_sha256=hashlib.sha256(
                        np.asarray(p.ids, dtype="<i4").tobytes()
                    ).hexdigest(),
                    **density(m),
                    **ans,
                )
                if checks:
                    info["reference"] = checks[j]
                dest = a.out / f'{r["id"]}.{arm}.json'
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(info, ensure_ascii=False) + "\n")
                tmp.replace(dest)
            print(
                arm,
                pos + len(group),
                len(rows),
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--cap", type=int, default=3072)
    p.add_argument("--new-tokens", type=int, default=24)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    run(p.parse_args())
