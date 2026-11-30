"""Serialize the same evidence once and construct causal masks on token-aligned entity spans."""
from dataclasses import dataclass
import hashlib

import numpy as np

ARMS = ("dense", "triple", "incidence", "rewired", "closed_book")


@dataclass
class Prompt:
    ids: list
    bounds: list
    endpoints: list
    owner: np.ndarray
    suffix: int
    facts: list


def prepare_prompt(row, tokenizer, cap=3072, closed=False):
    marker = "__EVIDENCE_HERE__"
    instruction = "Give one short answer to the question. Output only the answer."
    message = (
        instruction
        + "\n"
        + ("" if closed else "Facts (subject | relation | object):\n" + marker)
        + "\nQuestion: "
        + row["question"]
    )
    text = tokenizer.apply_chat_template(
        [dict(role="user", content=message)], tokenize=False, add_generation_prompt=True
    )
    if closed:
        ids = tokenizer(text, add_special_tokens=False).input_ids
        return Prompt(ids, [], [], np.full(len(ids), -1), 0, [])
    prefix, suffix = text.split(marker)

    def line(fact):
        h, r, t = fact
        return f"{h} | {r.replace('_',' ')} | {t}\n"

    budget = (
        cap - len(tokenizer(prefix + suffix, add_special_tokens=False).input_ids) - 8
    )
    facts = []
    lines = [line(f) for f in row["facts"]]
    line_ids = tokenizer(lines, add_special_tokens=False).input_ids if lines else []
    for fact, ids in zip(row["facts"], line_ids):
        if len(ids) > budget:
            break
        facts.append(fact)
        budget -= len(ids)
    facts.sort(
        key=lambda t: hashlib.sha256(
            (row["id"] + "\0" + "\0".join(t)).encode()
        ).digest()
    )
    pieces = [prefix]
    spans = []
    offset = len(prefix)
    for fact in facts:
        h, _, t = fact
        s = line(fact)
        spans.append(
            (offset, offset + len(s), offset + len(h), offset + len(s) - len(t) - 1)
        )
        pieces.append(s)
        offset += len(s)
    pieces.append(suffix)
    tokens = tokenizer(
        "".join(pieces), return_offsets_mapping=True, add_special_tokens=False
    )
    mid = np.array([(a + b - 1) // 2 for a, b in tokens.offset_mapping])
    if len(tokens.input_ids) > cap or (np.diff(mid) < 0).any():
        raise ValueError("invalid token alignment")
    owner = np.full(len(mid), -1, dtype=np.int32)
    nodes = {}
    bounds = []
    endpoints = []
    for (h, _, t), (a, b, h_end, t_start) in zip(facts, spans):
        lo, hi = np.searchsorted(mid, [a, b])
        bounds.append((lo, hi))
        nodes.setdefault(h, len(nodes))
        nodes.setdefault(t, len(nodes))
        u, v = nodes[h], nodes[t]
        endpoints.append((u, v))
        owner[(mid >= a) & (mid < h_end)] = u
        owner[(mid >= t_start) & (mid < b - 1)] = v
    return Prompt(
        tokens.input_ids,
        bounds,
        endpoints,
        owner,
        int(np.searchsorted(mid, offset)),
        facts,
    )


def mask(prompt, arm, example_id):
    n = len(prompt.ids)
    causal = np.tri(n, dtype=bool)
    if arm in ("dense", "closed_book") or not prompt.bounds:
        return causal
    prefix = prompt.bounds[0][0]
    result = np.zeros_like(causal)
    result[:prefix] = causal[:prefix]
    result[prompt.suffix :] = causal[prompt.suffix :]
    result[:, :prefix] = causal[:, :prefix]
    entities = prompt.owner
    for j, (lo, hi) in enumerate(prompt.bounds):
        result[lo:hi, lo:hi] = causal[lo:hi, lo:hi]
        if arm == "triple":
            here = set(prompt.endpoints[j])
            for i, (left, right) in enumerate(prompt.bounds[:j]):
                if here.intersection(prompt.endpoints[i]):
                    result[lo:hi, left:right] = True
        elif arm in ("incidence", "rewired"):
            previous = entities[prefix:lo]
            cross = (entities[lo:hi, None] == previous[None, :]) & (
                previous[None, :] >= 0
            )
            if arm == "rewired" and len(previous) > 1:
                seed = int.from_bytes(
                    hashlib.sha256(f"{example_id}/{j}".encode()).digest()[:8], "little"
                )
                cross = np.roll(cross, 1 + seed % (len(previous) - 1), axis=1)
            result[lo:hi, prefix:lo] = cross
        else:
            raise ValueError(arm)
    return result


def density(matrix, tile=128):
    n = len(matrix)
    count = (n + tile - 1) // tile
    pad = np.zeros((count * tile, count * tile), dtype=bool)
    pad[:n, :n] = matrix
    active = pad.reshape(count, tile, count, tile).any(axis=(1, 3)).sum()
    return dict(
        length=n,
        logical_pairs=int(matrix.sum()),
        causal_pairs=n * (n + 1) // 2,
        active_tiles=int(active),
        causal_tiles=count * (count + 1) // 2,
    )
