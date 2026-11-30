"""Can earlier occurrences of the recent tokens predict where a reused selection goes stale?

Hypothesis: on agent trajectories the model often copies from the context
(file contents shown by a tool, earlier edits), and a copying head attends to
the token that followed an earlier occurrence of the current suffix. The
blocks holding those positions can be found by an n-gram lookup over token
ids, without scanning the compressed keys.

For every decode step of the `--dump-steps` data this script finds the
earlier occurrences of the last n tokens (the most recent --max-matches of
them), takes the blocks holding the position after each occurrence, and
measures:
  * how much of the attention mass that reuse misses lies in those blocks;
  * recall and recompute rate of reuse policies with and without adding the
    n-gram blocks to the reused selection, and how many blocks are added.

    PYTHONPATH=<transformers>=5> python experiments/sparse_attn/ngram_repair.py \
        results/sparse_attn/steps_qwen35_9b_16k --model-path <Qwen3.5-9B snapshot>
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reuse_policy import forced, load, prepare  # noqa: E402
from selection_structure import BLOCK, contexts  # noqa: E402


def ngram_blocks(ids, positions, n, max_matches, nb):
    """For each position p: boolean [nb] of blocks holding j+1 for earlier j with ids[j-n+1..j] == ids[p-n+1..p]."""
    index = defaultdict(list)
    out = np.zeros((len(positions), nb), bool)
    first = positions[0]
    for j in range(n - 1, first):
        index[tuple(ids[j - n + 1:j + 1])].append(j)
    for t, p in enumerate(positions):
        if t:                                                              # add the positions passed since the last step
            for j in range(positions[t - 1], p):
                index[tuple(ids[j - n + 1:j + 1])].append(j)
        hits = index.get(tuple(ids[p - n + 1:p + 1]), [])[-max_matches:]
        for j in hits:
            out[t, (j + 1) // BLOCK] = True
    return out


def simulate(s, extra, gate):
    """Reuse the selection of the last recompute; recompute when gate(t, qcos) is True. extra: [P, nb] added blocks or None."""
    P = s["mass"].shape[0]
    kept, calls, rec, added = s["fresh"][0].copy(), 1, np.empty(P), 0
    qref = s["q"][:, 0]
    for t in range(P):
        qt = s["q"][:, t]
        qcos = float((np.sum(qt * qref, -1) / (np.linalg.norm(qt, axis=-1) * np.linalg.norm(qref, axis=-1) + 1e-9)).mean())
        if t > 0 and gate(t, qcos):
            kept, calls, qref = s["fresh"][t].copy(), calls + 1, qt
        sel = kept | s["frc"][t]
        if extra is not None:
            added += int((extra[t] & ~sel).sum())
            sel = sel | extra[t]
        rec[t] = (s["mass"][t] * sel).sum()
    return calls / P, float((s["recall_fresh"] - rec).mean()), added / P


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--model-path", help="tokenizer, needed only for prompt-position dumps")
    p.add_argument("--n", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--max-matches", type=int, default=4)
    args = p.parse_args(argv)
    import pandas as pd

    meta = json.loads((args.root / "meta.json").read_text())
    seqs, n_tok, P = load(args.root)
    for s in seqs:
        prepare(s, forced(s["pos"], s["lse"].shape[-1]))
    domains = sorted({s["domain"] for s in seqs})
    cand = {}
    if meta.get("decode"):                                                  # token ids saved with the dump
        for f in sorted((args.root / "steps").glob("*.npz")):
            d, c = f.stem.rsplit("_", 1)
            z = np.load(f)
            ids = np.concatenate([z["prompt_ids"], z["generated_ids"]]).tolist()
            pos_key = next(k for k in z.files if k.endswith("_pos"))
            nb = z[pos_key.replace("_pos", "_lse")].shape[-1]
            for n in args.n:
                cand[(d, int(c), n)] = ngram_blocks(ids, z[pos_key], n, args.max_matches, nb)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_path)
        nb = seqs[0]["lse"].shape[-1]
        ids = {d: contexts(d, tok, meta["n"], meta["length"]) for d in domains}
        positions = np.arange(n_tok - P, n_tok)
        cand = {(d, c, n): ngram_blocks(ids[d][c], positions, n, args.max_matches, nb)
                for d in domains for c in range(len(ids[d])) for n in args.n}

    # 1. where does the mass that one-step reuse misses go?
    rows = []
    for s in seqs:
        miss = s["fresh"][1:] & ~(s["fresh"][:-1] | s["frc"][1:])               # blocks a one-step reuse would miss
        mmass = (s["mass"][1:] * miss).sum(-1)
        for n in args.n:
            c = cand[(s["domain"], s["ctx"], n)][1:]
            rows.append(dict(domain=s["domain"], layer=s["layer"], n=n, missed_mass=mmass.mean(),
                             covered=float((s["mass"][1:] * miss * c).sum(-1).sum() / max(mmass.sum(), 1e-12)),
                             cand_blocks=float(c.sum(-1).mean()),
                             any_match=float((c.sum(-1) > 0).mean())))
    cov = pd.DataFrame(rows)
    print("== share of the mass missed by one-step reuse that lies in n-gram blocks")
    print(cov.groupby(["n", "domain"])[["missed_mass", "covered", "cand_blocks", "any_match"]].mean().round(3).unstack(0).to_string())

    # 2. reuse policies with and without n-gram repair
    gates = {"never": lambda t, c: False, "every-4": lambda t, c: t % 4 == 0,
             "qsim-0.6": lambda t, c: c < 0.6, "qsim-0.5": lambda t, c: c < 0.5, "qsim-0.4": lambda t, c: c < 0.4}
    prow = []
    for s in seqs:
        for gname, gate in gates.items():
            for n in [None] + args.n:
                extra = None if n is None else cand[(s["domain"], s["ctx"], n)]
                rate, loss, added = simulate(s, extra, gate)
                prow.append(dict(domain=s["domain"], gate=gname, repair="none" if n is None else f"{n}-gram",
                                 rate=rate, loss=loss, added=added))
    pol = pd.DataFrame(prow)
    pol.to_csv(args.root / "ngram_policies.csv", index=False)
    cov.to_csv(args.root / "ngram_coverage.csv", index=False)
    summary = pol.groupby(["gate", "repair", "domain"])[["rate", "loss", "added"]].mean().round(3).unstack("domain")
    print("== policies (rate = recompute rate, loss = mean recall loss, added = n-gram blocks added per step)")
    print(summary.to_string())


if __name__ == "__main__":
    main()
