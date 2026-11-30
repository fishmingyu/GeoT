"""When should a block-sparse attention layer recompute its selection? Offline policy simulation.

Input: per-step dumps of `selection_structure.py --dump-steps` (per query head
and 64-token block, the log-sum-exp of the attention logits, and the fresh
top-64 selection of every step). For every (context, layer, KV head) sequence
of decode steps a policy decides at which steps to recompute the selection
(an "indexer call"); in between, the last selection is reused together with
the always-attended init and local blocks.

Policies:
  every     recompute every step (recall reference, cost 1 per step);
  fixed-k   recompute every k steps;
  random    recompute with probability r per step (matches a given rate);
  drift     recompute at step t+1 when, at step t, the share of the attended
            softmax mass that falls in the init + local blocks has grown by more
            than tau since the last recompute. The share is computed from the
            blocks the kernel already attends to, so it costs no extra reads;
  qsim      recompute at step t when the mean cosine similarity between the current
            query heads and those at the last recompute falls below c (known before
            attention runs, so the decision is not delayed);
  oracle    recompute exactly when reuse would lose more than eps recall
            (knows the true attention; an upper bound for any signal).

Metrics, per task type: indexer calls per step, mean recall loss relative
to recomputing every step, and the 95th percentile of the per-sequence mean
loss.

    python experiments/sparse_attn/reuse_policy.py results/sparse_attn/steps_qwen35_9b_16k
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BLOCK, LOCAL, INIT = 64, 2, 1


def load(root: Path):
    meta = json.loads((root / "meta.json").read_text())
    n, P = meta["length"], meta.get("positions", meta.get("steps"))
    seqs = []
    for f in sorted((root / "steps").glob("*.npz")):
        domain, ctx = f.stem.rsplit("_", 1)
        z = np.load(f)
        for key in sorted(k for k in z.files if k.endswith("_lse")):
            layer = int(key[1:].split("_")[0])
            lse = z[key].astype(np.float32)                               # [Hkv, G, P, nb]
            fresh = z[key.replace("_lse", "_per_head")]                   # [Hkv, P, nb]
            pk = key.replace("_lse", "_pos")
            pos = z[pk] if pk in z.files else np.arange(n - P, n)          # decode dumps store real positions
            qk = key.replace("_lse", "_q")
            q = z[qk].astype(np.float32) if qk in z.files else None       # [Hkv, G, P, D]
            for h in range(lse.shape[0]):
                seqs.append(dict(domain=domain, ctx=int(ctx), layer=layer, head=h, lse=lse[h], fresh=fresh[h],
                                 q=None if q is None else q[h], pos=pos))
    return seqs, n, P


def forced(pos, nb):
    cur = np.asarray(pos) // BLOCK
    b = np.arange(nb)
    return (b[None] < INIT) | ((b[None] <= cur[:, None]) & (b[None] > cur[:, None] - LOCAL))   # [P, nb]


def _lse(x, mask):
    x = np.where(mask, x, -np.inf)
    m = x.max(-1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))[..., 0]


def prepare(s, frc):
    lse = s["lse"]                                                         # [G, P, nb]
    tot = _lse(lse, np.ones_like(lse, bool))                               # [G, P]
    mass = np.exp(lse - tot[..., None]).mean(0)                            # [P, nb], mean over query heads
    s["mass"] = np.nan_to_num(mass)
    s["frc"] = frc
    s["recall_fresh"] = (s["mass"] * s["fresh"]).sum(-1)


def run(s, decide):
    """decide(t, state) -> True to recompute at step t. Returns (calls, recall per step)."""
    P = s["mass"].shape[0]
    kept = s["fresh"][0].copy()
    calls, rec = 1, np.empty(P)
    state = dict(base=None, fire=False, qref=None if s["q"] is None else s["q"][:, 0])
    for t in range(P):
        if s["q"] is not None:                                             # query similarity to the last recompute
            qt, qr = s["q"][:, t], state["qref"]
            state["qcos"] = float((np.sum(qt * qr, -1) / (np.linalg.norm(qt, axis=-1) * np.linalg.norm(qr, axis=-1) + 1e-9)).mean())
        if t > 0 and decide(t, state):
            if s["q"] is not None:
                state["qref"] = s["q"][:, t]
            kept = s["fresh"][t].copy()
            calls += 1
            state["base"] = None
        sel = kept | s["frc"][t]
        rec[t] = (s["mass"][t] * sel).sum()
        # kernel-visible drift signal: share of attended softmax mass in init + local blocks
        attended = _lse(s["lse"][:, t], np.broadcast_to(sel, s["lse"][:, t].shape))
        local = _lse(s["lse"][:, t], np.broadcast_to(s["frc"][t], s["lse"][:, t].shape))
        share = float(np.exp(local - attended).mean())
        if state["base"] is None:
            state["base"] = share
        state["fire"] = share - state["base"]
        state["recall"] = rec[t]
    return calls, rec


def policies(taus, ks, eps_list, rng):
    out = {"every": lambda t, st: True, "never": lambda t, st: False}
    for k in ks:
        out[f"fixed-{k}"] = (lambda k: lambda t, st: t % k == 0)(k)
    for tau in taus:
        out[f"drift-{tau}"] = (lambda tau: lambda t, st: st["fire"] > tau)(tau)
    for c in (0.5, 0.6, 0.7, 0.8, 0.9):
        out[f"qsim-{c}"] = (lambda c: lambda t, st: st.get("qcos", 1.0) < c)(c)
    for r in (0.1, 0.2, 0.3, 0.5):
        out[f"random-{r}"] = (lambda r: lambda t, st: rng.random() < r)(r)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--taus", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.04, 0.08])
    p.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.02, 0.05])
    args = p.parse_args(argv)
    import pandas as pd

    seqs, n, P = load(args.root)
    for s in seqs:
        prepare(s, forced(s["pos"], s["lse"].shape[-1]))
    rng = np.random.default_rng(0)
    rows = []
    for name, decide in policies(args.taus, args.ks, args.eps, rng).items():
        for s in seqs:
            calls, rec = run(s, decide)
            rows.append(dict(policy=name, domain=s["domain"], ctx=s["ctx"], layer=s["layer"], head=s["head"],
                             rate=calls / P, loss=float((s["recall_fresh"] - rec).mean())))
    for eps in args.eps:                                                   # oracle: recompute when reuse loses > eps
        for s in seqs:
            kept, calls, rec = s["fresh"][0].copy(), 1, np.empty(P)
            for t in range(P):
                r_keep = (s["mass"][t] * (kept | s["frc"][t])).sum()
                if t > 0 and s["recall_fresh"][t] - r_keep > eps:
                    kept, calls = s["fresh"][t].copy(), calls + 1
                rec[t] = (s["mass"][t] * (kept | s["frc"][t])).sum()
            rows.append(dict(policy=f"oracle-{eps}", domain=s["domain"], ctx=s["ctx"], layer=s["layer"], head=s["head"],
                             rate=calls / P, loss=float((s["recall_fresh"] - rec).mean())))
    df = pd.DataFrame(rows)
    df.to_csv(args.root / "policies.csv", index=False)
    summary = df.groupby(["policy", "domain"]).agg(rate=("rate", "mean"), loss=("loss", "mean"),
                                                   loss_p95=("loss", lambda x: np.percentile(x, 95))).reset_index()
    summary.to_csv(args.root / "policy_summary.csv", index=False)
    pd.set_option("display.width", 220)
    for metric in ("rate", "loss", "loss_p95"):
        print(f"== {metric}")
        print(summary.pivot(index="policy", columns="domain", values=metric).round(3).to_string())


if __name__ == "__main__":
    main()
