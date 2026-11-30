# Block-sparse attention selections: how reusable are they, and on what does it depend?

Trained block-sparse attention in recent models (InfLLM-v2 in MiniCPM4,
CSA / HCA in DeepSeek-V4, CSA2 in DeepSeek-V4.1-Flash, which shares top-k
indices across layers) compresses keys with a segment reduction, scores the
compressed keys with the query and attends to the top-k blocks. Recomputing
the selection costs a scan over all compressed keys every decode step and
layer; reusing an earlier selection (previous step, previous layer) skips
that scan but may miss attention mass. `selection_structure.py` measures
how much, on real queries and keys.

## Setup

- Model: Qwen3.5-9B (8 full-attention layers, 16 query / 4 KV heads, head
  dim 256). It is **not** trained with sparse attention, so the InfLLM-v2
  default rule is applied training-free: mean of K over 32-token windows
  with stride 16, window softmax scores summed over the query heads of a KV
  head, max-pooled to 64-token blocks, top-64 blocks including block 0 and
  the two most recent blocks.
- Contexts: exactly 16,384 tokens; 12 per task type. agent = SWE-agent
  trajectories, chat = concatenated ShareGPT conversations, multidoc =
  HotpotQA paragraphs with distractors + question, kg = serialized WebQSP
  triples + question. The last 32 positions act as teacher-forced decode
  steps.
- Recall = share of the true attention mass (mean over the query heads of a
  KV head) that falls in the selected blocks.

## Results (`results/sparse_attn/selection_qwen35_9b_16k`)

| Task | Fresh selection | Reuse previous step | Reuse previous layer | Best 64 blocks |
| --- | --- | --- | --- | --- |
| agent | 0.804 | 0.656 | 0.751 | 0.874 |
| chat | 0.909 | 0.890 | 0.896 | 0.945 |
| kg | 0.781 | 0.748 | 0.753 | 0.857 |
| multidoc | 0.843 | 0.808 | 0.814 | 0.899 |

(The previous-layer column compares against the layer-shared selection,
whose fresh recall is 0.792 / 0.906 / 0.776 / 0.837.)

Recall lost by reusing the previous step's selection, mean over contexts
with a 95% bootstrap interval: agent 0.148 [0.102, 0.199], chat 0.019
[0.008, 0.034], kg 0.034 [0.029, 0.039], multidoc 0.035 [0.028, 0.042].
Per context it ranges from 0.023 to 0.31 within agent alone. By layer, the
agent loss is 0.19-0.22 in layers 11-23 and 0.02-0.09 in the first and
last full-attention layers. Reusing older selections (4 or 16 steps) costs
little beyond the first step. Reusing the previous layer's selection loses
less than reusing the previous step on agent contexts (0.041 vs. 0.148) and
about the same elsewhere.

## What this means

Whether a selection can be reused is decided by the task, the individual
request and the layer, so a fixed reuse schedule (every step, every k
steps, always share across layers) is either wasteful on chat-like contexts
or lossy on agent contexts. A runtime policy that measures drift per
request and layer could recompute only where it matters.

Caveats: training-free selection on a dense-trained model; teacher-forced
positions on human or tool text rather than the model's own generations;
one context length. A model trained with sparse attention (MiniCPM4.1-8B,
InfLLM-v2) is the next check.

## When to recompute: policy simulation (`reuse_policy.py`)

Same model and rule, 96 teacher-forced decode positions per context
(`results/sparse_attn/steps_qwen35_9b_16k`). A policy decides at which steps
to recompute the selection; otherwise it reuses the last one plus the init
and local blocks. Loss = mean recall lost relative to recomputing every
step; p95 = 95th percentile over (context, layer, KV head) sequences.

| Policy | Recompute rate agent / chat / kg / multidoc | Loss | p95 loss |
| --- | --- | --- | --- |
| fixed every 2 steps | 0.50 / 0.50 / 0.50 / 0.50 | 0.072 / 0.008 / 0.028 / 0.015 | 0.190 / 0.022 / 0.050 / 0.028 |
| fixed every 4 steps | 0.25 (all) | 0.111 / 0.013 / 0.060 / 0.036 | 0.280 / 0.037 / 0.104 / 0.063 |
| random, rate 0.2 | 0.21 (all) | 0.119 / 0.020 / 0.090 / 0.049 | 0.278 / 0.052 / 0.162 / 0.095 |
| local-mass drift, tau 0.02 | 0.20 / 0.13 / 0.19 / 0.15 | 0.118 / 0.029 / 0.115 / 0.086 | 0.242 / 0.081 / 0.225 / 0.181 |
| query cosine < 0.6 | 0.62 / 0.25 / 0.43 / 0.34 | 0.015 / 0.008 / 0.025 / 0.016 | 0.036 / 0.020 / 0.041 / 0.032 |
| query cosine < 0.7 | 0.78 / 0.44 / 0.61 / 0.55 | 0.005 / 0.004 / 0.011 / 0.007 | 0.014 / 0.010 / 0.021 / 0.014 |
| oracle, loss > 0.02 | 0.68 / 0.17 / 0.56 / 0.40 | 0.000 / 0.002 / 0.000 / 0.004 | 0.005 / 0.007 / 0.003 / 0.006 |

- The kernel-visible signal (growth of the attended mass share in the init
  and local blocks, acted on one step late) is no better than random
  recomputation at the same rate. It does not work.
- Gating on query similarity to the last recompute tracks the oracle: one
  threshold yields a high rate on agent contexts and a low one on chat, in
  the oracle's order, with losses near the oracle's.

**Prior work.** Query-similarity-guided top-k reuse with periodic exact
refresh is ReTopK (arXiv 2607.27692), and step-to-step reuse of selected
blocks is measured and exploited by PRR (arXiv 2606.30389, about 68% of
blocks reused, consistent with 63-81% here), LFPS (arXiv 2506.15704) and
the KV-cache systems HiSparse (arXiv 2608.07009) and AVSG
(arXiv 2609.37538); cross-layer index sharing by CLSA (arXiv 2606.06467),
IndexCache and Kascade. The gating policy above is therefore not a new
method. What these measurements add is the size of the task dependence
(the oracle recompute rate is 0.68 on agent trajectories vs. 0.17 on chat
at the same loss target) and that fixed schedules tuned on chat-like text
lose 5-9x more recall on agent contexts.

## Correction: real decode steps (`decode_steps.py`)

The two sections above treat the last prompt positions as decode steps. On
agent and chat contexts those positions are mostly tool output or user
text, which a deployed model never generates, and on kg / multidoc they are
the question. `decode_steps.py` instead cuts agent and chat contexts at an
assistant-turn boundary (12.5K-16.4K tokens), keeps kg / multidoc ending
with the generation prompt, and records 96 greedy decode steps of the
model's own output (`results/sparse_attn/decode_qwen35_9b_16k`; Qwen3.5
starts most non-agent answers with a thinking section).

| Policy | Recompute rate agent / chat / kg / multidoc | Loss | p95 loss |
| --- | --- | --- | --- |
| fixed every 2 steps | 0.50 (all) | 0.015 / 0.003 / 0.006 / 0.005 | 0.044 / 0.007 / 0.015 / 0.013 |
| fixed every 4 steps | 0.25 (all) | 0.028 / 0.006 / 0.010 / 0.010 | 0.066 / 0.014 / 0.022 / 0.025 |
| query cosine < 0.6 | 0.28 / 0.25 / 0.32 / 0.30 | 0.019 / 0.005 / 0.005 / 0.007 | 0.039 / 0.011 / 0.013 / 0.014 |
| query cosine < 0.7 | 0.47 / 0.46 / 0.51 / 0.50 | 0.008 / 0.002 / 0.002 / 0.003 | 0.019 / 0.005 / 0.007 / 0.007 |
| oracle, loss > 0.02 | 0.36 / 0.11 / 0.16 / 0.17 | 0.002 / 0.003 / 0.002 / 0.003 | 0.005 / 0.007 / 0.005 / 0.006 |
| never recompute | 0.01 | 0.130 / 0.059 / 0.035 / 0.051 | 0.277 / 0.190 / 0.096 / 0.152 |

- Reuse is much safer at real decode steps than the prompt-position probe
  suggested (every 4 steps: agent loss 0.028 instead of 0.111). The
  prompt-position numbers above overstate selection churn and should not be
  used for decode claims.
- The task dependence remains but is smaller: at the same loss target the
  oracle recomputes 3.3x more often on agent trajectories than on chat, and
  a fixed schedule loses 4-5x more recall on agent contexts.
- Query-similarity gating no longer adapts its rate by task (0.25-0.32 at
  threshold 0.6); on agent contexts it halves the loss of a fixed schedule
  at the same rate and matches it elsewhere.

**n-gram repair (`ngram_repair.py`).** Blocks holding the token after an
earlier occurrence of the last 2-4 tokens contain 1.4-1.8% of the mass that
one-step reuse misses on agent decode steps and at most 0.9% elsewhere;
adding them changes the loss by at most 0.001 under periodic or gated
recompute. Copying from context does not explain where selections go stale.
