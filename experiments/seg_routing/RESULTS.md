# Routing units for sparse decode attention on KG contexts

Question: when decode attention reads only the KV of the best-scoring units
of a long context, what should a unit be? Existing block-sparse routers use
fixed blocks of 64-128 tokens (sized for tensor-core tiles); we compare
those with small fixed blocks and with semantic segments of a serialized
knowledge graph. Everything is training-free: units are scored by a segment
reduction of their keys (mean key per unit and KV head) against the current
query.

## Setup

| | |
| --- | --- |
| Model | Qwen3.5-9B (32 layers: 24 Gated DeltaNet, 8 full attention with 16 query / 4 KV heads, head dim 256), bf16, transformers 5.24 |
| Task | 256 hash-selected RoG-WebQSP test questions. Up to 160 triples from the 1-hop then 2-hop neighbourhood of the topic entities (gold answers unused), one `subject \| relation \| object` line each, prompts capped at 3,072 tokens (2,882 on average; about 2.8k evidence tokens) |
| Always attended | the instruction prefix, the question and generation prompt, and generated tokens |
| Budget | KV of the evidence that may be read, as a fraction of evidence tokens (2%, 5%, 10%); whole units are taken best-first while they fit |
| Units | fixed blocks of 4 / 6 / 8 / 16 / 64 / 128 tokens; fields (head / relation / tail of a triple, 6.4 tokens on average); facts (one triple line, 19 tokens); entities (all mentions of one entity across triples, non-contiguous, 23 tokens) |
| Router | max over the 4 query heads of a KV head of `q . mean_key(unit)`; per KV head and layer. A Quest-style elementwise min / max bound was also tried for the recall study |

Scripts: `mass_recall.py` (attention mass kept by each selection at the
position that emits the first answer token) and `routed_decode.py` (greedy
decode with routing applied from the first answer token on; prefill dense).

## 1. Attention mass kept (share of the evidence's attention mass)

Means over 256 questions x 8 full-attention layers x 4 KV heads, at the last
prompt position.

| Unit (mean tokens) | oracle @2% | oracle @5% | oracle @10% | mean-key router @2% | @5% | @10% |
| --- | --- | --- | --- | --- | --- | --- |
| token (1) | 0.585 | 0.728 | 0.828 | | | |
| block4 (4) | 0.440 | 0.596 | 0.721 | 0.321 | 0.458 | 0.588 |
| fields (6.4) | 0.405 | 0.556 | 0.681 | 0.290 | 0.421 | 0.540 |
| block6 (6) | 0.399 | 0.554 | 0.683 | 0.282 | 0.415 | 0.541 |
| block8 (8) | 0.368 | 0.524 | 0.655 | 0.267 | 0.387 | 0.514 |
| block16 (16) | 0.302 | 0.456 | 0.588 | 0.210 | 0.335 | 0.455 |
| facts (19) | 0.288 | 0.443 | 0.577 | 0.198 | 0.321 | 0.440 |
| entities (23, non-contiguous) | 0.271 | 0.422 | 0.554 | 0.181 | 0.299 | 0.418 |
| block64 (64) | 0.130 | 0.315 | 0.459 | 0.113 | 0.243 | 0.355 |
| block128 (128) | 0.014 | 0.243 | 0.379 | 0.014 | 0.183 | 0.300 |

Unit size dominates; semantic segments are no better than fixed blocks of
the same size (fields vs. block6: +0.006 at 5%, -0.001 at 10%). The Quest
bound ranks units worse than the mean key here (e.g. block4 0.384 vs. 0.458
at 5%).

## 2. Answer accuracy under routed decode

Dense exact match 0.422 (contains-gold 0.578). Exact match per arm; in
brackets the paired difference to dense in percentage points, * where the
paired 95% bootstrap interval excludes zero.

| Budget | token top-k | block4 | fields | block6 | block8 | block16 | facts | block64 | block128 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2% | 0.426 (+0.4) | 0.414 (-0.8) | 0.402 (-2.0) | 0.414 (-0.8) | 0.395 (-2.7) | 0.383 (-3.9*) | 0.395 (-2.7) | 0.277 (-14.5*) | 0.277 (-14.5*) |
| 5% | 0.426 (+0.4) | 0.422 (0.0) | 0.426 (+0.4) | 0.406 (-1.6) | 0.426 (+0.4) | 0.414 (-0.8) | 0.406 (-1.6) | 0.305 (-11.7*) | 0.270 (-15.2*) |
| 10% | 0.426 (+0.4) | 0.426 (+0.4) | 0.426 (+0.4) | 0.414 (-0.8) | 0.422 (0.0) | 0.414 (-0.8) | 0.410 (-1.2) | 0.344 (-7.8*) | 0.332 (-9.0*) |

Paired exact-match comparisons (all 256 questions; the 241 with a dense
answer of at least two tokens give the same picture). "Only" counts the
questions that exactly one side answers.

| Comparison | Budget | Difference (pp) | 95% interval | Only A / only B |
| --- | --- | --- | --- | --- |
| block4 vs. block16 | 2% | +3.1 | [-0.4, +6.6] | 15 / 7 |
| block4 vs. block16 | 5% | +0.8 | [-1.6, +3.1] | 6 / 4 |
| block4 vs. block16 | 10% | +1.2 | [-0.8, +3.1] | 5 / 2 |
| block16 vs. block64 | 2% / 5% / 10% | +10.5 / +10.9 / +7.0 | all exclude 0 | 30/3, 31/3, 20/2 |
| block4 vs. block128 | 2% / 5% / 10% | +13.7 / +15.2 / +9.4 | all exclude 0 | 39/4, 41/2, 29/5 |
| fields vs. block6 | 2% / 5% / 10% | -1.2 / +2.0 / +1.2 | [-3.9, +1.6] / [-0.4, +4.3] / [0.0, +2.7] | 5/8, 7/2, 3/0 |
| token top-k vs. block4 | 2% / 5% / 10% | +1.2 / +0.4 / 0.0 | all include 0 | 5/2, 2/1, 1/1 |

## What it says

- Units of 4-16 tokens keep dense accuracy at a 2-5% KV budget; 64-128-token
  blocks lose 8-15 points even at 10%. 4-token units at 2% (0.414) beat
  64- and 128-token blocks at 10% (0.344 / 0.332), i.e. better accuracy at a
  5x smaller budget.
- The cliff is between 16 and 64 tokens. 4 vs. 16 is not significant (at
  most +3.1 points at 2%). Quest's 16-token pages already sit on the good
  side.
- Semantic segments add nothing over fixed blocks of the same size, so the
  routing unit should be chosen for size, not meaning.
- This is the accuracy half of the plan's continuation test. The other half
  is cost: scanning unit summaries (BF16 summaries of 4-token units are a
  quarter of the K cache), selecting, and gathering the chosen KV must be
  timed end to end per output token against dense decode. Two-level indexes
  that cut the scan already exist (HISA).

## Caveats

One model, one task, training-free routers, short answers (dense exact
match 42%), contexts of about 3k tokens. Prefill is dense; routing applies
to decode only, from the first answer token on.
