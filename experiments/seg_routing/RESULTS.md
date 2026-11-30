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

## 3. Time per decode step (one full-attention layer)

`bench_routed_decode.py` times, as CUDA-graph replays with L2 flushed, one
decode step of one Qwen3.5-9B full-attention layer (4 KV x 4 query heads,
head dim 256, bf16, contiguous cache): router (score all BF16 unit
summaries + top-k) plus `geot.routing.routed_decode_attention` (gather the
selected units plus 64 sink and 64 recent tokens, tensor-core dot products,
split-KV merge), against FlashInfer's tensor-core batch decode over the
whole cache. No other process used the GPU. Speedup over FlashInfer:

| Batch, context | 4-token @2% | 16-token @2% | 16-token @5% | 64-token @10% |
| --- | --- | --- | --- | --- |
| 1, 8k | 0.67 | 0.79 | 0.77 | 0.78 |
| 1, 32k | 1.02 | 1.51 | 1.37 | 1.34 |
| 1, 128k | 2.10 | 2.70 | 2.35 | 2.61 |
| 8, 32k | 3.06 | 5.15 | 4.33 | 3.77 |
| 8, 128k | 4.62 | 9.16 | 6.83 | 5.91 |
| 32, 32k | 4.70 | 9.99 | 7.36 | 6.08 |
| 32, 128k | 5.75 | 14.02 | 9.39 | 7.33 |

(`results/seg_routing/bench/bench.csv` has all 81 configurations: batch 1 /
8 / 32, context 8k / 32k / 128k, units 4 / 16 / 64, budgets 2 / 5 / 10%.)

- Against the continuation test: **4-token units fail the speed half.**
  At 2% they are more accurate than 64-token blocks at 10% (0.414 vs. 0.344)
  but slower in every configuration, because the router scans 16x more
  summaries: it takes 57-69% of the routed time (median), against 34-51% for
  16-token and 21-38% for 64-token units.
- **16-token units pass both halves.** At 2% they are more accurate than
  64-token blocks at 10% (0.383 vs. 0.344) and faster everywhere except
  batch 1 at 8k (equal); at 5% they match dense accuracy (0.414) and are
  faster than 64-token blocks at 10% at batch 8 and 32 for every context
  length, but not at batch 1 (equal at 8k-32k, 10% slower at 128k).
- Short contexts at batch 1 are slower than dense decode for every unit
  (0.64-0.83x): fixed per-step costs dominate.
- The kernel is not yet efficient. Reading every token it is 1.11-1.58x
  slower than FlashInfer, and the selected-KV part reaches 0.5-1.5 TB/s at
  batch 32 against FlashInfer's 1.8-1.9 TB/s on the full cache. All gains
  above come from reading less KV.
- Building the 16-token summaries once per context costs 0.24-30 ms
  (batch 1 at 8k to batch 32 at 128k).
- These are per-layer numbers. Qwen3.5-9B has 8 full-attention layers in 32;
  the Gated DeltaNet and MLP layers are unaffected. A rough estimate for
  batch 32 at 128k (dense attention about 73 ms per step across the 8
  layers, about 10 ms for streaming the 18 GB of weights) puts the
  end-to-end step at about 4-5x faster with 16-token units at 5%; at batch 1
  and 8k attention is about 3% of the step and nothing is gained. This
  estimate is not a measurement.

## What it says

- Units of 4-16 tokens keep dense accuracy at a 2-5% KV budget; 64-128-token
  blocks lose 8-15 points even at 10%. The cliff is between 16 and 64
  tokens; 4 vs. 16 is not significant.
- Semantic segments add nothing over fixed blocks of the same size.
- With cost included, 16 tokens is the sweet spot here: more accurate at a
  2% budget than 64-token blocks at 10%, and faster per step in every
  configuration but batch 1 at 8k (equal). 4-token units lose the time they save on KV to the router
  scan. Quest's 16-token pages already sit at this point, and two-level
  indexes that shrink the scan exist (HISA), so the granularity finding
  itself is not new; what this adds is a measured accuracy-and-time
  trade-off for training-free routing on a hybrid model.

## Caveats

One model, one task, training-free routers, short answers (dense exact
match 42%). Accuracy was measured on contexts of about 3k tokens, timing on
8k-128k tokens with the same budget fractions; whether the fractions keep
accuracy on long contexts is untested. Prefill is dense; routing applies to
decode only, from the first answer token on. The timing uses random K / V
of the right shapes, a contiguous cache and one layer.
