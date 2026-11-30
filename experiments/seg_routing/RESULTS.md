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

## 3. Long contexts (512 triples, about 8k tokens)

The same 256 questions with up to 512 triples and an 8,192-token cap (7,948
evidence tokens on average). Dense exact match 0.512 (contains-gold 0.637).

| Budget | token top-k | block4 | block16 | block64 |
| --- | --- | --- | --- | --- |
| 2% | 0.504 (-0.8) | 0.496 (-1.6) | 0.457 (-5.5*) | 0.383 (-12.9*) |
| 5% | 0.508 (-0.4) | 0.508 (-0.4) | 0.496 (-1.6) | 0.418 (-9.4*) |
| 10% | 0.512 (0.0) | 0.496 (-1.6) | 0.488 (-2.3) | 0.461 (-5.1*) |

| Comparison | Budget | Difference (pp) | 95% interval | Only A / only B |
| --- | --- | --- | --- | --- |
| block4 vs. block16 | 2% / 5% / 10% | +3.9 / +1.2 / +0.8 | [+0.4, +7.4] / [-1.2, +3.5] / [-1.6, +3.1] | 15/5, 6/3, 6/4 |
| block16 vs. block64 | 2% / 5% / 10% | +7.4 / +7.8 / +2.7 | [+3.1, +11.7] / [+3.9, +11.7] / [-0.8, +6.2] | 26/7, 24/4, 15/8 |
| block4 vs. block64 | 2% / 5% / 10% | +11.3 / +9.0 / +3.5 | [+6.6, +16.4] / [+5.1, +13.3] / [-0.4, +7.4] | 36/7, 27/4, 17/8 |

The fractions carry over: 4-token units stay within 1.6 points of dense at
every budget, 64-token blocks still lose 5-13 points. With 2.8x more
evidence, 16-token units now need 5% (at 2% they drop 5.5 points, and
4-token units beat them by 3.9, significant).

## 4. Time per decode step (one full-attention layer)

`bench_routed_decode.py` times, as CUDA-graph replays with L2 flushed and a
100 ms warm-up per measurement (the first measurement after the GPU idles
ran up to 30% slow), one decode step of one Qwen3.5-9B full-attention layer
(4 KV x 4 query heads, head dim 256, bf16, contiguous cache): router (score
all BF16 unit summaries + top-k) plus `geot.routing.routed_decode_attention`
(gather the selected units plus 64 sink and 64 recent tokens, tensor-core dot
products, split-KV and a fused merge), against FlashInfer's tensor-core
batch decode over the whole cache. No other process used the GPU. Kernel
tile, warp and stage settings come from `tune_routed_kernel.py`. Speedup
over FlashInfer:

| Batch, context | 4-token @2% | 16-token @2% | 16-token @5% | 64-token @10% |
| --- | --- | --- | --- | --- |
| 1, 8k | 0.94 | 1.21 | 1.15 | 1.20 |
| 1, 32k | 1.29 | 2.12 | 1.91 | 1.93 |
| 1, 128k | 2.47 | 3.37 | 2.48 | 2.78 |
| 8, 8k | 2.26 | 3.62 | 3.11 | 3.03 |
| 8, 32k | 3.50 | 6.62 | 5.41 | 5.03 |
| 8, 128k | 5.00 | 10.92 | 8.23 | 7.29 |
| 32, 8k | 3.73 | 6.69 | 5.55 | 5.27 |
| 32, 32k | 5.16 | 11.92 | 8.82 | 7.68 |
| 32, 128k | 6.01 | 15.72 | 10.74 | 8.76 |

(`results/seg_routing/bench/bench.csv` has all 81 configurations: units
4 / 16 / 64 x budgets 2 / 5 / 10%.)

- Against the continuation test, with the long-context accuracy above:
  **16-token units at 5% pass both halves.** They keep dense accuracy at
  3k and 8k tokens, are faster than dense decode in every configuration
  (1.15-10.7x), faster than 4-token units at 2% (equal accuracy) in every
  configuration, and more accurate than 64-token blocks at 10%, which they
  also beat on speed at batch 8 and 32 (at batch 1 they are 4%, 1% and 11%
  slower at 8k, 32k and 128k).
- **4-token units fail the speed half**: as accurate, but 1.0-1.8x slower
  than 16-token units at the budget each needs, because the router scans 4x
  more summaries. The router is now the main cost: 62-82% of the routed time
  for 4-token units, 42-66% for 16-token and 28-50% for 64-token units
  (medians).
- The attention kernel now matches FlashInfer when reading every token at
  batch 8 and 32 (0.99-1.03x of its time; 1.11-1.31x slower at batch 1) and
  reaches 0.9-1.9 TB/s on the selected KV at batch 32.
- Building the 16-token summaries once per context costs 0.4-30 ms (batch 1
  at 8k to batch 32 at 128k).
- These are per-layer numbers; section 5 measures the whole decode step.

## 5. Whole decode step

`bench_decode_step.py` builds the decode step of a Qwen3.5-9B-shaped model
from its real layer shapes (random bf16 weights, about 8B parameters): 24
Gated DeltaNet layers (projections, conv state, gated delta-rule update of
the fp32 state), 8 full-attention layers with KV-cache write, SwiGLU MLPs
and the 248k-way LM head, timed as one CUDA graph. The serving stacks here
cannot run Qwen3.5 (vLLM 0.11 lacks it, and transformers uses PyTorch
reference kernels for Gated DeltaNet and grows the KV cache by
concatenation). Speedup of the whole step over dense FlashInfer attention:

| Batch, context | Attention share of the dense step | 16-token @5% | 4-token @2% | 64-token @10% |
| --- | --- | --- | --- | --- |
| 1, 8k | 2.2% | 1.00 | 1.00 | 1.00 |
| 1, 128k | 14.8% | 1.10 | 1.10 | 1.11 |
| 8, 32k | 22.5% | 1.23 | 1.20 | 1.23 |
| 8, 128k | 53.1% | 1.88 | 1.75 | 1.85 |
| 32, 8k | 17.1% | 1.17 | 1.15 | 1.16 |
| 32, 32k | 45.1% | 1.67 | 1.58 | 1.65 |

- End to end the gain is bounded by attention's share of the step: at most
  1.88x here (batch 8, 128k), nothing at batch 1 and 8k. An earlier
  back-of-envelope estimate of 4-5x at batch 32 and 128k assumed too little
  non-attention time; that configuration does not fit in 80 GB and was not
  measured.
- Once attention is routed it is a small part of the step, so the unit size
  barely matters for speed (16-token at 5% and 64-token at 10% are within
  2%), while it matters a lot for accuracy.
- The delta-rule update is written with several PyTorch ops and moves its
  state more often than a fused kernel; with a fused Gated DeltaNet the
  non-attention part would be smaller and these speedups larger. RoPE is
  omitted.

## What it says

- Units of 4-16 tokens keep dense accuracy at a 2-5% KV budget on 3k- and
  8k-token KG contexts; 64-128-token blocks lose 9-15 points at 2-5% and
  still 5-9 points at 10%.
  The cliff is between 16 and 64 tokens.
- Semantic segments add nothing over fixed blocks of the same size.
- With cost included, 16-token units at a 5% budget are the best point
  measured: dense accuracy, 1.15-10.7x faster than dense decode per layer,
  and ahead of both 4-token units (router cost) and 64-token blocks
  (accuracy). For the whole decode step of the hybrid model the gain is
  1.0-1.9x, set by attention's share of the step (2-53% here); it matters
  for long contexts at batch 8 and up. Quest's 16-token pages
  already sit at this granularity and two-level indexes that shrink the scan
  exist (HISA), so the granularity finding itself is not new; what this adds
  is a measured accuracy-and-time trade-off for training-free routing on a
  hybrid model, with the kernel to reproduce it.

## Caveats

One model, one task (WebQSP, short answers; dense exact match 42% at 3k
and 51% at 8k tokens), training-free mean-key routers. Accuracy was
measured on 3k- and 8k-token contexts, timing on 8k-128k tokens with the
same budget fractions; accuracy beyond 8k is untested. Prefill is dense;
routing applies to decode only, from the first answer token on. The timing
uses random K / V of the right shapes and a contiguous (not paged) cache;
the whole-step numbers come from a model with the real layer shapes and
random weights, not from a serving engine.
