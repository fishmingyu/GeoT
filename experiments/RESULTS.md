# GeoT v2: E0 and E1-proxy results

First measurements for the input-adaptive kernel portfolio plan: how far each
baseline is from a per-input oracle (E0), and how much a kernel choice tuned on
one input distribution loses on another (E1 proxy). Regenerate everything with
`bash experiments/run_all.sh`.

## Setup

| | |
| --- | --- |
| GPU | 1x NVIDIA H100 PCIe 80GB. Clocks not locked (no root); `nvidia-smi` showed SM at the 1755 MHz maximum with no throttle reasons |
| Exclusivity | before and after every measurement NVML is asked for other processes on the GPU; the runner waits for them to leave and retries. None of the 3,736 measurements below overlapped another process. An earlier run that overlapped another benchmark on the same GPU was discarded; its gaps agree with these within 0.015 |
| Software | torch 2.9.0+cu128, Triton 3.5, vLLM 0.11.2, FlashInfer 0.5.2, GeoT v1 CUDA extension rebuilt for sm_90 |
| Timing | L2 flushed before every repetition, warmup, per-repetition CUDA events, median of up to 30 repetitions. MoE and decode attention are timed as CUDA-graph replays (all 2,112 entries captured); SpMM is timed eagerly |
| Correctness | every variant on every input is checked against an FP32 / FP64 reference before it is timed (graph replays too). All 3,736 timed entries passed |
| Ceilings | measured on this GPU: 1.86 TB/s device-to-device copy, 547 TFLOPS bf16 GEMM, 38 TFLOPS fp32 GEMM |
| Metric | per input x, the oracle is the fastest correct variant. Gap = geomean over inputs of t(variant, x) / t(oracle, x), minus 1. p90 is the 90th percentile of that ratio |

The oracle only ranges over the known variants listed per workload, so every
gap below is a lower bound on the headroom a new kernel could add.

## Inputs

| Workload | Inputs | Source |
| --- | --- | --- |
| Graph SpMM (out = A·X, fp32) | 16 graphs x F in {32, 64, 128, 256} = 64 | ogbn-arxiv and ogbn-products (symmetrised, with self loops); radius graphs of thermally rattled Si / Cu / Fe / NaCl supercells (ASE neighbour list, 5-6 A cutoff) and a 60k-atom water box; synthetic Chung-Lu power-law, uniform-random radius and skewed bipartite graphs |
| MoE expert FFN (bf16) | 256 | Qwen3.5-35B-A3B routed experts (E=256, top-8, H=2048, I=512). Routing is the model's own top-k, dumped from layers 0/13/26/39 on about 200k chat-templated tokens each of code (BigCodeBench), math (GSM8K), chat (ShareGPT) and multilingual (Aya) text. Prefill batches are contiguous chunks of 1k / 4k / 8k tokens; decode batches take one token from each of 1-256 documents |
| Decode attention (bf16, paged KV, page 16) | 40 | Qwen3.5-35B-A3B full-attention layer shape (16 q heads, 2 KV heads, head dim 256). KV lengths come from a continuous-batching simulation (at most 256 requests, 2M KV tokens, steady state only) of ShareGPT conversations and SWE-agent trajectories (`nebius/SWE-agent-trajectories`), tokenized with the Qwen3.5 tokenizer. Batch sizes are sub-sampled to 1-256 (SWE-agent batches top out near 160 under the KV budget) |

Degree spread of the graphs (coefficient of variation of row degrees):
crystals 0.004-0.03, water 0.22, ogbn-products 1.9, ogbn-arxiv 4.7.

Request-length distributions behind the attention inputs: ShareGPT prompts
have a median of 778 tokens (p90 1,688; the cleaned split caps conversations
near 2k) with median output 264; SWE-agent prompts have a median of 10.4k
tokens (p90 25.8k) with median output 78.

Routing skew in the dumps (coefficient of variation of per-expert token
counts over the whole trace, averaged over 40 layers): code 1.56, math 1.47,
chat 0.74, multilingual 1.61. At most 1.6% of experts are idle in any layer.
vLLM tunes its fused-MoE tables on `torch.randn` gating logits
(`benchmarks/kernels/benchmark_moe.py`, line 90 at v0.11.2), i.e. on
near-uniform routing.

## E0: baselines vs. the per-input oracle

| Workload | Variants | Best single variant | Gap | p90 | Variants that win >= 1 input | K for 95% of inputs within 5% of oracle |
| --- | --- | --- | --- | --- | --- | --- |
| Graph SpMM | 30 | GeoT CUDA COO (cuSPARSE: 0.350, p90 2.48) | 0.339 | 1.62 | 11 | 6 |
| MoE expert FFN | 7 | vLLM fused_moe + H100-SXM tuned table | 0.002 | 1.01 | 5 | 1 |
| Decode attention | 8 | FlashInfer, tensor-core decode | 0.012 | 1.04 | 4 | 2 |

**Graph SpMM.** No library is close to the oracle, and the best choice
changes with the degree distribution. GeoT's CUDA kernel and cuSPARSE tie
overall (they swap places between runs), but GeoT has the lighter tail (p90
1.62 vs. 2.48). PyG's default SpMM path (`torch_sparse`: one warp per row, no
load balancing) falls further behind the more skewed the degrees are.

| Graph family | Inputs | cuSPARSE CSR | PyG torch_sparse | GeoT CUDA COO | GeoT CUDA CSR | Best single variant on this family (gap) |
| --- | --- | --- | --- | --- | --- | --- |
| OGB (arxiv, products) | 8 | 0.254 | 2.43 | 0.142 | 0.187 | GeoT CUDA COO (0.142) |
| Synthetic power-law | 16 | 0.147 | 4.30 | 0.154 | 0.204 | cuSPARSE (0.147) |
| Skewed bipartite | 8 | 0.751 | 16.6 | 0.545 | 0.283 | GeoT CUDA CSR (0.283) |
| Crystal supercells | 16 | 0.364 | 1.32 | 0.418 | 0.463 | Triton row-split, 4 rows / program (0.218) |
| Radius / water | 16 | 0.432 | 1.15 | 0.478 | 0.613 | Triton row-split, 1 row / program (0.065) |

The feature width matters as much as the graph: GeoT COO is the best single
variant at F = 32 and 64 (gaps 0.28 and 0.22), cuSPARSE at F = 128 and 256
(0.072 and 0.052). The same plain Triton row-split kernel
(`tr_csr_row_r1_k64_f32`) beats cuSPARSE on ogbn-products by 1.10x (F = 256)
to 1.96x (F = 32) and loses to it on ogbn-arxiv by 1.23x (F = 32) to 1.92x
(F = 128). The Triton nnz-split families (GeoT-style PR / SR segment
reduction) never beat the CUDA GeoT kernels here; they mainly add coverage
for skewed bipartite inputs.

**MoE.** On this GPU vLLM has no tuned table for E=256, N=512 (it ships one
for H100 SXM only), so `fused_experts` falls back to its default config, which
is 15.5% off the oracle on average and 1.35-1.52x slower on 1k-8k token
prefill chunks. Applying the H100-SXM table by token count M brings it to
within 0.2%. The routing distribution barely moves the best config once M is
fixed: the variant space here is block-size configs of one Triton kernel plus
`torch._grouped_mm` (1.2-2.4x slower), none of which exploits expert-load skew.

**Decode attention.** FlashInfer's tensor-core decode with its own split-KV
planner is within 1.2% of the oracle; vLLM's FA3 build is 4.1% off.
Disabling split-KV on the tensor-core path costs 8x at the p90 input. Two
variant pairs time the same within noise (vLLM FA2 with `num_splits` 0 vs. 1,
and FlashInfer's CUDA-core decode with and without `disable_split_kv`), so
the effective variant count is 6.

## Roofline: how much headroom is left

`experiments/roofline.py` converts every measurement into a fraction of the
measured ceiling: max(bytes / bandwidth, FLOPs / peak) divided by the measured
time, with bytes and FLOPs from each workload's model (`Workload.roofline`).
Medians per group, for the per-input oracle and for the main libraries:

| Workload, regime | Best known kernel (oracle) | Libraries |
| --- | --- | --- |
| SpMM, by graph family | 0.19-0.27 | cuSPARSE 0.11-0.18, GeoT CUDA 0.14-0.22, PyG 0.02-0.09 |
| MoE decode, T = 1 / 8 | 0.45 / 0.83 | vLLM default 0.42 / 0.80 |
| MoE decode, T = 32-256 | 0.94-0.96 | vLLM default 0.94-0.96 |
| MoE prefill, 1k / 4k / 8k tokens | 0.91 / 0.78 / 0.65 | vLLM default 0.66 / 0.58 / 0.43 |
| Attention, batch >= 64 | 0.71-0.99 | FlashInfer TC 0.71-0.99 |
| Attention, batch 1-16 | 0.09-0.88 (18-214 us per call) | FlashInfer TC 0.09-0.88 |

For SpMM the ceiling assumes every row of X is read from DRAM once, which no
real gather achieves, so the attainable fraction is below 1.0; even so, the
best known kernel sits at about a fifth of it on every graph family. MoE
decode at T >= 32 and attention at batch >= 64 already run within 5-30% of
the bandwidth ceiling. What is left there is either generic grouped-GEMM efficiency (MoE
prefill) or fixed per-call cost at tiny batch sizes, neither of which depends
on the input distribution.

## E1 proxy: tune on A, measure on B

The real E1 lets a kernel agent optimise on distribution A. Here the "agent"
is a perfect autotuner over the known variants: it picks the single best
variant (or a K = 4 greedy-cover portfolio) on A and is evaluated on B.
Drift = gap on B - gap on A. The plan's gate is drift > 0.15 on at least two
workloads.

| Workload | A -> B | Single best on A | Gap A | Gap B | Gap B if tuned on B | Drift | K=4 portfolio from A: gap on B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SpMM | ogbn-products -> crystal / radius | Triton row-split | 0.001 | 0.143 | 0.143 | +0.142 | 0.143 |
| SpMM | ogbn-products -> bipartite | Triton row-split | 0.001 | 4.352 | 0.283 | +4.351 | 4.352 |
| SpMM | OGB -> crystal | GeoT CUDA COO | 0.142 | 0.418 | 0.218 | +0.276 | 0.108 |
| SpMM | crystal -> OGB | Triton row-split | 0.218 | 0.453 | 0.142 | +0.234 | 0.098 |
| SpMM | power-law -> crystal / radius | cuSPARSE | 0.147 | 0.398 | 0.143 | +0.250 | 0.196 |
| MoE | chat prefill -> code decode | vLLM + SXM table | 0.000 | 0.004 | 0.004 | +0.004 | 0.004 |
| MoE | prefill -> decode | vLLM + SXM table | 0.000 | 0.004 | 0.004 | +0.003 | 0.004 |
| MoE | code -> multilingual | vLLM + SXM table | 0.003 | 0.000 | 0.000 | -0.003 | 0.000 |
| Attention | ShareGPT -> SWE-agent | FlashInfer TC | 0.010 | 0.015 | 0.015 | +0.005 | 0.001 |
| Attention | SWE-agent -> ShareGPT | FlashInfer TC | 0.015 | 0.010 | 0.010 | -0.005 | 0.001 |

## What this says about the plan

1. **Graph SpMM clears the gate on its own.** Choices tuned on one graph
   family lose 14-28% on another, and 5.4x on skewed bipartite graphs. A
   K = 4 portfolio tuned on A only partly helps on B, so the portfolio has to
   be built from inputs that span the families.
2. **MoE and decode attention do not, with today's variants.** Both libraries
   already adapt per input: vLLM looks up configs by token count and FlashInfer
   plans split-KV per batch. Real routing skew and agent-length KV
   distributions do not move the best choice among existing kernels. The
   proxy cannot see drift that only a kernel specialised by an agent would
   show. Whether such specialisation (for example skew-aware MoE scheduling)
   opens new headroom is the question the real E1 must answer before MoE is
   kept as a core workload.
3. **The headroom is in GeoT's own territory.** Graph SpMM / segment
   reduction is the only workload where the best known kernel is far from the
   ceiling (about 20% of it) and where the best kernel changes with the
   input. MoE and decode attention are near the ceiling with today's
   libraries.
4. **Free win found on the way.** vLLM on H100 PCIe runs MoE with its default
   config because its tuned tables are keyed by exact device name; the SXM
   table recovers 15.5% on average (up to 1.52x on prefill).

## Caveats

- Clocks were not locked. SM clocks sat at the maximum during the runs, but
  paper numbers should be rerun with `nvidia-smi -lgc`.
- The SpMM study is fp32. The MoE and attention studies are bf16 at Qwen3.5
  shapes only.
- MoE decode batches are built from teacher-forced routing of reference
  answers, not from generated tokens.
- ShareGPT V3 "cleaned_split" caps conversation length near 2k tokens.
  SWE-agent histories are taken in full (no observation truncation), so
  prompts top out at the 32k context of the agents' models.
- FlashSparse (`baseline/FlashSparse`, TF32 / FP16 tensor-core SpMM) builds for
  sm_90, but its Python entry points take host tensors, copy them to the GPU
  and time the kernel internally. It needs a device-tensor binding (and a
  TF32 tolerance) to be timed under this protocol, so it is not in the table.
- RelBench graphs, DeepGEMM and SGLang are not in this run. Synthetic
  heavy-tailed bipartite graphs stand in for RelBench.
