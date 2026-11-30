# GeoT v2: E0, E1-proxy and roofline results

First measurements for the input-adaptive kernel portfolio plan: how far each
baseline is from a per-input oracle (E0), how much a kernel choice tuned on
one input distribution loses on another (E1 proxy), and how far the best
known kernel is from the hardware ceiling (roofline). Regenerate everything
with `bash experiments/run_all.sh`.

## Setup

| | |
| --- | --- |
| GPU | 1x NVIDIA H100 PCIe 80GB. Clocks not locked (no root); `nvidia-smi` showed SM at the 1755 MHz maximum with no throttle reasons |
| Ceilings | measured on this GPU: 1.86 TB/s HBM (device-to-device copy), 6.52 TB/s L2 read (L1-bypassing reads of a 16 MB working set; it falls to HBM speed beyond about 40 MB), 537-547 TFLOPS bf16 GEMM, 38 TFLOPS fp32 GEMM |
| GPU exclusivity | before and after every measurement NVML is asked for other processes on the GPU; the runner waits for them to leave and retries, and E0 holds an exclusive `flock` on `results/gpu.lock` for the whole run. None of the 4,705 measurements below overlapped another GPU process. An earlier run that overlapped another benchmark was discarded |
| CPU load | the SpMM run shared the 64-core host with CPU-bound agent jobs (load average about 30). Kernels that do not synchronise with the host reproduce within 1% across runs; GeoT's v1 CUDA ops call `.item()` and allocate their output on every call, so their times include host latency and moved by up to 1.6x between runs on small bipartite inputs |
| Software | torch 2.9.0+cu128, Triton 3.5, vLLM 0.11.2, FlashInfer 0.5.2, PyG torch_sparse 0.6.18, GeoT v1 CUDA extension rebuilt for sm_90 |
| Timing | L2 flushed before every repetition, warmup, per-repetition CUDA events, median of up to 30 repetitions. MoE and decode attention are timed as CUDA-graph replays (all 2,112 entries captured); SpMM is timed eagerly |
| Correctness | every variant on every input is checked against an FP32 / FP64 reference before it is timed (graph replays too). All 4,705 timed entries passed |
| Metric | per input x, the oracle is the fastest correct variant. Gap = geomean over inputs of t(variant, x) / t(oracle, x), minus 1. p90 is the 90th percentile of that ratio |

The oracle only ranges over the known variants listed per workload.

## Inputs

| Workload | Inputs | Source |
| --- | --- | --- |
| Graph SpMM (out = A·X, fp32) | 24 graphs x F in {32, 64, 128, 256} = 96 | ogbn-arxiv and ogbn-products (symmetrised, with self loops); radius graphs of thermally rattled Si / Cu / Fe / NaCl supercells (ASE neighbour list, 5-6 A cutoff) and a 60k-atom water box; synthetic Chung-Lu power-law, uniform-random radius and skewed bipartite graphs; plus copies of the 8 atom graphs renumbered along a Morton curve |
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
| Graph SpMM | 36 | cuSPARSE CSR (GeoT CUDA COO: 0.400, p90 1.62) | 0.353 | 2.60 | 11 | 6 |
| MoE expert FFN | 7 | vLLM fused_moe + H100-SXM tuned table | 0.002 | 1.01 | 5 | 1 |
| Decode attention | 8 | FlashInfer, tensor-core decode | 0.012 | 1.04 | 4 | 2 |

**Graph SpMM.** No library is close to the oracle, and the best choice
changes with the degree distribution. Gaps on the 64 inputs in native node
order:

| Graph family | Inputs | cuSPARSE CSR | PyG torch_sparse | GeoT CUDA COO | GeoT CUDA CSR | Best single variant on this family (gap) |
| --- | --- | --- | --- | --- | --- | --- |
| OGB (arxiv, products) | 8 | 0.221 | 2.35 | 0.146 | 0.184 | GeoT CUDA COO (0.146) |
| Synthetic power-law | 16 | 0.132 | 4.23 | 0.166 | 0.213 | cuSPARSE (0.132) |
| Skewed bipartite | 8 | 0.715 | 16.3 | 0.657 | 0.441 | GeoT CUDA CSR (0.441) |
| Crystal supercells | 16 | 0.361 | 1.30 | 0.422 | 0.466 | Triton row-split, 4 rows / program (0.215) |
| Radius / water | 16 | 0.431 | 1.15 | 0.551 | 0.675 | Triton row-split, 1 row / program (0.063) |

PyG's default path (`torch_sparse`: one warp per row, no load balancing) is
2.1x-17x slower than the oracle, worse the more skewed the degrees. The
feature width matters as much as the graph: GeoT COO is the best single
variant at F = 32 and 64 (gaps 0.32 and 0.25), cuSPARSE at F = 128 and 256
(0.069 and 0.051). The same plain Triton row-split kernel
(`tr_csr_row_r1_k64_f32`) beats cuSPARSE on ogbn-products by 1.10x (F = 256)
to 1.96x (F = 32) and loses to it on ogbn-arxiv by 1.23x (F = 32) to 1.92x
(F = 128). The Triton nnz-split families (GeoT-style PR / SR segment
reduction) mainly add coverage for skewed bipartite inputs.

**A structure-specialised kernel that did not pay off.** Atom graphs look
like a fit for the cluster-pair idea of MD codes: renumber atoms along a
space-filling curve and treat the adjacency as 16 x 16 (or 32 x 32) dense
blocks, each multiplied on tensor cores (`tr_bsr*`, TF32x3 for fp32
accuracy), so that a loaded slice of X serves 16 output rows. At 5-6 A
cutoffs the blocks are too sparse for this: 6-10% of the entries of a
nonzero 16 x 16 block are edges, so a loaded row of X is reused by only 1-1.6
output rows. Where the BSR variants ran (48 inputs with block fill
>= 5%), their best was 1.06x-2.22x slower than the best other variant
(median 1.46x), and they never won an input. Renumbering itself changes
the oracle by -1% to +14% (median 1.00x on crystals, 1.03x on random-position
radius graphs, 1.07x on water), because these graphs' X fits in L2.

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

`experiments/roofline.py` converts every measurement into a fraction of a
ceiling: the time the workload's traffic model (`Workload.roofline`) needs at
the measured peaks, divided by the measured time. SpMM gets two ceilings:
**perfect reuse** charges only the DRAM traffic with X read once; **no on-chip
reuse** also charges every gathered row of X (nnz x F x 4 bytes) to L2
bandwidth, which is what a kernel that gathers row by row cannot beat.
Medians per group, for the per-input oracle and the main libraries:

| Workload, regime | Oracle vs. perfect-reuse ceiling | Oracle vs. no-reuse ceiling | Libraries (perfect-reuse ceiling) |
| --- | --- | --- | --- |
| SpMM, crystals (X fits in L2) | 0.22 | 0.71 | cuSPARSE 0.16, GeoT 0.15, PyG 0.09 |
| SpMM, radius / water (X fits in L2) | 0.20 | 0.68 | cuSPARSE 0.13, GeoT 0.13, PyG 0.09 |
| SpMM, synthetic power-law | 0.23 | 0.40 | cuSPARSE 0.18, GeoT 0.22, PyG 0.04 |
| SpMM, skewed bipartite | 0.26 | 0.41 | cuSPARSE 0.17, GeoT 0.15, PyG 0.02 |
| SpMM, OGB | 0.18 | 0.32 | cuSPARSE 0.11, GeoT 0.15, PyG 0.04 |
| MoE decode, T = 1 / 8 | 0.45 / 0.83 | | vLLM default 0.42 / 0.80 |
| MoE decode, T = 32-256 | 0.94-0.96 | | vLLM default 0.94-0.96 |
| MoE prefill, 1k / 4k / 8k tokens | 0.91 / 0.78 / 0.65 | | vLLM default 0.66 / 0.58 / 0.43 |
| Attention, batch >= 64 | 0.71-0.99 | | FlashInfer TC 0.71-0.99 |
| Attention, batch 1-16 | 0.09-0.88 (18-214 us per call) | | FlashInfer TC 0.09-0.88 |

On the atom graphs the best known kernels already run at about 70% of the
no-reuse ceiling. Beating that needs on-chip reuse of gathered rows, which
the block-fill numbers above show is scarce at MLIP cutoffs, so the realistic
headroom there is about 1.4-1.5x. On power-law, bipartite and OGB graphs the
oracle reaches only 0.32-0.41 of the no-reuse ceiling: their X does not fit
in L2 or their degrees are skewed, so locality and load balance still leave
2.4x-3.1x. MoE decode at T >= 32 and attention at batch >= 64 run within 5-30%
of the bandwidth ceiling; what is left there (MoE prefill GEMM efficiency,
fixed per-call cost at tiny batches) does not depend on the input
distribution.

## E1 proxy: tune on A, measure on B

The real E1 lets a kernel agent optimise on distribution A. Here the "agent"
is a perfect autotuner over the known variants: it picks the single best
variant (or a K = 4 greedy-cover portfolio) on A and is evaluated on B.
Drift = gap on B - gap on A. The plan's gate is drift > 0.15 on at least two
workloads. SpMM targets include the Morton-renumbered atom graphs.

| Workload | A -> B | Single best on A | Gap A | Gap B | Gap B if tuned on B | Drift | K=4 portfolio from A: gap on B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SpMM | ogbn-products -> crystal / radius | Triton row-split | 0.001 | 0.148 | 0.148 | +0.147 | 0.148 |
| SpMM | ogbn-products -> bipartite | Triton row-split | 0.001 | 4.233 | 0.441 | +4.232 | 4.233 |
| SpMM | OGB -> crystal | GeoT CUDA COO | 0.146 | 0.420 | 0.208 | +0.274 | 0.108 |
| SpMM | crystal -> OGB | Triton row-split | 0.208 | 0.411 | 0.146 | +0.203 | 0.078 |
| SpMM | power-law -> crystal / radius | cuSPARSE | 0.132 | 0.391 | 0.148 | +0.259 | 0.199 |
| MoE | chat prefill -> code decode | vLLM + SXM table | 0.000 | 0.004 | 0.004 | +0.004 | 0.004 |
| MoE | prefill -> decode | vLLM + SXM table | 0.000 | 0.004 | 0.004 | +0.003 | 0.004 |
| MoE | code -> multilingual | vLLM + SXM table | 0.003 | 0.000 | 0.000 | -0.003 | 0.000 |
| Attention | ShareGPT -> SWE-agent | FlashInfer TC | 0.010 | 0.015 | 0.015 | +0.005 | 0.001 |
| Attention | SWE-agent -> ShareGPT | FlashInfer TC | 0.015 | 0.010 | 0.010 | -0.005 | 0.001 |

## What this says about the plan

1. **Graph SpMM is the only workload with drift.** Choices tuned on one graph
   family lose 15-27% on another, and 5.2x on skewed bipartite graphs. A
   K = 4 portfolio tuned on A only partly helps on B, so a portfolio has to be
   built from inputs that span the families.
2. **MoE and decode attention have neither drift nor headroom with today's
   kernels.** Both libraries already adapt per input (vLLM looks up configs
   by token count, FlashInfer plans split-KV per batch) and run near the
   bandwidth ceiling. The proxy cannot see drift that only an
   agent-specialised kernel would show, but there is little room left for
   one to use.
3. **SpMM headroom is real but narrower than the perfect-reuse ceiling
   suggests.** On MLIP-style atom graphs the best kernels are at about 70% of
   what a row-by-row gather can reach, and the obvious specialisation
   (cluster-pair blocks on tensor cores) loses at 5-6 A cutoffs. The larger
   gap is on big or skewed graphs (OGB, power-law, bipartite: 2.4x-3.1x to the
   no-reuse ceiling), which is the locality and load-balancing problem GeoT
   v1 already works on.
4. **Free win found on the way.** vLLM on H100 PCIe runs MoE with its default
   config because its tuned tables are keyed by exact device name; the SXM
   table recovers 15.5% on average (up to 1.52x on prefill).

## Caveats

- Clocks were not locked. SM clocks sat at the maximum during the runs, but
  paper numbers should be rerun with `nvidia-smi -lgc`, on an otherwise idle
  host.
- The ceilings are measured peaks, not spec values; the no-reuse SpMM ceiling
  assumes every gathered row is served at full L2 bandwidth, which random
  gathers from a working set larger than L2 cannot reach.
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
