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
| GPU exclusivity | before and after every measurement NVML is asked for other processes on the GPU; the runner waits for them to leave and retries, and E0 holds an exclusive `flock` on `results/gpu.lock` for the whole run. None of the 5,593 measurements below overlapped another GPU process. An earlier run that overlapped another benchmark was discarded |
| CPU load | the SpMM run shared the 64-core host with CPU-bound agent jobs (load average 27-30). Kernels that do not synchronise with the host reproduce within 1% across runs; GeoT's v1 CUDA ops call `.item()` and allocate their output on every call, so their times include host latency and moved by up to 1.6x between runs on small bipartite inputs |
| Software | torch 2.9.0+cu128, Triton 3.5, vLLM 0.11.2, FlashInfer 0.5.2, PyG torch_sparse 0.6.18, GeoT v1 CUDA extension rebuilt for sm_90 |
| Timing | L2 flushed before every repetition, warmup, per-repetition CUDA events, median of up to 30 repetitions. MoE and decode attention are timed as CUDA-graph replays (all 2,112 entries captured); SpMM is timed eagerly |
| Correctness | every variant on every input is checked against an FP32 / FP64 reference before it is timed (graph replays too). All 5,593 timed entries passed |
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
| Graph SpMM | 48 | Triton degree-sorted row blocks, `tr_rowblock_w4k_r16_k8_f32` (cuSPARSE: 0.787) | 0.049 | 1.15 | 9 | 4 |
| MoE expert FFN | 7 | vLLM fused_moe + H100-SXM tuned table | 0.002 | 1.01 | 5 | 1 |
| Decode attention | 8 | FlashInfer, tensor-core decode | 0.012 | 1.04 | 4 | 2 |

**Graph SpMM.** No library is close to the oracle. Gaps on the 64 inputs in
native node order:

| Graph family | Inputs | cuSPARSE CSR | PyG torch_sparse | GeoT CUDA COO | GeoT CUDA CSR | Row blocks (`r16_k8_f32`) | Best single variant on this family (gap) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OGB (arxiv, products) | 8 | 0.445 | 2.95 | 0.314 | 0.361 | 0.026 | row blocks (0.026) |
| Synthetic power-law | 16 | 0.284 | 4.94 | 0.288 | 0.340 | 0.066 | row blocks (0.066) |
| Skewed bipartite | 8 | 0.899 | 18.1 | 0.657 | 0.391 | 0.134 | row blocks (0.134) |
| Crystal supercells | 16 | 0.981 | 2.36 | 1.064 | 1.138 | 0.074 | row blocks in 4096-row windows (0.005) |
| Radius / water | 16 | 0.962 | 1.95 | 1.042 | 1.219 | 0.008 | row blocks (0.008) |

PyG's default path (`torch_sparse`: one warp per row, no load balancing) is
2-19x slower than the oracle, worse the more skewed the degrees.

**A load-balanced row-block kernel captures most of the headroom.**
`tr_rowblock_*` visits rows in order of decreasing degree (globally, or
within 4096-row windows to keep the original locality), so the R rows of one
program have similar lengths and a 2D [R, BK] tile of nonzeros is mostly
full; it gathers BK rows of X per row per step with no atomics. Rows longer
than max(128, 4 x mean degree) nonzeros are split into chunks of half that
size, added atomically by a second kernel, so near-regular graphs are never
split while the long tail of skewed graphs is spread over many programs
instead of a few straggling row blocks (a fixed 512-nonzero threshold left
up to 2.8x on the table for power-law and bipartite graphs). The visiting
order is a schedule only; results land in the original rows. Against the
best of the other 36 variants on the same input:

| Graph family | Speedup of the new oracle, median (range) | Inputs where row blocks win | Oracle vs. L2-gather reference, before -> after |
| --- | --- | --- | --- |
| Crystal supercells | 1.45x (1.31-1.78x) | 16 / 16 | 0.72 -> 1.02 |
| Radius / water | 1.34x (1.23-1.60x) | 16 / 16 | 0.68 -> 0.90 |
| OGB | 1.11x (1.01-1.46x) | 8 / 8 | 0.32 -> 0.37 |
| Synthetic power-law | 1.05x (up to 1.53x) | 11 / 16 | 0.42 -> 0.50 |
| Skewed bipartite | 1.00x (up to 1.63x) | 2 / 8 | 0.41 -> 0.44 |

Over the 64 native-order inputs the geomean speedup is 1.26x, and against
cuSPARSE / GeoT CUDA the new oracle is about 1.7x faster (their gaps 0.70
and 0.68). One configuration (R = 16, BK = 8, BF = 32) is within 5.6% of the
oracle on those inputs (p90 1.18; the windowed variant is within 4.9% over
all 96) and is the best single variant at F = 32 / 64 / 128 (gaps 0.04 /
0.04 / 0.07). Row blocks beat cuSPARSE by 1.29-2.29x on ogbn-arxiv and
1.16-1.97x on ogbn-products. They still lose on power-law and dense
bipartite graphs at F >= 128 (1.13-1.21x behind cuSPARSE) and on the
mean-degree-4 bipartite graph (up to 1.44x behind the nnz-split segment
kernels), so 95% coverage needs K = 4 variants. The schedule costs 1.5-3.5
ms to build (sorting rows by degree and listing chunks, several host round
trips): 13-23 SpMM calls on the 32k-170k-row graphs, 0.19 calls on
ogbn-products. It is built once per graph and amortised over GNN layers and
epochs, or over the steps between neighbour-list rebuilds in MD.

**A structure-specialised kernel that did not pay off.** Atom graphs look
like a fit for the cluster-pair idea of MD codes: renumber atoms along a
space-filling curve and treat the adjacency as 16 x 16 (or 32 x 32) dense
blocks, each multiplied on tensor cores (`tr_bsr*`, TF32x3 for fp32
accuracy), so that a loaded slice of X serves 16 output rows. At 5-6 A
cutoffs the blocks are too sparse for this: 6-10% of the entries of a
nonzero 16 x 16 block are edges, so a loaded row of X is reused by only 1-1.6
output rows. Where the BSR variants ran (48 inputs with block fill
>= 5%), their best was 1.06x-2.22x slower than the best of the other
variants available before row blocks were added
and they never won an input; against the final oracle (with row blocks)
they are 1.52x-3.36x slower (median 2.12x). Renumbering itself changes the
oracle by -2% to +16% (median 1.00x on crystals, which are already in
lattice order, 1.08x on random-position radius graphs, 1.12x on water).
Small molecules are different: in the rMD17 batches of the transfer panel
below (32 frames of 9-24-atom molecules as disconnected components) the
16 x 16 block fill is 18-41%, and `tr_bsr16` is the oracle on 31 of 80
inputs.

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
**perfect reuse** charges only the DRAM traffic with X read once; the
**L2-gather reference** also charges every gathered row of X (nnz x F x 4
bytes) to L2 bandwidth, i.e. a kernel with no reuse in L1 or shared memory.
It is not a hard bound: a kernel whose consecutive rows share neighbours can
serve repeats from L1 and beat it.
Medians per group, for the per-input oracle and the main libraries:

| Workload, regime | Oracle vs. perfect-reuse ceiling | Oracle vs. L2-gather reference | Libraries (perfect-reuse ceiling) |
| --- | --- | --- | --- |
| SpMM, crystals (X fits in L2) | 0.31 | 1.02 | cuSPARSE 0.16, GeoT 0.15, PyG 0.09 |
| SpMM, radius / water (X fits in L2) | 0.27 | 0.95 | cuSPARSE 0.13, GeoT 0.14, PyG 0.09 |
| SpMM, synthetic power-law | 0.28 | 0.50 | cuSPARSE 0.18, GeoT 0.22, PyG 0.04 |
| SpMM, skewed bipartite | 0.29 | 0.44 | cuSPARSE 0.17, GeoT 0.17, PyG 0.02 |
| SpMM, OGB | 0.21 | 0.37 | cuSPARSE 0.11, GeoT 0.15, PyG 0.04 |
| MoE decode, T = 1 / 8 | 0.45 / 0.83 | | vLLM default 0.42 / 0.80 |
| MoE decode, T = 32-256 | 0.94-0.96 | | vLLM default 0.94-0.96 |
| MoE prefill, 1k / 4k / 8k tokens | 0.91 / 0.78 / 0.65 | | vLLM default 0.66 / 0.58 / 0.43 |
| Attention, batch >= 64 | 0.71-0.99 | | FlashInfer TC 0.71-0.99 |
| Attention, batch 1-16 | 0.09-0.88 (18-214 us per call) | | FlashInfer TC 0.09-0.88 |

With the row-block kernel the atom graphs reach 0.95-1.02 of the L2-gather
reference; on crystals the windowed order keeps the lattice locality, so
repeated rows of X come from L1 and the kernel slightly beats the
reference. Going much further needs reuse in shared memory, which the block
fill above shows is scarce at MLIP cutoffs. On power-law, bipartite and OGB
graphs the oracle still reaches only 0.37-0.50 of the reference (2-2.7x
left): ogbn-products' X does not fit in L2, and very low-degree rows waste
most of a row-block tile. MoE decode at T >= 32 and attention at batch >= 64
run within 5-30% of the bandwidth ceiling; what is left there (MoE prefill
GEMM efficiency, fixed per-call cost at tiny batches) does not depend on the
input distribution.

## E1 proxy: tune on A, measure on B

The real E1 lets a kernel agent optimise on distribution A. Here the "agent"
is a perfect autotuner over the known variants: it picks the single best
variant (or a K = 4 greedy-cover portfolio) on A and is evaluated on B.
Drift = gap on B - gap on A. The plan's gate is drift > 0.15 on at least two
workloads. SpMM targets include the Morton-renumbered atom graphs. Before
the row-block kernel was added, the same SpMM pairs drifted by 0.15-0.27 (and
4.2 on bipartite targets), because each family's best library differed.

| Workload | A -> B | Single best on A | Gap A | Gap B | Gap B if tuned on B | Drift | K=4 portfolio from A: gap on B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SpMM | ogbn-products -> crystal / radius | Triton row-split | 0.035 | 0.636 | 0.013 | +0.601 | 0.309 |
| SpMM | ogbn-products -> bipartite | Triton row-split | 0.035 | 4.781 | 0.134 | +4.746 | 1.096 |
| SpMM | OGB -> crystal | row blocks, R = 16, BK = 8 | 0.026 | 0.073 | 0.005 | +0.047 | 0.073 |
| SpMM | crystal -> OGB | row blocks, windowed, R = 16, BK = 8 | 0.005 | 0.026 | 0.026 | +0.021 | 0.026 |
| SpMM | power-law -> crystal / radius | row blocks, R = 16, BK = 8 | 0.066 | 0.048 | 0.013 | -0.017 | 0.048 |
| MoE | chat prefill -> code decode | vLLM + SXM table | 0.000 | 0.004 | 0.004 | +0.004 | 0.004 |
| MoE | prefill -> decode | vLLM + SXM table | 0.000 | 0.004 | 0.004 | +0.003 | 0.004 |
| MoE | code -> multilingual | vLLM + SXM table | 0.003 | 0.000 | 0.000 | -0.003 | 0.000 |
| Attention | ShareGPT -> SWE-agent | FlashInfer TC | 0.010 | 0.015 | 0.015 | +0.005 | 0.001 |
| Attention | SWE-agent -> ShareGPT | FlashInfer TC | 0.015 | 0.010 | 0.010 | -0.005 | 0.001 |

## Agent-generated kernels

The plan's core claim is that a kernel agent can produce such variants.
`experiments/eval_agent_spmm.py` times the kernels frozen by an earlier
agent search (`experiments/agent_kernels/`: ddot with a local
Qwen2.5-Coder-7B and with Qwen3-Coder-30B-A3B, 3 generation calls each, fit
on six ogbn-products blocks; KernelAgent with the 7B model accepted nothing)
in the same run as all 48 built-in variants on the 64 native-order inputs.
All 192 agent measurements were correct; none shared the GPU. Gap to the
oracle over the built-in variants:

| Kernel | Overall (p90) | OGB | Power-law | Bipartite | Crystal | Radius / water |
| --- | --- | --- | --- | --- | --- | --- |
| agent seed (row split) | 2.02 (8.37) | 1.27 | 2.56 | 16.1 | 0.99 | 0.90 |
| ddot + Qwen2.5-Coder-7B | 1.42 (6.06) | 0.95 | 1.84 | 11.7 | 0.62 | 0.49 |
| ddot + Qwen3-Coder-30B-A3B | 2.15 (4.96) | 1.32 | 2.33 | 4.99 | 2.18 | 1.48 |
| cuSPARSE / GeoT CUDA COO | 0.69 / 0.68 | 0.45 / 0.32 | 0.29 / 0.28 | 0.90 / 0.66 | 0.98 / 1.05 | 0.96 / 1.03 |
| row blocks (best config per input) | 0.02 | 0.00 | 0.04 | 0.12 | 0.00 | 0.00 |

The 7B search changed one constant (32 instead of 16 nonzeros per step):
1.25x faster than its seed overall, faster than the libraries on atom
graphs, but 2.4x behind the oracle and never faster than the row-block
kernel on any input. The 30B search rewrote the schedule and came out slower
than the seed. Both inherit the row-split weakness on skewed graphs
(bipartite gaps of 5-12), i.e. tuning on ogbn-products blocks does not
transfer. At this model size and call budget the agents did not find the
load-balancing schedule that captures the SpMM headroom.

## Transfer from small OGB blocks

The transfer study on branch `codex-transfer-study` fits a static policy on
six ogbn-products row blocks (512-8,192 destination rows) and measures its
gap to the per-input oracle on six source-test blocks, molecular (rMD17)
batches and relational (RelBench rel-f1) foreign-key graphs: 36 graphs x 5
widths = 180 inputs. Its first session used 28 candidates, which predate the
row-block, tensor-core BSR and PyG variants. `recheck_graph_shift.py`
re-timed the panel once with all 48 variants, then the full protocol
(`bench_graph_shift.py`: three shuffled rounds, fresh tensors per round,
correctness every round) was rerun with all 48 (25,920 entries, none
sharing the GPU):

| Candidates | Run | Fit-selected policy | Source-test gap | Molecular gap | Relational gap |
| --- | --- | --- | --- | --- | --- |
| 28 | earlier session, 3 rounds | `tr_seg_pr_c32_f32` | 0.124 | 0.810 | 0.169 |
| 28 | recheck, 1 round | `tr_seg_pr_c32_f32` | 0.123 | 0.820 | 0.165 |
| 48 | recheck, 1 round | `tr_seg_pr_c32_f32` | 0.139 | 1.354 | 0.165 |
| 48 | full protocol, 3 rounds | `tr_seg_pr_c32_f32` | 0.140 | 1.358 | 0.171 |

The fit picks the same nnz-split segment kernel in every run. The added
candidates mainly make the molecular oracle faster: there it is a
tensor-core BSR kernel on 31 of 80 inputs and a row-block kernel on another
31 (BSR wins no OGB or relational input), so the transferred choice is 2.36x
behind the oracle. In the row-length control (same blocks, column stream and
tensors; row lengths permuted or equalized) the fixed kernel's gap goes from
14.0% (observed) and 13.3% (permuted) to 41.9% (balanced) while its own
latency changes by 0.1%. The near-universal row-block result above holds
for whole graphs; on small row blocks and small molecules the best schedule
changes, so the selection problem remains. The paper draft on that branch
reports the 48-candidate run.

## What this says about the plan

1. **For SpMM on whole graphs, one good load-balanced kernel removes most
   of the drift.** With only libraries and simple kernels, choices tuned on
   one graph family lost 15-27% on another (5.2x on bipartite). With row
   blocks a single configuration is within 5-6% of the oracle on whole
   graphs and drift between families drops to 2-5%. This does not hold for
   small row blocks: a policy fit on 512-8,192-row ogbn-products blocks picks
   an nnz-split kernel and loses 2.36x on molecular batches (see the
   transfer section above). What is left comes from the one graph that does
   not fit in L2: the best kernel for ogbn-products alone (a plain row
   split) loses 60% on atom graphs and 4.7x on bipartite graphs. A small
   portfolio (K = 4) covers 95% of inputs.
2. **The agents tried so far do not find the headroom.** Local 7B / 30B
   coder models with three calls produced row-split kernels 2.4-3.1x behind
   the oracle and never beat the row blocks; whether stronger agents or
   larger budgets do is the open question for the agent part of the plan.
3. **MoE and decode attention have neither drift nor headroom with today's
   kernels.** Both libraries already adapt per input (vLLM looks up configs
   by token count, FlashInfer plans split-KV per batch) and run near the
   bandwidth ceiling. The proxy cannot see drift that only an
   agent-specialised kernel would show, but there is little room left for
   one to use.
4. **The SpMM headroom was real and was mostly load balance.** A kernel that
   schedules rows by degree and splits the long tail adaptively is 1.26x
   faster than the best of 36 earlier variants (1.34-1.45x on atom graphs,
   which now sit at the L2-gather reference) and about 1.7x faster than
   cuSPARSE and GeoT's CUDA kernels. The remaining 2-2.7x on OGB, power-law
   and bipartite graphs is locality (X larger than L2) and very short rows.
   The cluster-pair tensor-core kernel does not help at 5-6 A cutoffs.
5. **Free win found on the way.** vLLM on H100 PCIe runs MoE with its default
   config because its tuned tables are keyed by exact device name; the SXM
   table recovers 15.5% on average (up to 1.52x on prefill).

## Caveats

- Clocks were not locked. SM clocks sat at the maximum during the runs, but
  paper numbers should be rerun with `nvidia-smi -lgc`, on an otherwise idle
  host.
- The ceilings are measured peaks, not spec values. The SpMM L2-gather
  reference assumes every gathered row is served at full L2 bandwidth,
  which random gathers from a working set larger than L2 cannot reach, and
  kernels with L1 reuse can beat it.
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
