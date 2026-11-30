# GeoT: Tensor Centric Library for Graph Neural Network via Efficient Segment Reduction on GPU

## v2 (research branch): where irregular kernels leave headroom, and who captures it

GeoT v2 measures, on real inputs and against measured hardware ceilings, how far
today's kernels for irregular operators are from a per-input oracle, whether the best
kernel moves with the input distribution, and whether new kernels (hand-written or
agent-generated) capture the gap. Three workloads: graph SpMM / segment reduce, MoE
expert FFN (grouped GEMM) and paged decode attention, plus a study of routed sparse
decode attention over long knowledge-graph contexts on a hybrid model (Qwen3.5). The v1
kernels below stay as they are and serve as a baseline.

Findings so far (one H100 PCIe; details, numbers and caveats in
[`experiments/RESULTS.md`](experiments/RESULTS.md) and
[`experiments/seg_routing/RESULTS.md`](experiments/seg_routing/RESULTS.md)):

- **MoE and decode attention** run at 71-99% of the bandwidth ceiling in the regimes that
  dominate serving, and their libraries already adapt per input; routing skew and
  request-length shifts do not move the best kernel.
- **Graph SpMM** is far from the ceiling and its best kernel changes with the graph. A
  degree-sorted row-block Triton kernel with an adaptive long-row split is 1.26x faster
  than the best of 36 earlier variants (per-input best, geomean over 64 inputs) and about
  1.7x faster than cuSPARSE and GeoT v1, reaching the L2-gather reference on atom graphs.
- **Agent-generated kernels** from a local 7B / 30B coder model (3 calls each) stay 2.4-3.1x
  behind the oracle and never beat the row blocks.
- **Routed decode attention**: on 3k-8k-token KG contexts, 16-token units at a 5% KV budget
  keep dense accuracy and are 1.15-10.7x faster per attention layer; on the hybrid model
  the whole decode step gains 1.0-1.9x, bounded by attention's share of the step.
  Semantic segments (triples, entities) are no better than fixed blocks of the same size.

| Path | What |
| --- | --- |
| `geot/harness/` | timing (L2 flush, warm-up, CUDA events or graph replay), FP32 correctness, gap / p90 / coverage, roofline ceilings, GPU exclusivity (NVML check + shared `flock`) |
| `geot/workloads/{spmm,moe_gemm,decode_attn}/` | reference, metadata features, variants: library baselines and Triton families (row split, segment PR / SR, block-sparse tensor-core, degree-sorted row blocks) |
| `geot/traces/` | OGB loaders, crystal / water / synthetic graphs, Morton ordering, MoE routing hooks, continuous-batching KV-length simulator |
| `geot/portfolio/` | greedy set cover over variants |
| `geot/routing/` | unit summaries, top-k routing and a gather decode-attention kernel |
| `experiments/e0_oracle.py`, `e1_drift.py`, `roofline.py`, `run_all.sh` | E0 oracle gaps, E1 drift proxy, ceilings; `run_all.sh` reproduces `experiments/RESULTS.md` |
| `experiments/eval_agent_spmm.py`, `experiments/agent_kernels/` | frozen agent kernels timed against the full SpMM panel |
| `experiments/seg_routing/` | routing-unit study: attention-mass recall, routed-decode accuracy, per-layer and whole-step timing |
| `experiments/collect_moe_routing.py` | per-layer routing dumps of Qwen3.5-35B-A3B on code / math / chat / multilingual text |

```bash
python setup.py build_ext --inplace              # optional: GeoT CUDA baseline
bash experiments/run_all.sh                      # E0 / E1 / roofline for all three workloads
python experiments/eval_agent_spmm.py --kernel ddot_7b=experiments/agent_kernels/ddot_qwen25coder7b.py --out results/agent_spmm
python experiments/seg_routing/bench_routed_decode.py --out results/seg_routing/bench
pytest test/v2 -q
```

Environment used for the results: one H100 PCIe 80GB, torch 2.9 (CUDA 12.8), Triton 3.5,
vLLM 0.11.2, FlashInfer 0.5.2, PyG torch_sparse 0.6.18; `ogb` and `ase` for the graph
sources; transformers >= 5 for Qwen3.5 (routing traces and the routing study).

In conda environments FlashInfer's JIT ops need the system `libstdc++`; the experiment
scripts and `test/v2/conftest.py` preload it.

### Transfer study and manuscript

The [working paper](paper/main.pdf) reports measured source-to-target transfer, portfolio coverage on held-out graph groups, and host dispatch costs. The compressed timing rows, input manifests and routing summaries in [paper/evidence](paper/evidence) regenerate the quantitative results. The graph fits use disjoint destination blocks of OGB-products. The molecular and relational targets use revised MD17 trajectories and RelBench rel-f1.

From the repository root, regenerate the tables and figures from the recorded H100 measurements, then build the manuscript.

```bash
python paper/pilot_tables.py
python paper/graph_results.py
python paper/routing_figure.py
python paper/paired_effects.py
python paper/check_evidence.py
(cd paper && pdflatex -halt-on-error main.tex && bibtex main && pdflatex -halt-on-error main.tex && pdflatex -halt-on-error main.tex)
```

To rerun the graph study, place the official ogbn-products raw files under `data/ogb/ogbn_products/raw`. The preparation command fetches the pinned molecular and relational files. GPU runs use the available candidates installed in the environment. The released run used PyTorch 2.9.0+cu128, Triton 3.5.0 and the GeoT CUDA extension on an H100 PCIe.

```bash
python experiments/prepare_graph_shift.py
python experiments/prepare_degree_control.py --out data/traces/degree_control_v1
python experiments/bench_graph_shift.py --out results/graph_shift_48
python experiments/bench_graph_shift.py --manifest data/traces/degree_control_v1/manifest.json --out results/degree_control_48
python experiments/analyze_graph_shift.py results/graph_shift_48/table.csv --out results/graph_shift_48/analysis
python experiments/time_graph_dispatch.py --analysis results/graph_shift_48/analysis --table results/graph_shift_48/table.csv --out results/graph_shift_48/host
python experiments/routing_controls.py data/traces/qwen35*.npz --out results/routing_stats
python experiments/bench_routing_controls.py data/traces/qwen35*.npz --out results/routing_controls
```

The row-boundary intervention preserves the CSR column stream and all tensor draws within each held-out OGB block. Its recorded rows are in `paper/evidence/degree_control_48.csv.gz`. The full-FFN routing and decode inputs for the source-trained experiments are available as compact archives of expert assignments and context lengths in the same directory.

The 36 graph topologies and their hashes are bundled in `paper/evidence/graph_inputs.zip`. Extract the archive into `data/traces/graph_shift` to replay the graph panel without downloading the upstream datasets. The two serving archives contain only context lengths, group membership and expert IDs. The [serving protocol](experiments/agents/serving_gate.md) defines the source and target contrasts. `paper/evidence/timing_runtime.tar.gz` contains the exact Python modules and the compiled H100 extension used for the prospective timing runs. Each file digest is recorded in `runtime_manifest.json`.

The kernel-generation experiment exports a separate source-fit task for ddot. Its standalone bundle contains six OGB training graphs, randomized tensor inputs, a trusted reference, and all five feature widths.

```bash
python experiments/agents/export_spmm.py --out results/ddot_source/tasks
```

The source search used ddot revision `db42e1734e9bbefc7c585c7d79d5e6c9b38f014b`, Meta PyTorch KernelAgent revision `e0647170da36ef9b059ac0bd3d60103aa4ed378b`, and the Qwen2.5-Coder-7B-Instruct snapshot `c03e6d358207e414f1eca0bb1891e29f1db0e242`. The [source protocol](experiments/agents/spmm_gate.md) specifies the budget and fallback rules. The exact generated sources, source evaluator results, prompts, completions, and consumed tokens are in [the frozen source bundle](paper/evidence/frozen_spmm_v1). Replaying that bundle requires the GPU measurement environment and the graph fixtures. Regenerating the search also requires the two agent repositories and model snapshot.

```bash
mkdir -p results
python experiments/agents/measure_transfer.py --frozen paper/evidence/frozen_spmm_v1/frozen.json --lock results/gpu.lock --out results/replay_spmm
python experiments/agents/analyze_transfer.py results/replay_spmm/table.csv.gz --frozen paper/evidence/frozen_spmm_v1/frozen.json --protocol results/replay_spmm/protocol.json --out results/replay_spmm/analysis
```

The graph and serving timing utilities require CUDA, Triton, PyTorch and NVML. The manuscript's graph results use all 48 SpMM candidates (`graph_shift_48.csv.gz`, `degree_control_48.csv.gz`, protocols in `graph_protocol_48.json` and `degree_protocol_48.json`). An earlier session timed the 28 candidates without the row-block, block-sparse and PyG kernels under the same protocol, with the original GeoT extension and the versions in `paper/evidence/graph_protocol.json`; its tables (`graph_shift.csv.gz`, `degree_control.csv.gz`) are kept, and `paper/check_evidence.py` verifies both. PyG's paths used the matching PyTorch 2.9 / CUDA 12.8 `torch_scatter` wheel. Host dispatch timings for the 48-candidate tree from three repeated runs are in `dispatch_cost_48.csv.gz`. Clock ranges describe NVML samples during runs on the shared H100 PCIe. Operator measurements exclude layout preparation unless the variant performs it on every invocation.

## v1

### TODO
* general reduction type
* autograd
* CPU version
* PR into torch_scatter

## Motivation
We have identified that although the scatter and segment operations are cornerstone in the construction of geometric deep learning systems, current deep learning frameworks have not optimized it effectively. What's more, current framework solution does not support fusion for segment reduction. In torch.compile, the scatter and message will be fused into a fully-atomic SpMM, which largely affects the performance. (See benchmark detail [here](https://github.com/fishmingyu/inductor_test_gather_scatter))

## Our Proposed API

To address these challenges, we propose new operators and paradigms as shown in the following sections:

``` python
dst = index_scatter(dim, index, src, reduce, sorted=True) → Tensor
```

Contrary to the conventional [scatter_reduce](https://pytorch.org/docs/stable/generated/torch.Tensor.scatter_reduce_.html#torch.Tensor.scatter_reduce_) operation which allows for flexibility in the dimensionality of dst and src, our approach necessitates that both dst and src tensors share an identical number of dimensions. This constraint aligns our method more closely with the [index_reduce](https://pytorch.org/docs/stable/generated/torch.Tensor.index_reduce_.html#torch.Tensor.index_reduce_) operation. 

E.g. For a 3-D tensor with `reduce="sum"`, the output is calculated as follows:

```
dst[index[i]][j][k] += src[i][j][k]  # if dim == 0
dst[i][index[j]][k] += src[i][j][k]  # if dim == 1
dst[i][j][index[k]] += src[i][j][k]  # if dim == 2
```

Additionally, we have integrated a `sorted` flag to optimize the index_scatter_reduce kernel's performance. A sorted index enhances processing locality and minimizes atomic operations, thereby substantially improving the parallel processing efficiency for both CPUs and GPUs. This is formulated as implicit segment reduction (or [segment coo](https://pytorch-scatter.readthedocs.io/en/latest/functions/segment_coo.html#torch_scatter.segment_coo)).

### Fusion ability

In Graph Neural Networks (GNNs), fusing the message and aggregation steps is a prevalent strategy. PyTorch Geometric ([PyG](https://github.com/pyg-team/pytorch_geometric)) utilizes the [torch_sparse](https://github.com/rusty1s/pytorch_sparse) library, which offers optimized Sparse Matrix-Matrix Multiplication (SpMM) to facilitate this process. Beyond traditional sparse format utilization, we have developed a method for efficient SpMM built upon segment reduction. Within GeoT, SpMM can be effortlessly executed using the gather_scatter function, where it's ensured that the adjacency matrix is sorted by column.


``` python
# consider adj as edge_index
# no weight
dst = gather_scatter(edge_index[0], edge_index[1], src, reduce) → Tensor
# with weight
dst = gather_weight_scatter(edge_index[0], edge_index[1], weight, src, reduce) → Tensor
```

This format-agnostic approach ensures compatibility with mainstream frameworks and compilers by achieving segmentation implicitly, without requiring explicit sparse format specification. We plan to integrate this feature into the [Triton](https://triton-lang.org/main/index.html) language in the future.

## Run GeoT
Setup 
```bash
python setup.py build install
```
Run benchmark
```bash
cd benchmark
python bench_index_scatter.py
python bench_spmm.py
```

For more detail, please check our paper. If you find this repo useful, please cite the following bib

``` bibtex
@article{yu2024geot,
  title={GeoT: Tensor Centric Library for Graph Neural Network via Efficient Segment Reduction on GPU},
  author={Yu, Zhongming and Zhang, Genghan and Huang, Hanxian and Chen, Xin and Zhao, Jishen},
  journal={arXiv preprint arXiv:2404.03019},
  year={2024}
}
```
