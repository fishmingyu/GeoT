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
