# GeoT: Tensor Centric Library for Graph Neural Network via Efficient Segment Reduction on GPU

## v2 (in progress): input-adaptive kernel portfolios

GeoT v2 generalises GeoT's "pick the kernel config from the input" idea to irregular
operators beyond GNNs: graph SpMM / segment reduce, MoE grouped GEMM, and varlen decode
attention. Offline, a set of kernel variants is generated per input region and compressed
into a small portfolio; online, a dispatcher picks one from cheap metadata features. The
v1 kernels below stay as they are and serve as the GeoT baseline and variant seed.

| Path | What |
| --- | --- |
| `geot/harness/` | timing (L2 flush, warmup, per-rep CUDA events, median), FP32 correctness, gap / p90 / coverage |
| `geot/workloads/{spmm,moe_gemm,decode_attn}/` | reference, metadata features, known variants (library baselines + Triton families) |
| `geot/traces/` | graph generators + OGB, MoE routing hooks, continuous-batching KV-length simulator |
| `geot/portfolio/` | greedy set cover over variants |
| `experiments/e0_oracle.py` | E0: every baseline vs. the per-input oracle, best static variant, coverage curve |
| `experiments/e1_drift.py` | E1 proxy: tune on distribution A, measure the gap on B |
| `experiments/roofline.py` | each measurement as a fraction of the measured HBM / FLOP ceiling |
| `experiments/collect_moe_routing.py` | per-layer routing dumps of Qwen3.5-35B-A3B on code / math / chat / multilingual text |
| `experiments/run_all.sh` | reproduces everything in `experiments/RESULTS.md` |

```bash
python setup.py build_ext --inplace              # optional: GeoT CUDA baseline
python experiments/e0_oracle.py spmm --scale small --ogb ogbn-arxiv ogbn-products --crystals
python experiments/e0_oracle.py moe              # synthetic routing; --trace for real dumps
python experiments/e0_oracle.py attn --source sharegpt swe-agent
python experiments/e1_drift.py results/<run>/table.csv --pair 'ogb->crystal'
pytest test/v2 -q
```

Environment used for `experiments/RESULTS.md`: one H100 PCIe 80GB, torch 2.9 (CUDA 12.8),
Triton 3.5, vLLM 0.11.2, FlashInfer 0.5.2; `ogb` and `ase` for the graph sources;
transformers >= 5 only for collecting Qwen3.5 routing traces.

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
