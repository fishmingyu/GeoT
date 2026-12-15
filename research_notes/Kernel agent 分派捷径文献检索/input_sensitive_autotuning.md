# Input-sensitive autotuning and algorithm/format selection for sparse and irregular GPU kernels (generalization to unseen inputs; online timing-based selection)

Verification legend: **[V]** = details confirmed this session from the cited page (abstract/HTML/proceedings page). **[U]** = from the researcher's prior knowledge of the paper; URL given, but specific claims were NOT re-checked this session. The report writer should treat [U] claims as needing a quick check before quoting numbers.

Mapping to the paper's four claims: (a) selector overfitting to training inputs / confounded features; (b) runtime timing-based selection and its amortization; (c) portfolio-loss vs selection-loss decomposition; (d) evaluation on held-out matrix families.

---

## Q1. Classic runtime / input-sensitive tuning and ML format selection for sparse kernels

### Takeaway
Input-adaptive sparse tuning is a 20-year-old area (OSKI, SMAT, clSpMV, Nitro, WISE, Seer, AlphaSparse). Runtime timing/amortization (b) is well established: OSKI and MKL inspector-executor take an "expected number of calls" hint, an online SpMV autotuner reports break-even near 100 iterations, and Seer models feature-collection cost. ML selectors are almost always evaluated on random splits of SuiteSparse with "speedup over best single format / % of oracle" metrics. None of the sparse works found isolates selector overfitting to a confounded feature (a) or holds out whole matrix families (d). Ding et al. (PLDI 2015) comes closest to (a): it shows that features not aligned with performance yield selectors worse than a single static configuration.

### Cited Findings

**OSKI: Optimized Sparse Kernel Interface.** R. Vuduc, J. Demmel, K. Yelick. J. Physics: Conf. Series 16 (SciDAC 2005). [U] https://bebop.cs.berkeley.edu/oski/ ; https://iopscience.iop.org/article/10.1088/1742-6596/16/1/071
- Summary [U]: Runtime SpMV tuning. Register-block sizes are benchmarked offline once per machine on a dense matrix stored sparse. At runtime OSKI estimates the fill ratio of the user's matrix by sampling and combines it with the offline profile in a heuristic model to pick a block size. The user passes workload hints (e.g., the expected number of SpMV calls via `oski_SetHintMatMult`), and OSKI tunes only if that count justifies the tuning cost. The paper reports tuning cost as a small multiple of SpMV time (tens of SpMVs; exact figure unverified).
- Overlap/difference: Pre-empts the *principle* of (b): pay a one-time per-matrix tuning cost only when the expected call count amortizes it. Differences: OSKI picks block sizes from a model and does not time a shortlist of whole programs; it targets CPUs; it says nothing about held-out families (d) or confounded features (a). Our break-even numbers (~20 / ~100 calls) should be framed as a re-measurement of OSKI-style amortization for a GPU SpMM portfolio.

**ATLAS: Automated Empirical Optimization of Software.** R. C. Whaley, A. Petitet, J. Dongarra. Parallel Computing 27(1-2), 2001 (orig. SC98). [U] https://doi.org/10.1016/S0167-8191(00)00087-9
- Summary [U]: Install-time empirical search over dense BLAS kernel parameters, done once per machine. It is not input-sensitive: the tuned kernel is reused for all inputs.
- Overlap: Only background for "empirical timing beats models." No overlap with (a)/(c)/(d).

**SMAT: an input adaptive auto-tuner for sparse matrix-vector multiplication.** J. Li, G. Tan, M. Chen, N. Sun. PLDI 2013. [U] https://doi.org/10.1145/2491956.2462181
- Summary [U]: Offline data mining (C5.0 decision rules) on structural features of SuiteSparse matrices picks a format among CSR/COO/DIA/ELL. At runtime it extracts features and applies the rules. As recalled, when rule confidence is low it falls back to executing candidate kernels and timing them.
- Overlap: A *hybrid model-then-time* design, close to our timed shortlist (b). This should be verified and cited as prior art for "time a few candidates when the predictor is unsure." No family hold-out (d). The paper does not discuss confounded features.

**clSpMV: A cross-platform OpenCL SpMV framework on GPUs.** B.-Y. Su, K. Keutzer. ICS 2012. [U] https://doi.org/10.1145/2304576.2304624
- Summary [U]: Introduces the "Cocktail" format, which partitions a matrix into submatrices in different formats. Offline benchmarking per platform plus online analysis of the matrix choose the partitioning and formats.
- Overlap: A runtime model fed by offline per-platform benchmarks. Relevant to (b) only loosely, since it does not time candidates on the actual matrix.

**Nitro: A Framework for Adaptive Code Variant Tuning.** S. Muralidharan, M. Shantharam, M. Hall, M. Garland, B. Catanzaro. IPDPS 2014. [V] https://collections.lib.utah.edu/details?id=1344529 ; code https://github.com/srvm/nitro
- Summary [V]: A programmer-directed library interface. Developers register code variants and input features; Nitro trains an ML classifier (per Seer's description, an RBF-kernel model) to pick a variant for new inputs, and adds heuristics to cut training cost. Muralidharan's 2016 dissertation reports that input-adaptive selection reaches >93% of exhaustive-search variant performance across five GPU applications [V, dissertation PDF: https://collections.lib.utah.edu/dl_files/38/cb/38cbf1fc0d198131cc45f3fbe7be31bd5029dc00.pdf]. Seer states that Nitro does not account for feature-collection cost at runtime [V, https://arxiv.org/html/2403.17017v1].
- Overlap: The closest analog to our "3-NN selector fitted on development timings": a learned variant selector over a fixed portfolio. Difference: as far as found, no family-held-out evaluation and no analysis of spurious features. Nitro's "% of exhaustive" metric is the same as our "fraction of per-input oracle."

**Automatic selection of sparse matrix representation on GPUs.** N. Sedaghati, T. Mu, L.-N. Pouchet, S. Parthasarathy, P. Sadayappan. ICS 2015. [U] https://doi.org/10.1145/2751205.2751244
- Summary [U]: Decision-tree classifiers on structural features select among cuSPARSE/CUSP formats for SpMV across a large SuiteSparse set, evaluated by accuracy and slowdown vs. best format.
- Overlap: The classic "ML format selector" baseline. Random-split style evaluation (unverified), so no (d).

**Bridging the gap between deep learning and sparse matrix format selection.** Y. Zhao, J. Li, C. Liao, X. Shen. PPoPP 2018. [U] https://doi.org/10.1145/3178487.3178495 (ResearchGate listing seen this session: https://www.researchgate.net/publication/322965769_Bridging_the_gap_between_deep_learning_and_sparse_matrix_format_selection)
- Summary [U]: Represents a sparse matrix as a fixed-size image or density histogram and trains a CNN, with a "late-merging" architecture, to pick the SpMV format. Uses transfer learning to move the model across hardware platforms.
- Overlap: Addresses *cross-platform* transfer, not cross-family transfer. Learned features could absorb dataset-specific confounds, but the paper is not known to test that.

**WISE: Predicting the Performance of Sparse Matrix Vector Multiplication with Machine Learning.** S. Yesil, A. Heidarshenas, A. Morrison, J. Torrellas. PPoPP 2023. [V] https://ppopp23.sigplan.org/details/PPoPP-2023-papers/25/WISE-Predicting-the-Performance-of-Sparse-Matrix-Vector-Multiplication-with-Machine- ; PDF https://par.nsf.gov/servlets/purl/10410081
- Summary [V]: Argues that no single SpMV method wins across matrices. Uses features summarizing size, skew and locality, and predicts each method's *speedup over a baseline* rather than a class label, then picks the argmax. Reports a 2.4x average speedup over Intel MKL on ~1,500 matrices on a 24-core CPU. Seer notes that WISE does not charge feature-collection cost [V, Seer HTML].
- Overlap: A regression-then-argmax selector, analogous to our 3-NN on timings. The evaluation is on SuiteSparse with no held-out-family claim found [U]. Not GPU.

**Seer: Predictive Runtime Kernel Selection for Irregular Problems.** R. Swann, M. Osama, K. Sangaiah, J. Mahmud (AMD Research). CGO 2024. [V] https://arxiv.org/abs/2403.17017 ; https://2024.cgo.org/details/cgo-2024-main-conference/37/Seer-Predictive-Runtime-Kernel-Selection-for-Irregular-Problems
- Summary [V]: Trains decision trees for GPU SpMV kernel selection on "known" features (rows, cols, nnz; free) and "gathered" features (row-density stats; need GPU kernels). A third tree, on known features, decides whether paying for feature gathering is worthwhile. Test accuracies are 77% (known), 83% (gathered) and 95% (selector). The paper reports ~2x over the best single kernel and a 6.5x geomean over all individual kernels across SuiteSparse, and in multi-iteration mode predicts when preprocessing (e.g., adaptive-CSR binning) amortizes. It uses an "80-20 train-test" split without saying whether the split is random or grouped. It reports "close to Oracle" with no exact percentage.
- Overlap: Strongest prior art for the *cost-aware* side of (b): it explicitly trades selection overhead against kernel time and models preprocessing amortization over iterations. Differences: it predicts and does not time; it is SpMV only; it does not hold out families (d) or discuss confounds (a). Our finding that a learned selector fails on new families while timing does not is complementary, not pre-empted.

**AlphaSparse: Generating High Performance SpMV Codes Directly from Sparse Matrices.** Z. Du, J. Li, Y. Wang, X. Li, G. Tan, N. Sun. SC 2022. [V] https://arxiv.org/abs/2212.10432 ; https://sc22.supercomputing.org/proceedings/tech_paper/tech_paper_pages/pap145.html
- Summary [V]: Searches an "Operator Graph" design space (Designer, Format & Kernel Generator, Search Engine) to synthesize a new format and kernel *per input matrix*. On 843 SuiteSparse matrices it reports ~3.2x average over five hand-designed formats and ~1.5x average over the prior auto-tuner. Search cost per matrix is large (the exact figure was not checked here).
- Overlap: The extreme end of per-input search. Its search cost makes amortization (b) central but, as far as checked, not quantified as a break-even point. Relevant to the portfolio-loss term (c): a per-input generator has near-zero portfolio loss and huge search cost.

**Revisiting Online Autotuning for Sparse-Matrix Vector Multiplication Kernels on Next-Generation Architectures.** S. Garcia De Gonzalo, S. D. Hammond, C. R. Trott, W.-m. Hwu (author list [U]). HPCC 2017. [V for content] https://www.osti.gov/servlets/purl/1460277 ; http://impact.crhc.illinois.edu/shared/papers/hpcc17_SDH_camera_ready.pdf
- Summary [V]: An online autotuner for Kokkos SpMV that iterates over thread-team size and vector width at runtime on the real matrix. After ~100 iterations, some matrices benefit and others sit near break-even; matrices with long rows need many more iterations. Notes that iterative solvers typically make O(10)-O(100) SpMV calls.
- Overlap: **Directly pre-empts the form of (b)**: online per-matrix timing with a break-even analysis in calls. Our ~20 (same-family) / ~100 (new-family) break-even should cite this as precedent. Differences: it tunes parameters of one kernel, not a mixed portfolio of library and agent programs; SpMV, not SpMM.

**Auto-SpMV: Automated optimizing SpMV kernels on GPU.** M. Ashoury et al. arXiv 2302.05662 (2023). [V existence] https://arxiv.org/pdf/2302.05662
- Summary: ML classifiers choose format and compile-time parameters for GPU SpMV. Per the search summary, the authors claim generalization to unseen matrices and devices; the protocol was not verified.

**Optimizing Sparse Matrix Multiplications for Graph Neural Networks.** S. Qiu, L. You, Z. Wang. LCPC 2021 / arXiv 2111.00352. [V existence] https://arxiv.org/pdf/2111.00352
- Summary [U]: An XGBoost predictor selects the sparse format for GNN SpMM from adjacency and feature-matrix features, and argues the best format can change across GNN layers and iterations. The search summary says the authors claim the model applies to "any previously unseen matrix."
- Overlap: The closest *GNN SpMM* selector. A family hold-out evaluation was not verified, so the "unseen matrix" claim is likely random-split; the report writer should check before contrasting with (d).

**Automatic Sparse Matrix Format Selection via Dynamic Labeling and Clustering on Heterogeneous CPU-GPU Systems.** Electronics 14(19):3895, MDPI, 2025. [V existence] https://www.mdpi.com/2079-9292/14/19/3895
- Summary [V via search snippet]: Trained on execution times of 1,786 matrices. Reports 99.2% CPU/GPU selection accuracy and up to 98.95% format accuracy, with "cross-round evaluations" for generalization, which appears to be resampling rather than distribution shift.
- Overlap: An example of the high in-distribution accuracy typical of the field. It does not test held-out families (d).

**Vendor inspector-executor APIs (amortization hints).** [U]
- Intel oneMKL sparse inspector-executor: `mkl_sparse_set_mv_hint` / `mkl_sparse_set_mm_hint` take an `expected_calls` argument. `mkl_sparse_optimize` then performs analysis and possible format conversion only if justified. https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2024-2/inspector-executor-sparse-blas-routines.html
- NVIDIA cuSPARSE generic API: `cusparseSpMM` exposes multiple algorithm enums (e.g., `CUSPARSE_SPMM_CSR_ALG1/2/3`). `cusparseSpMM_preprocess` amortizes analysis over repeated calls. Choosing the algorithm is left to the user (or `ALG_DEFAULT`). https://docs.nvidia.com/cuda/cusparse/
- Overlap: Industrial precedent for "call-count-aware" one-time cost (b). The cuSPARSE algorithm enum is a small portfolio that users typically select by timing.

**DTC-SpMM, RoDe and similar recent GPU SpMM kernels.** [U] DTC-SpMM (R. Fan, W. Wang, X. Chu, ASPLOS 2024) https://doi.org/10.1145/3620666.3651378 is believed to include a lightweight runtime kernel selector driven by matrix features (unverified). RoDe (PPoPP 2024) and HC-SpMM (arXiv 2412.08902, [V existence] https://arxiv.org/pdf/2412.08902) use feature-based dispatch between execution paths (e.g., CUDA vs Tensor cores).
- Overlap: These *hand-written* dispatch rules are the human analog of our agent-written `M == N` branches. Our (a) critique applies to them too, but none of them evaluates dispatch on held-out families (unverified).

### Inferences
- (b) is pre-empted in *principle* by OSKI, MKL's `expected_calls`, Seer's cost-aware selector and especially the HPCC 2017 online-SpMV autotuner (break-even ~100 iterations). Our novelty is the *mixed* shortlist (agent plus mechanism-diverse library programs) and the finding that timing survives family shift where learned selection fails.
- SMAT's (unverified) "time candidates when confidence is low" is the closest design precedent to the timed shortlist. Check the PLDI 2013 text before citing.
- No sparse selector paper found evaluates on held-out *families*. Random 80/20 or k-fold splits over SuiteSparse appear standard (Seer explicitly 80/20, split type unstated), so (d) appears novel in the sparse-kernel literature.

### Gaps
- Exact OSKI tuning-cost figure and SMAT fallback mechanism are not verified this session.
- WISE's, Sedaghati's and Zhao's train/test protocols (random vs grouped) are not verified; if any used group or domain splits, (d) novelty claims must be softened.
- DTC-SpMM's selector details are not verified.

---

## Q2. Input sensitivity in autotuning: PetaBricks / Ding et al. (closest pre-emption of (a))

### Takeaway
Ding et al. (PLDI 2015) is the most important prior art for (a). Clustering inputs on raw features that do not align with performance produced selectors up to 29x *slower* than one static configuration. Their fix re-clusters inputs by performance behaviour of landmark configurations, which is the same failure mode as our "3-NN inherits the confound."

### Cited Findings

**Autotuning Algorithmic Choice for Input Sensitivity.** Y. Ding, J. Ansel, K. Veeramachaneni, X. Shen, U.-M. O'Reilly, S. Amarasinghe. PLDI 2015, pp. 379-390. [V] https://dspace.mit.edu/handle/1721.1/99720 ; https://commit.csail.mit.edu/papers/2015/yding-pldi15-pbinput.pdf
- Summary [V]: In PetaBricks, the best autotuned configuration varies with input. Level 1 clusters training inputs on raw features and autotunes a "landmark" configuration per centroid. Level 2 regroups inputs by how the landmarks *perform* on them and refines feature selection and classifier construction. It reports up to 3x over a single configuration and up to 34x over the traditional one-level method. The one-level method caused up to a **29x slowdown vs a single static configuration**.
- Overlap with (a): **Partially pre-empts.** They show that feature-space similarity is not performance similarity, and a feature-based selector can be worse than the single best configuration. Our k-NN result (0.46x of oracle on new families) is the same phenomenon under *family shift*, with an identified confound (the `M == N` / squareness correlation in 6 dev graphs). Difference: Ding et al. evaluate on held-out inputs from the same distributions, not held-out families, and do not use timing at deployment.

**ISAC / Hydra (related algorithm-configuration work).** [U] S. Kadioglu, Y. Malitsky, M. Sellmann, K. Tierney, "ISAC: Instance-Specific Algorithm Configuration," ECAI 2010, https://doi.org/10.3233/978-1-60750-606-5-751 : clusters instances in feature space and configures per cluster, the same "level-1" design Ding et al. criticize.

### Inferences
- Cite Ding et al. as establishing that feature-based input clustering can underperform a single configuration. Position our contribution as (i) identifying a *specific spurious correlate* of the development set and (ii) showing that agent-authored dispatch code and a k-NN selector *both* inherit it.

### Gaps
- Not checked whether Ding et al. include sparse benchmarks (PetaBricks benchmarks include sort, clustering, Helmholtz, Poisson, bin packing, SVD). Their benchmark list is unverified here.

---

## Q3. Dynamic-shape tensor compilers and framework autotuners (timing-based runtime selection with caching)

### Takeaway
Shape-keyed "benchmark once on first encounter, cache, reuse" is standard practice: Triton `@autotune(key=...)`, cuDNN `benchmark=True`, cuBLASLt heuristic-then-time, and Inductor max-autotune. This is direct industrial precedent for (b). These systems treat shape as the key; our setting differs because the sparsity *structure* is the key and cannot be hashed cheaply, so each new matrix pays the timing cost. DietCode and related work target generalizing *across shapes* with shape-generic cost models but do not study family shift in sparse structure.

### Cited Findings

**DietCode: Automatic Optimization for Dynamic Tensor Programs.** B. Zheng, Z. Jiang, C. H. Yu, H. Shen, J. Fromm, Y. Liu, Y. Wang, L. Ceze, T. Chen, G. Pekhimenko. MLSys 2022. [V] https://proceedings.mlsys.org/paper_files/paper/2022/file/f89b79c9a28d4cae22ef9e557d9fa191-Paper.pdf ; TVM RFC https://discuss.tvm.apache.org/t/rfc-dietcode-an-auto-scheduler-for-dynamic-tensor-programs/12757
- Summary [V]: Builds a shape-generic search space of "micro-kernels," each computing one tile and applicable to any shape, plus a shape-aware cost model. It tunes once for a set of shapes and dispatches micro-kernels per shape at runtime. Reports up to 5.88x less tuning time than Ansor and up to 69.5% better performance than the auto-scheduler and 18.6% better than vendor libraries, on 8 uniformly sampled dynamic shapes.
- Overlap: Shape-generalizing tuning with a learned *dispatch* (shape to micro-kernel). The shapes tested are sampled from the same range as training, so there is no family hold-out (d). DietCode has a dispatch-rule portfolio, but no confound analysis (a).

**Nimble: Efficiently Compiling Dynamic Neural Networks for Model Inference.** H. Shen, J. Roesch, Z. Chen, W. Chen, Y. Wu, M. Li, V. Sharma, Z. Tatlock, Y. Wang. MLSys 2021. [U] https://proceedings.mlsys.org/paper/2021/hash/4e732ced3463d06de0ca9a15b6153677-Abstract.html
- Summary [U]: A VM-based runtime in TVM for dynamic shapes, with symbolic shapes and shape functions. Kernels are tuned for representative shapes, and a residue-dispatch scheme selects among them. No input-family generalization study.

**BladeDISC: Optimizing Dynamic Shape ML Workloads via Compiler Approach.** Z. Zheng et al. (Alibaba). Proc. ACM Manag. Data (SIGMOD) 2023. [U] https://doi.org/10.1145/3617327
- Summary [U]: An MLIR-based dynamic-shape compiler. Generates shape-agnostic kernels with multiple versions and runtime selection by shape constraints. Not timing-based per input.

**Ansor (OSDI 2020) / MetaSchedule (NeurIPS 2022).** [U] L. Zheng et al., https://www.usenix.org/conference/osdi20/presentation/zheng ; J. Shao et al., https://proceedings.neurips.cc/paper_files/paper/2022/hash/e894eafae43e68b4c8dfdacf742bcbf3-Abstract-Conference.html
- Summary [U]: Static-shape search with learned cost models trained on measured programs. Shape variation is handled by re-tuning per shape or by bucketing; Ansor's cost model is known to transfer imperfectly across workloads (TenSet, NeurIPS 2021 Datasets track, studies cross-workload cost-model transfer: https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/a684eceee76fc522773286a895bc8436-Abstract-round1.html [U]).
- Overlap: TenSet-style cross-workload cost-model transfer is a parallel to our "selection loss under shift." It is not sparse.

**Triton `@triton.autotune`.** [U] https://triton-lang.org/main/python-api/generated/triton.autotune.html
- Summary [U]: Takes a list of `Config`s and a `key` (argument names). The first time a new key value is seen, it benchmarks every config (optionally pruned via `prune_configs_by` / `early_config_prune`) and caches the winner for that key. The documentation warns that tuning runs the kernel multiple times, so side-effecting kernels need `reset_to_zero`/`restore_value`.
- Overlap: The *exact mechanism* of a timed shortlist, keyed on shape. For sparse inputs the key would need to be a structure hash; keying on (M, N, nnz) reintroduces the shortcut risk we identify.

**PyTorch `torch.backends.cudnn.benchmark` and Inductor `max-autotune`.** [U] https://pytorch.org/docs/stable/backends.html ; https://pytorch.org/docs/stable/torch.compiler_cudagraph_trees.html (Inductor docs index: https://pytorch.org/docs/stable/torch.compiler.html)
- Summary [U]: With `cudnn.benchmark=True`, cuDNN times candidate convolution algorithms (`cudnnFind*`) on the first call for each input-shape configuration and caches the fastest. PyTorch docs advise it only when input sizes do not vary, since each new shape re-triggers timing (an explicit amortization caveat). Inductor `mode="max-autotune"` benchmarks Triton GEMM/conv templates against ATen/cuBLAS at compile time per shape and keeps the fastest.
- Overlap: Mainstream precedent for "time candidates once per new input, keep the fastest" (b). The amortization caveat matches our break-even framing.

**cuBLASLt heuristics.** [U] https://docs.nvidia.com/cuda/cublas/#cublasltmatmulalgogetheuristic
- Summary [U]: `cublasLtMatmulAlgoGetHeuristic` returns a *ranked list* of candidate algorithms for a problem descriptor. NVIDIA samples (`LtSgemmSimpleAutoTuning`) time the top-k returned algorithms and keep the fastest.
- Overlap: A "heuristic shortlist plus timing" design, structurally identical to our mixed shortlist (predict a few, time them, keep the best). Good to cite as industrial practice.

### Inferences
- The timed-shortlist recommendation is well grounded in practice (cuBLASLt top-k timing, cuDNN benchmark mode, Triton autotune). Our contribution is quantifying break-even for sparse SpMM under family shift and showing that *mechanism diversity* of the shortlist matters.
- In shape-keyed systems, the input key is a sufficient statistic for performance. In sparse kernels, (M, N, nnz) is not, and that gap is exactly where agent dispatch rules overfit.

### Gaps
- Not verified: exact Triton and PyTorch doc wording; whether Inductor caches across processes (it has an on-disk autotune cache in recent versions [U]).
- No dynamic-shape compiler paper was found that evaluates on held-out workload *families*.

---

## Q4. Algorithm selection literature: metrics (VBS/SBS, gap closed), generalization, held-out families, and loss decomposition (c)

### Takeaway
The standard AS metrics are VBS (per-instance oracle), SBS (single best solver chosen on training data), and the normalized "gap closed" (SBS-to-VBS). Our "fraction of per-input oracle" and "portfolio loss vs selection loss" map directly onto these. Decomposing into VBS-vs-portfolio (portfolio/marginal-contribution analysis) and selector-vs-VBS (selection gap) is standard, so (c) is *conceptually pre-empted*; cite ASlib, the competition papers and Shapley/marginal-contribution analyses. Standard AS benchmarks use random-instance CV (ASlib), and recent work shows selectors often fail to beat SBS on held-out problem classes. Family-held-out evaluation exists in AS/optimization but is not the default.

### Cited Findings

**The Algorithm Selection Problem.** J. R. Rice. Advances in Computers 15:65-118, 1976. [U] https://doi.org/10.1016/S0065-2458(08)60520-3
- Summary [U]: Formalizes problem space, feature space, algorithm space and performance space, with a selection mapping from features to algorithms. Rice notes explicitly that feature choice determines what selection can achieve.
- Overlap: The canonical citation for framing our selector problem. Rice's feature-space caveat is the abstract version of (a).

**SATzilla: Portfolio-based Algorithm Selection for SAT.** L. Xu, F. Hutter, H. Hoos, K. Leyton-Brown. JAIR 32:565-606, 2008. [U] https://doi.org/10.1613/jair.2490
- Summary [U]: Empirical hardness models predict each solver's runtime and pick the argmin. It includes *pre-solvers*, run for a short fixed time before feature computation, and *feature-cost-aware* backup solvers. Evaluated per SAT Competition category (Random / Crafted / Industrial).
- Overlap: Pre-solving schedules are the AS analog of the timed shortlist (b): run a few cheap candidates first and fall back to the model. Feature-cost accounting parallels Seer.

**3S: Algorithm Selection and Scheduling.** S. Kadioglu, Y. Malitsky, A. Sabharwal, H. Samulowitz, M. Sellmann. CP 2011. [U] https://doi.org/10.1007/978-3-642-23786-7_35
- Summary [U]: A static schedule of short runs of several solvers, followed by k-NN selection for the remaining time. Precedent for "run a few, then select" and for k-NN selectors in AS.

**AutoFolio: An Automatically Configured Algorithm Selector.** M. Lindauer, H. Hoos, F. Hutter, T. Schaub. JAIR 53:745-778, 2015. [U] https://doi.org/10.1613/jair.4726
- Summary [U]: Uses algorithm configuration (SMAC) to choose the selector approach and hyperparameters per scenario on ASlib. Reports gap-closed improvements over fixed selectors under ASlib's CV splits.

**ASlib: A Benchmark Library for Algorithm Selection.** B. Bischl, P. Kerschke, L. Kotthoff, M. Lindauer, Y. Malitsky, A. Fréchette, H. Hoos, F. Hutter, K. Leyton-Brown, K. Tierney, J. Vanschoren. AIJ 237:41-58, 2016. [V existence] https://arxiv.org/abs/1506.02465
- Summary [V/U]: A standardized cross-domain scenario format with performance data for every algorithm on every instance [V]. Scenarios ship with fixed **10-fold random cross-validation splits** (`cv.arff`), so evaluation is random-instance CV, not family hold-out [U: confirm]. Reports PAR10, number solved, and misclassification penalty, normalized against VBS and SBS [U].

**ICON Challenge on Algorithm Selection (2015 report).** L. Kotthoff et al. arXiv 1511.04326. [V] https://arxiv.org/abs/1511.04326
- Metric [V]: The score s is normalized so that **0 = VBS and 1 = SBS**, smaller is better; the "gap closed" is 1 minus this. The SBS is the solver with the smallest overall runtime across all instances. All entries closed more than half of the SBS-VBS gap on average.

**The Algorithm Selection Competitions 2015 and 2017.** M. Lindauer, J. N. van Rijn, L. Kotthoff. AIJ 272:86-100, 2019. [V] https://arxiv.org/abs/1805.01214
- Metric [V/U]: Uses the same normalized gap, $\hat m = (m_{AS} - m_{VBS})/(m_{SBS} - m_{VBS})$ [U formula form]. Reports the VBS averaging a **31.8x** speedup over SBS on runtime scenarios [V via search summary]. This quantifies "portfolio potential" (the SBS-VBS gap) separately from how much a selector captures, which is the standard decomposition.

**Standard metric definitions to cite (for the paper's terminology):**
- **VBS (virtual best solver / oracle):** per-instance best over the portfolio, $m_{VBS} = \frac{1}{|I|}\sum_i \min_a m(a,i)$. Our "per-input oracle."
- **SBS (single best solver):** $\arg\min_a \sum_i m(a,i)$, chosen on *training* instances in proper evaluations. Our "best single program."
- **Gap closed:** $(m_{SBS} - m_{AS})/(m_{SBS} - m_{VBS})$; 1 = oracle, 0 = no better than SBS, negative = worse than SBS (the AS analog of our 0.46x-of-oracle result if it falls below the SBS).
- **Portfolio vs selection decomposition (c):** With $P^*$ the full candidate set (including implementations the deployed portfolio lacks), $m_{AS} - m_{VBS}(P^*) = [m_{VBS}(P) - m_{VBS}(P^*)]$ (portfolio loss) $+ [m_{AS} - m_{VBS}(P)]$ (selection loss). The second term is exactly the AS "VBS-selector gap." The first is analysed in AS via marginal contribution and Shapley values:
  - L. Xu, F. Hutter, H. Hoos, K. Leyton-Brown, "Evaluating Component Solver Contributions to Portfolio-Based Algorithm Selectors," SAT 2012. [U] https://doi.org/10.1007/978-3-642-31612-8_18 : defines a solver's *marginal contribution* as the VBS drop when it is removed.
  - A. Fréchette, L. Kotthoff, T. Michalak, T. Rahwan, H. Hoos, K. Leyton-Brown, "Using the Shapley Value to Analyze Algorithm Portfolios," AAAI 2016. [U] https://ojs.aaai.org/index.php/AAAI/article/view/10440
- **PAR10:** Penalized average runtime with timeouts counted as 10x cutoff. Not needed for kernels, but this is the standard AS runtime metric [U].

**Automated Algorithm Selection: Survey and Perspectives.** P. Kerschke, H. Hoos, F. Neumann, H. Trautmann. Evolutionary Computation 27(1):3-45, 2019. [U] https://doi.org/10.1162/evco_a_00242
- Summary [U]: Survey that uses VBS/SBS framing. Discusses feature cost and the risk that benchmark instance sets are unrepresentative of deployment instances.

**Landscape Features in Single-Objective Continuous Optimization: Have We Hit a Wall in Algorithm Selection Generalization?** G. Cenikj, G. Petelin, M. Seiler, N. Cenikj, T. Eftimov. Swarm and Evolutionary Computation 94:101894, 2025. [V] https://arxiv.org/abs/2501.17663
- Summary [V]: Tests whether AS models using ELA, topological and deep-learned landscape features generalize across problem representations and classes beyond BBOB's 24 function classes. The concern is that train and test share similar landscape features under standard splits. The search summary reports that supervised selectors often fail to beat the SBS under held-out protocols, and that leave-instance-out evaluation is criticized [V-snippet; read the full paper before quoting].
- Overlap with (a)/(d): **The closest AS-literature pre-emption of (d)**: selectors validated within-class fail across classes, and the paper recommends always comparing to SBS. Our contribution is the GPU-kernel instance plus a mechanistic account (a specific confound in 6 dev graphs).

**OOD-Chameleon: Is Algorithm Selection for OOD Generalization Learnable?** ICML 2025. arXiv 2410.02735. [V existence] https://arxiv.org/abs/2410.02735
- Summary [V-snippet]: Learns to select ML training algorithms for distribution-shift tasks. Uses leave-one-descriptor-out analysis and notes that selector generalization is bounded by the coverage of shift types in the meta-training set.
- Overlap: The general principle behind (a)/(d): a selector cannot extrapolate beyond the variation present in its training inputs.

**DaSAThco: Data-Aware SAT Heuristics Combinations Optimization via LLMs.** arXiv 2509.12602 (2025). [V existence] https://arxiv.org/pdf/2509.12602
- Summary [V-snippet]: Evaluates in-domain (unseen instances from partly seen families) and **out-of-domain (entire SAT families held out)**. Reports that the adaptive approach generalizes better out-of-domain than a single fixed configuration.
- Overlap: An explicit family-held-out protocol (d) in an LLM-driven configuration setting. Its result (adaptive beats fixed OOD) is the opposite direction from our k-NN finding, so it is worth contrasting.

### Inferences
- (c) is not novel as a decomposition: "VBS-vs-SBS potential," "selector gap," and marginal/Shapley portfolio contributions are standard. Present it as applying AS's standard decomposition, extended to measure *transfer* loss across families. The framing "portfolio loss = VBS(P) - VBS(P*)" is a mild novelty because AS usually fixes the portfolio.
- Report our results also as "gap closed" (relative to an SBS chosen on dev graphs) so AS readers can compare. A selector at 0.46x of oracle may have *negative* gap closed if the SBS does better; check this.
- (d) Family-held-out evaluation is not standard in ASlib (random CV) but appears in recent AS/optimization work (Cenikj et al. 2025; DaSAThco 2025). In the sparse-kernel literature it appears absent.

### Gaps
- Not verified whether the 2017 AS competition chose the SBS on the training or the test split.
- No AS paper was found that analyses a *specific spurious feature-performance correlation* (confound) as the cause of transfer failure. "Benchmark/instance-set bias" is discussed qualitatively (Kerschke et al., unverified).

---

## Q5. Agent / LLM-written kernels: overfitting to development inputs (recent, 2025-2026)

### Takeaway
2025-2026 benchmarks document that agent-generated kernels overfit to the shapes seen during optimization: robust-kbench, AgentKernelArena and "Correctness Illusion" mostly treat this as *correctness* failure or speedup loss on unseen shapes. None found studies agent-written *dispatch rules* over a library portfolio, held-out sparse-graph families, or a timed-shortlist remedy. SparseDitto (Aug 2026) does per-matrix agentic SpMM/SpMV synthesis with profiling; it is the closest system-level neighbour, and its held-out protocol is unknown.

### Cited Findings

**Towards Robust Agentic CUDA Kernel Benchmarking, Verification, and Optimization (robust-kbench).** R. T. Lange et al. (Sakana AI). arXiv 2509.14279, 2025. [V] https://arxiv.org/abs/2509.14279
- Summary [V-snippet]: Tests evolved kernels on input shapes not used during optimization. For simple ops (LayerNorm, MNIST Linear-ReLU), kernels "overfit to the specific input shapes used during training." For a ResNet block, speedups held. Motivated by KernelBench testing only fixed shapes.
- Overlap with (a): Shape-level overfitting of agent kernels, not dispatch-rule overfitting to spurious *structural* correlates. Our result extends this to sparse inputs, where the "shape" is graph structure, and to the dispatch layer.

**AgentKernelArena: Generalization-Aware Benchmarking of GPU Kernel Optimization Agents.** S. Younesian, ..., E. Barsoum (AMD). arXiv 2605.16819, May 2026. [V] https://arxiv.org/abs/2605.16819
- Summary [V]: 196 tasks (HIP-to-HIP, Triton-to-Triton, PyTorch-to-HIP). Mean speedups up to 6.89x / 6.69x / 2.13x. An unseen-configuration protocol shows that HIP/Triton optimizations mostly transfer while PyTorch-to-HIP suffers correctness drops, because "agents generating kernels from scratch frequently hardcode shape-specific assumptions."
- Overlap: Generalization-aware evaluation of agent kernels (d) for dense shapes. No sparse families, no selection/dispatch analysis, no timing-based remedy.

**The Correctness Illusion in LLM-Generated GPU Kernels.** arXiv 2606.20128 (2026). [V existence via search] https://arxiv.org/pdf/2606.20128
- Summary [V-snippet]: Kernels with boundary-handling or block-size assumptions pass at the tested shape and fail elsewhere.
- Overlap: Correctness-side overfitting. We focus on performance-side dispatch overfitting.

**KernelBench: Can LLMs Write Efficient GPU Kernels?** A. Ouyang et al. arXiv 2502.10517 (2025; ICML 2025 [U]). [V existence] https://arxiv.org/abs/2502.10517
- Overlap: The baseline benchmark, which evaluates at fixed input shapes (per robust-kbench's critique).

**SparseDitto: An Agentic Sparse Compilation Framework through Architecture-Aware Synthesis on GPUs.** S. Li, G. Sun, J. Tang, Y. Wang, M. Hong, C. Ding. arXiv 2608.05033, Aug 2026 (v3 Sep 2026). [V] https://arxiv.org/abs/2608.05033
- Summary [V]: Jointly plans representation, schedule and hardware mapping per input. Synthesis is guided by structural analysis and a *learned template-ranking prior*; an LLM lowers plans to CUDA, and on-GPU profiling refines them. Covers SpMV, SpMM and SpGEMM. Reports 2.68x (RTX PRO 6000) and 2.79x (H200) geomean over cuSPARSE on SuiteSparse (max 146.61x), and up to 3.39x for full-batch GCN training.
- Overlap: **Most relevant 2026 system.** Its learned ranking prior is a selector that could suffer our (a)/(d) failure, and profiling refinement is per-input timing (b). The abstract states no held-out-family protocol, no cost amortization, and only cuSPARSE as baseline (not a library portfolio). **Flag for the authors: read the full paper to check whether it pre-empts (b) or (d).**

**SparseCraft: Agentic Hardware-Software Co-Optimization for Sparse Computing.** arXiv 2610.05037 (Oct 2026). [V existence via search] https://arxiv.org/abs/2610.05037
- Summary [V-snippet]: Agentic co-design for a Gemmini accelerator. Its held-out transfer analysis finds that designs specialise to their training workload.
- Overlap: Shows agent-optimized designs overfit to their development workloads (a), in an accelerator rather than GPU setting.

**mlc-ai/TIRx-kernels PR #193 (agent-evolved DeepSeek sparse MLA kernel generalized to all shapes).** [V existence] https://github.com/mlc-ai/TIRx-kernels/pull/193
- Summary [V-snippet]: The search summary says this practitioner PR describes an agent-evolved kernel that initially "passed only by overfitting" on some rows/shapes, followed by work to generalize it. This is anecdotal, not peer-reviewed.

### Inferences
- (a) is partially anticipated at the *shape* level for agent kernels (robust-kbench, AgentKernelArena). Our distinct claims are (i) overfitting in *dispatch logic* that keys on a spurious graph property (`M == N`), (ii) a learned non-agent selector failing for the same reason, which shows the problem is the development set and not the agent, and (iii) evaluation on held-out *sparse graph families*.
- SparseDitto is the item most likely to overlap with our deployment story. It must be read in full.

### Gaps
- Full texts of SparseDitto, Correctness Illusion and SparseCraft were not read, so their evaluation splits are unknown.
- No 2025-2026 paper was found that studies agent-written dispatch/selection code across held-out sparse families or proposes a timed mixed shortlist with break-even analysis. This is a negative search result (one targeted query), not proof of absence.

---

## Summary table: pre-emption flags for (a)-(d)

| Claim | Strongest prior art | Verdict |
|---|---|---|
| (a) selector overfits confounded dev features | Ding et al. PLDI 2015 (feature clustering up to 29x slower than a static config); Cenikj et al. 2025 (AS selectors don't generalize across classes); robust-kbench / AgentKernelArena (agent kernels overfit shapes) | **Partially pre-empted.** The phenomenon is known; our specific confound, the agent-dispatch-code angle, and the sparse setting are new. |
| (b) runtime timing-based selection plus amortization | OSKI `num_calls` hints; MKL `expected_calls`; HPCC 2017 online SpMV autotuner (break-even ~100 iters); Seer (cost-aware, preprocessing amortization); SMAT (time on low confidence, [U]); cuDNN benchmark mode; cuBLASLt top-k timing; Triton autotune; SATzilla presolvers / 3S | **Pre-empted in principle.** Novelty is limited to the mixed agent-plus-library shortlist, the mechanism-diversity criterion, and break-even measured under family shift. |
| (c) portfolio vs selection loss | AS standard: VBS/SBS gap, gap-closed metric (ICON 2015; Lindauer et al. 2019); marginal contribution (Xu et al. 2012); Shapley (Fréchette et al. 2016) | **Pre-empted conceptually.** Cite these and use their terminology; the framing as transfer loss across families is a modest extension. |
| (d) held-out matrix families | Sparse literature: none found (random splits typical; Seer 80/20). AS/optimization: Cenikj et al. 2025, DaSAThco 2025 (held-out SAT families). Agents: AgentKernelArena (unseen shapes) | **Not pre-empted in sparse kernels** (pending checks of WISE, Zhao 2018, SparseDitto protocols); precedented in AS. |
