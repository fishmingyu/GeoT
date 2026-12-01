# MACE force evaluation on one H100 PCIe: where the time goes

`profile_mace.py`, MACE-OFF23-medium shaped (random weights, r_max 5 A,
hidden 128x0e+128x1o, l_max 3, correlation 3, 2 interactions), energy +
forces in fp32, eager PyTorch 2.9, MACE 0.3.17, e3nn 0.6.0,
cuEquivariance 0.14.0 (`results/mlip/profile_mace/profile.csv`).

Median time per force evaluation (ms):

| Input | Atoms | Edges | e3nn | cueq (unfused) | cueq fused conv |
| --- | --- | --- | --- | --- | --- |
| 32 aspirin frames | 672 | 9,654 | 20.1 | 36.0 | 37.3 |
| 256 aspirin frames | 5,376 | 77,458 | 116.6 | 34.4 | 41.0 |
| 256 ethanol frames | 2,304 | 18,432 | 42.2 | 37.7 | 41.6 |
| Si diamond | 4,096 | 114,688 | 127.0 | 36.1 | 41.9 |
| Cu fcc | 4,000 | 171,180 | 158.8 | 35.8 | 37.1 |
| liquid water | 3,000 | 162,008 | 142.0 | 39.6 | 37.7 |
| Si diamond | 32,768 | 917,504 | OOM | 164.5 | 97.6 |
| liquid water | 30,000 | 1,657,516 | OOM | 260.9 | 141.0 |

- Up to about 5,000 atoms the cuEquivariance backends take 34-42 ms
  regardless of size: the step is bound by launching about 600 kernels from
  Python. In a separate run, a 672-atom batch took 26.3 ms with 3.0 ms of
  GPU kernel time (11% busy); 5,376 aspirin atoms 27.9 ms with 17.5 ms busy;
  3,000 water atoms 31.6 ms with 26.0 ms busy.
- Capturing the force evaluation as a CUDA graph fails as written
  ("operation failed due to a previous error during capture").
- In the unfused cuEquivariance backend at 3K-30K water atoms, gather,
  scatter and index_add kernels take 29-30% of GPU kernel time; the fused
  convolution removes them and is 1.85x faster on 30K water and 1.68x on
  32K Si.

Related: JET-MLIPs (arXiv 2611.31865) fuses the convolution with tabulated
radial weights for NequIP-family models (1.5-5.9x step time at 5,632
atoms) and reports the fused convolution at 44-65% of MACE GPU time;
TorchMD-Net 2.0 attributes the small-system plateau to launch overhead and
uses CUDA graphs. No whole-step (forward + force backward) persistent
kernel for an equivariant MLIP was found.

## Size sweep and headroom (`baselines_mace.py`)

Every (backend, input) pair in a fresh process
(`results/mlip/baselines_mace/baselines.csv`). "Best available" is the
fastest of eager execution and CUDA-graph replay over the three backends;
only e3nn can be captured (replay matches eager within 1e-7 eV/A), the
cuEquivariance 0.14 kernels invalidate stream capture even for the forward
pass alone, and no synchronizing op is reported by
`torch.cuda.set_sync_debug_mode("error")`. "Busy" is GPU kernel time per
evaluation of the fused-convolution backend: what a perfect capture of the
fastest kernels would approach.

| Input | Atoms | Best available (ms) | Fused busy (ms) | Ratio | Kernels |
| --- | --- | --- | --- | --- | --- |
| aspirin x8 | 168 | 5.45 (e3nn graph) | 1.44 | 3.8 | 578 |
| aspirin x32 | 672 | 15.77 (e3nn graph) | 2.27 | 6.9 | 585 |
| aspirin x128 | 2,688 | 26.55 (fused, eager) | 6.32 | 4.2 | 596 |
| aspirin x512 | 10,752 | 33.62 (fused, eager) | 23.12 | 1.5 | 595 |
| water | 300 | 15.72 (e3nn graph) | 2.29 | 6.9 | 582 |
| water | 3,000 | 26.36 (cueq, eager) | 13.70 | 1.9 | 594 |
| water | 9,000 | 43.00 (fused, eager) | 41.49 | 1.04 | 594 |
| water | 30,000 | 139.30 (fused, eager) | 137.57 | 1.01 | 608 |
| Si diamond | 512 | 17.55 (e3nn graph) | 2.29 | 7.7 | 581 |
| Si diamond | 4,096 | 28.14 (cueq, eager) | 12.31 | 2.3 | 594 |
| Si diamond | 32,768 | 97.45 (fused, eager) | 96.49 | 1.01 | 593 |

Below about 5,000 atoms the fastest kernels exist but cannot be replayed
without launch overhead, leaving 2-8x between what runs today and the
fused backend's own kernel time; from about 10,000 atoms the step is
compute-bound. In the small cases the ~580 kernels average 2.5-4 us each,
so even the busy floor is mostly per-kernel fixed cost that one persistent
kernel would not pay. Missing baselines: torch.compile, OpenEquivariance,
JET-MLIPs.

## More baselines: OpenEquivariance and torch.compile

OpenEquivariance 0.7.0 (0.8.x needs PyTorch >= 2.10; built JIT against
CUDA 12.8) as MACE's fused convolution with atomic accumulation
(`--backends oeq_fused`, `results/mlip/baselines_mace_oeq`). Its force
evaluation can be captured as a CUDA graph (replay = busy time), so it
lowers the best available time for small inputs:

| Input | Atoms | OEQ graph replay (ms) | Fused cueq busy (ms) | Ratio |
| --- | --- | --- | --- | --- |
| aspirin x8 | 168 | 3.70 | 1.44 | 2.6 |
| aspirin x32 | 672 | 10.11 | 2.27 | 4.5 |
| water | 300 | 6.13 | 2.29 | 2.7 |
| Si diamond | 512 | 8.56 | 2.29 | 3.7 |

From ~3,000 atoms OEQ is slower than cuEquivariance (e.g. 51.6 vs 26.4 ms on
3,000 water atoms): MACE routes only the convolution to OEQ, and the
symmetric contraction stays on e3nn kernels.

torch.compile on 672 aspirin atoms (energy + forces, steady state after
compilation, results equal to eager within 1e-7): e3nn 27.6 ms (default)
and 25.9 ms (reduce-overhead); fused cueq 23.9 ms (default), while
reduce-overhead fails on the same capture error.

## Convolution schedules (`conv_schedules.py`)

The second interaction block's convolution (128x0e+128x1o nodes, spherical
harmonics to l=3, per-edge weights) alone, GPU kernel time per call
(`results/mlip/conv_schedules/conv_schedules.csv`):

| Input (atoms / edges) | e3nn | cueq | cueq fused | OEQ atomic | OEQ sorted |
| --- | --- | --- | --- | --- | --- |
| forward: aspirin x32 (672 / 9,654) | 1.342 | 0.676 | **0.087** | 0.132 | 0.233 |
| forward: aspirin x512 (10,752 / 154,864) | 21.00 | 10.71 | **1.349** | 4.665 | 1.392 |
| forward: water (3,000 / 162,008) | 21.89 | 11.15 | **1.320** | 3.459 | 1.321 |
| forward: water (9,000 / 512,752) | 70.96 | 35.66 | 4.137 | 14.27 | **3.977** |
| forward: Si (4,096 / 114,688) | 15.61 | 7.98 | 1.023 | 2.825 | **0.985** |
| forward: Si (32,768 / 917,504) | 128.98 | 64.21 | 8.160 | 25.05 | **6.660** |
| fwd+bwd: aspirin x32 | 5.081 | 1.364 | **0.177** | 0.315 | 0.444 |
| fwd+bwd: aspirin x512 | 79.00 | 20.95 | **2.667** | 8.237 | 4.949 |
| fwd+bwd: water 3,000 | 82.80 | 21.76 | **2.568** | 6.813 | 4.752 |
| fwd+bwd: water 9,000 | 258.05 | 69.01 | **8.457** | 25.41 | 15.02 |
| fwd+bwd: Si 4,096 | 60.48 | 15.59 | **1.981** | 5.251 | 3.431 |
| fwd+bwd: Si 32,768 | 463.68 | 124.70 | **16.80** | 46.78 | 28.17 |

- Atomic vs. receiver-sorted accumulation flips with the input: atomic is
  1.8x faster on the 672-atom molecule batch, sorted is 3.4-3.8x faster in
  the forward pass from ~5,000 atoms. MACE's OEQ integration fixes atomic.
- Fused cuEquivariance is the fastest forward + backward schedule
  everywhere measured.
- On the 672-atom batch the two convolutions take about 0.35 ms (fwd+bwd)
  of the fused model's 2.27 ms kernel time; the rest is spread over ~580
  other small kernels, so a whole-step kernel, not a faster convolution, is
  what removes the small-system overhead.

## Milestone 2, first version: one interaction block in one kernel (`megakernel/`)

`megakernel/codegen.py` generates a cooperative CUDA kernel for the message
path of MACE interaction block 1 (linear_up, radial MLP 8-64-64-64-1280,
ten-path channel-wise tensor product with receiver-sorted segmented
accumulation, output linear / avg_num_neighbors) from the e3nn modules;
`reference.py` is the unrolled specification it is checked against and
`check_block.py` the harness (`results/mlip/megakernel/check_block_v0.csv`).
Correctness-first version: fp32 CUDA cores, no tensor cores, one atom per
thread block, last MLP layer fused into the tensor product (the 1,280
per-edge weights are never written to memory).

| Input | Atoms | Max rel. error vs fp64 | Fused kernel (ms) | cueq kernel time, 64 kernels (ms) | cueq eager (ms) |
| --- | --- | --- | --- | --- | --- |
| aspirin x8 | 168 | 5.2e-7 | 0.154 | 0.224 | 2.35 |
| aspirin x32 | 672 | 6.9e-7 | 0.335 | 0.394 | 2.48 |
| aspirin x128 | 2,688 | 6.6e-7 | 1.175 | 1.131 | 3.60 |
| water | 300 | 8.0e-7 | 0.443 | 0.464 | 2.54 |
| Si diamond | 512 | 8.6e-7 | 0.428 | 0.438 | 2.56 |
| water | 3,000 | 8.5e-7 | 3.309 | 3.627 | 3.74 |

The single launch matches or beats the summed kernel time of the
cuEquivariance block (64 kernels) except at 2,688 atoms (+4%), and is
7-15x faster than the cuEquivariance block as it runs below 1,000 atoms.
Not yet done: tensor cores for the radial MLP and linears, several atoms
per block to reuse weights, the skip connection, the product block,
readout and the force backward.

## The whole forward pass (energy) in one kernel (`megakernel/codegen_full.py`)

One cooperative launch computes the MACE energy from positions, elements and
receiver-sorted edges: per-edge geometry (unit vector, spherical harmonics,
Bessel x cutoff) inside the kernel, both interaction blocks, both symmetric
contractions (U-tensor nonzeros baked into the source, element-dependent
weights), skip connections, readouts and the per-structure energy sum, with
two grid-wide barriers. Checked against MACE's float32 forward and the
float64 unrolled reference (`reference_full.py`);
`results/mlip/megakernel/check_full_v0.csv`. Energy only (no forces yet),
fp32 CUDA cores.

| Input | Atoms | Rel. error vs fp64 (MACE fp32) | One kernel (ms) | e3nn + CUDA graph (ms) | cueq fused, eager (ms) | cueq kernel time, 222 kernels (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| aspirin x8 | 168 | 6.0e-7 (3.8e-7) | 0.225 | 2.01 | 13.85 | 0.61 |
| aspirin x32 | 672 | 8.2e-7 (4.5e-7) | 0.652 | 6.00 | 10.12 | 0.92 |
| aspirin x128 | 2,688 | 8.5e-7 (4.3e-7) | 2.438 | 21.95 | 10.34 | 2.20 |
| water | 300 | 5.6e-7 (2.8e-7) | 0.847 | 5.23 | 10.46 | 1.00 |
| Si diamond | 512 | 7.3e-8 (1.1e-7) | 0.825 | 5.95 | 14.10 | 0.99 |
| water | 3,000 | 7.0e-7 (7.6e-8) | 6.077 | 46.15 | 10.27 | 6.12 |
| Si diamond | 4,096 | 1.3e-6 (2.1e-7) | 4.883 | 43.64 | 10.77 | 5.02 |

Against the fastest runnable energy-only baseline the single kernel is 6-9x
faster below 1,000 atoms and 1.7-2.2x faster at 3,000-4,000 atoms; it is
also below the summed kernel time of the 222 cuEquivariance kernels (which
cannot be replayed back to back) for small inputs and about equal at
3,000-4,000 atoms. OpenEquivariance energy-only timings are not included
yet. Next: the force backward.

## Energy and forces in two kernel launches (`megakernel/codegen_step.py`)

The forward kernel saves the symmetric-contraction inputs and readout
pre-activations; a second cooperative kernel computes the forces (layer-1
backward per receiver with sender-gradient atomics, grid barrier, layer-0
backward), following the manual backward of `reference_bwd.py`. Optimized
with transposed weight copies (coalesced reads in every transposed product
and in the reduction into the last radial-MLP layer), hidden activations
cached per edge chunk, and 12 edges per chunk at 3 blocks per SM
(`check_step_v1*.csv`; every row timed on an otherwise idle GPU).

| Input | Atoms | Force rel. error vs fp64 (MACE fp32) | Step: energy + forces (ms) | Best runnable baseline (ms) | Speedup |
| --- | --- | --- | --- | --- | --- |
| aspirin x8 | 168 | 4.9e-6 (1.0e-6) | 0.81 | 3.70 (OEQ + CUDA graph) | 4.6x |
| aspirin x32 | 672 | 5.8e-6 (1.1e-6) | 2.01 | 10.11 (OEQ + CUDA graph) | 5.0x |
| aspirin x128 | 2,688 | 6.4e-6 (1.6e-6) | 7.24 | 26.55 (fused cueq, eager) | 3.7x |
| water | 300 | 3.3e-6 (8.2e-7) | 2.99 | 6.13 (OEQ + CUDA graph) | 2.1x |
| Si diamond | 512 | 8.3e-6 (3.4e-6) | 2.72 | 8.56 (OEQ + CUDA graph) | 3.1x |
| water | 3,000 | 5.1e-6 (1.2e-6) | 22.09 | 26.36 (cueq, eager) | 1.2x |
| Si diamond | 4,096 | 8.8e-6 (5.6e-6) | 16.46 | 28.14 (cueq, eager) | 1.7x |

Baselines are the per-input best of the earlier sweeps (`baselines_mace*.csv`:
e3nn and OpenEquivariance with CUDA-graph replay, cuEquivariance eager),
each measured in a fresh process. Force errors are 3-5x MACE's own fp32
error (fast-math and different accumulation order) and well inside what MD
needs:

NVE MD (`md_nve.py`, `results/mlip/megakernel/md_nve_aspirin8.json`): 8
aspirin molecules, 168 atoms, 2,000 velocity-Verlet steps of 0.5 fs (1 ps),
neighbour list rebuilt on the GPU every step. Total-energy drift 1.1e-4 eV
with the kernels vs 0.9e-4 eV with MACE's e3nn forces; 0.89 ms per MD step
with the kernels (including neighbour list and integrator) vs 34 ms with
eager e3nn. The two trajectories agree within 0.002 A for the first 250 fs
and then separate (0.19 A at 1 ps), as fp32 rounding differences grow in
chaotic dynamics.

Remaining: tensor cores (3xTF32) for the radial MLP and its backward, one
launch instead of two, structure-adaptive schedules across molecules,
liquids and crystals, and baselines against JET-MLIPs when available.

## Does the step kernel need structure-adaptive schedules? No (`megakernel/schedule_sweep.py`)

One MD step (energy + forces) timed for 18 backward schedules (edges per
chunk 4-32 x minimum blocks per SM 2-4; 72 measurements, all on an idle GPU)
on molecule batches (168-2,688 atoms, ~14 neighbours), liquid water (300 and
3,000 atoms, ~54), Si (512 and 4,096, ~28) and Cu (4,000, ~43)
(`results/mlip/megakernel/schedule_sweep.csv`).

- The schedule matters: per input the slowest schedule is 1.13-1.39x the
  fastest, and the worst schedule's geometric-mean gap to the per-input
  oracle is 22.6%.
- But the best schedule does not move with the structure: (12 edges, 3
  blocks) is optimal on six of the eight inputs, its geometric-mean gap is
  0.6%, and its largest loss is 4.9% (168 atoms). (8, 3) is within 4.7% on
  every input.

With one thread per channel, each edge's work is spread over the 128
channels rather than over edges, so a receiver's degree changes how many
times the edge loop runs but not how many threads are busy. A single schedule
tuned once is enough; unlike the stand-alone SpMM kernels (where the best
schedule flips between molecular and relational graphs), no per-input
selection is needed inside this kernel.

Tried and reverted: computing the per-edge, per-path weights and the
reduction into the last MLP layer with tensor cores (WMMA, 3xTF32 for fp32
accuracy, 16-edge chunks) made the step 12-37% slower (e.g. 0.69 -> 0.87 ms
at 168 atoms, 2.53 -> 3.24 ms on 300 water atoms; force errors 1.1e-5 to
1.4e-5). The kernel is bound by latency and occupancy rather than FMA
throughput at these sizes; the fixed 16-edge chunk, the extra shared memory
and the per-step hi/lo splitting outweigh the saved FMAs.

## MD throughput in the same loop (`md_nve.py --providers ...`)

One velocity-Verlet MD loop on the GPU (neighbour list rebuilt every step
from the intra-molecular pair list, 0.5 fs, 300 steps, idle GPU), with the
force provider swapped: the two generated kernel launches, or MACE's e3nn,
fused-cuEquivariance and OpenEquivariance backends called as MD drivers call
them (eagerly: the edge set changes every step, so the baselines cannot be
replayed as CUDA graphs) (`results/mlip/megakernel/md_throughput_aspirin*.json`).

| Atoms | Kernels: ms / step (ns / day) | e3nn | fused cueq | OEQ | Speedup vs best baseline | Energy drift, kernels / OEQ (eV) |
| --- | --- | --- | --- | --- | --- | --- |
| 168 | 0.91 (47.6) | 38.9 | 41.3 | 28.9 | 31.8x | 7.0e-5 / 6.9e-5 |
| 672 | 2.03 (21.3) | 41.7 | 39.0 | 30.0 | 14.8x | 1.4e-4 / 1.4e-4 |
| 2,688 | 6.68 (6.5) | 67.8 | 40.9 | 40.9 | 6.1x | 9.3e-4 / 8.7e-4 |

In an MD loop the baselines pay their per-step launch and framework overhead
in full (30-40 ms regardless of size up to ~2,700 atoms), which the two
launches avoid; energy conservation is the same for all providers.

## Against an ideally captured cuEquivariance (`cueq_capture_diag.py`)

The fused cuEquivariance backend is the fastest set of MACE kernels, but it
cannot be replayed as a CUDA graph, and every speedup above against "the best
runnable baseline" leans on that. Why it fails: capture is invalidated inside
the first fused-convolution call (`cuequivariance.uniform_1d`, operator 261 of
the energy evaluation). The nsys CUDA API trace shows the extension recording
an event on the capturing stream and making another stream wait on it;
`cudaStreamWaitEvent` returns 906 (`cudaErrorStreamCaptureImplicit`: the
legacy default stream would depend on a capturing stream), and the kernel
launch that follows fails. Capturing on the warm-up stream and the `relaxed`
and `global` capture modes all fail the same way; 0.14.0 is the newest
release. The cause is inside the closed extension, so it is a fixable bug on
NVIDIA's side, not a property of the approach.

How much would capture give? For the two backends that capture (e3nn,
OpenEquivariance), graph replay takes the same time as the summed kernel
durations measured by the profiler (busy time), to within 0.23 us per kernel
on 168 atoms and within noise from 672 atoms on. So the busy time of fused
cuEquivariance is what a captured cuEquivariance step would cost:

| Input | Atoms | fused cueq eager (ms) | fused cueq busy = ideal capture (ms) | generated kernels (ms) | ideal cueq / kernels |
| --- | --- | --- | --- | --- | --- |
| aspirin_x8 | 168 | 32.5 | 1.44 | 0.68 | 2.10x |
| aspirin_x32 | 672 | 28.3 | 2.27 | 1.80 | 1.26x |
| aspirin_x128 | 2,688 | 26.5 | 6.32 | 6.45 | 0.98x |
| water_300 | 300 | 34.6 | 2.29 | 2.54 | 0.90x |
| si_512 | 512 | 32.8 | 2.29 | 2.43 | 0.94x |
| water_3000 | 3,000 | 34.8 | 13.70 | 19.28 | 0.71x |
| si_4096 | 4,096 | 29.9 | 12.31 | 14.57 | 0.84x |

Against this bound the generated kernels win only on sparse molecule batches
below ~1,000 atoms (2.1x at 168 atoms, 1.26x at 672) and lose by 2-29%
everywhere else, including 300-512-atom dense water and Si. At 168 atoms the
bound is set by kernel count, not work: 578 kernels in 1.44 ms is about 2.5 us
per kernel, close to the minimum duration of a kernel even inside a graph.
Per FLOP the two are similar (about 21 GFLOP at 672 atoms: 11.8 TFLOP/s for
the generated kernels, 9.4 TFLOP/s for cuEquivariance's), so the large
speedups reported above come from removing launch and framework overhead
that a working CUDA-graph capture would also remove, not from faster
kernels. In an MD loop the same holds once the baselines pad the edge list to
a fixed capacity so that the step can be captured.

## Go / no-go: stop (2026-11-30)

Goal set for a time-boxed attempt: a kernel at least 1.3x faster than an
ideally captured fused cuEquivariance on every input. Decision: no-go,
before spending the implementation time, because of prior work.

JET-MLIPs (Yoo and Ju, arXiv:2611.31865, 24 Nov 2026; code public) already
fuses edge geometry, a cubic Hermite table that replaces the radial MLP
(N = 4096 nodes for MACE), the tensor product and neighbour aggregation
into one forward kernel and one force-backward kernel, and leaves the
other modules to torch.compile under one CUDA graph. On a 5632-atom
electrolyte on an H200 it reports 3.1x (MACE-MP-0 large) to 4.1x (MACE-MP-0
medium) over cuEquivariance when both run inside the same CUDA-graph
wrapper (5.9x end-to-end against the eager cuEquivariance deployment),
fp32 force errors at 0.54-1.02x those of the cuEquivariance backend, and
near-linear scaling to 10^5 atoms.

Against that, the generated whole-model kernels here are slower than an
ideally captured cuEquivariance above ~1,000 atoms, and the radial MLP
(about three quarters of the forward FLOPs, recomputed in the backward)
is the work JET-MLIPs removes by tabulation. Adding tabulation would
reproduce JET-MLIPs. What would remain new, fusing the non-convolution
modules as well, only pays below ~1,000 atoms, where a CUDA graph over the
remaining modules already recovers most of the launch cost. That is not
enough for the planned paper.

Kept from this direction: the code generator and float64 references
(energy to 1e-14, forces to ~3e-7), the cuEquivariance capture diagnosis,
and the measurements above.
