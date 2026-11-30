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
