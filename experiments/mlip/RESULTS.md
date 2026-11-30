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
