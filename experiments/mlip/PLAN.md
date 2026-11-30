# A whole-step persistent kernel for equivariant MLIP molecular dynamics

## Question

Molecular dynamics with an equivariant interatomic potential (MACE here)
evaluates energy and forces once per time step, millions of times, usually
for hundreds to a few thousand atoms. At that size a step is dominated by
fixed per-kernel cost: can one persistent kernel that runs the whole force
evaluation, with GeoT-style balanced segments for the irregular graph parts,
close the gap to the intrinsic work?

## Evidence so far (`RESULTS.md`, H100 PCIe, fp32, MACE-OFF23-medium shape)

| Atoms (input) | Intrinsic work, fwd + bwd (est.) | At 30 TFLOP/s | Fused cueq kernel time | Best runnable today |
| --- | --- | --- | --- | --- |
| 168 (aspirin x8) | 5.3 GFLOP | 0.18 ms | 1.44 ms | 3.70 ms (OEQ + CUDA graph) |
| 672 (aspirin x32) | 21.3 GFLOP | 0.71 ms | 2.27 ms | 10.11 ms (OEQ + CUDA graph) |
| 300 (water) | 20.3 GFLOP | 0.68 ms | 2.29 ms | 6.13 ms (OEQ + CUDA graph) |
| 512 (Si) | 22.3 GFLOP | 0.74 ms | 2.29 ms | 8.56 ms (OEQ + CUDA graph) |
| 30,000 (water) | 2017 GFLOP | 67 ms | 138 ms | 139 ms (fused cueq, eager) |

(`flops_mace.py`: equivariant work from the cuEquivariance descriptors,
dense work from FlopCounterMode, backward estimated as 2x forward.)

- Below ~5K atoms the fastest kernels (cuEquivariance) cannot be captured
  as a CUDA graph and run ~580 kernels of 2.5-4 us each; the capturable
  backends (OEQ, e3nn) have slower kernels; torch.compile does not help.
- Inside the convolution the best accumulation flips with the input
  (atomic vs. receiver-sorted, 1.8x one way at 672 atoms, 3.4-3.8x the
  other way from ~5K atoms), and the convolution is only ~15% of the
  small-system kernel time.
- Related work: JET-MLIPs (arXiv 2611.31865) fuses the convolution and
  tabulates radial weights; TorchMD-Net 2.0 uses CUDA graphs; cuEquivariance
  and OpenEquivariance provide fused convolutions. None runs the whole
  force evaluation in one kernel.

## Milestones and gates

1. Kernel skeleton and reference harness. A CUDA persistent kernel built
   with torch.utils.cpp_extension (nvcc 12.8), driven by a task list of
   balanced atom segments (receiver-sorted CSR, GeoT segment
   partitioning) with in-kernel dependency counters between stages.
   Reference: the MACE modules themselves, checked to 1e-5 relative.
2. One interaction block, forward: radial basis + cutoff, radial MLP,
   spherical harmonics, channel-wise tensor product with segmented
   accumulation, output linear. Gate: below the summed cuEquivariance kernel
   time of the same block on 168-2,688-atom inputs.
3. Product block (symmetric contraction, correlation 3) and readout, then the
   analytic backward for forces. Gate: whole step below the fused
   cuEquivariance kernel time (2.27 ms at 672 atoms) and well below the best
   runnable time (10.1 ms).
4. Structure-adaptive schedules: segment size and atomic vs. sorted
   accumulation chosen from the neighbour-count distribution, evaluated
   across molecule batches, liquids and crystals (the GeoT contribution).
5. End-to-end MD (ASE / LAMMPS): ns/day against cuEquivariance, OEQ and
   JET-MLIPs if available; energy conservation over long NVE runs.
