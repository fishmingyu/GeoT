"""Optimized Triton-based SpMM for H100 PCIe with improved memory access patterns."""
import triton
import triton.language as tl


@triton.jit
def _spmm_kernel(ptr, col, weight, x, out, N: tl.constexpr, F: tl.constexpr,
                 BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    if row >= N:
        return
    
    # Load row boundaries
    row_start = tl.load(ptr + row)
    row_end = tl.load(ptr + row + 1)
    
    # Initialize accumulator
    acc = tl.zeros((F,), dtype=tl.float32)
    
    # Process elements in blocks
    for base in range(row_start, row_end, BLOCK_SIZE):
        # Vectorized load of indices and weights
        indices = tl.load(col + base + tl.arange(0, BLOCK_SIZE), mask=(base + tl.arange(0, BLOCK_SIZE)) < row_end)
        weights = tl.load(weight + base + tl.arange(0, BLOCK_SIZE), mask=(base + tl.arange(0, BLOCK_SIZE)) < row_end)
        
        # Compute feature indices
        feat_indices = indices[:, None] * F + tl.arange(0, F)[None, :]
        
        # Load features with proper masking
        x_vals = tl.load(x + feat_indices, mask=((base + tl.arange(0, BLOCK_SIZE)) < row_end)[:, None] & (tl.arange(0, F)[None, :] < F), other=0.0)
        
        # Accumulate weighted features
        acc += tl.sum(weights[:, None] * x_vals, axis=0)
    
    # Store result
    tl.store(out + row * F + tl.arange(0, F), acc, mask=tl.arange(0, F) < F)


def launch(inputs, outputs, shape):
    ptr, row, col, val, x = inputs
    out = outputs[0]
    
    # Choose optimal block size based on problem characteristics
    BLOCK_SIZE = 128
    grid_size = (shape["N"], 1)
    
    _spmm_kernel[grid_size](
        ptr, col, val, x, out,
        N=shape["N"],
        F=shape["F"],
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
        num_stages=3
    )
