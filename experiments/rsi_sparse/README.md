# Counterfactual dispatch for CSR SpMM

Two agent-written Triton programs, `U_6` and `D_1`, each provide a native
entry and a second entry that bypasses the host choice of a row schedule.
The second entry exposes the program's own segmented reduction. Both plans
have distinct cache keys. The overrides are explicit in the two programs.

## Run

Run from the repository root with Python 3.10+ and NumPy. The optional GPU
path targets Hopper and was tested with PyTorch 2.9.0, CUDA 12.8 and Triton
3.5.0, including its experimental Gluon API. No GeoT extension build is needed.

```sh
python -m unittest experiments.rsi_sparse.test_dispatch
SPARSE_TEST_CUDA=1 python -m unittest experiments.rsi_sparse.test_dispatch
```

This example generates a small timing file on the current GPU. It uses
different patterns for fitting and evaluation. The two programs can also
be evaluated separately by passing one name to `fit` or `--programs`.

```python
import json
import numpy as np
import torch

from experiments.rsi_sparse.decision_audit import fit
from experiments.rsi_sparse.spmm import PROGRAMS, calibrate, prepare

def ring(n):
    ptr = 4 * np.arange(n + 1)
    col = np.sort((np.arange(n)[:, None] + np.arange(4)) % n, axis=1)
    return ptr, col.ravel()

train = calibrate("small", *ring(128), 128, [32])
policy = fit(train, PROGRAMS)
ptr, col = ring(256)
test = calibrate("large", ptr, col, 256, [32], panel="test")
with open("spmm.jsonl", "w") as stream:
    for record in train + test:
        print(json.dumps(record), file=stream)

x = torch.randn(256, 32, device="cuda")
run, y, winner, entries = prepare(
    policy, torch.tensor(ptr, device="cuda"), torch.tensor(col, device="cuda"),
    torch.ones(len(col), device="cuda"), x,
)
print(winner, entries)
x.mul_(2)
y = run()
```

Use nonempty CSR with sorted unique columns per row. The GPU interface
expects contiguous, 16-byte aligned int64 indices and FP32 values and features.
Supported widths are 32, 64, 128, 256 and 512. The callable reuses its output
buffer. Keep the CSR pattern and tensor addresses fixed, and call `prepare`
again for a new pattern.

## Selection and replay

Row redistribution preserves dimensions, nonzero count and each column count.
For square matrices it concentrates one entry per column in the first row.
For rectangles it spreads entries across rows. The new matrix gets a fresh
FP64 reference using the same random draws as its source.

Calibration selects the program with the lowest geometric mean of its faster
entry's median latency on each input. For each width, the audit looks for two
different patterns from the same source with matching dimensions, nonzero
count and seeds. The three medians for one entry must all beat the other's
on one pattern, with the opposite ordering on the other pattern. This rule
flags widths to probe. It cannot identify the faster path on a new input.
When flagged and the two launches differ, time each once and keep the faster
callable. Otherwise use the native entry.

```sh
python -m experiments.rsi_sparse.decision_eval spmm.jsonl --calls 100
```

Replay accepts JSONL and gzip-compressed JSONL. Only records labeled
`panel="fit"` participate in calibration. Each entry in `times` has three
`[probe_ms, median_ms]` pairs. Round zero selects the winner. Its geometric
mean of the other two medians estimates subsequent calls. The projected
device cost includes every probe and counts the winning output as the first
call. A single entry pays the median estimate for every call. Allocation,
CSR validation, warmup and synchronization are outside this estimate.

`speedup_over` divides each control's projected cost by the policy cost and
takes the geometric mean over matrix-width inputs. `changed` counts decisions
that differ from always probing distinct launches. If every width is flagged,
the two rules coincide. For recordings with additional library entries, pass
their names with `--library` and one of them with `--fallback` to compare the
two choices of second probe for each program across three probe rotations.
