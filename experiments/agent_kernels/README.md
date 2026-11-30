# Frozen agent-generated SpMM kernels

Copies of the kernels frozen by the agent search run in this repository's
working tree (`paper/evidence/frozen_spmm_v1`, `paper/evidence/frozen_spmm_30b`),
kept here so `experiments/eval_agent_spmm.py` can be rerun from a checkout.
Each file defines `launch(inputs, outputs, shape)` with
inputs = (rowptr, row, col, val, x).

| File | SHA-256 (prefix) | Origin |
| --- | --- | --- |
| `seed_row_split.py` | 2a94148dc70e01eb | common seed: FP32 row-parallel CSR SpMM, 16 nonzeros x 32 features per step |
| `ddot_qwen25coder7b.py` | 1c85002af43e7a3c | ddot with a local Qwen2.5-Coder-7B-Instruct, greedy, 3 calls, fit on 6 ogbn-products blocks (30 shapes); all 3 proposals were this file (32 nonzeros per step), 0.75x the seed's source latency. KernelAgent with the same model accepted no proposal and fell back to the seed |
| `ddot_qwen3coder30b.py` | fa3b0dc485506220 | ddot with Qwen3-Coder-30B-A3B, same budget, started from the fastest library choice; one row per program over all F features, 128 nonzeros per step |
