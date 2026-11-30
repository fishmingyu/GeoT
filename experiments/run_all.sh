#!/usr/bin/env bash
# Reproduce the v2 E0 / E1-proxy results in experiments/RESULTS.md.
#
#   QWEN35_PATH=<local Qwen3.5-35B-A3B snapshot> TF5_PATH=<dir with transformers>=5> \
#       bash experiments/run_all.sh
#
# Steps (each skipped when its output already exists):
#   1. MoE routing traces of Qwen3.5-35B-A3B on four text domains (needs transformers >= 5)
#   2. E0 for graph SpMM, MoE grouped GEMM, decode attention
#   3. E1 proxy (tune on A, measure on B) for the plan's drift pairs
#   4. Roofline: each workload as a fraction of the measured HBM / FLOP ceiling
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_ID="Qwen/Qwen3.5-35B-A3B"
MODEL_PATH="${QWEN35_PATH:-$MODEL_ID}"
OUT="${OUT:-results}"
mkdir -p data/traces "$OUT"

# 1. routing traces ---------------------------------------------------------
for d in code math chat multilingual; do
  f="data/traces/qwen35_35b_a3b_${d}.npz"
  [ -f "$f" ] && continue
  mt=2048; [ "$d" = chat ] && mt=1024
  PYTHONPATH="${TF5_PATH:-}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" \
    python experiments/collect_moe_routing.py --model "$MODEL_ID" --model-path "$MODEL_PATH" \
      --domain "$d" --max-tokens "$mt" --max-total-tokens 200000 --out "$f"
done

# 2. E0 ---------------------------------------------------------------------
[ -f "$OUT/e0_spmm/summary.json" ] || \
  python experiments/e0_oracle.py spmm --scale small --ogb ogbn-arxiv ogbn-products --crystals --spatial-order \
    --out "$OUT/e0_spmm"

[ -f "$OUT/e0_moe/summary.json" ] || \
  python experiments/e0_oracle.py moe --no-synthetic --trace data/traces/qwen35_35b_a3b_*.npz \
    --phase prefill decode --layers 0 13 26 39 --per-setting 2 --out "$OUT/e0_moe"

[ -f "$OUT/e0_attn/summary.json" ] || \
  python experiments/e0_oracle.py attn --source sharegpt swe-agent --tokenizer "$MODEL_PATH" \
    --per-source 20 --out "$OUT/e0_attn"

# 3. E1 proxy ---------------------------------------------------------------
python experiments/e1_drift.py "$OUT/e0_spmm/table.csv" \
  --pair 'id:ogbn-products->crystal|radius' --pair 'id:ogbn-products->bipartite' \
  --pair 'ogb->crystal' --pair 'crystal->ogb' --pair 'powerlaw->crystal|radius'
python experiments/e1_drift.py "$OUT/e0_moe/table.csv" \
  --pair 'chat/prefill->code/decode' --pair 'chat->code' --pair 'code->multilingual' \
  --pair 'prefill->decode' --pair 'decode->prefill'
python experiments/e1_drift.py "$OUT/e0_attn/table.csv" \
  --pair 'sharegpt->swe-agent' --pair 'swe-agent->sharegpt'

# 4. Roofline: fraction of the measured hardware ceiling ---------------------
python experiments/roofline.py "$OUT/e0_spmm/table.csv" "$OUT/e0_moe/table.csv" "$OUT/e0_attn/table.csv" \
  --peaks "$OUT/peaks.json" --out "$OUT/roofline.json"
