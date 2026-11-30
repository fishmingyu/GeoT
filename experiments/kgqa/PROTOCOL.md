# Zero-shot KGQA prefill feasibility

The primary contrast is entity-incidence prefill versus dense causal prefill. Both arms use the same frozen Qwen2.5-7B-Instruct checkpoint, prompt tokens, positions and greedy dense KV-cache decoding, with up to 24 generated tokens. Use all 256 hash-selected questions from the 1,628-question WebQSP test split. Use the separate validation split only to check implementation. Select up to 160 triples from the published RoG-WebQSP question graph using supplied topic entities, BGE relation similarity and graph proximity. Neither gold answers nor answer entities enter ranking or serialization. Cap prompts at 3,072 tokens, drop whole lower-ranked triples and order the retained triples by a deterministic question-specific hash.

All prompt prefixes are causal and visible. The question and assistant readout at the end can see all earlier tokens. All tokens within a triple retain causal visibility. The triple-neighbor arm additionally links entire triples that share either endpoint. The incidence arm only links endpoint tokens referring to the same entity across triples. The rewired control cyclically shifts the permitted earlier evidence positions within each triple, preserving the number of visible keys for every token. The closed-book arm removes the evidence. It measures the model's ability to answer these questions from its parameters. Normalize case, whitespace, punctuation and standalone English articles, then compare the entire predicted answer with any supplied gold answer. Report the exact-one-answer hit rate, paired 95% question-bootstrap intervals, and dense-to-sparse losses and gains. Report exact-set coverage of at least one gold entity separately.

Count logical token pairs against the unpadded causal triangle including instructions and question readout. Separately report the fraction of 128-by-128 causal tiles touched, token-weighted density, and per-question quantiles. A candidate for kernel follow-up should have median full-prompt density at most 5% and a paired 95% accuracy-difference lower bound of at least -3 percentage points. A graph-specific quality claim additionally needs evidence over the equally sparse rewiring control. These are pilot decision thresholds. This study applies no graph restriction to generated decode tokens. It does not test cross-request KV reuse.

Before collecting test predictions, designate an exploratory mask-density sensitivity calculation on the first 64 hash-selected test questions, retaining up to 512 triples at an 8,192-token cap. Compare these same questions under the primary cap. This CPU calculation measures how much longer evidence can dilute the fixed prompt overhead. The primary quality decision uses the original 256 questions and cap.

## Reproduction

The experiment used Python 3.11, PyTorch 2.9.0+cu128, Transformers 4.57.3, PyArrow 23.0.1, pandas 2.3.0, and one H100 PCIe. Preparation and density calculations run on CPU. The model and the retrieval encoder are pinned in `prepare.py`. The standard Hugging Face cache and `HF_HUB_OFFLINE` are supported. Run from the repository root on an idle GPU.

```bash
KG=experiments/kgqa
OUT=results/kgqa
python "$KG/prepare.py" --download --data "$OUT/data" --split validation --n 8 --out "$OUT/validation.json"
python "$KG/prepare.py" --download --data "$OUT/data" --split test --n 256 --out "$OUT/test.json"
python "$KG/run.py" --panel "$OUT/validation.json" --out "$OUT/validation_checked" --batch 2 --limit 2 --verify
python "$KG/run.py" --panel "$OUT/test.json" --out "$OUT/test_run" --batch 4
python "$KG/analyze.py" "$OUT/test_run" --out "$OUT/analysis"
python "$KG/prepare.py" --data "$OUT/data" --split test --n 64 --facts 512 --out "$OUT/long.json"
python "$KG/density_study.py" --primary "$OUT/test.json" --long "$OUT/long.json" --out "$OUT/analysis/length_sensitivity.csv"
```

Each question and mask has an atomic output file. The evaluator resumes an interrupted run in the same output directory when its manifest matches. For validation, `--verify` compares the batched, padded FlexAttention prefill against an independent, unpadded additive-mask SDPA implementation. The first two steps of cached batched decode are compared against an independent per-example cache using the same previous token. Predictions use deterministic greedy decoding with BF16 weights. Close logits can yield different argmaxes across GPU implementations.

The geometry check found that only the longer cap reached a median density below 5%. Before scoring any test-set incidence predictions, add an exploratory frozen-model comparison on the same 64 long prompts (dense, incidence and matched rewiring, batch size two). Keep the primary decision procedure and gold scoring unchanged. Compare lengths using the same 64 question IDs. The 64-question intervals are descriptive and do not replace the 256-question comparison.

```bash
python "$KG/run.py" --panel "$OUT/long.json" --out "$OUT/long_run" --cap 8192 --batch 2 --arms dense incidence rewired
python "$KG/analyze.py" "$OUT/long_run" --out "$OUT/long_analysis"
```
