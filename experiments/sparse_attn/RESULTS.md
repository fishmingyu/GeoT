# Block-sparse attention selections: how reusable are they, and on what does it depend?

Trained block-sparse attention in recent models (InfLLM-v2 in MiniCPM4,
CSA / HCA in DeepSeek-V4, CSA2 in DeepSeek-V4.1-Flash, which shares top-k
indices across layers) compresses keys with a segment reduction, scores the
compressed keys with the query and attends to the top-k blocks. Recomputing
the selection costs a scan over all compressed keys every decode step and
layer; reusing an earlier selection (previous step, previous layer) skips
that scan but may miss attention mass. `selection_structure.py` measures
how much, on real queries and keys.

## Setup

- Model: Qwen3.5-9B (8 full-attention layers, 16 query / 4 KV heads, head
  dim 256). It is **not** trained with sparse attention, so the InfLLM-v2
  default rule is applied training-free: mean of K over 32-token windows
  with stride 16, window softmax scores summed over the query heads of a KV
  head, max-pooled to 64-token blocks, top-64 blocks including block 0 and
  the two most recent blocks.
- Contexts: exactly 16,384 tokens; 12 per task type. agent = SWE-agent
  trajectories, chat = concatenated ShareGPT conversations, multidoc =
  HotpotQA paragraphs with distractors + question, kg = serialized WebQSP
  triples + question. The last 32 positions act as teacher-forced decode
  steps.
- Recall = share of the true attention mass (mean over the query heads of a
  KV head) that falls in the selected blocks.

## Results (`results/sparse_attn/selection_qwen35_9b_16k`)

| Task | Fresh selection | Reuse previous step | Reuse previous layer | Best 64 blocks |
| --- | --- | --- | --- | --- |
| agent | 0.804 | 0.656 | 0.751 | 0.874 |
| chat | 0.909 | 0.890 | 0.896 | 0.945 |
| kg | 0.781 | 0.748 | 0.753 | 0.857 |
| multidoc | 0.843 | 0.808 | 0.814 | 0.899 |

(The previous-layer column compares against the layer-shared selection,
whose fresh recall is 0.792 / 0.906 / 0.776 / 0.837.)

Recall lost by reusing the previous step's selection, mean over contexts
with a 95% bootstrap interval: agent 0.148 [0.102, 0.199], chat 0.019
[0.008, 0.034], kg 0.034 [0.029, 0.039], multidoc 0.035 [0.028, 0.042].
Per context it ranges from 0.023 to 0.31 within agent alone. By layer, the
agent loss is 0.19-0.22 in layers 11-23 and 0.02-0.09 in the first and
last full-attention layers. Reusing older selections (4 or 16 steps) costs
little beyond the first step. Reusing the previous layer's selection loses
less than reusing the previous step on agent contexts (0.041 vs. 0.148) and
about the same elsewhere.

## What this means

Whether a selection can be reused is decided by the task, the individual
request and the layer, so a fixed reuse schedule (every step, every k
steps, always share across layers) is either wasteful on chat-like contexts
or lossy on agent contexts. A runtime policy that measures drift per
request and layer could recompute only where it matters.

Caveats: training-free selection on a dense-trained model; teacher-forced
positions on human or tool text rather than the model's own generations;
one context length. A model trained with sparse attention (MiniCPM4.1-8B,
InfLLM-v2) is the next check.
