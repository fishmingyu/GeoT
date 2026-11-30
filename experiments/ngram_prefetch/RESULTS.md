# MTP-guided prefetch for n-gram embedding tables: hit rate

N-gram embedding tables (Qwen3.8-Flash-Next: one layer at layer 2, 51B
parameters held off the accelerator; DeepSeek Engram: hashed 2/3-gram
lookups) are indexed by the n-grams ending at the current token, so a
step's rows are known only once its token is sampled. SlackTier
(arXiv 2611.13413) places the DeepSeek-V4.1 tables across GPU cache,
host DRAM and NVMe and issues all lookups at step start; it reports a
0.3 ms window for the early table. The multi-token-prediction head already
predicts token t+2 after step t, so rows for its top-k candidates could be
read a full decode step ahead.

`mtp_hit_rate.py` measures that hit rate with Qwen3.5-9B's own MTP head
on the 48 greedy decode traces of `experiments/sparse_attn/decode_steps.py`
(96 generated tokens each after 12.5K-16.4K-token prompts). The MTP layer
is checked to be causal (changing later inputs leaves earlier outputs
bit-identical). The input order fc([norm(embed), norm(hidden)]) gave top-1
1.00 on the first context and the reverse order 0.00; RoPE position j or
j+1 made no difference there.

| Task | top-1 | top-2 | top-4 | top-8 |
| --- | --- | --- | --- | --- |
| agent | 0.934 | 0.978 | 0.985 | 0.992 |
| chat | 0.872 | 0.951 | 0.982 | 0.991 |
| kg | 0.911 | 0.977 | 0.997 | 0.998 |
| multidoc | 0.942 | 0.986 | 1.000 | 1.000 |

Prefetching the rows of the top-4 candidates would cover 98-100% of greedy
decode steps at 4x the row reads. Caveats: greedy decoding only (sampling
lowers the hit rate); most non-agent generations are the start of a
thinking section; the MTP head is Qwen3.5-9B's, not Qwen3.8-Flash-Next's.
This is an I/O-scheduling result with no GeoT kernel in it, and MTP
drafts are already used for speculative decoding, so the idea is a natural
extension rather than a new mechanism.
