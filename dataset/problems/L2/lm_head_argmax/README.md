# LM head and greedy argmax (L2)

Compute `logits = hidden @ lm_head` with float32 accumulation. The weight is stored
`[hidden_size, vocab]` (transposed from HF `nn.Linear`), with no bias. Unlike HF's materialized bf16
logits, this greedy-sampling contract selects directly from the **float32-accumulated logits**, with
no bf16 rounding before argmax. Return the lowest token id on an exact tie and the selected logit in
float32.

For each row, let `gap = best_logit - second_best_logit`. If `gap < 2e-4`, the reference returns NaN
for both `tokens` and `max_logit` at that row; the harness ignores those elements. Solutions still
return their ordinary int32 id and float32 logit.

```python
def run(hidden, lm_head):  # bf16 [batch,hidden_size], bf16 [hidden_size,vocab]
    return tokens, max_logit  # int32 [batch], float32 [batch]
```

Workloads: correctness-only batch 5 with vocabulary 1000; Qwen3-4B (2560 x 151936) at decode batches
1 and 64; Llama-3.1-8B (4096 x 128256) at decode batch 64. Token tolerance is exact. Max-logit
tolerance `rtol=atol=0.02`, 99.9%, provisional.
