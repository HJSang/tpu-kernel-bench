# Gemma-3-27B sliding decoder layer, prefill (L3)

Run one text-only sliding-attention decoder layer, with no cache, embedding, final norm, or LM head.
Weights are `[in, out]` (transposed from HF `nn.Linear`). All inputs and outputs are bf16.

```python
def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    return hidden, k, v
```

`x` and `hidden` are `[batch,tokens,5376]`; `k` and `v` are `[batch,tokens,16,128]`.
For each token, with positions `0..tokens-1`:

1. `a = rmsnorm(x, input_norm)`. Every Gemma norm computes in float32 and returns
   `bf16(normalized * (1 + weight))`, with epsilon `1e-6`.
2. `q = a @ wq`, `k = a @ wk`, `v = a @ wv`, with 32 query heads and 16 KV heads of width 128.
   Apply separate per-head `q_norm` and `k_norm` (V is not normalized).
3. Apply full-width rotate-half RoPE with local theta 10000 and no scaling. Return this post-RoPE `k`
   and the projected `v`.
4. Query head `h` uses KV head `h//2`. Scores are scaled by `1/sqrt(168)`, not `1/sqrt(128)`.
   The causal sliding mask permits `query-1023 <= key <= query`: exactly 1024 positions including
   the current token. Softmax is computed in float32 and rounded to bf16 before multiplying by V.
5. Project the concatenated 32 heads with `wo`, apply `post_attention_norm`, then add the input residual.
6. Apply `pre_ffn_norm`, then `down(gelu_tanh(gate(m)) * up(m))` with intermediate width 21504 and
   `gelu_tanh(g) = 0.5*g*(1+tanh(sqrt(2/pi)*(g+0.044715*g^3)))`.
7. Apply `post_ffn_norm` before adding the second residual. There are four layer norms total and no biases.

Every matmul has bf16 operands and float32 accumulation; linear outputs and bf16 elementwise results are
rounded to bf16 as in HF. The residual stream is bf16. The reference loops over attention heads and chunks
MLP tokens to bound CPU memory. Workloads are 1100-token correctness-only, then 4096- and 8192-token
prefills. Tolerance is `rtol=atol=0.03`, 99% of elements, calibrated on TPU v7x (see `task.json`
coverage).
