# Qwen3.5-27B Gated DeltaNet decoder layer, decode (L3)

One token through one complete Qwen3.5-27B **linear-attention** decoder layer, including both residual
paths and the dense MLP. All weights are stored `[in,out]` (transposed from HF `nn.Linear`). Activations
and weights are bf16; convolution and recurrent states are float32. Every linear accumulates in float32
and returns bf16. Ordinary residual additions are bf16.

```python
def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down):
    return hidden_out, new_conv_state, new_rec_state
```

`hidden` is `[B,5120]`, `conv_state` is `[B,3,10240]` (three raw previous QKV rows, oldest first), and
`rec_state` is `[B,48,128,128]`. Projection widths are QKV 10240, Z 6144, and B/A gates 48. The packed
QKV channel blocks are `[Q 2048 | K 2048 | V 6144]`. MLP widths are 5120 -> 17408 -> 5120.

The forward order is:

1. `n = RMS(hidden)` where decoder RMS is
   `bf16(f32(hidden) * rsqrt(mean(f32(hidden)^2)+1e-6) * (1+f32(input_norm)))`.
2. Compute bf16 `qkv = n@w_qkv`, `z = n@w_z`, `b = n@w_b`, and `a = n@w_a`. Append `qkv` to the
   history and cast the four-row window to bf16. Apply depthwise causal convolution with `conv_w[c,r]`
   multiplying row `r`, then SiLU. `new_conv_state` is the last three **raw, pre-convolution, pre-SiLU**
   rows, converted back to float32.
3. Split/reshape Q,K to 16 heads and V to 48 heads. Repeat each Q/K head into three consecutive value
   heads (`repeat_interleave`, head `h` -> `3h,3h+1,3h+2`). In float32, L2-normalize Q and K with eps
   1e-6, then scale Q by `1/sqrt(128)`. Compute `beta = bf16(sigmoid(b))`, then float32
   `g = -exp(f32(a_log)) * softplus(f32(a)+f32(dt_bias))`.
4. For each value head, with float32 state `S`:
   `S *= exp(g)`; `delta = beta * (v - k@S)`; `S += outer(k,delta)`; `o = q@S`.
   Return this updated `S` as `new_rec_state`. Cast `o` to bf16.
5. Per 128-wide value head, apply Qwen3.5's gated norm in HF order: normalize `o` in float32, cast the
   normalized value to bf16, multiply by bf16 `o_norm` (this norm uses **weight, not 1+weight**), multiply
   by `silu(f32(z))`, and cast to bf16. Flatten to 6144, apply `w_out`, and add the first residual.
6. Apply `post_norm` using the same `1+weight` decoder RMS form, compute
   `(silu(n@w_gate) * (n@w_up)) @ w_down`, and add the second residual. Return bf16 `hidden_out`.

The odd correctness case has batch 3; timed workloads are decode batches 8 and 64. Tolerance is
`rtol=atol=0.03`, 99.9% of elements, with recurrent-state `atol=0.003`. Provisional.
