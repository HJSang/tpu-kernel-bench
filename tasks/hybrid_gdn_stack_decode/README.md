# Hybrid Gated DeltaNet + attention stack, decode (megakernel task)

One decode token per request through the whole 24-layer text stack of a Qwen3.5-2B-shaped model, on
one TPU v7x device. Three of every four layers are Gated DeltaNet (GDN) layers with a fixed-size
recurrent state; every fourth is full attention over a KV cache; every layer ends with a SwiGLU MLP.
Compared with `dense_decoder_stack_decode`, the kernel must also stream each request's recurrent state
(18 MB float32 per request) in and out, so at batch 32 the state traffic is as large as the weights.

## Contract

```python
def run(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
        w_gate, w_up, w_down):
    ...
    return hidden, new_k, new_v, new_conv_state, new_rec_state
```

Shapes are in `task.json`. Layer `i` is attention when `i % 4 == 3` and GDN otherwise; attention
weights are indexed by attention layer (`i // 4`), GDN weights and states by GDN layer.

Each layer: `a = rmsnorm(h) * attn_norm[i]` (eps 1e-6), mixer, `h += mixer_out`, then
`f = rmsnorm(h) * ffn_norm[i]`, `h += (silu(f @ w_gate) * (f @ w_up)) @ w_down`. Finally
`hidden = rmsnorm(h) * final_norm`.

**Attention layer** (Qwen3.5 full attention). `a @ wq` gives, per head, a query then an output gate
(each `head_dim`). Query and key get a per-head RMSNorm (`q_norm`, `k_norm`), then rotate-half RoPE on
their first 64 dims only (partial rotary 0.25, theta 1e7) at position `seq_lens[b]`. The token attends to
cache positions `0 .. seq_lens[b]-1` and to itself (GQA); slots at or beyond `seq_lens[b]` hold
garbage. The attention output is multiplied by `sigmoid(gate)` before `wo`. Return the new K/V rows.

**GDN layer** (Qwen3.5 linear attention, one token):
1. `qkv = a @ w_qkv` (query, key, value blocks: `gdn_kq_heads*128`, `gdn_kq_heads*128`,
   `gdn_v_heads*128`). Append it to the 3 previous rows in `conv_state` (oldest first), apply the
   width-4 depthwise conv `conv_w` and SiLU. The last 3 rows of the window are `new_conv_state`.
2. `q = l2norm(q) / sqrt(128)`, `k = l2norm(k)` per head (eps 1e-6 inside the square root);
   key heads are shared by `gdn_v_heads / gdn_kq_heads` value heads.
3. `beta = sigmoid(a @ w_b)`, `g = exp(-exp(a_log) * softplus(a @ w_a + dt_bias))` per value head.
4. With state `S` [k_dim, v_dim]: `v' = beta * (v - g * k S)`, `o = g * q S + (q . k) v'`,
   `S' = g * S + k^T v'` (= `new_rec_state`).
5. `out = (rmsnorm(o) * o_norm * silu(a @ w_z)) @ w_out`, RMSNorm per value head.

**Precision.** Weights and caches are bf16. Activations are float32 and are rounded to bf16 only as
the operand of a weight matmul (accumulate in float32), plus the attention probabilities. New K/V rows
are bf16; conv and recurrent states stay float32. The GDN recurrence (steps 2-4) is float32.

## Correctness

`reference.py` is float64 NumPy. Each output must have 99.9% of elements within `rtol=atol=0.03` and
none beyond 10 times that; `new_rec_state` uses `atol=0.002` (its elements are about 0.05). Calibrated
on TPU v7x (see `task.json` coverage).

## Baseline and size

`baseline.py` is plain JAX with the layers unrolled. Per step it reads 2.74 GB of layer weights, plus
per request 18 MB of recurrent state (read and written) and the KV cache of 6 attention layers (12 KB per
token). At the device's measured 2.83 TB/s copy rate that is a floor of about 1 ms at batch 1 and
about 1.5 ms at batch 32 (estimate).

## Workloads

Two correctness-only cases (an empty cache with one hybrid block; two blocks with a full cache), then
three timed Qwen3.5-2B-shaped cases: batch 1 at 4,000 tokens, batch 8 with uneven contexts, and batch
32 at up to 1,024 tokens. Weights and states are random; these are not production profiles.

Not modeled: MRoPE sections (text-only positions make them plain RoPE), the multi-token-prediction
head, prefill.

## Rules

- Any JAX or Pallas. Keep the precision contract.
- No caching across calls; four different input sets per workload.
- Do not modify the input caches or states; return new states.
