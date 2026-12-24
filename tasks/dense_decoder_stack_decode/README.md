# Dense decoder stack, one decode token (megakernel task)

Run one decode token for `batch` sequences through a whole stack of dense decoder layers, as fast as
possible on one TPU v7x device. This is the TPU version of the GPU "megakernel" problem: the work is
small per layer, so the step is bound by streaming every layer's weights from HBM once. A good
solution keeps the weight stream busy across layer boundaries (fetching layer `l+1` while layer `l`
computes) instead of paying a fill and drain per operator. One `pallas_call` for the whole stack is
allowed but not required.

## Contract

```python
def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    ...
    return hidden, new_k, new_v
```

Shapes and dtypes are in `task.json`. Weights are stacked per layer (`[layers, ...]`). The model is
Llama-style: pre-norm RMSNorm (eps 1e-5), grouped-query attention, rotate-half RoPE (theta 500000),
SwiGLU MLP, final RMSNorm. There is no embedding and no LM head: `x` is the new token's embedding.

For each sequence `b`, `seq_lens[b]` tokens are cached and the new token is at position `seq_lens[b]`.
For each layer `l`:

1. `a = rmsnorm(h) * attn_norm[l]`; projections `q = a @ wq[l]`, `k = a @ wk[l]`, `v = a @ wv[l]`.
2. RoPE on `q` and `k` at position `seq_lens[b]`. Return `new_k[l] = k`, `new_v[l] = v` (bf16).
3. Attention of each query head over cached positions `0 .. seq_lens[b]-1` of `k_cache[l, b]` /
   `v_cache[l, b]` (stored post-RoPE) plus the new token itself; query head `h` uses KV head
   `h // (q_heads / kv_heads)`; scale `head_dim ** -0.5`. Slots at or beyond `seq_lens[b]` hold
   garbage and must not be read into the result.
4. `h = h + attn @ wo[l]`; then `f = rmsnorm(h) * ffn_norm[l]`;
   `h = h + (silu(f @ w_gate[l]) * (f @ w_up[l])) @ w_down[l]`.

Finally `hidden = rmsnorm(h) * final_norm` (float32). The residual stream `h` starts as `x` in float32.

**Precision.** Every matmul takes bf16 operands and accumulates in float32: round activations to bf16
right before each projection and before `wo` and `w_down`; round the query to bf16 for the scores and
the softmax probabilities to bf16 before multiplying by values. Norms, RoPE, softmax and the residual
stream are float32. The caches are inputs and are not updated in place; the caller writes `new_k` /
`new_v`.

## Correctness

`reference.py` is float64 NumPy that rounds to bf16 at exactly those points. Every output must have
99.9% of elements within `rtol=atol=0.03` and none beyond 10 times that; outputs have rms near 1, so
this is 3% of their scale. Calibrated on TPU v7x (2026-11-25): the XLA baseline's worst element sits at
0.99 of this bound, because rounding differences compound over 16 layers. Cache slots beyond
each sequence's length are filled with 300.0, so reading them changes the result.

## Baseline and headroom

`baseline.py` is the same step in plain JAX with the layer loop unrolled, so XLA compiles the whole
stack as one program. It is the stronger XLA form: a `lax.scan` over layers
(`tasks/dense_decoder_stack_decode/scan_xla.py`) is about 2x slower. There is no shipped TPU kernel for this
model. On GPUs, published megakernels for the same Llama-3.2-1B shape gain about 1.5x at batch 1 (Hazy
Research). Our TPU megakernels (Kimi-K3, Muse Spark, GLM-5.3-Flash in sglang-torchtpu) rely on the same
mechanism; Kimi-K3's measured 2.1x batch-1 decode gain is for a different model and a 32-device mesh.

**Measured on TPU v7x (one device, JAX 0.12.1, 2026-11-25).** Each step must read 1.946 GB of weights
plus 32 KB of KV cache per cached token (K and V over 16 layers). The same device sustained 2.83 TB/s
in a large copy (read plus write, `validation/hbm_bandwidth.py`), which sets the floor below:

| Workload | Bytes read | XLA baseline | Baseline bandwidth | Floor at 2.83 TB/s | Room |
|---|---:|---:|---:|---:|---:|
| batch 1, 2,000 tokens | 2.01 GB | 1.40 ms | 1.43 TB/s | 0.71 ms | 2.0x |
| batch 8, up to 2,047 tokens | 2.27 GB | 1.93 ms | 1.17 TB/s | 0.80 ms | 2.4x |
| batch 1, 8,000 tokens | 2.21 GB | 1.57 ms | 1.40 TB/s | 0.78 ms | 2.0x |

Fresh-process noise was 2.7%. "Room" is the gap to the copy rate, not a demonstrated speedup: no
kernel has reached it yet, and a pure read stream may do better or worse than a copy.

## Workloads

Two small correctness-only cases (an empty cache, GQA group 4, a full cache), then three timed
Llama-3.2-1B-shaped cases: batch 1 at 2,000 tokens, batch 8 with uneven lengths up to 2,047, and batch 1
at 8,000 tokens. Weights are random (`N(0, 1/fan_in)`); these are not production profiles.

## Rules

- Any JAX or Pallas. Keep the precision contract: no lower-precision weights or accumulators.
- No caching of results across calls; inputs differ between calls (four input sets per workload).
- Do not modify the input caches.
