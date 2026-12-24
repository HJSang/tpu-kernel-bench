# Dense decoder stack, speculative verify with LM head (megakernel task)

Verify `rows` draft tokens per request in one step: run them through a 16-layer dense decoder stack,
then the LM head and a greedy argmax, on one TPU v7x device. This is the step our GLM-5.3-Flash and
Kimi-K3 megakernels run for speculative decoding (MTP / DSpark verify). Compared with
`dense_decoder_stack_decode` it adds a block of rows that attend causally to each other, and a 128,256 x
2,048 LM head (0.5 GB) whose weights must also stream from HBM.

## Contract

```python
def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    ...
    return hidden, tokens, new_k, new_v
```

Shapes are in `task.json`. `x[b, t]` is the embedding of row `t` of request `b`, at position
`seq_lens[b] + t`. The layer is the same Llama-style layer as `dense_decoder_stack_decode` (RMSNorm eps
1e-5, GQA, rotate-half RoPE theta 500000, SwiGLU), except for attention: row `t` attends to cached
positions `0 .. seq_lens[b]-1` and to new rows `0 .. t` of the same request (causal within the block).
Cache slots at or beyond `seq_lens[b]` hold garbage.

After the last layer, `hidden = rmsnorm(h) * final_norm`, `logits = hidden @ lm_head`, and
`tokens = argmax(logits)` (lowest token id on equal values). Return `hidden` (float32), `tokens`
(int32), and every layer's new K/V rows (bf16). Accepting or rejecting drafts is host logic and not
part of the task.

**Precision.** Weights and caches are bf16; activations stay float32, and every matmul multiplies a
float32 activation by a bf16 weight at full float32 precision (on TPU: `Precision.HIGHEST`). Only the
new K/V rows are rounded to bf16, and rows attend to them after that rounding. Float32 activations are
required because `tokens` is an argmax: with bf16 activations, rounding differences compound over 16
layers and would flip near-tied argmaxes.

## Correctness

`reference.py` is float64 NumPy. `hidden`, `new_k` and `new_v` must have 99.9% of elements within
`rtol=atol=0.01` and none beyond 10 times that (calibrated on TPU v7x; see `task.json` coverage). `tokens` must match
exactly, except rows whose two best logits are within 2e-4: the reference returns NaN there and the
harness does not compare them.

## Baseline and size

`baseline.py` is plain JAX with the layers unrolled. Per step it reads 1.95 GB of layer weights plus
0.53 GB of LM head plus the KV cache; on this device a copy sustains about 2.83 TB/s
(`dense_decoder_stack_decode` README), so about 0.9 ms is a floor estimate.

## Workloads

Two correctness-only cases (an empty cache, and a full cache with rows past its end), then three timed
Llama-3.2-1B-shaped cases: 4 rows and 8 rows for one request at 2,000 cached tokens, and 4 requests x 8
rows with uneven prefixes. Weights are random; these are not production profiles.

## Rules

- Any JAX or Pallas. Keep the precision contract.
- No caching across calls; four different input sets per workload.
- Do not modify the input caches.
