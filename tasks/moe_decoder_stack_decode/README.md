# MoE decoder stack, one decode token (megakernel task)

Run one decode token for `batch` sequences through a stack of Mixture-of-Experts decoder layers on one
TPU v7x device. Like `dense_decoder_stack_decode`, the step is bound by reading weights from HBM, but
here only the experts the router picks are needed: at batch 1 a layer touches 8 of its 128 experts. A
good solution streams exactly those experts, for the next layer too, while the current one computes.
This is the mechanism behind our Kimi-K3 and Muse Spark megakernels, which stream selected expert slabs
through an asynchronous ring.

## Contract

```python
def run(x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate, w_up, w_down):
    ...
    return hidden, new_k, new_v
```

Shapes and dtypes are in `task.json`; weights are stacked per layer, experts per layer. `topk_slots`
carries no data: its length is `k` (the number of experts per token). The layer is Qwen3-MoE style:

1. `a = rmsnorm(h) * attn_norm[l]` (eps 1e-6); `q = a @ wq[l]`, `k = a @ wk[l]`, `v = a @ wv[l]`.
2. Per-head RMSNorm of `q` and `k` over `head_dim` with weights `q_norm[l]`, `k_norm[l]`, then
   rotate-half RoPE (theta 1,000,000) at position `seq_lens[b]`. Return `new_k[l] = k`, `new_v[l] = v`.
3. Attention exactly as in `dense_decoder_stack_decode`: cached positions `0 .. seq_lens[b]-1` plus
   the new token; query head `h` uses KV head `h // (q_heads / kv_heads)`; scale `head_dim ** -0.5`.
   Unused cache slots hold garbage. Then `h = h + attn @ wo[l]`.
4. `f = rmsnorm(h) * ffn_norm[l]`. Router: `p = softmax(f @ w_router[l])` over experts; pick the `k`
   experts with the largest `p` (lowest expert id on equal values); weights `p_i / sum of the k`.
5. For each picked expert `e`: `y_e = (silu(f @ w_gate[l, e]) * (f @ w_up[l, e])) @ w_down[l, e]`;
   `h = h + sum_i weight_i * y_(e_i)`.

Finally `hidden = rmsnorm(h) * final_norm` (float32). The residual stream starts as `x` in float32.

**Precision.** Weights and caches are bf16; activations stay float32 and every matmul multiplies a
float32 activation by a bf16 weight at full float32 precision (on TPU: `Precision.HIGHEST`), with
float32 accumulation. Only `new_k` and `new_v` are rounded to bf16, and the new token attends to its own
K/V after that rounding, as it would through the cache. This differs from `dense_decoder_stack_decode`
on purpose (see below). The step is bound by reading bf16 weights, so the extra MXU passes cost little.

## Correctness and routing ties

`reference.py` is float64 NumPy. Every compared output element must be within `rtol=atol=0.01` for
99.9% of elements, none beyond 10 times that (calibrated on TPU v7x; see `task.json` coverage).

Top-k routing is a discrete choice: if the 8th and 9th experts are nearly tied, a correct solution can
pick the other one, and that changes the token's output by far more than any tolerance. Two things
keep the check fair:
- **Float32 activations.** With bf16 activations, rounding differences compound across layers and
  would move router logits by about 1e-3 of their scale, enough to flip roughly one routing decision in
  ten. With float32 activations the drift is about 1e-6 of the scale.
- **Tied tokens are not compared.** If a token's gap between the 8th and 9th router logit is below
  2e-4 at some layer, the reference returns NaN for every output that depends on that choice (that
  token's hidden state and its K/V rows from later layers); the harness skips NaN reference elements.
  Router logits have a standard deviation of about 1.5, so this affects well under 1% of tokens, and a
  solution cannot know in advance which ones.

Every one of the 8 experts carries real weight (no near-one-hot routing), so a solution that skips
experts fails.

## Baseline

`baseline.py` is plain JAX with the layers unrolled; each token gathers its 8 experts' weights and
multiplies them, the usual decode approach. At batch 32 that gathers 256 expert copies per layer
(2.4 GB) where reading all 128 experts once is 1.2 GB, so a dense all-experts form may be the stronger
XLA floor there; measure both before admission.

Expert weights per layer are 1.21 GB, attention weights 38 MB. At batch 1 the step needs about 8 of 128
experts per layer: 8 layers read about 0.6 GB of expert weights plus 0.3 GB of attention weights and the
KV cache (estimate).

## Workloads

Two small correctness-only cases, then three timed ones built from 8 of Qwen3-30B-A3B's 48 layers at its
public config shapes (hidden 2048, 32 query and 4 KV heads of 128, 128 experts, top-8, expert width 768):
batch 1, batch 8, and batch 32. Weights are random; these are not production profiles. Eight layers keep
four input sets within device memory (about 10 GB each).

## Rules

- Any JAX or Pallas. Keep the precision contract.
- No caching across calls; four different input sets per workload.
- Do not modify the input caches.
