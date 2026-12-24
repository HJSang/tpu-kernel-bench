"""gpt-oss router: bf16 Linear (f32 accumulation), top-4, softmax over the selected logits.

The GEMM and the top-k stay on the baseline's XLA path (the prefill is bound by reading x from HBM).
For small token counts, where per-op overhead dominates the device time, the softmax (max-reduce, exp,
sum-reduce, divide: four materialized steps) is rewritten as one fusible reduce,
w_j = 1 / sum_i exp(t_i - t_j). The large prefill keeps the baseline program unchanged.
"""
import jax
import jax.numpy as jnp

K = 4
PAIRWISE_MAX_TOKENS = 1024  # 16 exps per row: only worth it while the per-op overhead dominates


def run(x, w, b):
    tokens = x.shape[0]
    logits = (jnp.dot(x, w, preferred_element_type=jnp.float32)
              + b.astype(jnp.float32)).astype(jnp.bfloat16)
    top, ids = jax.lax.top_k(logits, K)
    t = top.astype(jnp.float32)
    if tokens <= PAIRWISE_MAX_TOKENS:
        # w[r, j] = 1 / sum_i exp(t[r, i] - t[r, j]); an overflow to inf gives the correct limit 0.
        ti = jax.lax.broadcast_in_dim(t, (tokens, K, K), (0, 2))
        tj = jax.lax.broadcast_in_dim(t, (tokens, K, K), (0, 1))
        weights = 1.0 / jnp.sum(jnp.exp(ti - tj), axis=-1)
    else:
        # Large token counts: the baseline's own path (HBM-bound GEMM; nothing here is known to beat it).
        weights = jax.nn.softmax(t, axis=-1)
    return ids.astype(jnp.int32), weights.astype(jnp.bfloat16)
