"""Linear softmax cross-entropy, forward + analytic VJP, for TPU v7x (XLA).

Same math as the baseline (materialized [B,V] float32 logits), but the VJP is
written out by hand so that XLA sees far fewer passes over the [B,V] tensor:

  * no scatter of the one-hot cotangent (an iota compare is fused instead),
  * no full [B,V] log-prob tensor just to gather B values from it,
  * no reduction over the scattered cotangent,
  * the logit gradient is produced directly in bf16 (what the MXU consumes),
    halving the bytes written once and read by both backward matmuls,
  * all three matmuls take the bf16 operands directly and accumulate in
    float32 (`preferred_element_type`), so no float32 copies of x / w.

Logits, softmax statistics and the loss stay float32 throughout.
"""

import jax
import jax.numpy as jnp
from jax import lax

_F32 = jnp.float32


def run(x, labels, w):
    vocab = w.shape[1]

    # Forward projection: bf16 MXU operands, float32 accumulation.
    logits = lax.dot_general(
        x, w, (((1,), (0,)), ((), ())), preferred_element_type=_F32
    )  # [B, V] f32

    row_max = jnp.max(logits, axis=1, keepdims=True)  # [B, 1]
    exp_shifted = jnp.exp(logits - row_max)  # [B, V] f32, in (0, 1]
    normalizer = jnp.sum(exp_shifted, axis=1, keepdims=True, dtype=_F32)  # >= 1

    picked = jnp.take_along_axis(logits, labels[:, None], axis=1)  # [B, 1]
    loss = jnp.sum(row_max + jnp.log(normalizer) - picked, dtype=_F32)

    # d loss / d logits = softmax - onehot, emitted in the MXU operand dtype.
    inv_norm = 1.0 / normalizer
    probs = exp_shifted * inv_norm
    is_label = lax.broadcasted_iota(jnp.int32, (1, vocab), 1) == labels[:, None]
    g = jnp.where(is_label, probs - 1.0, probs).astype(w.dtype)  # [B, V]

    # dx = g @ w.T ; dw = x.T @ g  (float32 accumulation, then input dtype).
    dx = lax.dot_general(
        g, w, (((1,), (1,)), ((), ())), preferred_element_type=_F32
    )
    dw = lax.dot_general(
        x, g, (((0,), (0,)), ((), ())), preferred_element_type=_F32
    )
    return loss.astype(_F32), dx.astype(x.dtype), dw.astype(w.dtype)
