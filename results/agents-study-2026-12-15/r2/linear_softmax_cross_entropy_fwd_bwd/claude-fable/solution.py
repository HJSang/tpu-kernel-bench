"""Linear softmax cross-entropy, forward + analytic VJP, for TPU v7x (XLA).

The baseline is bound by passes over the [B, V] logit tensor (HBM traffic and
VPU work), not by the MXU.  This version keeps those passes to a minimum:

  1. logits = x @ w                 bf16 operands straight into the MXU, f32 out
  2. m      = max(logits)           per row
  3. e      = exp(logits - m)       the only exp pass, f32
  4. s      = sum(e)                per row
  5. g      = bf16(e / s - onehot)  rounded once, written at 2 bytes/element
  6. dx = g @ w^T, dw = x^T @ g     bf16 operands, f32 accumulation

No autodiff: no log-prob tensor, no [B, V] scatter, no f32 copies of x / w,
and the two gradient matmuls read a bf16 operand instead of an f32 one.
"""

import jax
import jax.numpy as jnp
from jax import lax

_F32 = jnp.float32
_BF16 = jnp.bfloat16


def _dot(a, b, lhs_axis, rhs_axis):
    return lax.dot_general(
        a, b, (((lhs_axis,), (rhs_axis,)), ((), ())), preferred_element_type=_F32
    )


def run(x, labels, w):
    vocab = w.shape[1]
    labels = labels.astype(jnp.int32)
    idx = labels[:, None]

    # 1. logits: exact products of the bf16 inputs, accumulated in f32.
    logits = _dot(x, w, 1, 0)

    # 2-4. stable softmax pieces with a single exp pass.
    row_max = jnp.max(logits, axis=1, keepdims=True)
    e = jnp.exp(logits - row_max)
    s = jnp.sum(e, axis=1, keepdims=True, dtype=_F32)  # >= 1

    picked = jnp.take_along_axis(logits, idx, axis=1, mode="promise_in_bounds")
    loss = jnp.sum(row_max + jnp.log(s) - picked, dtype=_F32)

    # 5. g = softmax - onehot in f32, rounded once to bf16 for the MXU.
    p = e * (1.0 / s)
    onehot = lax.broadcasted_iota(jnp.int32, (1, vocab), 1) == idx
    g = jnp.where(onehot, p - 1.0, p).astype(_BF16)

    # 6. gradients: bf16 operands, f32 accumulation, one rounding on the way out.
    dx = _dot(g, w, 1, 1)  # [B, H] = g @ w^T
    dw = _dot(x, g, 0, 0)  # [H, V] = x^T @ g

    return loss.astype(_F32), dx.astype(x.dtype), dw.astype(w.dtype)
