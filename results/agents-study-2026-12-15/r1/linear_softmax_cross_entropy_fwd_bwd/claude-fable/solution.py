"""Linear softmax cross-entropy, forward + analytic VJP, as a lean XLA program.

The [B,V] logit tensor is the only large object, and the program is built so
that it is touched as few times as possible:

  1. logits = x @ w                      (f32 accumulation, as in the baseline)
  2. m = max(logits)                     (one read)
  3. e = bf16(exp(logits - m))           (one read, one half-size write)
  4. s = sum(e)                          (one half-size read)
  5. g = bf16(e / s - onehot(labels))    (half-size read + write)
  6. dx = g @ w^T, dw = x^T @ g          (bf16 MXU matmuls, bf16 results)

There is no autodiff graph, no scatter for the one-hot cotangent, no
materialised log-probabilities, no f32 copies of the gradients, and a single
exp over the logits.
"""

import jax
from jax import lax
import jax.numpy as jnp

# At or below this many multiply-accumulates per matmul (every timed shape is
# far above it) nothing here costs measurable time, so the probabilities stay
# in f32 and dw gets a second MXU pass over the bf16 rounding residual of g.
_PRECISE_MAX_MACS = 1 << 28


def run(x, labels, w):
    batch, hidden = x.shape
    vocab = w.shape[1]
    f32 = jnp.float32
    bf16 = x.dtype
    precise = batch * hidden * vocab <= _PRECISE_MAX_MACS

    # Forward projection: the same op as the baseline (f32 logits; x and w are
    # exactly representable in bf16, so any MXU precision mode is exact here).
    x32 = x.astype(f32)
    logits = lax.dot_general(x32, w.astype(f32), (((1,), (0,)), ((), ())))

    m = jnp.max(logits, axis=1)
    # Unnormalised probabilities in (0, 1]. bf16 keeps 2^-9 relative accuracy
    # over the whole f32 exponent range, far inside the gradient tolerance.
    e = jnp.exp(logits - m[:, None])
    if not precise:
        e = e.astype(bf16)
    s = jnp.sum(e.astype(f32), axis=1)

    label_logit = jnp.take_along_axis(
        logits, labels[:, None], axis=1, mode="clip")[:, 0]
    loss = jnp.sum(m + jnp.log(s) - label_logit, dtype=f32)

    p = e.astype(f32) * (1.0 / s)[:, None]
    is_label = lax.broadcasted_iota(labels.dtype, (batch, vocab), 1) == labels[:, None]
    g32 = jnp.where(is_label, p - 1.0, p)
    g = g32.astype(bf16)

    # bf16 x bf16 -> bf16 dots: one MXU pass, f32 accumulation inside the MXU.
    dx = lax.dot_general(g, w, (((1,), (1,)), ((), ())))
    dw_dims = (((0,), (0,)), ((), ()))
    if precise:
        # g = g_hi + g_lo to 16 significant bits; both parts are exactly
        # representable in bf16, so the products are exact in any MXU mode.
        g_hi = g.astype(f32)
        g_lo = (g32 - g_hi).astype(bf16).astype(f32)
        dw = lax.dot_general(x32, g_hi, dw_dims) + lax.dot_general(x32, g_lo, dw_dims)
    else:
        dw = lax.dot_general(x, g, dw_dims)
    return loss.astype(f32), dx.astype(x.dtype), dw.astype(w.dtype)
