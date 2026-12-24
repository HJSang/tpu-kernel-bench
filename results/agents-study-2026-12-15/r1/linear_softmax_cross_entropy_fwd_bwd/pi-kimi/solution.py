import jax
import jax.numpy as jnp


def _matmul(a, b):
    return jax.lax.dot_general(
        a, b, (((a.ndim - 1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32)


def _run(x, labels, w):
    logits = _matmul(x, w)
    row_max = jnp.max(logits, axis=1, keepdims=True)
    exp_logits = jnp.exp(logits - row_max)
    denom = jnp.sum(exp_logits, axis=1, keepdims=True)
    target = jnp.take_along_axis(logits, labels[:, None], axis=1)
    loss = jnp.sum(row_max[:, 0] + jnp.log(denom[:, 0]) - target[:, 0], dtype=jnp.float32)
    probs = (exp_logits / denom).astype(x.dtype)
    probs = probs.at[jnp.arange(x.shape[0]), labels].add(jnp.asarray(-1.0, x.dtype))
    dx = _matmul(probs, w.T)
    dw = _matmul(x.T, probs)
    return loss, dx.astype(x.dtype), dw.astype(w.dtype)


def run(x, labels, w):
    return _run(x, labels, w)
