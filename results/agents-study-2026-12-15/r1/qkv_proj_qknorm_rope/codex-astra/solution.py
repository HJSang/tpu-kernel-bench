"""Qwen3 QKV projection with a tiled RMSNorm and RoPE pass for prefill."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np


def _project(x, weight):
    return jnp.dot(x, weight, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _small(x, wq, wk, wv, q_norm, k_norm, positions):
    # Keep the simple XLA path for batches smaller than one transpose tile.
    tokens, dim = x.shape[0], q_norm.shape[0]

    def norm(y, weight):
        f = y.astype(jnp.float32)
        n = f * lax.rsqrt(jnp.mean(f * f, axis=-1, keepdims=True) + 1e-6)
        return weight * n.astype(jnp.bfloat16)

    q = norm(_project(x, wq).reshape(tokens, -1, dim), q_norm)
    k = norm(_project(x, wk).reshape(tokens, -1, dim), k_norm)
    v = _project(x, wv).reshape(tokens, -1, dim)
    inv_freq = 1.0 / (1e6 ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
    freqs = positions.astype(jnp.float32)[:, None] * inv_freq
    angles = jnp.concatenate([freqs, freqs], axis=-1)
    cos = jnp.cos(angles).astype(jnp.bfloat16)
    sin = jnp.sin(angles).astype(jnp.bfloat16)

    def rope(y):
        rotated = jnp.concatenate([-y[..., dim // 2:], y[..., :dim // 2]], axis=-1)
        return y * cos[:, None, :] + rotated * sin[:, None, :]

    return rope(q), rope(k), v


def _head_tile(y, weight, cos, sin):
    # Each column holds one token. Halves of a head now occupy disjoint
    # whole registers, and the RMS reduction doesn't cross the 128 lanes.
    f = y.T.astype(jnp.float32)
    sq = f * f
    sq = sq[:64] + sq[64:]
    sq = sq[:32] + sq[32:]
    mean = jnp.sum(sq, axis=0, keepdims=True) * (1.0 / 128)
    n = (f * lax.rsqrt(mean + 1e-6)).astype(jnp.bfloat16) * weight
    lo, hi = n[:64], n[64:]
    return jnp.concatenate((lo * cos - hi * sin, hi * cos + lo * sin), axis=0).T


def _kernel(y_ref, weight_ref, cos_ref, sin_ref, out_ref):
    weight = weight_ref[...]
    cos = cos_ref[...]
    sin = sin_ref[...]

    def heads(i, _):
        # Independent heads allow the two transposes and vector work to overlap.
        for j in range(4):
            cols = pl.ds((i * 4 + j) * 128, 128)
            out_ref[:, cols] = _head_tile(y_ref[:, cols], weight, cos, sin)

    lax.fori_loop(0, y_ref.shape[1] // 512, heads, None)


def _postprocess(y, norm, cos, sin):
    tokens, width = y.shape
    stripe = pl.BlockSpec((128, width), lambda i: (i, 0))
    table = pl.BlockSpec((64, 128), lambda i: (0, i))
    weight = jnp.broadcast_to(norm[:, None], (128, 128))
    result = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(y.shape, y.dtype),
        grid=(tokens // 128,),
        in_specs=[stripe, pl.BlockSpec((128, 128), lambda i: (0, 0)), table, table],
        out_specs=stripe,
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(y, weight, cos, sin)
    return result.reshape(tokens, -1, 128)


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens = x.shape[0]
    if tokens % 128:
        return _small(x, wq, wk, wv, q_norm, k_norm, positions)

    # Inverse frequencies are constants. Keep only one copy per pair and
    # arrange the tables the same way as the transposed tiles.
    exponent = np.arange(0, 128, 2, dtype=np.float32) / np.float32(128)
    inv_freq = np.reciprocal(np.power(np.float32(1e6), exponent))
    angles = jnp.asarray(inv_freq)[:, None] * positions.astype(jnp.float32)[None, :]
    cos = jnp.cos(angles).astype(jnp.bfloat16)
    sin = jnp.sin(angles).astype(jnp.bfloat16)
    q = _postprocess(_project(x, wq), q_norm, cos, sin)
    k = _postprocess(_project(x, wk), k_norm, cos, sin)
    v = _project(x, wv).reshape(tokens, -1, 128)
    return q, k, v
