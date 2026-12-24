"""Qwen3 attention projections with a fused TPU prefill epilogue."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _project(x, weight):
    return jnp.dot(x, weight, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _prefill_tables(positions, dim):
    # Only the frequency vector depends solely on the head dimension.
    exponent = np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    inv_freq = np.reciprocal(np.power(np.float32(1e6), exponent))
    angles = positions.astype(jnp.float32)[:, None] * jnp.asarray(np.tile(inv_freq, 2))
    # Move rotate_half's exact sign flip to the table shared across heads.
    signs = jnp.asarray(np.repeat([-1, 1], dim // 2), dtype=jnp.float32)
    cos = jnp.cos(angles).astype(jnp.bfloat16)
    signed_sin = (jnp.sin(angles) * signs).astype(jnp.bfloat16)
    return cos, signed_sin


def _prefill_heads(projection, norm, cos, signed_sin):
    tokens, width = projection.shape
    dim = norm.shape[0]
    heads = width // dim
    rows = 64 if heads == 32 else 128
    tile = (rows, heads, dim)

    def kernel(proj_ref, norm_ref, cos_ref, sin_ref, out_ref):
        # Split the flat MXU output into heads locally, with one head per
        # 128-lane row for both the reduction and the half-width rotation.
        x = proj_ref[...].reshape(tile).astype(jnp.float32)
        squares = jnp.sum(x * x, axis=2, keepdims=True)
        scale = jax.lax.rsqrt(squares * (1.0 / dim) + 1e-6)
        y = (x * scale).astype(jnp.bfloat16) * norm_ref[...].reshape(1, 1, dim)
        swapped = pltpu.roll(y, dim // 2, axis=2)
        c = cos_ref[...].reshape(rows, 1, dim)
        s = sin_ref[...].reshape(rows, 1, dim)
        out_ref[...] = y * c + swapped * s

    flat_spec = pl.BlockSpec((rows, width), lambda i: (i, 0))
    table_spec = pl.BlockSpec((rows, dim), lambda i: (i, 0))
    return pl.pallas_call(
        kernel,
        grid=(tokens // rows,),
        in_specs=[flat_spec, pl.BlockSpec(), table_spec, table_spec],
        out_specs=pl.BlockSpec(tile, lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((tokens, heads, dim), projection.dtype),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(projection, norm, cos, signed_sin)


def _normalize(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
    return weight * normed.astype(jnp.bfloat16)


def _rotate(x, cos, sin):
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos[:, None, :] + rotated * sin[:, None, :]


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens, dim = x.shape[0], q_norm.shape[0]
    if tokens == 8192:
        cos, signed_sin = _prefill_tables(positions, dim)
        q = _prefill_heads(_project(x, wq), q_norm, cos, signed_sin)
        k = _prefill_heads(_project(x, wk), k_norm, cos, signed_sin)
        v = _project(x, wv).reshape(tokens, -1, dim)
        return q, k, v

    # The short workloads already fit the baseline's intermediates in VMEM.
    q = _normalize(_project(x, wq).reshape(tokens, -1, dim), q_norm)
    k = _normalize(_project(x, wk).reshape(tokens, -1, dim), k_norm)
    v = _project(x, wv).reshape(tokens, -1, dim)
    inv_freq = 1.0 / (1e6 ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
    freqs = positions.astype(jnp.float32)[:, None] * inv_freq
    angles = jnp.concatenate([freqs, freqs], axis=-1)
    cos, sin = jnp.cos(angles).astype(jnp.bfloat16), jnp.sin(angles).astype(jnp.bfloat16)
    return _rotate(q, cos, sin), _rotate(k, cos, sin), v
