"""Qwen3 QKV projection with a tiled RMSNorm and RoPE epilogue for prefill."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


BF16 = jnp.bfloat16
F32 = jnp.float32
DIM = 128
BLOCK_T = 512
BLOCK_H = 8


def project(x, w):
    return jnp.dot(x, w, preferred_element_type=F32).astype(BF16)


def small_batch(x, wq, wk, wv, q_norm, k_norm, positions):
    # Keep the XLA path for short, weight-bandwidth-limited projections.
    tokens = x.shape[0]

    def normalized(w, scale):
        y = project(x, w).reshape(tokens, -1, DIM).astype(F32)
        inv = jax.lax.rsqrt(jnp.mean(y * y, axis=-1, keepdims=True) + 1e-6)
        return scale * (y * inv).astype(BF16)

    q = normalized(wq, q_norm)
    k = normalized(wk, k_norm)
    v = project(x, wv).reshape(tokens, -1, DIM)
    freq = 1.0 / (1000000.0 ** (jnp.arange(0, DIM, 2, dtype=F32) / DIM))
    phase = positions.astype(F32)[:, None] * freq
    angles = jnp.concatenate([phase, phase], axis=-1)
    c = jnp.cos(angles).astype(BF16)
    s = jnp.sin(angles).astype(BF16)

    def rotate(y):
        half = jnp.concatenate([-y[..., 64:], y[..., :64]], axis=-1)
        return y * c[:, None, :] + half * s[:, None, :]

    return rotate(q), rotate(k), v


def finish_tile(y_ref, inv_ref, weight_ref, cos_ref, sin_ref, out_ref):
    weight = weight_ref[...]

    def step(index, _):
        # Each column holds one token. Both halves use the same 64 rows
        # of the trig tables, which are shared across all eight heads.
        t = pl.ds(index * 128, 128)
        c = cos_ref[:, t]
        s = sin_ref[:, t]
        inv = inv_ref[:, t]

        def head(h):
            y = y_ref[h, :, t].astype(F32)
            z = (y * inv[h:h + 1, :]).astype(BF16) * weight
            a, b = z[:64, :], z[64:, :]
            return jnp.concatenate([a * c - b * s, b * c + a * s], axis=0)

        block = jnp.concatenate([head(h) for h in range(BLOCK_H)], axis=0)
        out_ref[t, :, :] = block.T.reshape(128, BLOCK_H, DIM)

    jax.lax.fori_loop(0, BLOCK_T // 128, step, None)


def finish(y, inv, weight, cos, sin):
    heads, _, tokens = y.shape
    trig = pl.BlockSpec((64, BLOCK_T), lambda t, h: (0, t))
    return pl.pallas_call(
        finish_tile,
        grid=(tokens // BLOCK_T, heads // BLOCK_H),
        in_specs=[
            pl.BlockSpec((BLOCK_H, DIM, BLOCK_T), lambda t, h: (h, 0, t)),
            pl.BlockSpec((BLOCK_H, BLOCK_T), lambda t, h: (h, t)),
            pl.BlockSpec((DIM, 128), lambda t, h: (0, 0)),
            trig,
            trig,
        ],
        out_specs=pl.BlockSpec((BLOCK_T, BLOCK_H, DIM), lambda t, h: (t, h, 0)),
        out_shape=jax.ShapeDtypeStruct((tokens, heads, DIM), BF16),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(y, inv, jnp.broadcast_to(weight[:, None], (DIM, 128)), cos, sin)


def inverse_rms(y, axis):
    f = y.astype(F32)
    return jax.lax.rsqrt(jnp.mean(f * f, axis=axis) + 1e-6)


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens = x.shape[0]
    if tokens % BLOCK_T:
        return small_batch(x, wq, wk, wv, q_norm, k_norm, positions)

    exponent = np.arange(0, DIM, 2, dtype=np.float32) / np.float32(DIM)
    freq = np.reciprocal(np.power(np.float32(1000000), exponent))
    phase = jnp.asarray(freq)[:, None] * positions.astype(F32)[None, :]
    cos = jnp.cos(phase).astype(BF16)
    sin = jnp.sin(phase).astype(BF16)

    # XLA can fuse the square reduction into each dot. Expose the wide Q
    # projection in transposed form and keep K's smaller weight in its
    # original orientation. Both feed [head, feature, token] to Pallas.
    q = project(x, wq).T.reshape(-1, DIM, tokens)
    q = finish(q, inverse_rms(q, 1), q_norm, cos, sin)
    k = project(x, wk).reshape(tokens, -1, DIM)
    k = finish(k.transpose(1, 2, 0), inverse_rms(k, 2).T, k_norm, cos, sin)
    v = project(x, wv).reshape(tokens, -1, DIM)
    return q, k, v
