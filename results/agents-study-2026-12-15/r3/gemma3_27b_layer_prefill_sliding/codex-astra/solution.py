"""Gemma 3 local prefill, with one complete sliding softmax per Pallas tile."""

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


BF16 = jnp.bfloat16
F32 = jnp.float32
WINDOW = 1024
ROWS = 128
COLS = WINDOW + ROWS


def linear(x, weight):
    return jnp.dot(x, weight, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    x = x.astype(F32)
    scale = lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    return (x * scale * (1.0 + weight.astype(F32))).astype(BF16)


def rope_tables(tokens, dim):
    exponents = np.arange(0, dim, 2, dtype=np.float32) / dim
    freq = jnp.asarray(1.0 / (10000.0 ** exponents), F32)
    angle = jnp.arange(tokens, dtype=F32)[:, None] * freq[None, :]
    angle = jnp.concatenate((angle, angle), axis=-1)[:, None, :]
    return jnp.cos(angle).astype(BF16), jnp.sin(angle).astype(BF16)


def rotate(x, cos, sin):
    lo, hi = jnp.split(x, 2, axis=-1)
    return x * cos + jnp.concatenate((-hi, lo), axis=-1) * sin


def local_kernel(q_ref, k_ref, v_ref, bias_ref, out_ref):
    tile = pl.program_id(1)
    # At the left edge the KV slice stays at zero. Once a full window
    # precedes the tile, the bias stays fixed and the slice moves instead.
    left_tiles = jnp.minimum(tile, WINDOW // ROWS)
    span = pl.dslice((tile - left_tiles) * ROWS, COLS)
    scores = lax.dot_general(q_ref[...], k_ref[span, :],
                             (((1,), (1,)), ((), ())), preferred_element_type=F32)
    scaled = scores.astype(BF16).astype(F32) * (168 ** -0.5)
    logits = (scaled + bias_ref[left_tiles, :, :]).astype(BF16).astype(F32)
    exp = jnp.exp(logits - jnp.max(logits, axis=1, keepdims=True))
    inv = 1.0 / jnp.sum(exp, axis=1, keepdims=True)
    probs = (exp * inv).astype(BF16)
    out_ref[...] = lax.dot(probs, v_ref[span, :], preferred_element_type=F32).astype(BF16)


def attention(q, k, v):
    batch, tokens, heads, dim = q.shape
    group = heads // k.shape[2]
    length = max(COLS, pl.cdiv(tokens, ROWS) * ROWS)

    def head_major(x):
        x = x.transpose(0, 2, 1, 3).reshape(-1, tokens, dim)
        if length != tokens:
            x = jnp.pad(x, ((0, 0), (0, length - tokens), (0, 0)))
        return x

    # Just nine distinct masks, shared by all heads and all sequence lengths.
    row = jnp.arange(COLS).reshape(-1, ROWS, 1)
    distance = row - jnp.arange(COLS)[None, None, :]
    bias = jnp.where((distance >= 0) & (distance < WINDOW), 0.0, -jnp.inf).astype(F32)

    q_spec = pl.BlockSpec((None, ROWS, dim), lambda h, i: (h, i, 0))
    kv_spec = pl.BlockSpec((None, length, dim), lambda h, i: (h // group, 0, 0))
    bias_spec = pl.BlockSpec(bias.shape, lambda h, i: (0, 0, 0))
    opts = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    out = pl.pallas_call(
        local_kernel,
        out_shape=jax.ShapeDtypeStruct((batch * heads, length, dim), BF16),
        grid=(batch * heads, length // ROWS),
        in_specs=(q_spec, kv_spec, kv_spec, bias_spec),
        out_specs=q_spec,
        **opts,
    )(head_major(q), head_major(k), head_major(v), bias)
    out = out[:, :tokens].reshape(batch, heads, tokens, dim)
    return out.transpose(0, 2, 1, 3).reshape(batch * tokens, heads * dim)


def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    dim = q_norm.shape[0]
    residual = x.reshape(-1, hidden)
    a = rms(residual, input_norm)
    cos, sin = rope_tables(tokens, dim)
    q = rms(linear(a, wq).reshape(batch, tokens, -1, dim), q_norm)
    k = rms(linear(a, wk).reshape(batch, tokens, -1, dim), k_norm)
    q, k = rotate(q, cos, sin), rotate(k, cos, sin)
    v = linear(a, wv).reshape(batch, tokens, -1, dim)
    projected = linear(attention(q, k, v), wo)
    residual = residual + rms(projected, post_attention_norm)
    m = rms(residual, pre_ffn_norm)
    gate = linear(m, w_gate)
    up = linear(m, w_up)
    gelu = jax.nn.gelu(gate.astype(F32), approximate=True).astype(BF16)
    down = linear(gelu * up, w_down)
    return (residual + rms(down, post_ffn_norm)).reshape(x.shape), k, v
