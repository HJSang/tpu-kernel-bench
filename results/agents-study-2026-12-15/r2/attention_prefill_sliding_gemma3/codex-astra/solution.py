"""Gemma 3 grouped-query prefill with a full local softmax per query tile."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


BLOCK = 128
WINDOW = 1024
HISTORY = WINDOW // BLOCK
SPAN = WINDOW + BLOCK
SCALE = 168 ** -0.5


def _bias():
    # The first query sits at offset 0, 128, ..., or 1024 in the KV tile.
    # All tiles after the prefix use the last bias matrix.
    offset = jnp.arange(HISTORY + 1)[:, None, None] * BLOCK
    rows = offset + jnp.arange(BLOCK)[None, :, None]
    lag = rows - jnp.arange(SPAN)[None, None, :]
    return jnp.where((lag >= 0) & (lag < WINDOW), jnp.float32(0),
                     jnp.float32(jnp.finfo(jnp.bfloat16).min))


def _attention_tile(q_ref, k_ref, v_ref, bias_ref, out_ref):
    dots = lax.dot_general(q_ref[...], k_ref[...], (((1,), (1,)), ((), ())),
                           preferred_element_type=jnp.float32)
    # Round twice, with the scale itself evaluated in float32.
    dots = dots.astype(jnp.bfloat16).astype(jnp.float32)
    logits = (dots * SCALE).astype(jnp.bfloat16).astype(jnp.float32)
    logits += bias_ref[...]

    weights = jnp.exp(logits - jnp.max(logits, axis=1, keepdims=True))
    inv_sum = lax.reciprocal(jnp.sum(weights, axis=1, keepdims=True))
    probs = (weights * inv_sum).astype(jnp.bfloat16)
    out_ref[...] = lax.dot(probs, v_ref[...],
                           preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def run(q, k, v):
    batch, tokens, heads, dim = q.shape
    kv_heads = k.shape[2]
    group = heads // kv_heads
    length = max(SPAN, pl.cdiv(tokens, BLOCK) * BLOCK)

    def head_major(x):
        x = x.transpose(0, 2, 1, 3).reshape(-1, tokens, dim)
        if length != tokens:
            x = jnp.pad(x, ((0, 0), (0, length - tokens), (0, 0)))
        return x

    # Consecutive query heads in a group share both KV input windows.
    q_spec = pl.BlockSpec((None, BLOCK, dim),
                          lambda h, i, g: (h * group + g, i, 0))
    kv_spec = pl.BlockSpec(
        (None, pl.Element(SPAN), pl.Element(dim)),
        lambda h, i, g: (h, jnp.maximum(i - HISTORY, 0) * BLOCK, 0),
    )
    bias_spec = pl.BlockSpec((None, BLOCK, SPAN),
                             lambda h, i, g: (jnp.minimum(i, HISTORY), 0, 0))

    q = head_major(q)
    kwargs = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    out = pl.pallas_call(
        _attention_tile,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=(batch * kv_heads, length // BLOCK, group),
        in_specs=(q_spec, kv_spec, kv_spec, bias_spec),
        out_specs=q_spec,
        **kwargs,
    )(q, head_major(k), head_major(v), _bias())
    out = out.reshape(batch, heads, length, dim)
    return out[:, :, :tokens, :].transpose(0, 2, 1, 3)
