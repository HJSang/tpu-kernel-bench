"""Sliding-window Gemma 3 prefill on TPU."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


WINDOW = 1024
BLOCK = 128
SPAN = WINDOW + BLOCK
SCALE = 168 ** -0.5
MASK_VALUE = float(jnp.finfo(jnp.bfloat16).min)


def _attend(q_ref, k_ref, v_ref, out_ref):
    # Clamp the first few tiles to the beginning of the sequence.
    tile = pl.program_id(2)
    first = jnp.maximum(tile - WINDOW // BLOCK, 0)
    keys = pl.ds(first * BLOCK, SPAN)
    q = q_ref[0, 0, :, :]
    k = k_ref[0, 0, keys, :]
    qk = lax.dot_general(
        q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )

    # Round both the raw and the scaled logits. Keep the scalar in fp32.
    qk = qk.astype(jnp.bfloat16).astype(jnp.float32)
    scores = (qk * SCALE).astype(jnp.bfloat16).astype(jnp.float32)
    rows = lax.broadcasted_iota(jnp.int32, scores.shape, 0)
    cols = lax.broadcasted_iota(jnp.int32, scores.shape, 1)
    lag = (tile - first) * BLOCK + rows - cols
    # Future keys have negative lag and thus wrap above WINDOW.
    scores = jnp.where(lag.astype(jnp.uint32) < WINDOW, scores, MASK_VALUE)

    # The tile contains every valid key for each row, so we can round the
    # fully normalized probabilities before feeding them to the second dot.
    numer = jnp.exp(scores - jnp.max(scores, axis=1, keepdims=True))
    inv = 1.0 / jnp.sum(numer, axis=1, keepdims=True)
    probs = (numer * inv).astype(jnp.bfloat16)
    v = v_ref[0, 0, keys, :]
    out = lax.dot(probs, v, preferred_element_type=jnp.float32)
    out_ref[0, 0, :, :] = out.astype(jnp.bfloat16)


def run(q, k, v):
    batch, tokens, heads, dim = q.shape
    group = heads // k.shape[2]
    length = max(SPAN, pl.cdiv(tokens, BLOCK) * BLOCK)

    def head_major(x):
        if length != tokens:
            x = jnp.pad(x, ((0, 0), (0, length - tokens), (0, 0), (0, 0)))
        return x.transpose(0, 2, 1, 3)

    q, k, v = head_major(q), head_major(k), head_major(v)
    q_spec = pl.BlockSpec((1, 1, BLOCK, dim), lambda b, h, i: (b, h, i, 0))
    # Adjacent tiles and grouped query heads reuse the same KV blocks.
    kv_spec = pl.BlockSpec(
        (1, 1, length, dim), lambda b, h, i: (b, lax.div(h, group), 0, 0)
    )
    options = {}
    if jax.default_backend() != "tpu":
        options["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        _attend,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=(batch, heads, length // BLOCK),
        in_specs=(q_spec, kv_spec, kv_spec),
        out_specs=q_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")
        ),
        **options,
    )(q, k, v)
    return out.transpose(0, 2, 1, 3)[:, :tokens]
