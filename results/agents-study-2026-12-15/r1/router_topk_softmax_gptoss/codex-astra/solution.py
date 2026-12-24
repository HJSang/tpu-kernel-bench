"""GPT-OSS top-4 router with a single-tile TPU kernel for short batches."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _flip_negative(bits):
    # Reverse the magnitude ordering for negative floats. This transform
    # preserves the sign bit and is its own inverse.
    return (bits & 0x7fffffff) ^ (bits >> 31)


def _top_four(logits):
    # A bf16 value widened to f32 has 16 zero low bits. Use these to
    # break ties in favor of smaller expert IDs during signed max reductions.
    bits = lax.bitcast_convert_type(logits.astype(jnp.float32), jnp.int32)
    expert = lax.broadcasted_iota(jnp.int32, logits.shape, 0)
    keys = (_flip_negative(bits) | 0xffff) ^ expert

    winners = []
    for rank in range(4):
        best = jnp.max(keys, axis=0, keepdims=True)
        winners.append(best)
        if rank < 3:
            keys = jnp.where(keys == best, jnp.iinfo(jnp.int32).min, keys)

    top = jnp.concatenate(winners, axis=0)
    ids = (~top) & 0xffff
    values = lax.bitcast_convert_type(_flip_negative(top) & -65536, jnp.float32)
    return ids, values


def _decode_kernel(x_ref, wt_ref, bias_ref, ids_ref, weights_ref):
    # Keep tokens in lanes and reduce over the 32 experts in sublanes.
    dots = jnp.dot(wt_ref[...], x_ref[...].T, preferred_element_type=jnp.float32)
    logits = (dots + bias_ref[...].astype(jnp.float32).T).astype(jnp.bfloat16)
    ids, top = _top_four(logits)
    exps = jnp.exp(top - top[:1])
    weights = exps / jnp.sum(exps, axis=0, keepdims=True)
    ids_ref[...] = ids
    weights_ref[...] = weights.astype(jnp.bfloat16)


def run(x, w, b):
    tokens = x.shape[0]
    if tokens > 128:
        # Keep XLA's streaming projection and top-k for bandwidth-bound prefill.
        logits = (jnp.dot(x, w, preferred_element_type=jnp.float32)
                  + b.astype(jnp.float32)).astype(jnp.bfloat16)
        top, ids = lax.top_k(logits, 4)
        weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1)
        return ids.astype(jnp.int32), weights.astype(jnp.bfloat16)

    # Let the kernel launch all three input DMAs together. The transposes
    # at the call boundary are layout bitcasts on these short TPU batches.
    args = [pltpu.with_memory_space_constraint(v, pltpu.HBM)
            for v in (x, w.T, b[None, :])]
    opts = {}
    if jax.default_backend() != "tpu":
        opts["interpret"] = pltpu.InterpretParams()
    ids, weights = pl.pallas_call(
        _decode_kernel,
        out_shape=(jax.ShapeDtypeStruct((4, tokens), jnp.int32),
                   jax.ShapeDtypeStruct((4, tokens), jnp.bfloat16)),
        **opts,
    )(*args)
    return ids.T, weights.T
