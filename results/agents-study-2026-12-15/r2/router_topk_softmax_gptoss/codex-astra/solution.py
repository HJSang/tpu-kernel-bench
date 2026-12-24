"""GPT-OSS top-four routing, with a single TensorCore kernel for decode."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _flip_negative(bits):
    # Reverse the magnitude bits of negative floats for signed integer order.
    # Applying the same operation again restores the float representation.
    return bits ^ ((bits >> 31) & 0x7FFF_FFFF)


def _decode(x_ref, wt_ref, bias_ref, ids_ref, weights_ref):
    # Keep tokens in the lanes, with four 8-expert tiles along the other axis.
    scores = jnp.dot(wt_ref[...], x_ref[...].T, preferred_element_type=jnp.float32)
    logits = (scores + bias_ref[...].astype(jnp.float32).T).astype(jnp.bfloat16)

    # Widening bf16 leaves 16 low bits free. Put the complemented expert ID
    # there so one signed max returns both fields and favors smaller IDs.
    bits = lax.bitcast_convert_type(logits.astype(jnp.float32), jnp.int32)
    experts = lax.broadcasted_iota(jnp.int32, scores.shape, 0)
    keys = (_flip_negative(bits) | 0xFFFF) ^ experts

    best = []
    for rank in range(4):
        key = jnp.max(keys, axis=0, keepdims=True)
        best.append(key)
        if rank < 3:
            keys = jnp.where(keys == key, jnp.int32(-2147483648), keys)

    winners = jnp.concatenate(best, axis=0)
    ids_ref[...] = (~winners) & 31
    top = lax.bitcast_convert_type(_flip_negative(winners) & -65536, jnp.float32)
    exp = jnp.exp(top - top[:1, :])
    weights_ref[...] = (exp / jnp.sum(exp, axis=0, keepdims=True)).astype(jnp.bfloat16)


def run(x, w, b):
    n = x.shape[0]
    if n == 64:
        # Let the kernel issue all three HBM reads together. The transposes
        # at the boundary are layout bitcasts on TPU7x for these shapes.
        args = (x, w.T, b[None, :])
        inputs = [pltpu.with_memory_space_constraint(a, pltpu.HBM) for a in args]
        outputs = (jax.ShapeDtypeStruct((4, n), jnp.int32),
                   jax.ShapeDtypeStruct((4, n), jnp.bfloat16))
        options = {}
        if jax.default_backend() != "tpu":
            options["interpret"] = pltpu.InterpretParams()
        ids, weights = pl.pallas_call(_decode, out_shape=outputs, **options)(*inputs)
        return ids.T, weights.T

    # Keep XLA's streamed projection for prefill and handle odd sizes here.
    logits = (jnp.dot(x, w, preferred_element_type=jnp.float32)
              + b.astype(jnp.float32)).astype(jnp.bfloat16)
    top, ids = lax.top_k(logits, 4)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    return ids.astype(jnp.int32), weights
