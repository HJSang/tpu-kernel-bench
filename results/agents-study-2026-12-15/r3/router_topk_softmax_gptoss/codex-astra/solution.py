"""Fused GPT-OSS router for TPU. Tiles in the kernel are expert-major."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _flip_negative(bits):
    # For negative bf16 values reverse the exponent and fraction bits.
    # This maps float order to signed int order and is its own inverse.
    return bits ^ ((bits >> 31) & 0x7FFF0000)


def _route(logits):
    # Widening the rounded logits leaves 16 zero bits for a tie breaker.
    # Smaller expert IDs win ties. Every key in a column is now unique.
    rounded = logits.astype(jnp.bfloat16).astype(jnp.float32)
    bits = lax.bitcast_convert_type(rounded, jnp.int32)
    expert = lax.broadcasted_iota(jnp.int32, logits.shape, 0)
    keys = _flip_negative(bits) | (31 - expert)

    winners = []
    for rank in range(4):
        best = jnp.max(keys, axis=0, keepdims=True)
        winners.append(best)
        if rank < 3:
            keys = jnp.where(keys == best, jnp.int32(-2147483648), keys)

    top = jnp.concatenate(winners, axis=0)
    ids = 31 - (top & 31)
    values = lax.bitcast_convert_type(_flip_negative(top) & -65536, jnp.float32)

    # The first selection is already the maximum for the stable softmax.
    exp = jnp.exp(values - values[:1, :])
    scale = pltpu.reciprocal(jnp.sum(exp, axis=0, keepdims=True))
    return ids, (exp * scale).astype(jnp.bfloat16)


def run(x, w, b):
    tokens, hidden = x.shape
    small = tokens <= 64
    block = min(tokens, 2048)

    # Keep the longer input dimension contiguous in each case. For small
    # batches the MXU transposes the RHS as it loads it.
    if small:
        x_spec = pl.BlockSpec()
        rhs_axis = 1
        args = (x, w.T, b[None, :])
        # Launch the three reads together in the single kernel iteration.
        args = tuple(pltpu.with_memory_space_constraint(a, pltpu.HBM) for a in args)
    else:
        x_spec = pl.BlockSpec((hidden, block), lambda i: (0, i))
        rhs_axis = 0
        args = (x.T, w.T, b[None, :])

    def kernel(x_ref, w_ref, b_ref, ids_ref, weights_ref):
        product = lax.dot_general(
            w_ref[...], x_ref[...],
            dimension_numbers=(((1,), (rhs_axis,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        logits = product + b_ref[...].astype(jnp.float32).T
        ids_ref[...], weights_ref[...] = _route(logits)

    out_spec = pl.BlockSpec((4, block), lambda i: (0, i))
    ids, weights = pl.pallas_call(
        kernel,
        grid=(pl.cdiv(tokens, block),),
        in_specs=(x_spec, pl.BlockSpec(), pl.BlockSpec()),
        out_specs=(out_spec, out_spec),
        out_shape=(
            jax.ShapeDtypeStruct((4, tokens), jnp.int32),
            jax.ShapeDtypeStruct((4, tokens), jnp.bfloat16),
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(*args)
    return ids.T, weights.T
