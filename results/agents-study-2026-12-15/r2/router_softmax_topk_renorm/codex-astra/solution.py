"""Stable top-eight routing for 128 experts."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _signed_order(bits):
    # Float sign-magnitude <-> monotonically ordered signed integer.
    # This is its own inverse except that both zero encodings become +0.
    return jnp.where(bits < 0, jnp.int32(-2147483648) - bits, bits)


def _sort8(x):
    # Six layers of independent compare-exchanges, descending.
    for i, j in (
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
        (0, 1), (2, 3), (4, 5), (6, 7),
        (2, 4), (3, 5),
        (1, 4), (3, 6),
        (1, 2), (3, 4), (5, 6),
    ):
        x[i], x[j] = jnp.maximum(x[i], x[j]), jnp.minimum(x[i], x[j])
    return x


def _merge(a, b):
    # First layer of a bitonic merge discards the lower eight immediately.
    x = [jnp.maximum(u, v) for u, v in zip(a, reversed(b))]
    for stride in (4, 2, 1):
        for i in range(8):
            if (i & stride) == 0:
                j = i + stride
                x[i], x[j] = jnp.maximum(x[i], x[j]), jnp.minimum(x[i], x[j])
    return x


def _route_tile(logits_ref, ids_ref, weights_ref):
    # Each column after transpose is one token. The low 16 bits of a
    # bf16-valued float32 are zero, so the ID breaks ties losslessly.
    logits = logits_ref[...].T
    expert = lax.broadcasted_iota(jnp.int32, logits.shape, 0)
    keys = _signed_order(lax.bitcast_convert_type(logits, jnp.int32)) | (127 - expert)

    # Sixteen (8, 128) registers, with one expert group per sublane.
    groups = [keys[i:i + 8] for i in range(0, 128, 8)]
    top = _merge(_sort8(groups[:8]), _sort8(groups[8:]))
    # After each merge, sublanes separated by 'distance' have identical
    # lists. This makes a cyclic shift equivalent to a butterfly exchange.
    for distance in (4, 2, 1):
        top = _merge(top, [pltpu.roll(x, distance, axis=0) for x in top])

    # All sublanes now have the same list. Keep a different rank in each.
    rank = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    choices = top
    for bit in (1, 2, 4):
        even = (rank & bit) == 0
        choices = [jnp.where(even, a, b)
                   for a, b in zip(choices[::2], choices[1::2])]
    selected = choices[0]
    ids_ref[...] = 127 - (selected & 127)

    def unpack(x):
        return lax.bitcast_convert_type(_signed_order(x & -65536), jnp.float32)

    # Softmax is monotone and its common denominator cancels in renorm.
    # The maximum contributes 1, so the new denominator is in [1, 8].
    numer = jnp.exp(unpack(selected) - unpack(top[0]))
    denom = numer.sum(axis=0, keepdims=True)
    weights_ref[...] = numer * pltpu.reciprocal(denom, full_range=False)


def _tiled_route(logits):
    blocks = logits.shape[0] // 128
    shape = (blocks * 8, 128)
    out = pl.BlockSpec((8, 128), lambda i: (i, 0))
    params = {}
    if jax.default_backend() != "tpu":
        params["interpret"] = pltpu.InterpretParams()
    ids, weights = pl.pallas_call(
        _route_tile,
        grid=(blocks,),
        in_specs=[pl.BlockSpec((128, 128), lambda i: (i, 0))],
        out_specs=(out, out),
        out_shape=(jax.ShapeDtypeStruct(shape, jnp.int32),
                   jax.ShapeDtypeStruct(shape, jnp.float32)),
        **params,
    )(logits)

    def token_major(x):
        return x.reshape(blocks, 8, 128).swapaxes(1, 2).reshape(-1, 8)

    return token_major(ids), token_major(weights).astype(jnp.bfloat16)


def run(logits):
    if logits.shape[0] % 128:
        # Keep the XLA path for short batches that would require padding.
        probs = jax.nn.softmax(logits, axis=-1).astype(jnp.float32)
        weights, ids = lax.top_k(probs, 8)
        weights = weights / weights.sum(axis=-1, keepdims=True)
        return ids.astype(jnp.int32), weights.astype(jnp.bfloat16)
    return _tiled_route(logits)
