"""Stable top-eight routing for 128 experts with bf16-valued logits."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _signed_code(b):
    # Convert a sign-extended bf16 bit pattern to a signed, monotone integer.
    # This is its own inverse, with -0 canonicalized to +0.
    return jnp.where(b < 0, -32768 - b, b)


def _pack(logits):
    bits = lax.bitcast_convert_type(logits, jnp.int32) >> 16
    reverse_ids = 127 - jnp.arange(128, dtype=jnp.int32)
    # A unit difference in code outweighs all seven tie-breaking bits.
    # The resulting integers have magnitude <= 2**22, exact in float32.
    return ((_signed_code(bits) << 7) + reverse_ids).astype(jnp.float32)


def _unpack(keys):
    keys = keys.astype(jnp.int32)
    ids = 127 - (keys & 127)
    bits = _signed_code(keys >> 7) << 16
    return ids, lax.bitcast_convert_type(bits, jnp.float32)


def _sort8(v):
    # Six layers of independent comparators, descending.
    for layer in (
        ((0, 2), (1, 3), (4, 6), (5, 7)),
        ((0, 4), (1, 5), (2, 6), (3, 7)),
        ((0, 1), (2, 3), (4, 5), (6, 7)),
        ((2, 4), (3, 5)),
        ((1, 4), (3, 6)),
        ((1, 2), (3, 4), (5, 6)),
    ):
        for i, j in layer:
            a, b = v[i], v[j]
            v[i], v[j] = lax.max(a, b), lax.min(a, b)
    return v


def _merge8(a, b):
    # The first bitonic split keeps the upper half only.
    v = [lax.max(x, y) for x, y in zip(a, reversed(b))]
    for stride in (4, 2, 1):
        for i in range(8):
            if not i & stride:
                j = i + stride
                x, y = v[i], v[j]
                v[i], v[j] = lax.max(x, y), lax.min(x, y)
    return v


def _top8(x, start, count):
    if count == 8:
        return _sort8([x[i, :, :] for i in range(start, start + 8)])
    n = count // 2
    return _merge8(_top8(x, start, n), _top8(x, start + n, n))


def _select_kernel(keys_ref, winners_ref):
    # Each wire holds a full (8, 128) vector of independent tokens.
    winners = _top8(keys_ref, 0, 128)
    for i, value in enumerate(winners):
        winners_ref[i, :, :] = value


def _prefill(logits):
    tiles = logits.shape[0] // 1024
    keys = _pack(logits).reshape(tiles, 1024, 128).swapaxes(1, 2)
    keys = keys.reshape(tiles, 128, 8, 128)
    options = {}
    if jax.default_backend() != "tpu":
        options["interpret"] = pltpu.InterpretParams()
    winners = pl.pallas_call(
        _select_kernel,
        out_shape=jax.ShapeDtypeStruct((tiles, 8, 8, 128), jnp.float32),
        grid=(tiles,),
        in_specs=[pl.BlockSpec((None, 128, 8, 128), lambda i: (i, 0, 0, 0))],
        out_specs=pl.BlockSpec((None, 8, 8, 128), lambda i: (i, 0, 0, 0)),
        **options,
    )(keys)
    ids, values = _unpack(winners.reshape(tiles, 8, 1024))
    # The full-softmax denominator cancels. The first winner is the max.
    numer = jnp.exp(values - values[:, :1, :])
    weights = numer / numer.sum(axis=1, keepdims=True)
    return (ids.swapaxes(1, 2).reshape(-1, 8),
            weights.astype(jnp.bfloat16).swapaxes(1, 2).reshape(-1, 8))


def run(logits):
    if logits.shape[0] % 1024 == 0:
        return _prefill(logits)
    # Keep the small batches on the original XLA path.
    probs = jax.nn.softmax(logits, axis=-1).astype(jnp.float32)
    weights, ids = lax.top_k(probs, 8)
    weights = weights / weights.sum(axis=-1, keepdims=True)
    return ids.astype(jnp.int32), weights.astype(jnp.bfloat16)
