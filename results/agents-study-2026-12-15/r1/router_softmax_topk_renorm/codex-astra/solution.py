"""Top-8 routing for 128 experts and bf16-valued float32 logits."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _ordered(bits):
    # Convert IEEE sign-magnitude bits to signed integer order. This map
    # is its own inverse (up to signed zero), and maps both zeros to 0.
    return jnp.where(bits < 0, jnp.int32(-2147483648) - bits, bits)


def _compare(x, i, j):
    a, b = x[i], x[j]
    x[i], x[j] = jnp.maximum(a, b), jnp.minimum(a, b)


def _sort8(x):
    # Odd-even mergesort on eight vectors, descending at each position.
    for i, j in (
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (1, 2), (5, 6),
        (0, 4), (2, 6), (1, 5), (3, 7),
        (2, 4), (3, 5),
        (1, 2), (3, 4), (5, 6),
    ):
        _compare(x, i, j)
    return x


def _merge(a, b):
    # The larger of each opposite-rank pair belongs to the upper half
    # of the bitonic sequence a + reverse(b). Only sort that half.
    x = [jnp.maximum(a[i], b[7 - i]) for i in range(8)]
    for stride in (4, 2, 1):
        for i in range(8):
            if not (i & stride):
                _compare(x, i, i + stride)
    return x


def _route_tile(logits_ref, ids_ref, weights_ref):
    # One token per lane. Within each lane, sublane s initially owns
    # experts s, s+8, ..., s+120.
    bits = lax.bitcast_convert_type(logits_ref[...].T, jnp.int32)
    expert = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    # BF16 values leave 16 low bits clear, so subtracting the expert
    # index is exact, prefers lower IDs, and cannot reverse distinct logits.
    keys = _ordered(bits) - expert
    v = [keys[i:i + 8, :] for i in range(0, 128, 8)]
    best = _merge(_sort8(v[:8]), _sort8(v[8:]))

    # All-reduce the sorted lists across sublanes. After each merge the
    # lists repeat with period 'shift', so a rotation pairs disjoint sets.
    for shift in (4, 2, 1):
        other = [pltpu.roll(x, shift, axis=0) for x in best]
        best = _merge(best, other)

    # Each rank is replicated on all eight sublanes. Keep rank s on s.
    rank = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    for bit in (1, 2, 4):
        even = (rank & bit) == 0
        best = [lax.select(even, a, b) for a, b in zip(best[::2], best[1::2])]
    key = best[0]
    ids = (-key) & 127
    selected = lax.bitcast_convert_type(_ordered(key + ids), jnp.float32)

    # The full softmax denominator cancels in the final normalization.
    scores = jnp.exp(selected - jnp.max(selected, axis=0, keepdims=True))
    weights = scores / jnp.sum(scores, axis=0, keepdims=True)
    ids_ref[...] = ids
    weights_ref[...] = weights


def run(logits):
    tokens = logits.shape[0]
    if tokens == 64:
        probs = jax.nn.softmax(logits, axis=-1).astype(jnp.float32)
        weights, ids = lax.top_k(probs, 8)
        weights = weights / weights.sum(axis=-1, keepdims=True)
        return ids.astype(jnp.int32), weights.astype(jnp.bfloat16)

    padded = pl.cdiv(tokens, 128) * 128
    if tokens != padded:
        logits = jnp.pad(logits, ((0, padded - tokens), (0, 0)))
    out_spec = pl.BlockSpec((8, 128), lambda i: (0, i))
    options = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    ids, weights = pl.pallas_call(
        _route_tile,
        grid=(padded // 128,),
        in_specs=[pl.BlockSpec((128, 128), lambda i: (i, 0))],
        out_specs=(out_spec, out_spec),
        out_shape=(jax.ShapeDtypeStruct((8, padded), jnp.int32),
                   jax.ShapeDtypeStruct((8, padded), jnp.float32)),
        **options,
    )(logits)
    return ids.T[:tokens], weights.T[:tokens].astype(jnp.bfloat16)
