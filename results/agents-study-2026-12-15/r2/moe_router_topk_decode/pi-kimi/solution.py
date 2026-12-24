import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _scores(logits):
    return (1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32)))).astype(
        jnp.bfloat16
    ).astype(jnp.float32)


def _rank_kernel(logits_ref, bias_ref, w_ref, ids_ref, *, k):
    scores = _scores(logits_ref[...])
    choice = scores + bias_ref[...].reshape(1, -1)
    experts = logits_ref.shape[1]
    cj = jnp.broadcast_to(choice.reshape(experts, 1), (experts, experts))
    ce = jnp.broadcast_to(choice, (experts, experts))
    ji = jax.lax.broadcasted_iota(jnp.int32, (experts, experts), 0)
    ei = jax.lax.broadcasted_iota(jnp.int32, (experts, experts), 1)
    before = jnp.where(ji < ei, cj >= ce, cj > ce)
    cnt = jnp.sum(before.astype(jnp.int32).reshape(experts // 8, 8, experts), axis=0)
    rank = jnp.sum(cnt, axis=0, keepdims=True)
    slot = jax.lax.broadcasted_iota(jnp.int32, (k, experts), 0)
    hit = jnp.broadcast_to(rank, (k, experts)) == slot
    expert = jax.lax.broadcasted_iota(jnp.int32, (k, experts), 1)
    ids_c = jnp.sum(jnp.where(hit, expert, 0), axis=1, keepdims=True)
    w_c = jnp.sum(jnp.where(hit, jnp.broadcast_to(scores, (k, experts)), 0.0),
                  axis=1, keepdims=True)
    ids = jnp.transpose(jnp.broadcast_to(ids_c, (k, 128)))[0:1, 0:k]
    weights = jnp.transpose(jnp.broadcast_to(w_c, (k, 128)))[0:1, 0:k]
    weights = weights * (2.5 / (jnp.sum(weights, axis=-1, keepdims=True) + 1e-20))
    w_ref[...] = weights
    ids_ref[...] = ids


def _iter_kernel(logits_ref, bias_ref, w_ref, ids_ref, *, k):
    logits = logits_ref[...]
    scores = _scores(logits)
    choice = scores + bias_ref[...].reshape(1, -1)
    tokens, experts = choice.shape
    lane = jnp.broadcast_to(jnp.arange(experts, dtype=jnp.int32)[None, :],
                            (tokens, experts))
    col = jnp.broadcast_to(jnp.arange(k, dtype=jnp.int32)[None, :], (tokens, k))
    ids = jnp.zeros((tokens, k), jnp.int32)
    weights = jnp.zeros((tokens, k), jnp.float32)
    bits = jax.lax.bitcast_convert_type(scores, jnp.int32) >> 16
    key = lane * 65536 + bits
    no_key = jnp.int32(experts * 65536)
    for r in range(k):
        m = jnp.max(choice, axis=-1, keepdims=True)
        best = jnp.min(jnp.where(choice == m, key, no_key), axis=-1, keepdims=True)
        idx = best >> 16
        w = jax.lax.bitcast_convert_type((best & 0xFFFF) << 16, jnp.float32)
        ids = jnp.where(col == r, idx, ids)
        weights = jnp.where(col == r, w, weights)
        choice = jnp.where(lane == idx, -jnp.inf, choice)
    weights = weights * (2.5 / (jnp.sum(weights, axis=-1, keepdims=True) + 1e-20))
    w_ref[...] = weights
    ids_ref[...] = ids


def run(logits, bias):
    tokens, experts = logits.shape
    k = 16 if experts == 896 else 8
    kernel = _rank_kernel if tokens == 1 else _iter_kernel
    full = lambda shape: pl.BlockSpec(shape, lambda i: (0,) * len(shape))
    return pl.pallas_call(
        functools.partial(kernel, k=k),
        out_shape=(jax.ShapeDtypeStruct((tokens, k), jnp.float32),
                   jax.ShapeDtypeStruct((tokens, k), jnp.int32)),
        grid=(1,),
        in_specs=[full((tokens, experts)), full((experts,))],
        out_specs=(full((tokens, k)), full((tokens, k))),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=(64 if tokens == 1 else 4) * 1024 * 1024,
            allow_input_fusion=[True, False],
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
        name=f"router_{tokens}_{experts}",
    )(logits, bias)
