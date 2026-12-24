import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _rank_kernel(logits_ref, bias_ref, w_ref, ids_ref, k):
    experts = logits_ref.shape[1]
    tiles = experts // 128
    logits = logits_ref[...]
    scores = (1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32)))).astype(logits.dtype).astype(jnp.float32)
    choice = scores + bias_ref[...].reshape(1, -1).astype(jnp.float32)
    col = jnp.transpose(jnp.broadcast_to(choice, (8, experts)))[:, 0:1]
    col = jnp.broadcast_to(col, (experts, 128))
    j_iota = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    e_iota = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
    ranks = []
    for t in range(tiles):
        ce = jnp.broadcast_to(choice[:, t * 128:(t + 1) * 128], (128, 128))
        cnt = jnp.zeros((8, 128), jnp.int32)
        for b in range(tiles):
            cj = col[b * 128:(b + 1) * 128, :]
            if b < t:
                before = cj >= ce
            elif b > t:
                before = cj > ce
            else:
                before = (cj > ce) | ((cj == ce) & (j_iota < e_iota))
            cnt = cnt + jnp.sum(before.astype(jnp.int32).reshape(16, 8, 128), axis=0)
        ranks.append(jnp.sum(cnt, axis=0, keepdims=True))
    rank = jnp.concatenate(ranks, axis=1)
    kp = max(8, -(-k // 8) * 8)
    slot = jax.lax.broadcasted_iota(jnp.int32, (kp, experts), 0)
    hit = jnp.broadcast_to(rank, (kp, experts)) == slot
    expert = jax.lax.broadcasted_iota(jnp.int32, (kp, experts), 1)
    ids_c = jnp.sum(jnp.where(hit, expert, 0), axis=1, keepdims=True)
    w_c = jnp.sum(jnp.where(hit, jnp.broadcast_to(scores, (kp, experts)), 0.0), axis=1, keepdims=True)
    ids = jnp.transpose(jnp.broadcast_to(ids_c, (kp, 128)))[0:1, 0:k]
    weights = jnp.transpose(jnp.broadcast_to(w_c, (kp, 128)))[0:1, 0:k]
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + 1e-20) * 2.5
    w_ref[...] = weights
    ids_ref[...] = ids


def _iterative_kernel(logits_ref, bias_ref, w_ref, ids_ref, k):
    logits = logits_ref[...]
    scores = (1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32)))).astype(logits.dtype).astype(jnp.float32)
    choice = scores + bias_ref[...].reshape(1, -1).astype(jnp.float32)
    tokens, experts = choice.shape
    lane = jnp.broadcast_to(jnp.arange(experts, dtype=jnp.int32)[None, :], (tokens, experts))
    selected_ids = []
    selected_weights = []
    for r in range(k):
        idx = jnp.argmax(choice, axis=-1)[:, None]
        selected_ids.append(idx)
        selected_weights.append(jnp.take_along_axis(scores, idx, axis=-1))
        if r + 1 < k:
            choice = jnp.where(lane == idx, -jnp.inf, choice)
    ids = jnp.concatenate(selected_ids, axis=1)
    weights = jnp.concatenate(selected_weights, axis=1)
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + 1e-20) * 2.5
    w_ref[...] = weights
    ids_ref[...] = ids


def run(logits, bias):
    tokens, experts = logits.shape
    k = 16 if experts == 896 else 8
    kernel = _rank_kernel if tokens == 1 else _iterative_kernel
    full = lambda shape: pl.BlockSpec(shape, lambda i: (0,) * len(shape))
    return pl.pallas_call(
        functools.partial(kernel, k=k),
        out_shape=(jax.ShapeDtypeStruct((tokens, k), jnp.float32),
                   jax.ShapeDtypeStruct((tokens, k), jnp.int32)),
        grid=(1,),
        in_specs=[full((tokens, experts)), full((experts,))],
        out_specs=(full((tokens, k)), full((tokens, k))),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=4 * 1024 * 1024,
                                             allow_input_fusion=[True, False]),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        name=f"router_topk_{k}_of_{experts}",
    )(logits, bias)
