"""Biased sigmoid MoE router top-k for TPU v7x (fused Pallas kernel).

T == 1 (E a multiple of 128, <= 1024): the upstream rank formulation, with the
renormalization sum taken straight from the ranks (in parallel with the slot
gathers) instead of from the gathered weights (one reduction later).

T > 1: upstream runs k rounds of [max-reduce -> min-reduce], a serial chain of
2k cross-lane reductions. Here the same top-k comes from two chains that run
side by side, each one reduction per step:
  * levels:   v_r = r-th largest DISTINCT choice value (max of what is < v_{r-1})
  * emission: K = level * 2^26 + expert * 2^16 + score_bits is a total-order key
              ((choice desc, expert asc) == K asc); slot r = min K above slot r-1.
Slot r only needs the levels < r to be labelled, which v_1..v_r provide, so the
dependent chain is k + 1 reductions deep instead of 2k.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-20
ROUTED_SCALE = 2.5
_RANK_MAX_EXPERTS = 1024


def _top_k(experts):
    if experts == 896:
        return 16
    if experts == 288:
        return 8
    raise ValueError(f"unsupported static expert count: {experts}")


def _scores_and_choice(logits_ref, bias_ref):
    logits = logits_ref[...]
    # sigmoid in f32, rounded to the logits dtype, promoted back to f32.
    scores = (
        (1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32))))
        .astype(logits.dtype)
        .astype(jnp.float32)
    )
    choice = scores + bias_ref[...].reshape(1, -1).astype(jnp.float32)
    return scores, choice


def _levels_kernel(logits_ref, bias_ref, w_ref, ids_ref, *, k, eps, scale):
    scores, choice = _scores_and_choice(logits_ref, bias_ref)
    tokens, experts = choice.shape
    lane = jnp.broadcast_to(
        jnp.arange(experts, dtype=jnp.int32)[None, :], (tokens, experts)
    )
    col = jnp.broadcast_to(jnp.arange(k, dtype=jnp.int32)[None, :], (tokens, k))
    # Scores are bf16 values in [0, 1]: their top 16 bits carry them exactly.
    bits = jax.lax.bitcast_convert_type(scores, jnp.int32) >> 16
    key = lane * 65536 + (bits & 0xFFFF)  # < 2^26 (experts <= 1024)
    big = jnp.int32(1 << 26)  # one level
    no_key = jnp.int32(2**31 - 1)
    neg = jnp.float32(-jnp.inf)

    ids = jnp.zeros((tokens, k), jnp.int32)
    weights = jnp.zeros((tokens, k), jnp.float32)
    total = None
    v = jnp.max(choice, axis=-1, keepdims=True)  # v_1
    win = None
    for r in range(k):
        # Step r consumes v_{r+1} and slot r-1, and issues two independent
        # reductions: the next level and slot r.
        below = choice < v
        if r + 1 < k:
            v = jnp.max(jnp.where(below, choice, neg), axis=-1, keepdims=True)
        # Elements under the lowest known level move one level down; those at
        # or above it keep their (now exact) level for good.
        key = jnp.where(below, key + big, key)
        if win is None:
            win = jnp.min(key, axis=-1, keepdims=True)
        else:
            win = jnp.min(jnp.where(key > win, key, no_key), axis=-1, keepdims=True)
        idx = (win >> 16) & 1023
        w = jax.lax.bitcast_convert_type((win & 0xFFFF) << 16, jnp.float32)
        ids = jnp.where(col == r, idx, ids)
        weights = jnp.where(col == r, w, weights)
        total = w if total is None else total + w
    weights = weights / (total + eps)
    weights = weights * scale
    w_ref[...] = weights
    ids_ref[...] = ids


def _rank_kernel_1tok(logits_ref, bias_ref, w_ref, ids_ref, *, k, eps, scale):
    """rank[e] = #{j : choice[j] > choice[e] or (== and j < e)}; slot r takes
    the expert of rank r."""
    experts = logits_ref.shape[1]
    tiles = experts // 128
    scores, choice = _scores_and_choice(logits_ref, bias_ref)
    # choice[j] down the sublanes, broadcast across the lanes: [E, 128].
    col = jnp.transpose(jnp.broadcast_to(choice, (8, experts)))[:, 0:1]
    col = jnp.broadcast_to(col, (experts, 128))
    j_iota = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    e_iota = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
    ranks = []
    for t in range(tiles):
        ce = jnp.broadcast_to(choice[:, t * 128 : (t + 1) * 128], (128, 128))
        cnt = jnp.zeros((8, 128), jnp.int32)
        for b in range(tiles):
            cj = col[b * 128 : (b + 1) * 128, :]
            if b < t:
                before = cj >= ce
            elif b > t:
                before = cj > ce
            else:
                before = (cj > ce) | ((cj == ce) & (j_iota < e_iota))
            cnt = cnt + jnp.sum(before.astype(jnp.int32).reshape(16, 8, 128), axis=0)
        ranks.append(jnp.sum(cnt, axis=0, keepdims=True))
    rank = jnp.concatenate(ranks, axis=1)  # [1, E]
    kp = max(8, -(-k // 8) * 8)
    slot = jax.lax.broadcasted_iota(jnp.int32, (kp, experts), 0)
    hit = jnp.broadcast_to(rank, (kp, experts)) == slot
    expert = jax.lax.broadcasted_iota(jnp.int32, (kp, experts), 1)
    ids_c = jnp.sum(jnp.where(hit, expert, 0), axis=1, keepdims=True)  # [kp, 1]
    w_c = jnp.sum(
        jnp.where(hit, jnp.broadcast_to(scores, (kp, experts)), 0.0),
        axis=1,
        keepdims=True,
    )
    # The selected-weight sum, independent of the slot gathers above.
    total = jnp.sum(jnp.where(rank < k, scores, 0.0), axis=1, keepdims=True)
    ids = jnp.transpose(jnp.broadcast_to(ids_c, (kp, 128)))[0:1, 0:k]
    weights = jnp.transpose(jnp.broadcast_to(w_c, (kp, 128)))[0:1, 0:k]
    weights = weights / (total + eps)
    weights = weights * scale
    w_ref[...] = weights
    ids_ref[...] = ids


def run(logits, bias):
    tokens, experts = logits.shape
    k = _top_k(experts)
    if tokens == 1 and experts % 128 == 0 and k <= experts <= _RANK_MAX_EXPERTS:
        kernel = _rank_kernel_1tok
        vmem_limit = 4 * 1024 * 1024  # as upstream: same memory profile
    else:
        kernel = _levels_kernel
        vmem_limit = 32 * 1024 * 1024  # the default cap; live state is ~1 MiB
    full = lambda shape: pl.BlockSpec(shape, lambda i: (0,) * len(shape))
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(kernel, k=k, eps=EPS, scale=ROUTED_SCALE),
        out_shape=(
            jax.ShapeDtypeStruct((tokens, k), jnp.float32),
            jax.ShapeDtypeStruct((tokens, k), jnp.int32),
        ),
        grid=(1,),
        # The bias stays 1-D: [E] -> [1, E] outside the kernel is a relayout op.
        in_specs=[full((tokens, experts)), full((experts,))],
        out_specs=(full((tokens, k)), full((tokens, k))),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit,
            allow_input_fusion=[True, False],
        ),
        name=f"router_topk_{k}_of_{experts}_t{tokens}",
        **extra,
    )(logits, bias.reshape(experts).astype(jnp.float32))
