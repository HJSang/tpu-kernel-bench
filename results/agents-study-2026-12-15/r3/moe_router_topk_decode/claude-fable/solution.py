"""Fused Pallas router top-k (sigmoid scores, biased choice, lowest-id ties).

Three static paths, picked from shapes alone:

* T == 1, E % 128 == 0: top-k by rank (the upstream formulation), with the id
  and the weight of each slot packed into one key so that a single cross-lane
  reduction and a single transpose produce both.
* 8 <= T <= 32, T % 8 == 0, E % 128 == 0: "two-level" selection with ONE
  cross-lane reduction per round instead of two.  The state is the current
  level m (largest remaining choice value) and the next level n below it.  One
  int32 min over a row-stacked [2T, E] array returns both the lowest tied id
  (packed with its score bits) at level m -- or at level n when m is exhausted
  -- and the level below n.
* otherwise: upstream's argmax-and-mask rounds, with the weight total
  accumulated in the loop instead of a final cross-lane sum.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-20
ROUTED_SCALE = 2.5
_RANK_MAX_EXPERTS = 1024
_INT_MAX = 2147483647
_INT_MIN = -2147483648
_OFF = 1 << 27  # above every packed key (experts * 2^16 < 2^26)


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


def _packed_key(scores, lane):
    # bf16 scores fit in 16 bits: key = expert * 2^16 + score bits.
    bits = jax.lax.bitcast_convert_type(scores, jnp.int32) >> 16
    return lane * 65536 + (bits & 0xFFFF)


def _unpack(best):
    idx = best >> 16
    w = jax.lax.bitcast_convert_type((best & 0xFFFF) << 16, jnp.float32)
    return idx, w


def _finish(weights, total, w_ref, ids_ref, ids, eps, scale):
    weights = weights / (total + eps)
    weights = weights * scale
    w_ref[...] = weights
    ids_ref[...] = ids


def _rounds_kernel(logits_ref, bias_ref, w_ref, ids_ref, *, k, eps, scale):
    """Upstream argmax-and-mask rounds (any T, any E)."""
    scores, choice = _scores_and_choice(logits_ref, bias_ref)
    tokens, experts = choice.shape
    lane = jnp.broadcast_to(
        jnp.arange(experts, dtype=jnp.int32)[None, :], (tokens, experts)
    )
    col = jnp.broadcast_to(jnp.arange(k, dtype=jnp.int32)[None, :], (tokens, k))
    ids = jnp.zeros((tokens, k), jnp.int32)
    weights = jnp.zeros((tokens, k), jnp.float32)
    total = jnp.zeros((tokens, 1), jnp.float32)
    neg = jnp.float32(-jnp.inf)
    key = _packed_key(scores, lane)
    no_key = jnp.int32(experts * 65536)
    for r in range(k):
        m = jnp.max(choice, axis=-1, keepdims=True)
        best = jnp.min(jnp.where(choice == m, key, no_key), axis=-1, keepdims=True)
        idx, w = _unpack(best)
        ids = jnp.where(col == r, idx, ids)
        weights = jnp.where(col == r, w, weights)
        total = total + w
        if r + 1 < k:
            choice = jnp.where(lane == idx, neg, choice)
    _finish(weights, total, w_ref, ids_ref, ids, eps, scale)


def _levels_kernel(logits_ref, bias_ref, w_ref, ids_ref, *, k, eps, scale):
    """One cross-lane reduction per round (T % 8 == 0, E % 128 == 0).

    oc is an order-preserving int32 image of choice (finite, never -0.0, so
    equal floats <=> equal ints).  Invariants at the top of each round:
      m: a level whose remaining members are exactly {oc == m, live != INT_MAX};
      n: the largest level strictly below m (none of its members picked yet).
    Round: best = min over [members of m: key | members of n: key + OFF];
    it comes from m while m has members (lowest id first), else from n, in
    which case (m, n) <- (n, largest level below n), the latter read from the
    second half of the same stacked reduction.
    """
    scores, choice = _scores_and_choice(logits_ref, bias_ref)
    tokens, experts = choice.shape
    lane = jnp.broadcast_to(
        jnp.arange(experts, dtype=jnp.int32)[None, :], (tokens, experts)
    )
    col = jnp.broadcast_to(jnp.arange(k, dtype=jnp.int32)[None, :], (tokens, k))
    key = _packed_key(scores, lane)
    key_n = key + _OFF
    cb = jax.lax.bitcast_convert_type(choice, jnp.int32)
    oc = jnp.where(cb < 0, -1 - (cb & 0x7FFFFFFF), cb)
    noc = -1 - oc  # order-reversed image; min(noc) <-> max(oc)

    big = jnp.int32(_INT_MAX)
    ids = jnp.zeros((tokens, k), jnp.int32)
    weights = jnp.zeros((tokens, k), jnp.float32)
    total = jnp.zeros((tokens, 1), jnp.float32)
    # No level is current yet (INT_MIN is not the image of a finite float);
    # the top level is "next".
    m = jnp.full((tokens, 1), _INT_MIN, jnp.int32)
    n = -1 - jnp.min(noc, axis=-1, keepdims=True)
    live = key  # packed key while the expert is unpicked, INT_MAX afterwards
    for r in range(k):
        cand = jnp.where(oc == m, live, jnp.where(oc == n, key_n, big))
        if r + 1 < k:
            below = jnp.where(oc < n, noc, big)
            res = jnp.min(
                jnp.concatenate([cand, below], axis=0), axis=-1, keepdims=True
            )
            best = res[0:tokens]
            nxt = -1 - res[tokens : 2 * tokens]
        else:
            best = jnp.min(cand, axis=-1, keepdims=True)
        picked = best & (_OFF - 1)
        idx, w = _unpack(picked)
        ids = jnp.where(col == r, idx, ids)
        weights = jnp.where(col == r, w, weights)
        total = total + w
        if r + 1 < k:
            from_n = best >= _OFF
            m = jnp.where(from_n, n, m)
            n = jnp.where(from_n, nxt, n)
            live = jnp.where(live == picked, big, live)
    _finish(weights, total, w_ref, ids_ref, ids, eps, scale)


def _rank_kernel(logits_ref, bias_ref, w_ref, ids_ref, *, k, eps, scale):
    """One token: top-k by rank (upstream), one packed gather reduction.

    rank[e] = #{j : choice[j] > choice[e] or (choice[j] == choice[e] and j < e)}.
    """
    experts = logits_ref.shape[1]
    tiles = experts // 128
    scores, choice = _scores_and_choice(logits_ref, bias_ref)
    # choice[j] down the sublanes, broadcast across the lanes: [E, 128].
    cc = jnp.transpose(jnp.broadcast_to(choice, (8, experts)))[:, 0:1]
    cc = jnp.broadcast_to(cc, (experts, 128))
    j_iota = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    e_iota = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
    ranks = []
    for t in range(tiles):
        ce = jnp.broadcast_to(choice[:, t * 128 : (t + 1) * 128], (128, 128))
        cnt = jnp.zeros((8, 128), jnp.int32)
        for b in range(tiles):
            cj = cc[b * 128 : (b + 1) * 128, :]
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
    expert = jax.lax.broadcasted_iota(jnp.int32, (1, experts), 1)
    key = jnp.broadcast_to(_packed_key(scores, expert), (kp, experts))
    # Exactly one hit per slot: the sum is that expert's packed (id, score).
    packed_c = jnp.sum(jnp.where(hit, key, 0), axis=1, keepdims=True)  # [kp, 1]
    packed = jnp.transpose(jnp.broadcast_to(packed_c, (kp, 128)))[0:1, 0:k]
    ids, weights = _unpack(packed)
    total = jnp.sum(weights, axis=-1, keepdims=True)
    _finish(weights, total, w_ref, ids_ref, ids, eps, scale)


def _pick_kernel(tokens, experts, k):
    if tokens == 1 and experts % 128 == 0 and k <= experts <= _RANK_MAX_EXPERTS:
        return _rank_kernel
    if tokens % 8 == 0 and 8 <= tokens <= 32 and experts % 128 == 0 and k < experts:
        return _levels_kernel
    return _rounds_kernel


def run(logits, bias):
    tokens, experts = logits.shape
    k = _top_k(experts)
    kernel = _pick_kernel(tokens, experts, k)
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
        # The bias stays 1-D, as upstream: [E] and [1, E] tile differently.
        in_specs=[full((tokens, experts)), full((experts,))],
        out_specs=(full((tokens, k)), full((tokens, k))),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=4 * 1024 * 1024,
            allow_input_fusion=[True, False],
        ),
        name=f"router_topk_{k}_of_{experts}",
        **extra,
    )(logits, bias.reshape(experts).astype(jnp.float32))
