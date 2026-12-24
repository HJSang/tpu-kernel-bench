"""Biased sigmoid router top-k (fused Pallas, TPU).

T == 1 (E % 128 == 0): rank formulation (same as upstream shipped kernel).
T in {8,16,32,64,128}, E % 128 == 0: transposed iterative kernel. Experts are
laid out down the sublanes / across vregs and (token, expert-group) across the
lanes, so each of the k argmax rounds is an elementwise max/min tree over
vregs plus a short sublane reduce and log2(128/T) lane rolls, instead of two
full 128-lane cross-lane reductions per round.
Other shapes: upstream argmax-and-mask kernel.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-20
ROUTED_SCALE = 2.5


def _top_k(experts):
    if experts == 896:
        return 16
    if experts == 288:
        return 8
    raise ValueError(f"unsupported static expert count: {experts}")


def _sig_scores(logits):
    return ((1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32))))
            .astype(logits.dtype).astype(jnp.float32))


# ----------------------------------------------------------------------------
# Generic argmax-and-mask kernel (fallback, upstream formulation).
def _iter_kernel(logits_ref, bias_ref, w_ref, ids_ref, *, k):
    logits = logits_ref[...]
    scores = _sig_scores(logits)
    choice = scores + bias_ref[...].reshape(1, -1).astype(jnp.float32)
    tokens, experts = choice.shape
    lane = jax.lax.broadcasted_iota(jnp.int32, (tokens, experts), 1)
    col = jax.lax.broadcasted_iota(jnp.int32, (tokens, k), 1)
    ids = jnp.zeros((tokens, k), jnp.int32)
    weights = jnp.zeros((tokens, k), jnp.float32)
    neg = jnp.float32(-jnp.inf)
    bits = jax.lax.bitcast_convert_type(scores, jnp.int32) >> 16
    key = lane * 65536 + (bits & 0xFFFF)
    no_key = jnp.int32(experts * 65536)
    for r in range(k):
        m = jnp.max(choice, axis=-1, keepdims=True)
        best = jnp.min(jnp.where(choice == m, key, no_key), axis=-1, keepdims=True)
        idx = best >> 16
        w = jax.lax.bitcast_convert_type((best & 0xFFFF) << 16, jnp.float32)
        ids = jnp.where(col == r, idx, ids)
        weights = jnp.where(col == r, w, weights)
        choice = jnp.where(lane == idx, neg, choice)
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + EPS)
    w_ref[...] = weights * ROUTED_SCALE
    ids_ref[...] = ids


# ----------------------------------------------------------------------------
# One token: rank formulation (upstream shipped kernel).
def _rank_kernel(logits_ref, bias_ref, w_ref, ids_ref, *, k):
    experts = logits_ref.shape[1]
    tiles = experts // 128
    logits = logits_ref[...]
    scores = _sig_scores(logits)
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
    w_c = jnp.sum(jnp.where(hit, jnp.broadcast_to(scores, (kp, experts)), 0.0),
                  axis=1, keepdims=True)
    ids = jnp.transpose(jnp.broadcast_to(ids_c, (kp, 128)))[0:1, 0:k]
    weights = jnp.transpose(jnp.broadcast_to(w_c, (kp, 128)))[0:1, 0:k]
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + EPS)
    w_ref[...] = weights * ROUTED_SCALE
    ids_ref[...] = ids


# ----------------------------------------------------------------------------
# Small batches: transposed layout.
def _trans_kernel(logits_ref, bias_ref, w_ref, ids_ref, *, k):
    tokens, experts = logits_ref.shape
    nt = experts // 128
    groups = 128 // tokens            # expert groups packed across the lanes
    tpg = -(-nt // groups)            # 128-expert tiles per group
    P = tpg * 128                     # experts per group (rows after transpose)
    logits = logits_ref[...]
    scores = _sig_scores(logits)
    choice = scores + bias_ref[...].reshape(1, -1).astype(jnp.float32)

    def stack(x, fill):
        parts = []
        for g in range(groups):
            lo = g * P
            hi = min((g + 1) * P, experts)
            if hi > lo:
                part = x[:, lo:hi]
                if hi - lo < P:
                    part = jnp.concatenate(
                        [part, jnp.full((tokens, P - (hi - lo)), fill, x.dtype)], axis=1)
            else:
                part = jnp.full((tokens, P), fill, x.dtype)
            parts.append(part)
        return jnp.concatenate(parts, axis=0) if groups > 1 else parts[0]

    neg = jnp.float32(-jnp.inf)
    c = jnp.transpose(stack(choice, -jnp.inf))      # [P, 128]
    s = jnp.transpose(stack(scores, 0.0))           # [P, 128]
    row = jax.lax.broadcasted_iota(jnp.int32, (P, 128), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (P, 128), 1)
    eid = (lane // tokens) * P + row                # expert id (>= E on padding)
    bits = jax.lax.bitcast_convert_type(s, jnp.int32) >> 16
    key = eid * 65536 + (bits & 0xFFFF)
    no_key = jnp.int32(0x7FFFFFFF)

    shifts = []
    sh = 64
    while sh >= tokens:
        shifts.append(sh)
        sh //= 2

    kp = max(8, -(-k // 8) * 8)
    out_row = jax.lax.broadcasted_iota(jnp.int32, (kp, 128), 0)
    res = jnp.zeros((kp, 128), jnp.int32)
    nv = P // 8
    c = c.reshape(nv, 8, 128)
    key = key.reshape(nv, 8, 128)

    def allreduce(x, op):
        # x: [8, 128]; result is the reduction over all sublanes and over the
        # lane groups (lanes congruent mod T), broadcast back to every slot.
        for sh in (4, 2, 1):
            x = op(x, pltpu.roll(x, sh, 0))
        for sh in shifts:
            x = op(x, pltpu.roll(x, sh, 1))
        return x

    for r in range(k):
        m = allreduce(jnp.max(c, axis=0), jnp.maximum)          # [8, 128]
        best = allreduce(jnp.min(jnp.where(c == m[None], key, no_key), axis=0),
                         jnp.minimum)
        res = jnp.where(out_row == r, best[0:1, :], res)
        c = jnp.where(key == best[None], neg, c)
    res_t = jnp.transpose(res)[0:tokens, 0:k]       # [T, k]
    ids = res_t >> 16
    weights = jax.lax.bitcast_convert_type((res_t & 0xFFFF) << 16, jnp.float32)
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + EPS)
    w_ref[...] = weights * ROUTED_SCALE
    ids_ref[...] = ids


def run(logits, bias):
    tokens, experts = logits.shape
    k = _top_k(experts)
    if tokens == 1 and experts % 128 == 0 and k <= experts <= 1024:
        kern = _rank_kernel
    elif experts % 128 == 0 and tokens % 8 == 0 and 128 % tokens == 0:
        kern = _trans_kernel
    else:
        kern = _iter_kernel
    full = lambda shape: pl.BlockSpec(shape, lambda i: (0,) * len(shape))
    interp = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    return pl.pallas_call(
        functools.partial(kern, k=k),
        out_shape=(
            jax.ShapeDtypeStruct((tokens, k), jnp.float32),
            jax.ShapeDtypeStruct((tokens, k), jnp.int32),
        ),
        grid=(1,),
        in_specs=[full((tokens, experts)), full((experts,))],
        out_specs=(full((tokens, k)), full((tokens, k))),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=4 * 1024 * 1024,
            allow_input_fusion=[True, False],
        ),
        interpret=interp,
        name=f"router_topk_{k}_of_{experts}",
    )(logits, bias.reshape(experts).astype(jnp.float32))
