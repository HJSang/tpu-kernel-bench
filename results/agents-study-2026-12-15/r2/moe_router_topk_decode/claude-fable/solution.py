"""MoE router top-k (sigmoid scores + bias, top-k, renormalize, scale) for TPU v7x.

T == 1 (and row counts that are not a multiple of 8) keep the upstream SGLang
kernel formulations (rank path / argmax-and-mask rounds).  For T % 8 == 0 with
bf16 logits the k rounds use ONE cross-lane reduction per round instead of two:
the three quantities a round needs (lowest tied key, highest tied key, next
distinct level) are stacked along rows and reduced by a single int32 min.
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


def _scores_choice(logits_ref, bias_ref):
    logits = logits_ref[...]
    # sigmoid in f32, rounded to the logits dtype, promoted back to f32.
    scores = (
        (1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32))))
        .astype(logits.dtype)
        .astype(jnp.float32)
    )
    choice = scores + bias_ref[...].reshape(1, -1).astype(jnp.float32)
    return logits, scores, choice


# ----------------------------------------------------------------------------
# One reduction per round (T % 8 == 0, bf16 logits).
# ----------------------------------------------------------------------------
def _topk_kernel_fused(logits_ref, bias_ref, w_ref, ids_ref, *, k, eps, scale):
    _, scores, choice = _scores_choice(logits_ref, bias_ref)
    tokens, experts = choice.shape
    # -0.0 and +0.0 compare equal as floats; give them one bit pattern.
    choice = jnp.where(choice == 0.0, jnp.float32(0.0), choice)
    lane = jax.lax.broadcasted_iota(jnp.int32, (tokens, experts), 1)
    col = jax.lax.broadcasted_iota(jnp.int32, (tokens, k), 1)
    big = jnp.int32(0x7FFFFFFF)

    # key = expert * 2^16 + bf16 score bits: unique, ordered by expert id.
    bits = jax.lax.bitcast_convert_type(scores, jnp.int32) >> 16
    key = lane * 65536 + (bits & 0xFFFF)
    nkey = jnp.int32(0) - key
    # n: order-reversing int32 image of the finite f32 choice (smaller n is a
    # larger choice; equal choice <=> equal n).  Removed experts hold `big`.
    ic = jax.lax.bitcast_convert_type(choice, jnp.int32)
    ic = jnp.where(ic < 0, ic ^ jnp.int32(0x7FFFFFFF), ic)
    n = jnp.int32(0) - ic

    ids = jnp.zeros((tokens, k), jnp.int32)
    weights = jnp.zeros((tokens, k), jnp.float32)
    m = jnp.min(n, axis=-1, keepdims=True)  # current best level per token
    for r in range(k):
        tied = n == m
        stacked = jnp.concatenate(
            [
                jnp.where(tied, key, big),  # -> lowest tied expert (+ its score)
                jnp.where(tied, nkey, big),  # -> minus the highest tied key
                jnp.where(n > m, n, big),  # -> next distinct level
            ],
            axis=0,
        )
        red = jnp.min(stacked, axis=-1, keepdims=True)  # [3T, 1]
        best = red[0:tokens]
        idx = best >> 16
        w = jax.lax.bitcast_convert_type((best & 0xFFFF) << 16, jnp.float32)
        ids = jnp.where(col == r, idx, ids)
        weights = jnp.where(col == r, w, weights)
        if r + 1 < k:
            nmax = red[tokens : 2 * tokens]
            nxt = red[2 * tokens : 3 * tokens]
            # Another expert still tied at this level iff lowest != highest key.
            m = jnp.where(best + nmax != 0, m, nxt)
            n = jnp.where(key == best, big, n)
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + eps)
    weights = weights * scale
    w_ref[...] = weights
    ids_ref[...] = ids


# ----------------------------------------------------------------------------
# Upstream formulations (SGLang-TorchTPU router_topk.py, Apache-2.0).
# ----------------------------------------------------------------------------
def _topk_kernel(logits_ref, bias_ref, w_ref, ids_ref, *, k, eps, scale):
    tokens, experts = logits_ref.shape
    if tokens == 1 and experts % 128 == 0 and k <= experts <= _RANK_MAX_EXPERTS:
        return _topk_kernel_1tok(
            logits_ref, bias_ref, w_ref, ids_ref, k=k, eps=eps, scale=scale
        )
    logits = logits_ref[...]
    scores = (
        (1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32))))
        .astype(logits.dtype)
        .astype(jnp.float32)
    )
    choice = scores + bias_ref[...].reshape(1, -1).astype(jnp.float32)
    tokens, experts = choice.shape
    lane = jnp.broadcast_to(
        jnp.arange(experts, dtype=jnp.int32)[None, :], (tokens, experts)
    )
    col = jnp.broadcast_to(jnp.arange(k, dtype=jnp.int32)[None, :], (tokens, k))
    ids = jnp.zeros((tokens, k), jnp.int32)
    weights = jnp.zeros((tokens, k), jnp.float32)
    neg = jnp.float32(-jnp.inf)
    packed = logits.dtype == jnp.bfloat16
    if packed:
        bits = jax.lax.bitcast_convert_type(scores, jnp.int32) >> 16
        key = lane * 65536 + (bits & 0xFFFF)
        no_key = jnp.int32(experts * 65536)
    for r in range(k):
        m = jnp.max(choice, axis=-1, keepdims=True)
        if packed:
            best = jnp.min(jnp.where(choice == m, key, no_key), axis=-1, keepdims=True)
            idx = best >> 16
            w = jax.lax.bitcast_convert_type((best & 0xFFFF) << 16, jnp.float32)
        else:
            idx = jnp.min(jnp.where(choice == m, lane, experts), axis=-1, keepdims=True)
            w = jnp.sum(jnp.where(lane == idx, scores, 0.0), axis=-1, keepdims=True)
        ids = jnp.where(col == r, idx, ids)
        weights = jnp.where(col == r, w, weights)
        choice = jnp.where(lane == idx, neg, choice)
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + eps)
    weights = weights * scale
    w_ref[...] = weights
    ids_ref[...] = ids


def _topk_kernel_1tok(logits_ref, bias_ref, w_ref, ids_ref, *, k, eps, scale):
    experts = logits_ref.shape[1]
    tiles = experts // 128
    logits = logits_ref[...]
    scores = (
        (1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32))))
        .astype(logits.dtype)
        .astype(jnp.float32)
    )
    choice = scores + bias_ref[...].reshape(1, -1).astype(jnp.float32)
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
    ids = jnp.transpose(jnp.broadcast_to(ids_c, (kp, 128)))[0:1, 0:k]
    weights = jnp.transpose(jnp.broadcast_to(w_c, (kp, 128)))[0:1, 0:k]
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + eps)
    weights = weights * scale
    w_ref[...] = weights
    ids_ref[...] = ids


def _full(shape):
    return pl.BlockSpec(shape, lambda i: (0,) * len(shape))


def run(logits, bias):
    tokens, experts = logits.shape
    k = _top_k(experts)
    fused = tokens % 8 == 0 and logits.dtype == jnp.bfloat16
    kernel = _topk_kernel_fused if fused else _topk_kernel
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(kernel, k=k, eps=EPS, scale=ROUTED_SCALE),
        out_shape=(
            jax.ShapeDtypeStruct((tokens, k), jnp.float32),
            jax.ShapeDtypeStruct((tokens, k), jnp.int32),
        ),
        grid=(1,),
        in_specs=[_full((tokens, experts)), _full((experts,))],
        out_specs=(_full((tokens, k)), _full((tokens, k))),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=(16 if fused else 4) * 1024 * 1024,
            allow_input_fusion=[True, False],
        ),
        name=f"router_topk_{k}_of_{experts}",
        **kwargs,
    )(logits, bias.reshape(experts).astype(jnp.float32))
