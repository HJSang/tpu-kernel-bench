"""Biased sigmoid MoE router top-k (fused Pallas, TPU v7x).

T == 1 (or E not a multiple of 128): the upstream kernels (rank path / round loop).
1 < T <= 128, E % 128 == 0: a transposed round loop.  Experts go down the
sublanes / vreg rows and tokens across the lanes, so every per-round reduction
over experts is elementwise VPU work across vregs plus one small sublane
reduction -- no serial cross-lane (XLU) reductions in the k-round chain.
Each element carries key = expert * 2^16 + bf16 score bits, so the winning key
gives both the id (lowest id on exact ties) and the unbiased weight.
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
    scores = (
        (1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32))))
        .astype(logits.dtype)
        .astype(jnp.float32)
    )
    choice = scores + bias_ref[...].reshape(1, -1).astype(jnp.float32)
    return scores, choice


# ----------------------------------------------------------------------------
# Upstream formulations (used for T == 1 and for E not a multiple of 128).
# ----------------------------------------------------------------------------
def _topk_kernel_loop(logits_ref, bias_ref, w_ref, ids_ref, *, k):
    scores, choice = _scores_choice(logits_ref, bias_ref)
    tokens, experts = choice.shape
    lane = jnp.broadcast_to(
        jnp.arange(experts, dtype=jnp.int32)[None, :], (tokens, experts)
    )
    col = jnp.broadcast_to(jnp.arange(k, dtype=jnp.int32)[None, :], (tokens, k))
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


def _topk_kernel_1tok(logits_ref, bias_ref, w_ref, ids_ref, *, k):
    experts = logits_ref.shape[1]
    tiles = experts // 128
    scores, choice = _scores_choice(logits_ref, bias_ref)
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
    ids_c = jnp.sum(jnp.where(hit, expert, 0), axis=1, keepdims=True)
    w_c = jnp.sum(
        jnp.where(hit, jnp.broadcast_to(scores, (kp, experts)), 0.0),
        axis=1,
        keepdims=True,
    )
    ids = jnp.transpose(jnp.broadcast_to(ids_c, (kp, 128)))[0:1, 0:k]
    weights = jnp.transpose(jnp.broadcast_to(w_c, (kp, 128)))[0:1, 0:k]
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + EPS)
    w_ref[...] = weights * ROUTED_SCALE
    ids_ref[...] = ids


# ----------------------------------------------------------------------------
# Transposed round loop for 1 < T <= 128, E % 128 == 0.
# ----------------------------------------------------------------------------
def _topk_kernel_t(logits_ref, bias_ref, w_ref, ids_ref, x_ref, k_ref, *, k):
    tokens, experts = logits_ref.shape
    tiles = experts // 128
    scores, choice = _scores_choice(logits_ref, bias_ref)
    bits = jax.lax.shift_right_logical(
        jax.lax.bitcast_convert_type(scores, jnp.int32), 16
    )
    lane = jax.lax.broadcasted_iota(jnp.int32, (tokens, experts), 1)
    key = lane * 65536 + bits
    if tokens < 128:
        choice = jnp.concatenate(
            [choice, jnp.zeros((128 - tokens, experts), jnp.float32)], axis=0
        )
        key = jnp.concatenate(
            [key, jnp.zeros((128 - tokens, experts), jnp.int32)], axis=0
        )
    # x_ref[e, t] = choice[t, e]; k_ref[e, t] = key[t, e].
    for c in range(tiles):
        sl = slice(c * 128, (c + 1) * 128)
        x_ref[sl, :] = jnp.transpose(choice[:, sl])
        k_ref[sl, :] = jnp.transpose(key[:, sl])

    neg = jnp.float32(-jnp.inf)
    big = jnp.int32(2**31 - 1)
    kp = max(8, -(-k // 8) * 8)
    slot = jax.lax.broadcasted_iota(jnp.int32, (kp, 128), 0)
    acc = jnp.zeros((kp, 128), jnp.int32)
    best8 = None
    for r in range(k):
        parts = []
        for b in range(tiles):
            av = ak = None
            for i in range(16):
                rows = pl.ds(b * 128 + i * 8, 8)
                v = x_ref[rows, :]
                kk = k_ref[rows, :]
                if r > 0:
                    v = jnp.where(kk == best8, neg, v)
                    if r < k - 1:  # the last round's mask is never read again
                        x_ref[rows, :] = v
                if av is None:
                    av, ak = v, kk
                else:
                    # rows visited in increasing order: strict > keeps lowest id on ties
                    gt = v > av
                    av = jnp.maximum(av, v)
                    ak = jnp.where(gt, kk, ak)
            parts.append((av, ak))
        # ordered tree combine (lower block wins ties)
        while len(parts) > 1:
            nxt = []
            for j in range(0, len(parts) - 1, 2):
                (lv, lk), (hv, hk) = parts[j], parts[j + 1]
                gt = hv > lv
                nxt.append((jnp.maximum(lv, hv), jnp.where(gt, hk, lk)))
            if len(parts) % 2:
                nxt.append(parts[-1])
            parts = nxt
        av, ak = parts[0]
        m = jnp.max(av, axis=0, keepdims=True)
        best = jnp.min(jnp.where(av == m, ak, big), axis=0, keepdims=True)  # [1,128]
        best8 = jnp.broadcast_to(best, (8, 128))
        acc = jnp.where(slot == r, jnp.broadcast_to(best, (kp, 128)), acc)

    ids = jax.lax.shift_right_logical(acc, 16)
    w = jax.lax.bitcast_convert_type(jax.lax.shift_left(acc & 0xFFFF, 16), jnp.float32)
    w = jnp.where(slot < k, w, 0.0)
    w = w / (jnp.sum(w, axis=0, keepdims=True) + EPS)
    w = w * ROUTED_SCALE
    w = jnp.concatenate([w, jnp.zeros((128 - kp, 128), jnp.float32)], axis=0)
    ids = jnp.concatenate([ids, jnp.zeros((128 - kp, 128), jnp.int32)], axis=0)
    w_ref[...] = jnp.transpose(w)[:tokens, :k]
    ids_ref[...] = jnp.transpose(ids)[:tokens, :k]


def run(logits, bias):
    tokens, experts = logits.shape
    k = _top_k(experts)
    interpret = jax.default_backend() != "tpu"
    full = lambda shape: pl.BlockSpec(shape, lambda i: (0,) * len(shape))
    scratch = []
    if tokens == 1 and experts % 128 == 0 and experts <= _RANK_MAX_EXPERTS:
        kern = functools.partial(_topk_kernel_1tok, k=k)
    elif 1 < tokens <= 128 and experts % 128 == 0:
        kern = functools.partial(_topk_kernel_t, k=k)
        scratch = [
            pltpu.VMEM((experts, 128), jnp.float32),
            pltpu.VMEM((experts, 128), jnp.int32),
        ]
    else:
        kern = functools.partial(_topk_kernel_loop, k=k)
    return pl.pallas_call(
        kern,
        out_shape=(
            jax.ShapeDtypeStruct((tokens, k), jnp.float32),
            jax.ShapeDtypeStruct((tokens, k), jnp.int32),
        ),
        grid=(1,),
        in_specs=[full((tokens, experts)), full((experts,))],
        out_specs=(full((tokens, k)), full((tokens, k))),
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=16 * 1024 * 1024,
            allow_input_fusion=[True, False],
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"router_topk_{k}_of_{experts}",
    )(logits, bias.reshape(experts).astype(jnp.float32))
