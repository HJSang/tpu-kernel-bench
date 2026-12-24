"""Biased sigmoid MoE router top-k (decode sizes) as one Pallas TPU kernel.

Multi-token path (T in {8,16,32,64}, E % 128 == 0): the [T, E] choice/key arrays are
restacked in-kernel into a transposed, lane-packed layout [W, 128] whose lanes are
(expert group g, token t) = g*T + t and whose rows are experts inside the group.  Each
of the k argmax-and-mask rounds then reduces mostly with elementwise VPU max/min across
vregs (per-slot max, then per-slot lowest key among the max), followed by ONE
lexicographic (choice desc, key asc) butterfly over sublanes and lane groups
(pltpu.roll), instead of two serial full cross-lane reductions per round.

Other shapes (T == 1, E not a multiple of 128, ...) use the upstream formulation.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-20
ROUTED_SCALE = 2.5
_RANK_MAX_EXPERTS = 1024
_BIG = 2147483647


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
    return logits, scores, choice


# ----------------------------------------------------------------------------
# Packed multi-token kernel.
# ----------------------------------------------------------------------------
def _packed_kernel(logits_ref, bias_ref, w_ref, ids_ref, *, k, groups, eps, scale):
    tokens, experts = logits_ref.shape
    _, scores, choice = _scores_choice(logits_ref, bias_ref)
    bits = jax.lax.bitcast_convert_type(scores, jnp.int32) >> 16
    lane = jax.lax.broadcasted_iota(jnp.int32, (tokens, experts), 1)
    key = lane * 65536 + (bits & 0xFFFF)

    tiles = experts // 128
    tpg = -(-tiles // groups)
    width = tpg * 128

    def stack(x, fill):
        pieces = []
        for g in range(groups):
            lo = g * width
            hi = lo + width
            if hi <= experts:
                pieces.append(x[:, lo:hi])
            elif lo < experts:
                pad = jnp.full((tokens, hi - experts), fill, x.dtype)
                pieces.append(jnp.concatenate([x[:, lo:experts], pad], axis=1))
            else:
                pieces.append(jnp.full((tokens, width), fill, x.dtype))
        s = pieces[0] if groups == 1 else jnp.concatenate(pieces, axis=0)  # [128, W]
        return jnp.transpose(s).reshape(width // 8, 8, 128)  # [W/8, 8, 128]

    neg = jnp.float32(-jnp.inf)
    c3 = stack(choice, neg)
    k3 = stack(key, _BIG)

    def lexi(m, kk, m2, k2):
        # (choice desc, key asc) best of two candidates; keys are unique.
        kn = jnp.where(m2 > m, k2, jnp.where(m > m2, kk, jnp.minimum(kk, k2)))
        return jnp.maximum(m, m2), kn

    def allreduce(m, kk):
        # m, kk: [8, 128] per-slot best; reduce over sublanes, then over lanes with
        # equal (lane mod T).
        for s in (4, 2, 1):
            m, kk = lexi(m, kk, pltpu.roll(m, s, 0), pltpu.roll(kk, s, 0))
        sh = 64
        while sh >= tokens:
            m, kk = lexi(m, kk, pltpu.roll(m, sh, 1), pltpu.roll(kk, sh, 1))
            sh //= 2
        return kk

    row8 = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    nacc = -(-k // 8)
    accs = [jnp.zeros((8, 128), jnp.int32) for _ in range(nacc)]
    for r in range(k):
        mv = jnp.max(c3, axis=0)
        kv = jnp.min(jnp.where(c3 == mv[None], k3, _BIG), axis=0)
        best = allreduce(mv, kv)
        if r + 1 < k:
            c3 = jnp.where(k3 == best[None], neg, c3)
        a = r // 8
        accs[a] = jnp.where(row8 == (r % 8), best, accs[a])
    best_k = accs[0] if nacc == 1 else jnp.concatenate(accs, axis=0)  # [kp, 128]
    kp = best_k.shape[0]
    ids_k = best_k >> 16
    w_k = jax.lax.bitcast_convert_type((best_k & 0xFFFF) << 16, jnp.float32)
    if kp != k:
        w_k = jnp.where(jax.lax.broadcasted_iota(jnp.int32, (kp, 128), 0) < k, w_k, 0.0)
    w_k = w_k / (jnp.sum(w_k, axis=0, keepdims=True) + eps)
    w_k = w_k * scale
    zi = jnp.zeros((128 - kp, 128), jnp.int32)
    zf = jnp.zeros((128 - kp, 128), jnp.float32)
    ids_t = jnp.transpose(jnp.concatenate([ids_k, zi], axis=0))  # [128, 128]
    w_t = jnp.transpose(jnp.concatenate([w_k, zf], axis=0))
    ids_ref[...] = ids_t[0:tokens, 0:k]
    w_ref[...] = w_t[0:tokens, 0:k]


# ----------------------------------------------------------------------------
# Upstream formulations (fallback for other shapes and the one-token case).
# ----------------------------------------------------------------------------
def _topk_kernel(logits_ref, bias_ref, w_ref, ids_ref, *, k, eps, scale):
    tokens, experts = logits_ref.shape
    if tokens == 1 and experts % 128 == 0 and k <= experts <= _RANK_MAX_EXPERTS:
        return _topk_kernel_1tok(logits_ref, bias_ref, w_ref, ids_ref, k=k, eps=eps, scale=scale)
    logits, scores, choice = _scores_choice(logits_ref, bias_ref)
    lane = jnp.broadcast_to(jnp.arange(experts, dtype=jnp.int32)[None, :], (tokens, experts))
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
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + eps)
    weights = weights * scale
    w_ref[...] = weights
    ids_ref[...] = ids


def _topk_kernel_1tok(logits_ref, bias_ref, w_ref, ids_ref, *, k, eps, scale):
    experts = logits_ref.shape[1]
    tiles = experts // 128
    _, scores, choice = _scores_choice(logits_ref, bias_ref)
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
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + eps)
    weights = weights * scale
    w_ref[...] = weights
    ids_ref[...] = ids


def _packed_ok(tokens, experts, k):
    return (
        tokens > 1
        and tokens % 8 == 0
        and 128 % tokens == 0
        and experts % 128 == 0
        and k <= 16
        and experts * 65536 + 65535 < _BIG
    )


def run(logits, bias):
    tokens, experts = logits.shape
    k = _top_k(experts)
    if _packed_ok(tokens, experts, k):
        groups = 128 // tokens
        kernel = functools.partial(_packed_kernel, k=k, groups=groups, eps=EPS, scale=ROUTED_SCALE)
    else:
        kernel = functools.partial(_topk_kernel, k=k, eps=EPS, scale=ROUTED_SCALE)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    full = lambda shape: pl.BlockSpec(shape, lambda i: (0,) * len(shape))
    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((tokens, k), jnp.float32),
            jax.ShapeDtypeStruct((tokens, k), jnp.int32),
        ),
        grid=(1,),
        in_specs=[full((tokens, experts)), full((experts,))],
        out_specs=(full((tokens, k)), full((tokens, k))),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=8 * 1024 * 1024,
            allow_input_fusion=[True, False],
        ),
        interpret=interpret,
        name=f"router_topk_{k}_of_{experts}",
    )(logits, bias.reshape(experts).astype(jnp.float32))
