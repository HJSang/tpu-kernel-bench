"""DeepSeek-V3 sigmoid grouped top-k router for TPU v7x.

Large token counts: one Pallas kernel over a transposed layout [expert, 8, 128] in which every
(8, 128) vector register holds one expert for 1024 tokens, so the whole router (sigmoid, bias,
per-group top-2, group ranking, masked top-8 with ids and unbiased scores, normalisation) is plain
elementwise float32 arithmetic between registers: no sort, top_k, gather or scatter.

Small token counts (decode): the plain XLA path of the baseline.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_E = 256          # experts
_G = 8            # groups
_PER = 32         # experts per group
_TOPG = 4         # groups kept
_K = 8            # experts selected
_SUB = 8          # sublanes of a vector register
_LANE = 128       # lanes of a vector register
_BT = _SUB * _LANE  # tokens per kernel block
_PALLAS_MIN_TOKENS = 1024


def _router_kernel(x_ref, b_ref, ids_ref, w_ref, c_ref, s_ref):
    # x_ref, b_ref, c_ref, s_ref: [256, 8, 128]; ids_ref, w_ref: [8, 8, 128].
    neg_inf = -jnp.inf
    pos_inf = jnp.inf

    # Pass 1: scores, biased scores, exact top-2 of every group of 32.
    gmax = []
    gscore = []
    for g in range(_G):
        m1 = None
        m2 = None
        for j in range(_PER):
            e = _PER * g + j
            x = x_ref[e]
            s = 1.0 / (1.0 + jnp.exp(-x))
            c = s + b_ref[e]
            s_ref[e] = s
            c_ref[e] = c
            if j == 0:
                m1 = c
            elif j == 1:
                m2 = jnp.minimum(m1, c)
                m1 = jnp.maximum(m1, c)
            else:
                m2 = jnp.maximum(m2, jnp.minimum(m1, c))
                m1 = jnp.maximum(m1, c)
        gmax.append(m1)
        gscore.append(m1 + m2)

    # Rank of every group (number of groups ahead of it; a lower index wins an exact tie).
    rank = [None] * _G
    for h in range(_G):
        for g in range(h):
            ahead = jnp.where(gscore[g] >= gscore[h], 1.0, 0.0)  # g is ahead of h
            rank[h] = ahead if rank[h] is None else rank[h] + ahead
            behind = 1.0 - ahead                                   # h is ahead of g
            rank[g] = behind if rank[g] is None else rank[g] + behind
    gmask = [jnp.where(rank[g] < (_TOPG - 0.5), 0.0, neg_inf) for g in range(_G)]

    # Largest eligible biased score.
    m = gmax[0] + gmask[0]
    for g in range(1, _G):
        m = jnp.maximum(m, gmax[g] + gmask[g])

    # Eight rounds of: take the first expert equal to the current maximum, record its id and
    # unbiased score, knock it out, and accumulate the next maximum.
    zeros = jnp.zeros((_SUB, _LANE), jnp.float32)
    for k in range(_K):
        target = m
        idx = zeros
        sel = zeros
        nxt = None
        last = k == _K - 1
        for e in range(_E):
            c = c_ref[e]
            if k == 0:
                c = c + gmask[e // _PER]
            eq = c == target
            idx = jnp.where(eq, float(e), idx)
            sel = jnp.where(eq, s_ref[e], sel)
            target = jnp.where(eq, pos_inf, target)  # only the first equal expert is taken
            if not last:
                c = jnp.where(eq, neg_inf, c)
                c_ref[e] = c
                nxt = c if nxt is None else jnp.maximum(nxt, c)
        ids_ref[k] = idx
        w_ref[k] = sel      # raw unbiased score; normalised below
        m = nxt

    picked = [w_ref[k] for k in range(_K)]
    total = ((picked[0] + picked[1]) + (picked[2] + picked[3])) + (
        (picked[4] + picked[5]) + (picked[6] + picked[7]))
    denom = total + 1e-20
    for k in range(_K):
        w_ref[k] = (picked[k] / denom) * 2.5


def _run_pallas(logits, bias):
    tokens = logits.shape[0]
    nb = -(-tokens // _BT)
    padded = nb * _BT
    x = logits
    if padded != tokens:
        x = jnp.pad(x, ((0, padded - tokens), (0, 0)))
    # token = (block, sublane, lane); experts become the leading in-block axis.
    x = x.reshape(nb, _SUB, _LANE, _E).transpose(0, 3, 1, 2)          # [nb, 256, 8, 128]
    b = jnp.broadcast_to(bias.astype(jnp.float32)[:, None, None], (_E, _SUB, _LANE))

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    ids_f, w = pl.pallas_call(
        _router_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((nb, _K, _SUB, _LANE), jnp.float32),
            jax.ShapeDtypeStruct((nb, _K, _SUB, _LANE), jnp.float32),
        ),
        grid=(nb,),
        in_specs=[
            pl.BlockSpec((None, _E, _SUB, _LANE), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((_E, _SUB, _LANE), lambda i: (0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((None, _K, _SUB, _LANE), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, _K, _SUB, _LANE), lambda i: (i, 0, 0, 0)),
        ),
        scratch_shapes=[
            pltpu.VMEM((_E, _SUB, _LANE), jnp.float32),
            pltpu.VMEM((_E, _SUB, _LANE), jnp.float32),
        ],
        **kwargs,
    )(x, b)
    ids = ids_f.transpose(0, 2, 3, 1).reshape(padded, _K)[:tokens].astype(jnp.int32)
    w = w.transpose(0, 2, 3, 1).reshape(padded, _K)[:tokens]
    return ids, w


def _run_xla(logits, e_score_correction_bias):
    # The baseline's path, kept where the kernel's fixed 1024-token block would not pay off.
    tokens = logits.shape[0]
    scores = jax.nn.sigmoid(logits)
    choice = scores + e_score_correction_bias
    grouped = choice.reshape(tokens, _G, _PER)
    top_two = jax.lax.top_k(grouped, 2)[0]
    group_scores = top_two.sum(axis=-1, dtype=jnp.float32)
    group_ids = jax.lax.top_k(group_scores, _TOPG)[1]
    group_mask = jnp.zeros_like(group_scores, dtype=jnp.bool_)
    group_mask = group_mask.at[jnp.arange(tokens)[:, None], group_ids].set(True)
    eligible = jnp.broadcast_to(group_mask[:, :, None], (tokens, _G, _PER)).reshape(tokens, _E)
    masked = jnp.where(eligible, choice, -jnp.inf)
    ids = jax.lax.top_k(masked, _K)[1]
    weights = jnp.take_along_axis(scores, ids, axis=-1)
    weights = weights / (weights.sum(axis=-1, keepdims=True, dtype=jnp.float32) + 1e-20)
    return ids.astype(jnp.int32), (2.5 * weights).astype(jnp.float32)


def run(logits, e_score_correction_bias):
    tokens = logits.shape[0]
    if tokens >= _PALLAS_MIN_TOKENS:
        return _run_pallas(logits, e_score_correction_bias)
    return _run_xla(logits, e_score_correction_bias)
