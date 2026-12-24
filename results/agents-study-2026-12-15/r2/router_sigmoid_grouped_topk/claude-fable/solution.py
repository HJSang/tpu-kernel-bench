"""DeepSeek-V3 sigmoid grouped top-k router for TPU v7x.

Experts are moved to the leading (non-vector) axis, so each expert's scores for a block of tokens is one
vector value and the whole selection is a fixed compare-exchange network of elementwise vector ops:
  * per group of 32 experts: sort 4x8 (19-CE networks), 3 bitonic "top-8" merges -> sorted top-8 list
    (key = biased score, exact float32; payload = int32 packing the unbiased score in 22-bit fixed point
    and the expert id);
  * group score = top1 + top2, group rank by 28 pairwise compares, ineligible groups' keys -> -inf;
  * 7 more top-8 merges across the 8 groups -> the 8 winners, already sorted by biased score.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_E = 256          # experts
_G = 8            # groups
_GS = 32          # experts per group
_K = 8            # experts kept
_KG = 4           # groups kept
_SCALE = 2.5
_QBITS = 22       # fixed-point bits of the unbiased score carried in the payload
_Q = float(1 << _QBITS)
_QINV = 1.0 / _Q
_SMALL_MAX = 127  # up to this many tokens: one (1, tokens) vector per expert, sigmoid done by XLA

# 19 compare-exchanges sorting 8 values (descending with _cx putting the larger first).
_SORT8 = ((0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7), (0, 1), (2, 3), (4, 5), (6, 7),
          (2, 4), (3, 5), (1, 4), (3, 6), (1, 2), (3, 4), (5, 6))
# Bitonic sorter for 8 values.
_BITONIC8 = ((0, 4), (1, 5), (2, 6), (3, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 1), (2, 3), (4, 5), (6, 7))


def _cx(keys, pays, i, j):
    """Larger key (with its payload) to slot i, smaller to slot j."""
    a, b = keys[i], keys[j]
    gt = a > b
    keys[i] = jnp.maximum(a, b)
    keys[j] = jnp.minimum(a, b)
    pa, pb = pays[i], pays[j]
    pays[i] = jnp.where(gt, pa, pb)
    pays[j] = jnp.where(gt, pb, pa)


def _sort8(keys, pays):
    keys, pays = list(keys), list(pays)
    for i, j in _SORT8:
        _cx(keys, pays, i, j)
    return keys, pays


def _merge_top8(a, b):
    """Sorted (descending) top-8 of the union of two sorted-descending 8-lists of (keys, payloads)."""
    (ka, pa), (kb, pb) = a, b
    keys, pays = [], []
    for i in range(8):
        x, y = ka[i], kb[7 - i]
        gt = x > y
        keys.append(jnp.maximum(x, y))
        pays.append(jnp.where(gt, pa[i], pb[7 - i]))
    for i, j in _BITONIC8:
        _cx(keys, pays, i, j)
    return keys, pays


def _select(load):
    """load(e) -> (biased score, payload) vectors of expert e. Returns 8 ids and 8 weights (vectors)."""
    groups = []
    for g in range(_G):
        items = [load(g * _GS + r) for r in range(_GS)]
        lists = []
        for q in range(4):
            part = items[8 * q:8 * q + 8]
            lists.append(_sort8([k for k, _ in part], [p for _, p in part]))
        groups.append(_merge_top8(_merge_top8(lists[0], lists[1]), _merge_top8(lists[2], lists[3])))

    # Group score: sum of the two largest biased scores. Rank = number of groups that beat it
    # (larger score, or equal score and smaller group index).
    score = [k[0] + k[1] for k, _ in groups]
    rank = [None] * _G
    for h in range(_G):
        for g in range(h + 1, _G):
            t = jnp.where(score[h] >= score[g], 1, 0).astype(jnp.int32)  # 1: h beats g, 0: g beats h
            rank[g] = t if rank[g] is None else rank[g] + t
            rank[h] = (1 - t) if rank[h] is None else rank[h] + (1 - t)
    neg_inf = float("-inf")
    masked = []
    for g in range(_G):
        keep = rank[g] < _KG
        keys, pays = groups[g]
        masked.append(([jnp.where(keep, k, neg_inf) for k in keys], pays))

    while len(masked) > 1:
        masked = [_merge_top8(masked[i], masked[i + 1]) for i in range(0, len(masked), 2)]
    _, pays = masked[0]

    ids = [p & (_E - 1) for p in pays]
    s = [(p >> 8).astype(jnp.float32) * _QINV for p in pays]
    total = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
    inv = _SCALE / (total + 1e-20)
    return ids, [v * inv for v in s]


def _kernel_raw(x_ref, b_ref, ids_ref, w_ref):
    """x_ref [1, 256, 8, 128] logits (expert-major), b_ref [256, 8, 128] bias; outputs [1, 8, 8, 128]."""
    def load(e):
        s = 1.0 / (1.0 + jnp.exp(-x_ref[0, e]))
        c = s + b_ref[e]
        p = ((s * _Q).astype(jnp.int32) << 8) | e
        return c, p

    ids, w = _select(load)
    for j in range(_K):
        ids_ref[0, j] = ids[j]
        w_ref[0, j] = w[j]


def _kernel_prepared(c_ref, p_ref, ids_ref, w_ref):
    """c_ref / p_ref [256, 1, tokens]: biased scores and payloads; outputs [8, 1, tokens]."""
    ids, w = _select(lambda e: (c_ref[e], p_ref[e]))
    for j in range(_K):
        ids_ref[j] = ids[j]
        w_ref[j] = w[j]


def _interpret():
    return {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}


def _run_small(logits, bias):
    tokens = logits.shape[0]
    scores = jax.nn.sigmoid(logits)
    choice = scores + bias
    payload = ((scores * _Q).astype(jnp.int32) << 8) | jnp.arange(_E, dtype=jnp.int32)
    c = choice.T.reshape(_E, 1, tokens)
    p = payload.T.reshape(_E, 1, tokens)
    ids, w = pl.pallas_call(
        _kernel_prepared,
        out_shape=(jax.ShapeDtypeStruct((_K, 1, tokens), jnp.int32),
                   jax.ShapeDtypeStruct((_K, 1, tokens), jnp.float32)),
        **_interpret(),
    )(c, p)
    return ids.reshape(_K, tokens).T, w.reshape(_K, tokens).T


def _run_large(logits, bias):
    tokens = logits.shape[0]
    block = 8 * 128
    steps = -(-tokens // block)
    padded = steps * block
    x = logits if padded == tokens else jnp.pad(logits, ((0, padded - tokens), (0, 0)))
    x = x.reshape(steps, 8, 128, _E).transpose(0, 3, 1, 2)          # [steps, 256, 8, 128]
    b = jnp.broadcast_to(bias[:, None, None], (_E, 8, 128))
    ids, w = pl.pallas_call(
        _kernel_raw,
        grid=(steps,),
        in_specs=[pl.BlockSpec((1, _E, 8, 128), lambda i: (i, 0, 0, 0)),
                  pl.BlockSpec((_E, 8, 128), lambda i: (0, 0, 0))],
        out_specs=[pl.BlockSpec((1, _K, 8, 128), lambda i: (i, 0, 0, 0)),
                   pl.BlockSpec((1, _K, 8, 128), lambda i: (i, 0, 0, 0))],
        out_shape=(jax.ShapeDtypeStruct((steps, _K, 8, 128), jnp.int32),
                   jax.ShapeDtypeStruct((steps, _K, 8, 128), jnp.float32)),
        **_interpret(),
    )(x, b)
    ids = ids.transpose(0, 2, 3, 1).reshape(padded, _K)
    w = w.transpose(0, 2, 3, 1).reshape(padded, _K)
    if padded != tokens:
        ids, w = ids[:tokens], w[:tokens]
    return ids, w


def run(logits, e_score_correction_bias):
    logits = logits.astype(jnp.float32)
    bias = e_score_correction_bias.astype(jnp.float32)
    if logits.shape[0] <= _SMALL_MAX:
        return _run_small(logits, bias)
    return _run_large(logits, bias)
