"""Qwen3-MoE router (softmax -> top-8 -> renormalize) as one Pallas TPU kernel.

Key ideas:
  * Renormalizing the top-8 softmax probabilities cancels the full softmax
    denominator: w_i = exp(l_i - l_max) / sum_{j in top8} exp(l_j - l_max).
    So only the 8 largest logits are needed (softmax is monotone).
  * Each logit is turned into a monotone int32 key whose low 7 bits hold
    (127 - expert_id).  One integer max per round then yields both the value
    and the id, with the lowest id winning exact ties; keys are unique, so
    the winner is removed with a single compare/select.
  * Tokens are put on lanes (in-kernel transpose of each 128-token chunk), so
    the max over the 128 experts is mostly elementwise VPU work across vregs
    plus one short sublane reduction.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

TOP_K = 8
E = 128
LOW_MASK = 0x7F
INT_MIN = -(2 ** 31)


def _route_chunk(xt):
    """xt: (E, n) float32, experts on sublanes, tokens on lanes.

    Returns ids (8, n) int32 and weights (8, n) float32."""
    n = xt.shape[1]
    b = lax.bitcast_convert_type(xt, jnp.int32)
    # Monotone signed-int key for float order.
    key = jnp.where(b < 0, b ^ 0x7FFFFFFF, b)
    eid = lax.broadcasted_iota(jnp.int32, (E, n), 0)
    key = (key & ~LOW_MASK) | (LOW_MASK - eid)
    row = lax.broadcasted_iota(jnp.int32, (TOP_K, n), 0)
    ids = jnp.zeros((TOP_K, n), jnp.int32)
    vals = jnp.zeros((TOP_K, n), jnp.float32)
    for k in range(TOP_K):
        m = jnp.max(key, axis=0, keepdims=True)  # (1, n)
        if k + 1 < TOP_K:
            key = jnp.where(key == m, INT_MIN, key)
        idk = LOW_MASK - (m & LOW_MASK)
        mk = m & ~LOW_MASK
        vb = jnp.where(mk < 0, mk ^ 0x7FFFFFFF, mk)
        vk = lax.bitcast_convert_type(vb, jnp.float32)
        ids = jnp.where(row == k, idk, ids)
        vals = jnp.where(row == k, vk, vals)
    e = jnp.exp(vals - vals[0:1, :])
    s = jnp.sum(e, axis=0, keepdims=True)
    w = e / s
    return ids, w


def _kernel(x_ref, ids_ref, w_ref, *, chunk, nchunks):
    def body(c, carry):
        start = pl.multiple_of(c * chunk, chunk)
        x = x_ref[pl.ds(start, chunk), :]  # (chunk, E)
        ids, w = _route_chunk(x.T)
        ids_ref[pl.ds(start, chunk), :] = ids.T
        w_ref[pl.ds(start, chunk), :] = w.T.astype(w_ref.dtype)
        return carry

    if nchunks == 1:
        body(0, 0)
    else:
        lax.fori_loop(0, nchunks, body, 0, unroll=min(nchunks, 2))


def _call(x, tb, chunk):
    T = x.shape[0]
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    ids_t, w_t = pl.pallas_call(
        functools.partial(_kernel, chunk=chunk, nchunks=tb // chunk),
        grid=(T // tb,),
        in_specs=[pl.BlockSpec((tb, E), lambda i: (i, 0))],
        out_specs=[pl.BlockSpec((tb, TOP_K), lambda i: (i, 0)),
                   pl.BlockSpec((tb, TOP_K), lambda i: (i, 0))],
        out_shape=[jax.ShapeDtypeStruct((T, TOP_K), jnp.int32),
                   jax.ShapeDtypeStruct((T, TOP_K), jnp.bfloat16)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        **kw,
    )(x)
    return ids_t, w_t


def run(logits):
    T, ne = logits.shape
    assert ne == E
    logits = logits.astype(jnp.float32)
    if T % 128 == 0:
        tb = min(T, 2048)
        while T % tb:
            tb //= 2
        return _call(logits, tb, 128)
    # Small / odd token counts: pad to a multiple of 8, single block.
    Tp = -(-T // 8) * 8
    x = jnp.pad(logits, ((0, Tp - T), (0, 0))) if Tp != T else logits
    ids, w = _call(x, Tp, Tp)
    return ids[:T], w[:T]
