"""Router softmax -> top-8 -> renormalize, as one Pallas TPU kernel.

Top-k of the softmax equals top-k of the logits (exp is monotone), and the
renormalized weights only need the eight selected logits:
    w_k = exp(l_k - l_0) / sum_j exp(l_j - l_0).
Each logit is mapped to an order-preserving int32 key whose low 7 bits hold
(127 - expert); one int max per step then yields value and lowest-id tie-break.
Experts go on sublanes (tokens on lanes) so the reductions are mostly VPU work.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

TOP_K = 8
E = 128
LOW = 0x7F


def _route_cols(xt):
    """xt: (128 experts, C tokens) float32 -> ids (8, C) int32, weights (8, C) f32."""
    b = pltpu.bitcast(xt, jnp.int32)
    key = jnp.where(b < 0, b ^ 0x7FFFFFFF, b)
    eid = jax.lax.broadcasted_iota(jnp.int32, key.shape, 0)
    key = (key & ~LOW) | (LOW - eid)
    ids, vals = [], []
    neg = jnp.int32(-2**31)
    for k in range(TOP_K):
        m = jnp.max(key, axis=0, keepdims=True)  # (1, C)
        ids.append(LOW - (m & LOW))
        v = m & ~LOW
        v = jnp.where(v < 0, v ^ 0x7FFFFFFF, v)
        vals.append(pltpu.bitcast(v, jnp.float32))
        if k + 1 < TOP_K:
            key = jnp.where(key == m, neg, key)
    ids = jnp.concatenate(ids, axis=0)  # (8, C)
    vals = jnp.concatenate(vals, axis=0)
    e = jnp.exp(vals - vals[0:1])
    w = e / jnp.sum(e, axis=0, keepdims=True)
    return ids, w


def _kernel(x_ref, ids_ref, w_ref, *, rows, nchunks):
    chunk = min(rows, E)

    def body(c, carry):
        r = pl.multiple_of(c * chunk, chunk)
        x = x_ref[pl.ds(r, chunk), :]  # (chunk, 128)
        if chunk < E:
            x = jnp.concatenate([x, jnp.zeros((E - chunk, E), x.dtype)], axis=0)
        ids, w = _route_cols(x.T)  # (8, 128) each
        packed = jnp.concatenate(
            [ids, pltpu.bitcast(w, jnp.int32),
             jnp.zeros((E - 2 * TOP_K, E), jnp.int32)], axis=0)
        pt = packed.T[:chunk]  # (chunk, 128): lanes 0:8 ids, 8:16 weight bits
        ids_ref[pl.ds(r, chunk), :] = pt[:, :TOP_K]
        wt = pltpu.bitcast(pt[:, TOP_K:2 * TOP_K], jnp.float32)
        w_ref[pl.ds(r, chunk), :] = wt.astype(w_ref.dtype)
        return carry

    if nchunks == 1:
        body(0, 0)
    else:
        jax.lax.fori_loop(0, nchunks, body, 0, unroll=min(nchunks, 2))


def run(logits):
    n, e = logits.shape
    assert e == E
    interpret = jax.default_backend() != "tpu"
    if n % E == 0:
        npad = n
        tb = min(n, 2048)
        while n % tb:
            tb //= 2
    else:
        npad = -(-n // 8) * 8
        if npad > E:
            npad = -(-n // E) * E
        tb = npad if npad <= E else min(npad, E)
    x = logits if npad == n else jnp.pad(logits, ((0, npad - n), (0, 0)))
    nchunks = max(tb // E, 1)
    kern = functools.partial(_kernel, rows=tb, nchunks=nchunks)
    ids, w = pl.pallas_call(
        kern,
        grid=(npad // tb,),
        in_specs=[pl.BlockSpec((tb, E), lambda i: (i, 0))],
        out_specs=[pl.BlockSpec((tb, TOP_K), lambda i: (i, 0)),
                   pl.BlockSpec((tb, TOP_K), lambda i: (i, 0))],
        out_shape=[jax.ShapeDtypeStruct((npad, TOP_K), jnp.int32),
                   jax.ShapeDtypeStruct((npad, TOP_K), jnp.bfloat16)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=pltpu.InterpretParams() if interpret else False,
    )(x)
    if npad != n:
        ids, w = ids[:n], w[:n]
    return ids, w
