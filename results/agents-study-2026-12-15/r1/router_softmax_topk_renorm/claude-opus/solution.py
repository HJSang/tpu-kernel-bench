"""Qwen3-MoE router (softmax -> top-8 -> renormalize) as one Pallas TPU kernel.

Softmax is monotone, so the top-8 of the probabilities is the top-8 of the logits, and the
renormalized weights are exp(l_k - l_max) / sum_top8 exp(l_j - l_max) (the full softmax
denominator cancels). The logits hold bf16 values (contract), so the low 16 bits of each float32
are zero: we build an order-preserving int32 key whose high half is the bf16 value and whose low
half is (127 - expert id). One max-reduction per selected expert then yields both the value and
the index (lowest id first on exact ties).

Layout: each 128-token chunk is transposed in-kernel so experts sit on sublanes and tokens on
lanes; the reductions over experts are then mostly elementwise VPU maxes across 16 vregs.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

TOP_K = 8
CH = 128  # tokens per in-kernel chunk
INT_MIN = -(2 ** 31)
HI_MASK = -65536  # 0xFFFF0000 as int32


def _chunk(x):
    """x: (CH tokens, 128 experts) f32 -> (CH, 128) int32 with ids in lanes 0..7, weight bits 8..15."""
    xt = jnp.transpose(x + 0.0)  # (experts, tokens); +0.0 maps -0.0 to +0.0
    b = jax.lax.bitcast_convert_type(xt, jnp.int32)
    mono = jnp.where(b < 0, b ^ 0x7FFFFFFF, b)
    e_iota = jax.lax.broadcasted_iota(jnp.int32, xt.shape, 0)
    keys = (mono & HI_MASK) | (127 - e_iota)

    row = jax.lax.broadcasted_iota(jnp.int32, (TOP_K, xt.shape[1]), 0)
    acc = jnp.zeros((TOP_K, xt.shape[1]), jnp.int32)
    for k in range(TOP_K):
        m = jnp.max(keys, axis=0, keepdims=True)  # (1, tokens)
        acc = jnp.where(row == k, m, acc)
        if k + 1 < TOP_K:
            keys = jnp.where(keys == m, INT_MIN, keys)

    ids = 127 - (acc & 0xFFFF)
    hi = acc & HI_MASK
    vbits = jnp.where(hi < 0, (hi ^ 0x7FFFFFFF) & HI_MASK, hi)
    v = jax.lax.bitcast_convert_type(vbits, jnp.float32)  # (8, tokens), row 0 is the max
    e = jnp.exp(v - v[0:1, :])
    w = e / jnp.sum(e, axis=0, keepdims=True)
    wbits = jax.lax.bitcast_convert_type(w, jnp.int32)

    packed = jnp.concatenate(
        [ids, wbits, jnp.zeros((128 - 2 * TOP_K, xt.shape[1]), jnp.int32)], axis=0)
    return jnp.transpose(packed)  # (tokens, 128)


def _kernel(x_ref, ids_ref, w_ref, *, n_chunks):
    def body(c, carry):
        r = pl.multiple_of(c * CH, CH)
        out = _chunk(x_ref[pl.ds(r, CH), :])
        ids_ref[pl.ds(r, CH), :] = out[:, 0:TOP_K]
        w = jax.lax.bitcast_convert_type(out[:, TOP_K:2 * TOP_K], jnp.float32)
        w_ref[pl.ds(r, CH), :] = w.astype(jnp.bfloat16)
        return carry

    if n_chunks == 1:
        body(0, 0)
    else:
        jax.lax.fori_loop(0, n_chunks, body, 0, unroll=2 if n_chunks % 2 == 0 else 1)


def run(logits):
    T, E = logits.shape
    assert E == 128
    t_pad = pl.cdiv(T, CH) * CH
    tb = min(1024, t_pad)
    n_chunks = tb // CH
    grid = (pl.cdiv(T, tb),)
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    ids, w = pl.pallas_call(
        functools.partial(_kernel, n_chunks=n_chunks),
        grid=grid,
        in_specs=[pl.BlockSpec((tb, E), lambda i: (i, 0))],
        out_specs=[pl.BlockSpec((tb, TOP_K), lambda i: (i, 0)),
                   pl.BlockSpec((tb, TOP_K), lambda i: (i, 0))],
        out_shape=[jax.ShapeDtypeStruct((T, TOP_K), jnp.int32),
                   jax.ShapeDtypeStruct((T, TOP_K), jnp.bfloat16)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        **kw,
    )(logits)
    return ids, w
