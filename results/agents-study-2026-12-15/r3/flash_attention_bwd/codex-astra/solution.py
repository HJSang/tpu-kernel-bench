"""Causal attention VJP for bfloat16 inputs on TPU."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _forward(q, k, v):
    scale = q.shape[-1] ** -0.5
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * scale
    visible = jnp.tril(jnp.ones(logits.shape[-2:], bool))
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)
    o = jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v, preferred_element_type=jnp.float32)
    return o.astype(q.dtype)


def _dot(a, b):
    return lax.dot(a, b, preferred_element_type=jnp.float32)


def _scores(a, b):
    return lax.dot_general(a, b, (((1,), (1,)), ((), ())),
                           preferred_element_type=jnp.float32)


def _kernel(q_ref, k_ref, v_ref, do_ref, dq_ref, dk_ref, dv_ref,
            weights, dp, dk_acc, dv_acc):
    i = pl.program_id(2)
    block, dim = q_ref.shape
    scale = dim ** -0.5
    q = q_ref[...]
    do = do_ref[...]

    # Matrices are [key, query]. Keep independent reductions in the eight
    # sublanes until the whole prefix has been visited.
    def stripes(x):
        return x.reshape(block // 8, 8, block)

    # Start with the diagonal block, the only block that needs a mask.
    diag = pl.ds(i * block, block)
    s = _scores(k_ref[diag, :], q)
    rows = lax.broadcasted_iota(jnp.int32, s.shape, 0)
    cols = lax.broadcasted_iota(jnp.int32, s.shape, 1)
    s = jnp.where(rows <= cols, s, -jnp.inf)
    weights[diag, :] = s

    def score_tile(j, high):
        tile = pl.ds(j * block, block)
        logits = _scores(k_ref[tile, :], q)
        weights[tile, :] = logits
        return jnp.maximum(high, jnp.max(stripes(logits), axis=0))

    high = lax.fori_loop(0, i, score_tile, jnp.max(stripes(s), axis=0))
    high = jnp.max(high, axis=0, keepdims=True)

    # Reuse the logits buffer for unnormalized probabilities. Accumulate
    # sum(P * dP) using the same normalizer as P, without computing O.
    def stats_tile(j, sums):
        tile = pl.ds(j * block, block)
        a = _scores(v_ref[tile, :], do)
        w = jnp.exp((weights[tile, :] - high) * scale)
        weights[tile, :] = w
        dp[tile, :] = a
        z, t = sums
        return z + stripes(w).sum(axis=0), t + stripes(w * a).sum(axis=0)

    zero = jnp.zeros((8, block), jnp.float32)
    z, t = lax.fori_loop(0, i + 1, stats_tile, (zero, zero))
    inv = 1.0 / z.sum(axis=0, keepdims=True)
    delta = t.sum(axis=0, keepdims=True) * inv

    # Each new query block exposes one more block of K and V.
    dk_acc[diag, :] = jnp.zeros((block, dim), jnp.float32)
    dv_acc[diag, :] = jnp.zeros((block, dim), jnp.float32)

    def grad_tile(j, dq):
        tile = pl.ds(j * block, block)
        p = weights[tile, :] * inv
        ds = (p * (dp[tile, :] - delta)).astype(q.dtype)
        dv_acc[tile, :] += _dot(p.astype(do.dtype), do)
        dk_acc[tile, :] += _dot(ds, q)
        return dq + _dot(ds.T, k_ref[tile, :])

    # Apply the scalar chain-rule factor once, after float32 accumulation.
    dq = lax.fori_loop(0, i + 1, grad_tile, jnp.zeros((block, dim), jnp.float32))
    dq_ref[...] = (dq * scale).astype(q.dtype)

    @pl.when(i == k_ref.shape[0] // block - 1)
    def finish_head():
        def write_tile(j, _):
            tile = pl.ds(j * block, block)
            dk_ref[tile, :] = (dk_acc[tile, :] * scale).astype(q.dtype)
            dv_ref[tile, :] = dv_acc[tile, :].astype(q.dtype)

        lax.fori_loop(0, k_ref.shape[0] // block, write_tile, None)


def _tiled(q, k, v, do):
    batch, heads, seq, dim = q.shape
    block = 256 if seq % 256 == 0 else 128
    query = pl.BlockSpec((None, None, block, dim), lambda b, h, i: (b, h, i, 0))
    head = pl.BlockSpec((None, None, seq, dim), lambda b, h, i: (b, h, 0, 0))
    # At 4096, two float32 slabs take 8 MiB, dK/dV take 4 MiB, and
    # double-buffering all seven bfloat16 operands takes 8.375 MiB.
    slab = pltpu.VMEM((seq, block), jnp.float32)
    acc = pltpu.VMEM((seq, dim), jnp.float32)
    opts = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    return pl.pallas_call(
        _kernel,
        out_shape=(jax.ShapeDtypeStruct(q.shape, q.dtype),) * 3,
        grid=(batch, heads, seq // block),
        in_specs=(query, head, head, query),
        out_specs=(query, head, head),
        scratch_shapes=(slab, slab, acc, acc),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")
        ),
        **opts,
    )(q, k, v, do)


def run(q, k, v, do):
    if q.shape[2] in (1024, 2048):
        _, vjp = jax.vjp(_forward, q, k, v)
        dq, dk, dv = vjp(do)
        return dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype)
    return _tiled(q, k, v, do)
