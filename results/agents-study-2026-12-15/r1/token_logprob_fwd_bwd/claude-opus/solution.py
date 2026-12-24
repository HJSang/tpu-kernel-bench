"""Fused single-pass-over-HBM token log-prob forward + VJP (Pallas TPU).

Each grid step owns 8 full rows of logits resident in VMEM: it reads them from
HBM once, computes the row max / sum-exp in VMEM, writes dlogits once, and
fixes up the target column with a small dynamic 128-lane window per row.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ROWS = 8
CHUNK = 1024  # columns per inner-loop step (8 vregs per (8, CHUNK) tile)


def _baseline(logits, token_ids, dlogprob):
    def fwd(x):
        lp = jax.nn.log_softmax(x, axis=-1)
        return jnp.take_along_axis(lp, token_ids[:, None], axis=1)[:, 0]

    logprob, pullback = jax.vjp(fwd, logits)
    (dlogits,) = pullback(dlogprob)
    return logprob.astype(jnp.float32), dlogits.astype(logits.dtype)


def _kernel(ids_ref, g_ref, x_ref, lp_ref, dx_ref, *, vocab):
    i = pl.program_id(0)
    nfull = vocab // CHUNK
    tail0 = nfull * CHUNK
    has_tail = tail0 < vocab
    unroll = 4 if nfull >= 4 else max(nfull, 1)

    # Pass 1: row max.
    def max_body(j, acc):
        s = pl.multiple_of(j * CHUNK, CHUNK)
        return jnp.maximum(acc, x_ref[:, pl.ds(s, CHUNK)])

    m = jnp.full((ROWS, 1), -jnp.inf, jnp.float32)
    if nfull:
        acc = jax.lax.fori_loop(
            0, nfull, max_body, jnp.full((ROWS, CHUNK), -jnp.inf, jnp.float32),
            unroll=unroll)
        m = jnp.max(acc, axis=1, keepdims=True)
    if has_tail:
        m = jnp.maximum(m, jnp.max(x_ref[:, tail0:vocab], axis=1, keepdims=True))

    # Pass 2: sum of exp(x - max).
    def sum_body(j, acc):
        s = pl.multiple_of(j * CHUNK, CHUNK)
        return acc + jnp.exp(x_ref[:, pl.ds(s, CHUNK)] - m)

    ssum = jnp.zeros((ROWS, 1), jnp.float32)
    if nfull:
        acc = jax.lax.fori_loop(
            0, nfull, sum_body, jnp.zeros((ROWS, CHUNK), jnp.float32),
            unroll=unroll)
        ssum = jnp.sum(acc, axis=1, keepdims=True)
    if has_tail:
        ssum = ssum + jnp.sum(jnp.exp(x_ref[:, tail0:vocab] - m), axis=1,
                              keepdims=True)
    lse = m + jnp.log(ssum)

    # Per-row cotangent as an (8, 1) vector from SMEM scalars.
    row_iota = jax.lax.broadcasted_iota(jnp.int32, (ROWS, 1), 0)
    g_vec = jnp.zeros((ROWS, 1), jnp.float32)
    for r in range(ROWS):
        g_vec = jnp.where(row_iota == r, g_ref[i * ROWS + r], g_vec)
    neg_g = -g_vec

    # Pass 3: dlogits = -g * softmax.
    def out_body(j, carry):
        s = pl.multiple_of(j * CHUNK, CHUNK)
        dx_ref[:, pl.ds(s, CHUNK)] = jnp.exp(x_ref[:, pl.ds(s, CHUNK)] - lse) * neg_g
        return carry

    if nfull:
        jax.lax.fori_loop(0, nfull, out_body, 0, unroll=unroll)
    if has_tail:
        dx_ref[:, tail0:vocab] = jnp.exp(x_ref[:, tail0:vocab] - lse) * neg_g

    # Target fix-ups: logprob gather and +g on the target column.
    lane = jax.lax.broadcasted_iota(jnp.int32, (1, 128), 1)
    xt_vec = jnp.zeros((ROWS, 1), jnp.float32)
    for r in range(ROWS):
        t = ids_ref[i * ROWS + r]
        base = pl.multiple_of((t // 128) * 128, 128)
        hit = lane == (t - base)
        xs = x_ref[pl.ds(r, 1), pl.ds(base, 128)]
        xt = jnp.sum(jnp.where(hit, xs, 0.0), axis=1, keepdims=True)
        xt_vec = jnp.where(row_iota == r, xt, xt_vec)
        d = dx_ref[pl.ds(r, 1), pl.ds(base, 128)]
        dx_ref[pl.ds(r, 1), pl.ds(base, 128)] = d + jnp.where(
            hit, g_ref[i * ROWS + r], 0.0)
    lp_ref[...] = xt_vec - lse


def _fused(logits, token_ids, dlogprob):
    m, vocab = logits.shape
    block_bytes = ROWS * vocab * 4
    vmem_limit = min(4 * block_bytes + (16 << 20), 60 << 20)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(m // ROWS,),
        in_specs=[pl.BlockSpec((ROWS, vocab), lambda i, ids, g: (i, 0))],
        out_specs=[
            pl.BlockSpec((ROWS, 1), lambda i, ids, g: (i, 0)),
            pl.BlockSpec((ROWS, vocab), lambda i, ids, g: (i, 0)),
        ],
    )
    lp, dx = pl.pallas_call(
        functools.partial(_kernel, vocab=vocab),
        grid_spec=grid_spec,
        out_shape=[
            jax.ShapeDtypeStruct((m, 1), jnp.float32),
            jax.ShapeDtypeStruct((m, vocab), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit),
        **kwargs,
    )(token_ids.astype(jnp.int32), dlogprob.astype(jnp.float32), logits)
    return lp[:, 0], dx


def run(logits, token_ids, dlogprob):
    m, vocab = logits.shape
    if (logits.dtype == jnp.float32 and m % ROWS == 0 and vocab % 128 == 0
            and ROWS * vocab * 4 <= (10 << 20)):
        return _fused(logits, token_ids, dlogprob)
    return _baseline(logits, token_ids, dlogprob)
