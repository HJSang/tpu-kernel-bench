"""Fused single-read token log-prob forward + VJP for TPU.

Each grid step holds 8 complete rows of logits in VMEM, computes max, sum-exp,
logprob and dlogits from that one HBM read, and writes dlogits once.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ROWS = 8
CHUNK = 1024


def _baseline(logits, token_ids, dlogprob):
    def fwd(x):
        lp = jax.nn.log_softmax(x, axis=-1)
        return jnp.take_along_axis(lp, token_ids[:, None], axis=1)[:, 0]

    logprob, pullback = jax.vjp(fwd, logits)
    (dlogits,) = pullback(dlogprob)
    return logprob.astype(jnp.float32), dlogits.astype(logits.dtype)


def _kernel(tok_ref, g_smem, x_ref, g_ref, lp_ref, out_ref, *, vocab, unroll):
    i = pl.program_id(0)
    n = vocab // CHUNK
    rem = vocab - n * CHUNK

    def load(k):
        off = pl.multiple_of(k * CHUNK, CHUNK)
        return x_ref[:, pl.ds(off, CHUNK)]

    # Pass 1: row max (lane-wise accumulation, one cross-lane reduce at the end).
    def max_body(k, acc):
        return jnp.maximum(acc, load(k))

    acc = jax.lax.fori_loop(0, n, max_body,
                            jnp.full((ROWS, CHUNK), -jnp.inf, jnp.float32),
                            unroll=unroll)
    mx = jnp.max(acc, axis=1, keepdims=True)
    if rem:
        mx = jnp.maximum(mx, jnp.max(x_ref[:, n * CHUNK:], axis=1, keepdims=True))

    # Pass 2: sum of exp(x - max).
    def sum_body(k, acc):
        return acc + jnp.exp(load(k) - mx)

    sacc = jax.lax.fori_loop(0, n, sum_body,
                             jnp.zeros((ROWS, CHUNK), jnp.float32), unroll=unroll)
    s = jnp.sum(sacc, axis=1, keepdims=True)
    if rem:
        s = s + jnp.sum(jnp.exp(x_ref[:, n * CHUNK:] - mx), axis=1, keepdims=True)

    lse = mx + jnp.log(s)
    coef = -g_ref[...] / s  # (ROWS, 1)

    # Pass 3: dlogits = -g * p.
    def out_body(k, carry):
        off = pl.multiple_of(k * CHUNK, CHUNK)
        out_ref[:, pl.ds(off, CHUNK)] = coef * jnp.exp(x_ref[:, pl.ds(off, CHUNK)] - mx)
        return carry

    jax.lax.fori_loop(0, n, out_body, 0, unroll=unroll)
    if rem:
        out_ref[:, n * CHUNK:] = coef * jnp.exp(x_ref[:, n * CHUNK:] - mx)

    # Target gather and one-hot fix-up, one 128-lane chunk per row.
    lane = jax.lax.broadcasted_iota(jnp.int32, (1, 128), 1)
    for r in range(ROWS):
        t = tok_ref[i * ROWS + r]
        g = g_smem[i * ROWS + r]
        base = pl.multiple_of((t // 128) * 128, 128)
        hit = lane == (t - base)
        xc = x_ref[pl.ds(r, 1), pl.ds(base, 128)]
        xt = jnp.sum(jnp.where(hit, xc, 0.0), axis=1, keepdims=True)
        lp_ref[pl.ds(r, 1), :] = xt - lse[r:r + 1, :]
        oc = out_ref[pl.ds(r, 1), pl.ds(base, 128)]
        out_ref[pl.ds(r, 1), pl.ds(base, 128)] = oc + jnp.where(hit, g, 0.0)


def run(logits, token_ids, dlogprob):
    m, vocab = logits.shape
    if m % ROWS or vocab % 128 or logits.dtype != jnp.float32:
        return _baseline(logits, token_ids, dlogprob)

    token_ids = token_ids.astype(jnp.int32)
    dlogprob = dlogprob.astype(jnp.float32)
    g2 = dlogprob.reshape(m, 1)

    block_bytes = ROWS * vocab * 4
    vmem_limit = min(4 * block_bytes + (8 << 20), 60 << 20)
    vmem_limit = max(vmem_limit, 32 << 20)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()

    kernel = functools.partial(_kernel, vocab=vocab, unroll=4)
    lp, dlogits = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(m // ROWS,),
            in_specs=[
                pl.BlockSpec((ROWS, vocab), lambda i, tok, gs: (i, 0)),
                pl.BlockSpec((ROWS, 1), lambda i, tok, gs: (i, 0)),
            ],
            out_specs=[
                pl.BlockSpec((ROWS, 1), lambda i, tok, gs: (i, 0)),
                pl.BlockSpec((ROWS, vocab), lambda i, tok, gs: (i, 0)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((m, 1), jnp.float32),
            jax.ShapeDtypeStruct((m, vocab), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit,
        ),
        **kwargs,
    )(token_ids, dlogprob, logits, g2)
    return lp[:, 0], dlogits
