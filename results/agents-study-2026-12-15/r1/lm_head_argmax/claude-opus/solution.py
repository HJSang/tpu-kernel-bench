"""LM head + greedy argmax: one Pallas pass streaming the weight, argmax fused (no logits in HBM)."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 128
SUB = 512  # columns per in-kernel matmul chunk


def _fold(x, col0, m_ref, j_ref, vocab, masked):
    """Fold logits x [B, SUB] (global columns col0..) into running per-lane max / chunk id."""
    m = m_ref[...]
    j = j_ref[...]
    for k in range(x.shape[1] // LANES):
        v = x[:, k * LANES:(k + 1) * LANES]
        c = col0 // LANES + k  # chunk id (global column = c*128 + lane)
        if masked:
            lane = jax.lax.broadcasted_iota(jnp.int32, v.shape, 1)
            v = jnp.where(c * LANES + lane < vocab, v, -jnp.inf)
        gt = v > m  # strict: earlier column wins ties
        m = jnp.where(gt, v, m)
        j = jnp.where(gt, c, j)
    m_ref[...] = m
    j_ref[...] = j


def _kernel(h_ref, w_ref, tok_ref, max_ref, m_ref, j_ref, *, tn, vocab, nsteps):
    i = pl.program_id(0)

    @pl.when(i == 0)
    def _():
        m_ref[...] = jnp.full(m_ref.shape, -jnp.inf, jnp.float32)
        j_ref[...] = jnp.zeros(j_ref.shape, jnp.int32)

    h = h_ref[...]
    last_valid = vocab - (nsteps - 1) * tn  # valid columns in the last tile

    def body(masked, ncols):
        for s in range(0, ncols, SUB):
            w = min(SUB, ncols - s)
            x = jnp.dot(h, w_ref[:, s:s + w], preferred_element_type=jnp.float32)
            _fold(x, i * tn + s, m_ref, j_ref, vocab, masked)

    if last_valid == tn:
        body(False, tn)
    else:
        ncols_last = -(-last_valid // LANES) * LANES

        @pl.when(i < nsteps - 1)
        def _():
            body(False, tn)

        @pl.when(i == nsteps - 1)
        def _():
            body(True, ncols_last)

    @pl.when(i == nsteps - 1)
    def _():
        m = m_ref[...]
        lane = jax.lax.broadcasted_iota(jnp.int32, m.shape, 1)
        idx = j_ref[...] * LANES + lane
        best = jnp.max(m, axis=1, keepdims=True)
        tok = jnp.min(jnp.where(m == best, idx, jnp.iinfo(jnp.int32).max), axis=1, keepdims=True)
        tok_ref[...] = tok
        max_ref[...] = best


def _pallas_argmax(hidden, lm_head, tn):
    b, hs = hidden.shape
    vocab = lm_head.shape[1]
    nsteps = pl.cdiv(vocab, tn)
    kernel = functools.partial(_kernel, tn=tn, vocab=vocab, nsteps=nsteps)
    w_bytes = hs * tn * 2
    vmem = min(3 * w_bytes + (8 << 20), 60 << 20)
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    tok, mx = pl.pallas_call(
        kernel,
        grid=(nsteps,),
        in_specs=[
            pl.BlockSpec((b, hs), lambda i: (0, 0)),
            pl.BlockSpec((hs, tn), lambda i: (0, i)),
        ],
        out_specs=[
            pl.BlockSpec((b, 1), lambda i: (0, 0)),
            pl.BlockSpec((b, 1), lambda i: (0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((b, 1), jnp.int32),
            jax.ShapeDtypeStruct((b, 1), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((b, LANES), jnp.float32),
            pltpu.VMEM((b, LANES), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem),
        cost_estimate=pl.CostEstimate(
            flops=2 * b * hs * vocab, transcendentals=0,
            bytes_accessed=hs * vocab * 2 + b * hs * 2),
        **kw,
    )(hidden, lm_head)
    return tok.reshape(b), mx.reshape(b)


def _xla(hidden, lm_head):
    logits = jnp.dot(hidden, lm_head, preferred_element_type=jnp.float32)
    return jnp.argmax(logits, axis=1).astype(jnp.int32), jnp.max(logits, axis=1)


def run(hidden, lm_head):
    b, hs = hidden.shape
    vocab = lm_head.shape[1]
    # Batch 1 is a pure weight stream XLA already runs at ~HBM speed; small/odd shapes too.
    if b % 8 != 0 or vocab < 8192:
        return _xla(hidden, lm_head)
    tn = 2048 if hs <= 2560 else 1024  # ~8-10 MiB weight tiles
    return _pallas_argmax(hidden, lm_head, tn)
