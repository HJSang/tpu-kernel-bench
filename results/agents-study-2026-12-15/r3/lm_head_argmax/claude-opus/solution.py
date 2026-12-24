"""LM head + greedy argmax fused in one Pallas kernel (weight streaming, no logits round trip)."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 128
_INT_MAX = 2**31 - 1


def _kernel(h_ref, w_ref, tok_ref, max_ref, acc_max, acc_idx, *, tn, vocab, nsteps):
    j = pl.program_id(0)

    @pl.when(j == 0)
    def _():
        acc_max[...] = jnp.full(acc_max.shape, -jnp.inf, jnp.float32)
        acc_idx[...] = jnp.zeros(acc_idx.shape, jnp.int32)

    s = jnp.dot(h_ref[...], w_ref[...], preferred_element_type=jnp.float32)  # (B, tn)
    b = s.shape[0]
    base = j * tn
    lane = jax.lax.broadcasted_iota(jnp.int32, (b, LANES), 1)
    ragged = vocab % tn != 0

    def update(mask):
        m = acc_max[...]
        ix = acc_idx[...]
        # Lane-wise running max over 128-wide chunks; strict '>' keeps the lowest id per lane.
        for c in range(tn // LANES):
            col = lane + (base + c * LANES)
            v = s[:, c * LANES:(c + 1) * LANES]
            better = v > m
            if mask:
                better = jnp.logical_and(better, col < vocab)
            m = jnp.where(better, v, m)
            ix = jnp.where(better, col, ix)
        acc_max[...] = m
        acc_idx[...] = ix

    if ragged:
        @pl.when(j < nsteps - 1)
        def _():
            update(False)

        @pl.when(j == nsteps - 1)
        def _():
            update(True)
    else:
        update(False)

    @pl.when(j == nsteps - 1)
    def _():
        m = acc_max[...]
        ix = acc_idx[...]
        best = jnp.max(m, axis=1, keepdims=True)
        tok = jnp.min(jnp.where(m == best, ix, _INT_MAX), axis=1, keepdims=True)
        max_ref[...] = best
        tok_ref[...] = tok


def _fused(hidden, lm_head, tn):
    b, h = hidden.shape
    v = lm_head.shape[1]
    nsteps = pl.cdiv(v, tn)
    kernel = functools.partial(_kernel, tn=tn, vocab=v, nsteps=nsteps)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    w_block = h * tn * 2
    vmem = min(60 * 1024 * 1024, max(32 * 1024 * 1024, 2 * w_block + 8 * 1024 * 1024))
    tok, mx = pl.pallas_call(
        kernel,
        grid=(nsteps,),
        in_specs=[
            pl.BlockSpec((b, h), lambda j: (0, 0)),
            pl.BlockSpec((h, tn), lambda j: (0, j)),
        ],
        out_specs=[
            pl.BlockSpec((b, 1), lambda j: (0, 0)),
            pl.BlockSpec((b, 1), lambda j: (0, 0)),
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
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem,
        ),
        cost_estimate=pl.CostEstimate(
            flops=2 * b * h * v,
            transcendentals=0,
            bytes_accessed=h * v * 2 + b * h * 2 + b * 8,
        ),
        **kwargs,
    )(hidden, lm_head)
    return tok.reshape(b), mx.reshape(b)


def _baseline(hidden, lm_head):
    logits = jnp.dot(hidden, lm_head, preferred_element_type=jnp.float32)
    return jnp.argmax(logits, axis=1).astype(jnp.int32), jnp.max(logits, axis=1)


def run(hidden, lm_head):
    b, h = hidden.shape
    v = lm_head.shape[1]
    if b < 8 and v >= 8192:
        # Batch-1 decode: XLA already streams the weight at ~HBM peak and the logits are tiny.
        return _baseline(hidden, lm_head)
    if v < 8192:
        tn = 256
    else:
        # ~8-10 MiB weight blocks, double-buffered.
        tn = max(LANES, (10 * 1024 * 1024 // (h * 2)) // 512 * 512)
    return _fused(hidden, lm_head, tn)
