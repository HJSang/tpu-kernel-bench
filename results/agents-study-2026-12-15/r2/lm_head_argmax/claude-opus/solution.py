"""LM head + greedy argmax: weight-streaming Pallas kernel with fused running argmax.

For batch > 1 the float32 logits are never written to HBM: the weight is streamed
from HBM in [hidden, TN] column chunks through a ring of NBUF VMEM buffers
(NBUF-1 DMAs always in flight), each chunk is multiplied on the MXU with f32
accumulation and folded into a per-lane running (max, lowest index) accumulator.
The ragged vocab tail (vocab % TN columns, static) gets its own small DMA.
Batch 1 keeps the XLA path (matvec, logits tiny).
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANES = 128
_BIG = 2**30
_TN = 1024
_NBUF = 4


def _fold(logits, m, idx, base, valid):
    """Fold a [b, n] logits block (columns base..base+n) into lane accumulators."""
    b, n = logits.shape
    lane = jax.lax.broadcasted_iota(jnp.int32, (b, _LANES), 1)
    for c in range(n // _LANES):
        v = logits[:, c * _LANES:(c + 1) * _LANES]
        col = lane + (base + c * _LANES)
        if valid is not None and (c + 1) * _LANES > valid:
            v = jnp.where(lane < valid - c * _LANES, v, -jnp.inf)
        better = v > m
        m = jnp.where(better, v, m)
        idx = jnp.where(better, col, idx)
    return m, idx


def _kernel(x_ref, w_hbm, tok_ref, max_ref, buf, tail_buf, sem, tail_sem,
            *, tn, nbuf, nmain, rem):
    b = x_ref.shape[0]

    def copy(c, slot):
        start = pl.multiple_of(c * tn, _LANES)
        return pltpu.make_async_copy(
            w_hbm.at[:, pl.ds(start, tn)], buf.at[slot], sem.at[slot])

    if rem:
        tail_copy = pltpu.make_async_copy(
            w_hbm.at[:, pl.ds(nmain * tn, rem)], tail_buf, tail_sem.at[0])
        tail_copy.start()
    for c in range(min(nbuf, nmain)):
        copy(c, c).start()

    x = x_ref[...]
    m = jnp.full((b, _LANES), -jnp.inf, jnp.float32)
    idx = jnp.zeros((b, _LANES), jnp.int32)

    if nmain:
        def body(c, carry):
            m, idx = carry
            slot = c % nbuf
            copy(c, slot).wait()
            logits = jnp.dot(x, buf[slot], preferred_element_type=jnp.float32)
            m, idx = _fold(logits, m, idx, c * tn, None)

            @pl.when(c + nbuf < nmain)
            def _():
                copy(c + nbuf, slot).start()

            return m, idx

        m, idx = jax.lax.fori_loop(0, nmain, body, (m, idx))

    if rem:
        tail_copy.wait()
        logits = jnp.dot(x, tail_buf[...], preferred_element_type=jnp.float32)
        m, idx = _fold(logits, m, idx, nmain * tn, None)

    best = jnp.max(m, axis=1, keepdims=True)
    cand = jnp.where(m == best, idx, _BIG)
    tok_ref[...] = jnp.min(cand, axis=1, keepdims=True)
    max_ref[...] = best


def _pallas_argmax(hidden, lm_head, tn=_TN, nbuf=_NBUF):
    b, h = hidden.shape
    vocab = lm_head.shape[1]
    nmain = vocab // tn
    rem = vocab - nmain * tn
    assert rem % _LANES == 0
    nbuf = max(1, min(nbuf, nmain))
    vmem = nbuf * h * tn * 2 + h * max(rem, _LANES) * 2
    vmem_limit = int(min(max(vmem + 12 * 2**20, 32 * 2**20), 60 * 2**20))

    kernel = functools.partial(_kernel, tn=tn, nbuf=nbuf, nmain=nmain, rem=rem)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else None
    tok, mx = pl.pallas_call(
        kernel,
        grid=(1,),
        in_specs=[
            pl.BlockSpec((b, h), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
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
            pltpu.VMEM((nbuf, h, tn), lm_head.dtype),
            pltpu.VMEM((h, max(rem, _LANES)), lm_head.dtype),
            pltpu.SemaphoreType.DMA((nbuf,)),
            pltpu.SemaphoreType.DMA((1,)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit,
        ),
        cost_estimate=pl.CostEstimate(
            flops=2 * b * h * vocab,
            transcendentals=0,
            bytes_accessed=h * vocab * 2 + b * h * 2 + b * 8,
        ),
        interpret=interpret,
    )(hidden, lm_head)
    return tok[:, 0], mx[:, 0]


def _xla(hidden, lm_head):
    logits = jnp.dot(hidden, lm_head, preferred_element_type=jnp.float32)
    return jnp.argmax(logits, axis=1).astype(jnp.int32), jnp.max(logits, axis=1)


def run(hidden, lm_head):
    b = hidden.shape[0]
    vocab = lm_head.shape[1]
    if b == 1 or vocab % _LANES != 0 or vocab < _TN:
        return _xla(hidden, lm_head)
    return _pallas_argmax(hidden, lm_head)
