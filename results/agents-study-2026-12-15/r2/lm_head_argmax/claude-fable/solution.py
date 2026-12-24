"""LM head + greedy argmax for TPU v7x.

The op is bound by streaming the bf16 weight out of HBM. The XLA baseline additionally writes the
float32 logits [batch, vocab] to HBM and reads them back for argmax and max. At decode batch 64 that
is several percent of the weight bytes, so there a single Pallas kernel streams vocab slices of the
weight through VMEM, does the MXU matmul with float32 accumulation and keeps a running
(max, first block) per (row, column-in-block) in VMEM; the logits never touch HBM. At small batch
the logits are negligible and the baseline's XLA path is kept unchanged.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_BLOCK_BYTES = 17 << 20  # one VMEM weight buffer (the pipeline keeps two)
_VMEM_LIMIT = 56 << 20


def _baseline(hidden, lm_head):
    logits = jnp.dot(hidden, lm_head, preferred_element_type=jnp.float32)
    return jnp.argmax(logits, axis=1).astype(jnp.int32), jnp.max(logits, axis=1)


def _kernel(h_ref, w_ref, tok_ref, max_ref, best_ref, blk_ref, *, vocab, block_v, steps):
    j = pl.program_id(0)
    batch = h_ref.shape[0]
    logits = jnp.dot(h_ref[...], w_ref[...], preferred_element_type=jnp.float32)  # [batch, block_v]

    def update(x):
        best = best_ref[...]
        better = x > best  # strict: the first (lowest) block keeps an exact tie
        best_ref[...] = jnp.where(better, x, best)
        blk_ref[...] = jnp.where(better, j.astype(jnp.float32), blk_ref[...])

    @pl.when(j == 0)
    def _():
        best_ref[...] = logits
        blk_ref[...] = jnp.zeros((batch, block_v), jnp.float32)

    tail = vocab - (steps - 1) * block_v  # valid columns of the last block
    if tail == block_v:
        @pl.when(j > 0)
        def _():
            update(logits)
    else:
        @pl.when((j > 0) & (j < steps - 1))
        def _():
            update(logits)

        @pl.when(j == steps - 1)
        def _():  # columns past the vocabulary hold stale buffer contents
            col = jax.lax.broadcasted_iota(jnp.int32, (batch, block_v), 1)
            update(jnp.where(col < tail, logits, -jnp.inf))

    @pl.when(j == steps - 1)
    def _():
        best = best_ref[...]
        top = jnp.max(best, axis=1, keepdims=True)
        col = jax.lax.broadcasted_iota(jnp.int32, (batch, block_v), 1).astype(jnp.float32)
        ids = blk_ref[...] * float(block_v) + col  # token ids < 2**24: exact in float32
        first = jnp.min(jnp.where(best == top, ids, float(1 << 24)), axis=1, keepdims=True)
        tok_ref[...] = first.astype(jnp.int32)
        max_ref[...] = top


def _fused(hidden, lm_head, block_v):
    batch, hidden_size = hidden.shape
    vocab = lm_head.shape[1]
    steps = -(-vocab // block_v)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    tokens, top = pl.pallas_call(
        functools.partial(_kernel, vocab=vocab, block_v=block_v, steps=steps),
        grid=(steps,),
        in_specs=[
            pl.BlockSpec((batch, hidden_size), lambda j: (0, 0)),
            pl.BlockSpec((hidden_size, block_v), lambda j: (0, j)),
        ],
        out_specs=[
            pl.BlockSpec((batch, 1), lambda j: (0, 0)),
            pl.BlockSpec((batch, 1), lambda j: (0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((batch, 1), jnp.int32),
            jax.ShapeDtypeStruct((batch, 1), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((batch, block_v), jnp.float32),
            pltpu.VMEM((batch, block_v), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT),
        interpret=interpret,
    )(hidden, lm_head)
    return tokens[:, 0], top[:, 0]


def _block_v(hidden_size, vocab):
    """Vocab columns per step: a multiple of 512 with one weight buffer of at most _BLOCK_BYTES."""
    cols = _BLOCK_BYTES // (2 * hidden_size)
    cols = min(4096, cols // 512 * 512)
    return cols if 512 <= cols < vocab else 0


def run(hidden, lm_head):
    batch, hidden_size = hidden.shape
    vocab = lm_head.shape[1]
    block_v = _block_v(hidden_size, vocab)
    # Fuse only where the logits round trip (8 bytes per logit) is worth >= 4% of the weight bytes,
    # the batch fills whole 8-row vector tiles and token ids stay exact in float32.
    worth = 4 * batch * 25 >= hidden_size
    if block_v and worth and batch % 8 == 0 and vocab < (1 << 24) and hidden_size % 128 == 0:
        return _fused(hidden, lm_head, block_v)
    return _baseline(hidden, lm_head)
