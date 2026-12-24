"""LM head + greedy argmax for TPU v7x.

Large batches: one fused Pallas kernel streams the [hidden, vocab] weight in column blocks (two
concurrent DMA streams), does the bf16 MXU matmul with float32 accumulation and folds every 128-column
tile of the logits into a running (batch, 128) max / tile-id state, so the [batch, vocab] float32 logits
are never written to or re-read from HBM. Small batches (nothing to fuse away) and shapes that are not
(128)-aligned keep the plain XLA path.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 128
STREAMS = 2
VMEM_LIMIT = 56 * 1024 * 1024
WEIGHT_BUDGET = 34 * 1024 * 1024  # all double-buffered weight blocks together


def _xla(hidden, lm_head):
    logits = jnp.dot(hidden, lm_head, preferred_element_type=jnp.float32)
    return jnp.argmax(logits, axis=1).astype(jnp.int32), jnp.max(logits, axis=1)


def _tiles_per_block(hidden_size, tiles):
    per_tile = hidden_size * LANES * 2  # bytes of one 128-column bf16 tile column
    tb = WEIGHT_BUDGET // (2 * STREAMS * per_tile)
    return int(max(1, min(tb, -(-tiles // STREAMS))))


def _kernel(h_ref, *refs, tb, tiles, steps):
    w_refs = refs[:STREAMS]
    m_out, t_out, m_s, t_s = refs[STREAMS:]
    i = pl.program_id(0)

    @pl.when(i == 0)
    def _init():
        m_s[...] = jnp.full(m_s.shape, -jnp.inf, jnp.float32)
        t_s[...] = jnp.zeros(t_s.shape, jnp.int32)

    def fold(valid):
        """Fold this step's blocks into the state; valid[s] = number of in-range tiles of stream s."""
        h = h_ref[...]
        m = m_s[...]
        t = t_s[...]
        for s in range(STREAMS):
            n = valid[s]
            if n == 0:
                continue
            w = w_refs[s][...] if n == tb else w_refs[s][:, : n * LANES]
            logits = jnp.dot(h, w, preferred_element_type=jnp.float32)
            base = (i * STREAMS + s) * tb
            for j in range(n):
                x = logits[:, j * LANES:(j + 1) * LANES]
                gt = x > m  # strict: the earliest tile keeps a lane on an exact tie
                m = jnp.where(gt, x, m)
                t = jnp.where(gt, base + j, t)
        return m, t

    last = steps - 1
    last_valid = tuple(int(min(tb, max(0, tiles - (last * STREAMS + s) * tb))) for s in range(STREAMS))

    if steps > 1:
        @pl.when(i < last)
        def _body():
            m, t = fold((tb,) * STREAMS)
            m_s[...] = m
            t_s[...] = t

    @pl.when(i == last)
    def _tail():
        m, t = fold(last_valid)
        m_out[...] = m
        t_out[...] = t


def _fused(hidden, lm_head):
    batch, hidden_size = hidden.shape
    vocab = lm_head.shape[1]
    tiles = vocab // LANES
    tb = _tiles_per_block(hidden_size, tiles)
    blocks = -(-tiles // tb)
    steps = -(-blocks // STREAMS)
    block = (hidden_size, tb * LANES)

    def w_spec(s):
        if blocks % STREAMS == 0:
            return pl.BlockSpec(block, lambda i: (0, i * STREAMS + s))
        # the clamp keeps the block of a stream with nothing left in the last step in range (it is not read)
        return pl.BlockSpec(block, lambda i: (0, jnp.minimum(i * STREAMS + s, blocks - 1)))

    whole = lambda i: (0, 0)
    interpret = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    m, t = pl.pallas_call(
        functools.partial(_kernel, tb=tb, tiles=tiles, steps=steps),
        grid=(steps,),
        in_specs=[pl.BlockSpec((batch, hidden_size), whole)] + [w_spec(s) for s in range(STREAMS)],
        out_specs=[pl.BlockSpec((batch, LANES), whole), pl.BlockSpec((batch, LANES), whole)],
        out_shape=[jax.ShapeDtypeStruct((batch, LANES), jnp.float32),
                   jax.ShapeDtypeStruct((batch, LANES), jnp.int32)],
        scratch_shapes=[pltpu.VMEM((batch, LANES), jnp.float32), pltpu.VMEM((batch, LANES), jnp.int32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=VMEM_LIMIT),
        **interpret,
    )(hidden, *([lm_head] * STREAMS))
    best = jnp.max(m, axis=1)
    ids = t * LANES + jnp.arange(LANES, dtype=jnp.int32)[None, :]
    ids = jnp.where(m == best[:, None], ids, jnp.int32(2**31 - 1))
    return jnp.min(ids, axis=1).astype(jnp.int32), best


def _use_fused(batch, hidden_size, vocab):
    # At tiny batch the XLA dot is already a pure weight stream; fusing only pays once the
    # [batch, vocab] float32 logits are a real HBM round trip.
    return (batch >= 16 and batch % 8 == 0 and hidden_size % LANES == 0 and vocab % LANES == 0
            and vocab >= 64 * LANES)


def run(hidden, lm_head):
    batch, hidden_size = hidden.shape
    vocab = lm_head.shape[1]
    if _use_fused(batch, hidden_size, vocab):
        return _fused(hidden, lm_head)
    return _xla(hidden, lm_head)
