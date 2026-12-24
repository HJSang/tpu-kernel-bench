"""LM head + greedy argmax for TPU v7x.

Wide batched decode (batch % 8 == 0, vocab % 128 == 0, batch >= hidden/48): one Pallas kernel
streams the weight in vocab slabs [H, Vt], does the bf16 MXU matmul with f32 accumulation on each
slab, and folds the slab's logits into a running per-(row, lane) best value / best 128-column chunk
kept in VMEM, so the [batch, vocab] f32 logits never go to HBM. The last grid step reduces the 128
lanes (lowest token id on exact ties).

Everything else: the plain XLA path. At batch 1 it already runs at weight-streaming speed, and when
the logits are small next to the weight (batch < hidden/48) the traffic the kernel saves is within
the uncertainty of its streaming rate, so the baseline's program is kept.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 128
_BLOCK_BYTES = 19 * 1024 * 1024  # one weight slab in VMEM (double-buffered by the pipeline)
_VMEM_LIMIT = 56 * 1024 * 1024


def _xla(hidden, lm_head):
    logits = jnp.dot(hidden, lm_head, preferred_element_type=jnp.float32)
    return jnp.argmax(logits, axis=1).astype(jnp.int32), jnp.max(logits, axis=1)


def _pick_chunks(hidden_size, n_chunks):
    """Chunks (of 128 vocab columns) per slab: even (slab % 256 == 0), within the VMEM budget, and
    wasting the fewest padded chunks in the ragged last slab; larger slabs win ties."""
    k_max = max(2, _BLOCK_BYTES // (hidden_size * LANES * 2))
    k_max = min(k_max - k_max % 2, n_chunks + n_chunks % 2)
    best = None
    for k in range(k_max, max(2, k_max // 2) - 1, -2):
        waste = -n_chunks % k
        if best is None or waste < best[0]:
            best = (waste, k)
    return best[1]


def _kernel(h_ref, w_ref, tok_ref, val_ref, bv_ref, bi_ref, *, k, n_steps, n_chunks):
    j = pl.program_id(0)

    @pl.when(j == 0)
    def _init():
        bv_ref[...] = jnp.full(bv_ref.shape, -jnp.inf, jnp.float32)
        bi_ref[...] = jnp.zeros(bi_ref.shape, jnp.int32)

    logits = jnp.dot(h_ref[...], w_ref[...], preferred_element_type=jnp.float32)  # [B, k*128] f32

    # Chunks at or past `full` only hold real columns before the last step (ragged last slab).
    full = n_chunks - (n_steps - 1) * k
    # Adding -inf there on the last step makes them -inf (or NaN), which never wins a strict >.
    pad = jnp.where(j < n_steps - 1, 0.0, -jnp.inf).astype(jnp.float32)
    nodes = []
    for c in range(k):
        v = logits[:, c * LANES:(c + 1) * LANES]
        if c >= full:
            v = v + pad
        nodes.append((v, c))
    # Tournament over the slab's chunks; the left operand is the lower chunk, strict > keeps it on ties.
    while len(nodes) > 1:
        nxt = []
        for a in range(0, len(nodes) - 1, 2):
            (va, ia), (vb, ib) = nodes[a], nodes[a + 1]
            upd = vb > va
            nxt.append((jnp.where(upd, vb, va), jnp.where(upd, ib, ia).astype(jnp.int32)))
        if len(nodes) % 2:
            nxt.append(nodes[-1])
        nodes = nxt
    tv, ti = nodes[0]

    bv = bv_ref[...]
    bi = bi_ref[...]
    upd = tv > bv  # earlier slabs hold lower token ids: strict > keeps them on ties
    bv = jnp.where(upd, tv, bv)
    bi = jnp.where(upd, ti + j * k, bi)
    bv_ref[...] = bv
    bi_ref[...] = bi

    @pl.when(j == n_steps - 1)
    def _finish():
        m = jnp.max(bv, axis=1, keepdims=True)
        lane = lax.broadcasted_iota(jnp.int32, bv.shape, 1)
        cand = (bi * LANES + lane).astype(jnp.float32)  # token ids < 2**24: exact in f32
        tok = jnp.min(jnp.where(bv == m, cand, jnp.float32(2.0 ** 30)), axis=1, keepdims=True)
        tok_ref[...] = tok.astype(jnp.int32)
        val_ref[...] = m


def _streamed(hidden, lm_head):
    batch, hidden_size = hidden.shape
    vocab = lm_head.shape[1]
    n_chunks = vocab // LANES
    k = _pick_chunks(hidden_size, n_chunks)
    n_steps = -(-n_chunks // k)
    interpret = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    tok, val = pl.pallas_call(
        functools.partial(_kernel, k=k, n_steps=n_steps, n_chunks=n_chunks),
        grid=(n_steps,),
        in_specs=[
            pl.BlockSpec((batch, hidden_size), lambda j: (0, 0)),
            pl.BlockSpec((hidden_size, k * LANES), lambda j: (0, j)),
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
            pltpu.VMEM((batch, LANES), jnp.float32),
            pltpu.VMEM((batch, LANES), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=_VMEM_LIMIT),
        **interpret,
    )(hidden, lm_head)
    return tok[:, 0], val[:, 0]


def run(hidden, lm_head):
    batch, hidden_size = hidden.shape
    vocab = lm_head.shape[1]
    if (batch >= 8 and batch % 8 == 0 and 48 * batch >= hidden_size and hidden_size % 16 == 0
            and vocab % LANES == 0 and vocab >= 4 * LANES and vocab < 2 ** 24):
        return _streamed(hidden, lm_head)
    return _xla(hidden, lm_head)
