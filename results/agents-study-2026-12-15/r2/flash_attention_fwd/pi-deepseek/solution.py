"""Causal flash attention forward (bf16) for TPU v7x.

One Pallas kernel, written from scratch but following the proven TPU layout
conventions (128-wide sublanes, m/l kept as [rows, 128] float32 tiles):

  grid = (q_blocks, batch*heads, kv_major_blocks)

The kv-major grid index is the reduction dimension ("arbitrary" semantics), so
the running softmax state (m, l, acc) lives in VMEM scratch and is carried
across grid steps on the single TensorCore.  Blocks that lie entirely above the
diagonal are skipped, and the causal mask is only materialized inside the
blocks that actually straddle the diagonal.

Softmax is done in base 2 (log2(e) folded into the scale), and the accumulator is
kept unnormalized (FA2 style: acc = acc * alpha + p @ v), so the only
per-block vector work is: scale, (mask), row max, rescale, exp2, row sum, cast.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_HEAD = 128              # head_dim, and also the width of the m/l tiles
_BK = 128                # kv sub-tile inside one program (MXU shape)
_MASK_VALUE = -0.7 * float(jnp.finfo(jnp.dtype("float32")).max)
_LOG2E = 1.4426950408889634


def _kernel_factory(bq, bkm, bk, nsteps, scale):
    """Body of the kernel for one (block_q, block_kv_major, block_k) choice."""

    def compute(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref, masked):
        qi = pl.program_id(0)
        kj = pl.program_id(2)
        first = kj == 0

        q = q_ref[0, :, :]                               # [bq, 128] bf16
        m = jnp.where(first, -jnp.inf, m_ref[...])       # [bq, 128] f32
        l = jnp.where(first, 0.0, l_ref[...])            # [bq, 128] f32
        acc = jnp.where(first, 0.0, acc_ref[...])        # [bq, 128] f32

        if masked:
            rows = qi * bq + jax.lax.broadcasted_iota(jnp.int32, (bq, bk), 0)
            cols = kj * bkm + jax.lax.broadcasted_iota(jnp.int32, (bq, bk), 1)

        for step in range(nsteps):
            sk = step * bk
            k = k_ref[0, pl.dslice(sk, bk), :]           # [bk, 128] bf16
            v = v_ref[0, pl.dslice(sk, bk), :]
            s = jax.lax.dot_general(
                q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )                                            # [bq, bk] f32
            s = s * scale
            if masked:
                s = jnp.where(cols + sk <= rows, s, _MASK_VALUE)
            m_new = jnp.maximum(m, jnp.max(s, axis=1, keepdims=True))
            alpha = jnp.exp2(m - m_new)
            p = jnp.exp2(s - m_new)
            l = l * alpha + jnp.sum(p, axis=1, keepdims=True)
            acc = acc * alpha + jax.lax.dot_general(
                p.astype(jnp.bfloat16), v, (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            m = m_new

        m_ref[...] = m
        l_ref[...] = l
        acc_ref[...] = acc

        @pl.when(kj * bkm + bkm >= (qi + 1) * bq)
        def _store():
            o_ref[0, :, :] = (acc / l).astype(jnp.bfloat16)

    def kernel(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref):
        qi = pl.program_id(0)
        kj = pl.program_id(2)
        runs = kj * bkm < (qi + 1) * bq
        # a mask is needed only where the block's columns reach the block's rows
        straddles = kj * bkm + bkm > qi * bq

        @pl.when(jnp.logical_and(runs, straddles))
        def _masked():
            compute(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref, True)

        @pl.when(jnp.logical_and(runs, jnp.logical_not(straddles)))
        def _plain():
            compute(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref, False)

    return kernel


def _blocks(seq):
    """(block_q, block_kv_major) for a given sequence length; both divide seq."""
    if seq <= 512:
        return 128, 128
    if seq <= 4096:
        return 512, 512
    return 1024, 1024


def run(q, k, v):
    batch, heads, seq, head_dim = q.shape
    bh = batch * heads
    bq, bkm = _blocks(seq)
    nq = seq // bq
    nkm = seq // bkm
    scale = head_dim ** -0.5 * _LOG2E   # logits live in log2 space
    kernel = _kernel_factory(bq, bkm, _BK, bkm // _BK, scale)

    def q_index(i, j, _):
        return (j, i, 0)

    def kv_index(_, j, l):
        return (j, l, 0)

    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()

    out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(nq, bh, nkm),
            in_specs=[
                pl.BlockSpec((1, bq, head_dim), q_index),
                pl.BlockSpec((1, bkm, head_dim), kv_index),
                pl.BlockSpec((1, bkm, head_dim), kv_index),
            ],
            out_specs=pl.BlockSpec((1, bq, head_dim), q_index),
            scratch_shapes=[
                pltpu.VMEM((bq, _HEAD), jnp.float32),
                pltpu.VMEM((bq, _HEAD), jnp.float32),
                pltpu.VMEM((bq, _HEAD), jnp.float32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((bh, seq, head_dim), q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")
        ),
        **kw,
    )(
        q.reshape(bh, seq, head_dim),
        k.reshape(bh, seq, head_dim),
        v.reshape(bh, seq, head_dim),
    )
    return out.reshape(batch, heads, seq, head_dim)
