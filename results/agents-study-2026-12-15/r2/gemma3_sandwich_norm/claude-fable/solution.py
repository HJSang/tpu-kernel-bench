"""Gemma 3 post-attention sandwich norms.

Large token counts: one Pallas kernel that streams row blocks HBM -> VMEM -> HBM once (2 arrays read,
2 written), doing both RMSNorms and the residual add while the block sits in VMEM. Small or oddly
shaped inputs: the plain XLA path (same program as the baseline).
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
LANES = 128  # lane tile
CHUNK = 16  # rows per in-kernel step: one packed bf16 (16, 128) tile
BLOCK_ROWS = 256  # rows per grid step (2.75 MB per bf16 array block)
NACC = 4  # independent accumulators for the sum of squares
PALLAS_MIN_TOKENS = 1024

F32 = jnp.float32
BF16 = jnp.bfloat16


def _rmsnorm(x, weight):
    xf = x.astype(F32)
    normed = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(F32))).astype(BF16)


def _xla(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    h = residual + _rmsnorm(attn_out, post_attention_weight)
    return h, _rmsnorm(h, pre_feedforward_weight)


def _tree_sum(xs):
    xs = [x for x in xs if x is not None]
    while len(xs) > 1:
        xs = [xs[i] + xs[i + 1] if i + 1 < len(xs) else xs[i] for i in range(0, len(xs), 2)]
    return xs[0]


def _kernel(a_ref, r_ref, w1_ref, w2_ref, h_ref, x_ref, w1s, w2s, *, block_rows, hidden):
    ntiles = hidden // LANES
    inv_hidden = 1.0 / hidden

    # (1 + w), float32 [1, hidden], broadcast over the 16 rows of a chunk, once per call.
    @pl.when(pl.program_id(0) == 0)
    def _():
        w1s[...] = jnp.broadcast_to(w1_ref[...], (CHUNK, hidden))
        w2s[...] = jnp.broadcast_to(w2_ref[...], (CHUNK, hidden))

    def scale(accs):
        ss = jnp.sum(_tree_sum(accs), axis=1, keepdims=True)
        return jnp.broadcast_to(lax.rsqrt(ss * inv_hidden + EPS), (CHUNK, LANES))

    def chunk(i, carry):
        rows = pl.ds(i * CHUNK, CHUNK)

        # sum of squares of attn_out
        accs = [None] * NACC
        for j in range(ntiles):
            cols = slice(j * LANES, (j + 1) * LANES)
            a = a_ref[rows, cols].astype(F32)
            sq = a * a
            accs[j % NACC] = sq if accs[j % NACC] is None else accs[j % NACC] + sq
        inv1 = scale(accs)

        # h = bf16(residual + bf16(norm(attn_out))), and the sum of squares of h
        accs = [None] * NACC
        for j in range(ntiles):
            cols = slice(j * LANES, (j + 1) * LANES)
            a = a_ref[rows, cols].astype(F32)
            post = (a * inv1 * w1s[:, cols]).astype(BF16)
            h = (r_ref[rows, cols].astype(F32) + post.astype(F32)).astype(BF16)
            h_ref[rows, cols] = h
            hf = h.astype(F32)
            sq = hf * hf
            accs[j % NACC] = sq if accs[j % NACC] is None else accs[j % NACC] + sq
        inv2 = scale(accs)

        # x_ffn = bf16(norm(h))
        for j in range(ntiles):
            cols = slice(j * LANES, (j + 1) * LANES)
            hf = h_ref[rows, cols].astype(F32)
            x_ref[rows, cols] = (hf * inv2 * w2s[:, cols]).astype(BF16)
        return carry

    lax.fori_loop(0, block_rows // CHUNK, chunk, 0)


def _pallas(attn_out, residual, post_attention_weight, pre_feedforward_weight, block_rows):
    tokens, hidden = attn_out.shape
    rows = pl.BlockSpec((block_rows, hidden), lambda i: (i, 0))
    vec = pl.BlockSpec((1, hidden), lambda i: (0, 0))
    out = jax.ShapeDtypeStruct((tokens, hidden), BF16)
    w1 = (1.0 + post_attention_weight.astype(F32)).reshape(1, hidden)
    w2 = (1.0 + pre_feedforward_weight.astype(F32)).reshape(1, hidden)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    h, x = pl.pallas_call(
        functools.partial(_kernel, block_rows=block_rows, hidden=hidden),
        grid=(tokens // block_rows,),
        in_specs=[rows, rows, vec, vec],
        out_specs=[rows, rows],
        out_shape=[out, out],
        scratch_shapes=[pltpu.VMEM((CHUNK, hidden), F32), pltpu.VMEM((CHUNK, hidden), F32)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(attn_out, residual, w1, w2)
    return h, x


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    tokens, hidden = attn_out.shape
    if tokens >= PALLAS_MIN_TOKENS and tokens % BLOCK_ROWS == 0 and hidden % LANES == 0:
        return _pallas(attn_out, residual, post_attention_weight, pre_feedforward_weight, BLOCK_ROWS)
    return _xla(attn_out, residual, post_attention_weight, pre_feedforward_weight)
