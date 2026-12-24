"""Gemma 3 post-attention sandwich norms: one fused single-pass Pallas kernel.

Each grid step streams a block of rows of attn_out/residual through VMEM once and writes both outputs,
so HBM sees every input and output exactly once (the XLA baseline re-reads attn_out and h for the two
row reductions).  Inside a block, rows are processed 16 at a time (one packed bf16 tile of sublanes) and
128 lanes at a time, so every temporary stays in vector registers.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16
ROWS = 16      # rows per inner iteration: one (16, 128) bf16 tile -> two (8, 128) f32 tiles
LANES = 128
MAX_BLOCK_ROWS = 256
NACC = 4       # independent accumulators for the sum of squares
VMEM_LIMIT = 48 * 1024 * 1024  # blocks use ~23 MiB at 256 rows x 5376; headroom only


def _rmsnorm(x, weight):
    xf = x.astype(F32)
    normed = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(F32))).astype(BF16)


def _plain(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    h = residual + _rmsnorm(attn_out, post_attention_weight)
    return h, _rmsnorm(h, pre_feedforward_weight)


def _tree_sum(xs):
    xs = list(xs)
    while len(xs) > 1:
        xs = [xs[i] + xs[i + 1] if i + 1 < len(xs) else xs[i] for i in range(0, len(xs), 2)]
    return xs[0]


def _scale(acc, inv_h):
    # acc: list of (ROWS, LANES) f32 partial sums of squares -> rsqrt(mean + eps) broadcast to a tile
    ss = jnp.sum(_tree_sum(acc), axis=1, keepdims=True)
    return jnp.broadcast_to(lax.rsqrt(ss * inv_h + EPS), (ROWS, LANES))


def _kernel(a_ref, r_ref, w1_ref, w2_ref, h_ref, x_ref, w1s, w2s, *, groups, tiles, inv_h):
    # 1 + w, in f32, broadcast over a tile of rows; computed once and kept in VMEM scratch.
    @pl.when(pl.program_id(0) == 0)
    def _init():
        w1s[...] = jnp.broadcast_to(1.0 + w1_ref[...].astype(F32), w1s.shape)
        w2s[...] = jnp.broadcast_to(1.0 + w2_ref[...].astype(F32), w2s.shape)

    def group(g, carry):
        rows = pl.ds(pl.multiple_of(g * ROWS, ROWS), ROWS)

        # pass 1: sum of squares of attn_out over the row
        acc = [None] * NACC
        for j in range(tiles):
            a = a_ref[rows, j * LANES:(j + 1) * LANES].astype(F32)
            sq = a * a
            acc[j % NACC] = sq if acc[j % NACC] is None else acc[j % NACC] + sq
        s1 = _scale([v for v in acc if v is not None], inv_h)

        # pass 2: post-attention norm, residual add, write h, sum of squares of h
        acc = [None] * NACC
        for j in range(tiles):
            cols = slice(j * LANES, (j + 1) * LANES)
            a = a_ref[rows, cols].astype(F32)
            post = (a * s1 * w1s[:, cols]).astype(BF16)
            h = (r_ref[rows, cols].astype(F32) + post.astype(F32)).astype(BF16)
            h_ref[rows, cols] = h
            hf = h.astype(F32)
            sq = hf * hf
            acc[j % NACC] = sq if acc[j % NACC] is None else acc[j % NACC] + sq
        s2 = _scale([v for v in acc if v is not None], inv_h)

        # pass 3: pre-feedforward norm of h
        for j in range(tiles):
            cols = slice(j * LANES, (j + 1) * LANES)
            hf = h_ref[rows, cols].astype(F32)
            x_ref[rows, cols] = (hf * s2 * w2s[:, cols]).astype(BF16)
        return carry

    lax.fori_loop(0, groups, group, 0)


def _block_rows(tokens):
    if tokens <= MAX_BLOCK_ROWS:
        return tokens
    for rows in range(MAX_BLOCK_ROWS, 0, -ROWS):
        if tokens % rows == 0:
            return rows
    return ROWS


def _fused(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    tokens, hidden = attn_out.shape
    rows = _block_rows(tokens)
    big = pl.BlockSpec((rows, hidden), lambda i: (i, 0))
    wspec = pl.BlockSpec((1, hidden), lambda i: (0, 0))
    kernel = functools.partial(_kernel, groups=rows // ROWS, tiles=hidden // LANES, inv_h=1.0 / hidden)
    out = jax.ShapeDtypeStruct((tokens, hidden), BF16)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid=(tokens // rows,),
        in_specs=[big, big, wspec, wspec],
        out_specs=[big, big],
        out_shape=[out, out],
        scratch_shapes=[pltpu.VMEM((ROWS, hidden), F32), pltpu.VMEM((ROWS, hidden), F32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=VMEM_LIMIT),
        **kwargs,
    )(attn_out, residual, post_attention_weight.reshape(1, hidden), pre_feedforward_weight.reshape(1, hidden))


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    tokens, hidden = attn_out.shape
    if tokens % ROWS or hidden % LANES:
        return _plain(attn_out, residual, post_attention_weight, pre_feedforward_weight)
    h, x_ffn = _fused(attn_out, residual, post_attention_weight, pre_feedforward_weight)
    return h, x_ffn
