"""Gemma 3 post-attention sandwich norms for TPU v7x.

Large, tile-aligned inputs (the prefill) run in ONE Pallas pass over HBM: each grid step pulls a block
of rows of attn_out and residual into VMEM, computes both RMSNorms and the residual add there, and
writes h and x_ffn back, so every array crosses HBM exactly once (the XLA baseline re-reads attn_out
and h for the two row reductions). Small or unaligned inputs keep the plain-XLA baseline path.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
LANES = 128
SLAB = 16  # rows per unrolled slab: one packed bf16 vector tile, two float32 tiles
MAX_BLOCK_ROWS = 256  # rows per grid step: 4 arrays x 2 buffers x 2.75 MB = 22 MB of VMEM at hidden=5376
MIN_PALLAS_TOKENS = 1024
VMEM_BUFFER_BUDGET = 24 * 1024 * 1024  # stays under the default 32 MiB scoped-VMEM limit
# The reference rounds the post-attention norm to bf16 before the residual add. The fused kernel keeps it
# in float32 (higher intermediate precision, one rounding instead of two): h then differs from the
# double-rounded value by at most half a bf16 ulp of `post`, well inside the 0.02 tolerance. Set True to
# reproduce the intermediate rounding exactly (costs a pack + unpack per element).
ROUND_POST_TO_BF16 = False


def _rmsnorm(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def _xla(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    h = residual + _rmsnorm(attn_out, post_attention_weight)
    return h, _rmsnorm(h, pre_feedforward_weight)


def _push(stack, v):
    """Pairwise (tree) summation with O(log n) live partial sums."""
    level = 0
    while stack and stack[-1][0] == level:
        v = stack.pop()[1] + v
        level += 1
    stack.append((level, v))


def _total(stack):
    v = stack.pop()[1]
    while stack:
        v = stack.pop()[1] + v
    return v


def _make_kernel(block_rows, hidden):
    n_slabs = block_rows // SLAB
    n_chunks = hidden // LANES
    inv_hidden = 1.0 / hidden
    f32 = jnp.float32
    bf16 = jnp.bfloat16

    def kernel(attn_ref, res_ref, wp_ref, h_ref, y_ref):
        # wp_ref: float32 [2 * SLAB, hidden]; rows [0, SLAB) hold 1 + post_attention_weight and rows
        # [SLAB, 2 * SLAB) hold 1 + pre_feedforward_weight, both already broadcast over SLAB rows.
        for s in range(n_slabs):
            rows = slice(s * SLAB, (s + 1) * SLAB)

            # Pass A: float32 sum of squares of attn_out per row.
            acc = []
            for j in range(n_chunks):
                cols = slice(j * LANES, (j + 1) * LANES)
                x = attn_ref[rows, cols].astype(f32)
                _push(acc, x * x)
            ss = jnp.sum(_total(acc), axis=1, keepdims=True)
            scale1 = jax.lax.rsqrt(ss * inv_hidden + EPS)

            # Pass B: h = bf16(residual + attn * scale1 * (1 + w1)); sum of squares of h.
            acc = []
            for j in range(n_chunks):
                cols = slice(j * LANES, (j + 1) * LANES)
                x = attn_ref[rows, cols].astype(f32)
                post = (x * scale1) * wp_ref[0:SLAB, cols]
                if ROUND_POST_TO_BF16:
                    post = post.astype(bf16).astype(f32)
                h = res_ref[rows, cols].astype(f32) + post
                h_ref[rows, cols] = h.astype(bf16)
                _push(acc, h * h)  # row statistic from h before its final rounding (~1e-5 relative)
            ss = jnp.sum(_total(acc), axis=1, keepdims=True)
            scale2 = jax.lax.rsqrt(ss * inv_hidden + EPS)

            # Pass C: x_ffn = bf16(h_bf16 * scale2 * (1 + w2)), from the rounded h just written.
            for j in range(n_chunks):
                cols = slice(j * LANES, (j + 1) * LANES)
                hb = h_ref[rows, cols].astype(f32)
                y_ref[rows, cols] = ((hb * scale2) * wp_ref[SLAB:2 * SLAB, cols]).astype(bf16)

    return kernel


def _block_rows(tokens, hidden):
    rows = MAX_BLOCK_ROWS
    while rows > SLAB and (tokens % rows or 8 * rows * hidden * 2 > VMEM_BUFFER_BUDGET):
        rows //= 2
    return rows


def _pallas(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    tokens, hidden = attn_out.shape
    block_rows = _block_rows(tokens, hidden)
    w = jnp.stack([post_attention_weight, pre_feedforward_weight]).astype(jnp.float32) + 1.0
    wp = jnp.broadcast_to(w[:, None, :], (2, SLAB, hidden)).reshape(2 * SLAB, hidden)

    row_block = pl.BlockSpec((block_rows, hidden), lambda i: (i, 0))
    out = jax.ShapeDtypeStruct((tokens, hidden), jnp.bfloat16)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    h, y = pl.pallas_call(
        _make_kernel(block_rows, hidden),
        grid=(tokens // block_rows,),
        in_specs=[row_block, row_block, pl.BlockSpec((2 * SLAB, hidden), lambda i: (0, 0))],
        out_specs=[row_block, row_block],
        out_shape=[out, out],
        **extra,
    )(attn_out, residual, wp)
    return h, y


def _use_pallas(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    if attn_out.ndim != 2 or residual.shape != attn_out.shape:
        return False
    if any(a.dtype != jnp.bfloat16 for a in (attn_out, residual, post_attention_weight, pre_feedforward_weight)):
        return False
    tokens, hidden = attn_out.shape
    if post_attention_weight.shape != (hidden,) or pre_feedforward_weight.shape != (hidden,):
        return False
    return tokens >= MIN_PALLAS_TOKENS and tokens % SLAB == 0 and hidden % LANES == 0


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    if _use_pallas(attn_out, residual, post_attention_weight, pre_feedforward_weight):
        return _pallas(attn_out, residual, post_attention_weight, pre_feedforward_weight)
    return _xla(attn_out, residual, post_attention_weight, pre_feedforward_weight)
