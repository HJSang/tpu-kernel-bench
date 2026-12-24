"""Gemma-3 post-attention sandwich norms, fused into a single Pallas TPU kernel.

h       = bf16(residual + bf16(attn_out * rsqrt(mean(attn_out^2) + eps) * (1 + w_post)))
x_ffn   = bf16(h * rsqrt(mean(h^2) + eps) * (1 + w_pre))

The plain-JAX form needs several passes over the [tokens, 5376] tensors (each rmsnorm is a reduction
pass plus an apply pass, plus the residual add). A row of the hidden dimension (5376 bf16 = 10.5 KiB)
fits comfortably in VMEM, so one program can hold a block of rows, do both row reductions in
registers and write both outputs: every input byte is read once and every output byte written once.
The row sum of squares is reduced as (R, H/128, 128) -> (R, 128) -> (R, 1), i.e. the bf16-lane half
is first folded with cheap register adds and only one 128-lane cross-lane reduction is left.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
LANES = 128
_INTERPRET = pltpu.InterpretParams()


def _rmsnorm_plain(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def _plain(attn_out, residual, w_post, w_pre):
    h = residual + _rmsnorm_plain(attn_out, w_post)
    return h, _rmsnorm_plain(h, w_pre)


def _kernel(rows, groups, hidden):
    def kernel(x_ref, r_ref, w_post_ref, w_pre_ref, h_ref, y_ref):
        inv = 1.0 / hidden
        eps = EPS
        # (1 + w) for both norms, per column.
        wp = w_post_ref[...].astype(jnp.float32) + 1.0
        wq = w_pre_ref[...].astype(jnp.float32) + 1.0

        xf = x_ref[...].astype(jnp.float32)
        ss = jnp.sum((xf * xf).reshape(rows, groups, LANES), axis=1)
        ss = jnp.sum(ss, axis=-1, keepdims=True) * inv
        post = (xf * jax.lax.rsqrt(ss + eps) * wp).astype(jnp.bfloat16)

        h = (r_ref[...].astype(jnp.float32) + post.astype(jnp.float32)).astype(jnp.bfloat16)
        h_ref[...] = h

        hf = h.astype(jnp.float32)
        s2 = jnp.sum((hf * hf).reshape(rows, groups, LANES), axis=1)
        s2 = jnp.sum(s2, axis=-1, keepdims=True) * inv
        y_ref[...] = (hf * jax.lax.rsqrt(s2 + eps) * wq).astype(jnp.bfloat16)

    return kernel


def _fused(attn_out, residual, w_post, w_pre, rows):
    tokens, hidden = attn_out.shape
    groups = hidden // LANES
    spec = pl.BlockSpec((rows, hidden), lambda i: (i, 0), pipeline_mode=pl.Buffered(2))
    ospec = pl.BlockSpec((rows, hidden), lambda i: (i, 0), pipeline_mode=pl.Buffered(2))
    wspec = pl.BlockSpec((hidden,), lambda i: (0,))
    out_shape = [jax.ShapeDtypeStruct((tokens, hidden), jnp.bfloat16)] * 2
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = _INTERPRET
    h, y = pl.pallas_call(
        _kernel(rows, groups, hidden),
        grid=(tokens // rows,),
        in_specs=[spec, spec, wspec, wspec],
        out_specs=[ospec, ospec],
        out_shape=out_shape,
        **kwargs,
    )(attn_out, residual, w_post, w_pre)
    return h, y


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    tokens, hidden = attn_out.shape
    if hidden % LANES == 0:
        rows = 64 if tokens <= 64 else 32
        if tokens % rows == 0:
            return _fused(attn_out, residual, post_attention_weight, pre_feedforward_weight, rows)
    return _plain(attn_out, residual, post_attention_weight, pre_feedforward_weight)
