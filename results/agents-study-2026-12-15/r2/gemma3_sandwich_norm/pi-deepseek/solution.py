"""Gemma3 post-attention sandwich norms (post-attention RMSNorm -> bf16 residual add -> pre-FFN RMSNorm).

Small token counts (the decode shape) run as ONE fused Pallas TPU kernel: every input byte is
read once and every output byte written once, and the two row reductions stay inside the kernel,
so the whole sandwich is a single program instead of XLA's two (reduce/normalize/add, then
reduce/normalize) kernels.  The row loop is software pipelined, with the two bf16 norm vectors
streamed through the same pipeline so their copies overlap the activations.

Large token counts keep the plain-JAX path: there XLA already fuses the work into two
bandwidth-bound kernels and a hand pipeline cannot be trusted to beat that from shapes alone.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _rmsnorm(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def _xla(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    h = residual + _rmsnorm(attn_out, post_attention_weight)
    return h, _rmsnorm(h, pre_feedforward_weight)


def _pallas(attn_out, residual, w_post, w_pre, block_rows):
    tokens, hidden = attn_out.shape
    steps = tokens // block_rows
    inv_h = 1.0 / hidden
    act_spec = pl.BlockSpec((block_rows, hidden), lambda i: (i, 0))
    one_spec = pl.BlockSpec((hidden,), lambda i: (0,))
    act_type = jax.ShapeDtypeStruct((tokens, hidden), jnp.bfloat16)

    def kernel(a_ref, r_ref, w1_ref, w2_ref, h_ref, x_ref):
        def body(a, r, w1, w2, h, x):
            g1 = 1.0 + w1[...].astype(jnp.float32)
            g2 = 1.0 + w2[...].astype(jnp.float32)
            af = a[...].astype(jnp.float32)
            rs = jax.lax.rsqrt(jnp.sum(af * af, axis=-1) * inv_h + EPS)
            hf = r[...].astype(jnp.float32) + af * rs[:, None] * g1[None, :]
            h[...] = hf.astype(jnp.bfloat16)
            rs2 = jax.lax.rsqrt(jnp.sum(hf * hf, axis=-1) * inv_h + EPS)
            x[...] = (hf * rs2[:, None] * g2[None, :]).astype(jnp.bfloat16)

        pltpu.emit_pipeline(
            body,
            grid=(steps,),
            in_specs=[act_spec, act_spec, one_spec, one_spec],
            out_specs=[act_spec, act_spec],
        )(a_ref, r_ref, w1_ref, w2_ref, h_ref, x_ref)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        out_shape=[act_type, act_type],
        name="gemma3_sandwich_norm",
        **kwargs,
    )(attn_out, residual, w_post, w_pre)


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    tokens, hidden = attn_out.shape
    if tokens <= 512 and tokens % 8 == 0 and hidden % 256 == 0:
        return _pallas(attn_out, residual, post_attention_weight,
                       pre_feedforward_weight, 8)
    return _xla(attn_out, residual, post_attention_weight, pre_feedforward_weight)
