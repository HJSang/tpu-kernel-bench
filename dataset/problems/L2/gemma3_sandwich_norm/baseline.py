"""Plain JAX: two Gemma RMSNorms around the bf16 post-attention residual add."""
import jax
import jax.numpy as jnp

EPS = 1e-6


def rmsnorm(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    h = residual + rmsnorm(attn_out, post_attention_weight)
    return h, rmsnorm(h, pre_feedforward_weight)
