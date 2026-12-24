import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(attn, residual, post_weight, pre_weight, h_out, ffn_out, hidden):
    a = attn[...].astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.sum(a * a, axis=1, keepdims=True) * (1.0 / hidden) + 1e-6)
    post = (a * scale * (1.0 + post_weight[...].astype(jnp.float32)[None, :])).astype(jnp.bfloat16)
    h = residual[...] + post
    h_out[...] = h

    x = h.astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.sum(x * x, axis=1, keepdims=True) * (1.0 / hidden) + 1e-6)
    ffn = x * scale * (1.0 + pre_weight[...].astype(jnp.float32)[None, :])
    ffn_out[...] = ffn.astype(jnp.bfloat16)


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    tokens, hidden = attn_out.shape
    rows = 64 if tokens >= 64 else 8
    block = (rows, hidden)
    data_spec = pl.BlockSpec(block, lambda i: (i, 0))
    weight_spec = pl.BlockSpec((hidden,), lambda i: (0,))
    shape = jax.ShapeDtypeStruct(attn_out.shape, attn_out.dtype)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else None
    return pl.pallas_call(
        lambda a, r, pw, fw, h, x: _kernel(a, r, pw, fw, h, x, hidden),
        grid=(pl.cdiv(tokens, rows),),
        in_specs=[data_spec, data_spec, weight_spec, weight_spec],
        out_specs=[data_spec, data_spec],
        out_shape=[shape, shape],
        interpret=interpret,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
    )(attn_out, residual, post_attention_weight, pre_feedforward_weight)
