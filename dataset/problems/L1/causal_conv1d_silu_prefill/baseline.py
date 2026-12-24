"""Plain JAX: four shifted depthwise products accumulated in float32, then bf16 SiLU."""
import jax
import jax.numpy as jnp

F32 = jnp.float32
BF16 = jnp.bfloat16


def run(x, conv_state, weight):
    tokens = x.shape[1]
    raw = jnp.concatenate([conv_state.astype(BF16), x], axis=1)
    wf = weight.astype(F32)
    acc = raw[:, 0:tokens].astype(F32) * wf[None, :, 0]
    for r in range(1, 4):
        acc += raw[:, r:r + tokens].astype(F32) * wf[None, :, r]
    out = jax.nn.silu(acc.astype(BF16).astype(jnp.float32)).astype(BF16)  # torch: silu in float32, one rounding
    return out, raw[:, -3:].astype(F32)
