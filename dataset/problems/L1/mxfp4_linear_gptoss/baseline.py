"""Plain JAX: unpack the nibbles, look up e2m1 values, scale by 2^(s - 127) (exact in bf16), one bf16 matmul
with float32 accumulation, then the bias."""
import jax.numpy as jnp

FP4_VALUES = jnp.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], jnp.float32)


def run(x, w_blocks, w_scales, bias):
    n, groups, _ = w_blocks.shape
    lo, hi = FP4_VALUES[w_blocks & 0x0F], FP4_VALUES[w_blocks >> 4]
    vals = jnp.stack([lo, hi], axis=-1).reshape(n, groups, 32)
    w = (vals * jnp.exp2(w_scales.astype(jnp.float32) - 127.0)[..., None]).reshape(n, -1).astype(jnp.bfloat16)
    y = jnp.dot(x, w.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return y + bias
