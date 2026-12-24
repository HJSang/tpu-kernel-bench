import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu import splash_attention


def _baseline(q, k, v):
    scale = q.shape[-1] ** -0.5
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k,
                        preferred_element_type=jnp.float32) * scale
    visible = jnp.tril(jnp.ones(logits.shape[-2:], bool))
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)
    o = jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v,
                   preferred_element_type=jnp.float32)
    return o.astype(q.dtype)


def run(q, k, v):
    b, h, s, d = q.shape
    if s <= 2048:
        return _baseline(q, k, v)

    # SplashAttention skips fully masked tiles and does not form S x S logits.
    # Large tiles amortize online-softmax rescaling and K/V refetches.
    q_scaled = (q.astype(jnp.float32) * (d ** -0.5)).astype(q.dtype)
    mask = splash_attention.MultiHeadMask(
        [splash_attention.CausalMask((s, s))])
    blocks = splash_attention.BlockSizes(
        block_q=512, block_kv=512, block_kv_compute=512)
    kernel = splash_attention.make_splash_mha_single_device(
        mask, block_sizes=blocks,
        interpret=jax.default_backend() != "tpu")
    out = kernel(q_scaled.reshape(b * h, s, d), k.reshape(b * h, s, d),
                 v.reshape(b * h, s, d))
    return out.reshape(b, h, s, d)
