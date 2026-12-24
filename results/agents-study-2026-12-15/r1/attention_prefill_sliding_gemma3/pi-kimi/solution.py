import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as sak
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as sam

SCALE = 168 ** -0.5


def run(q, k, v):
    batch, tokens, q_heads, head_dim = q.shape
    block_q = 128
    block_kv = 128
    padded = ((tokens + block_q - 1) // block_q) * block_q
    tail = padded - tokens
    q = (q.astype(jnp.float32) * SCALE).astype(jnp.bfloat16)
    q = q.transpose(0, 2, 1, 3)
    k = k.transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)
    if tail:
        pads = ((0, 0), (0, 0), (0, tail), (0, 0))
        q = jnp.pad(q, pads)
        k = jnp.pad(k, pads)
        v = jnp.pad(v, pads)
    mask = sam.MultiHeadMask([
        sam.LocalMask((padded, padded), (1023, 0), 0)
        for _ in range(q_heads)
    ])
    sizes = sak.BlockSizes(block_q=block_q, block_kv=block_kv,
                           block_kv_compute=block_kv)
    kernel = sak.make_splash_mha_single_device(
        mask, block_sizes=sizes,
        interpret=jax.default_backend() != "tpu")
    if batch == 1:
        out = kernel(q[0], k[0], v[0])[None]
    else:
        out = jax.vmap(kernel)(q, k, v)
    return out[:, :, :tokens].transpose(0, 2, 1, 3)
