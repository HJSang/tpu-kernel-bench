"""Sliding-window GQA prefill using TPU sparse flash attention."""
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu import splash_attention as sa

SCALE = 168 ** -0.5
WINDOW = 1024


def run(q, k, v):
    batch, tokens, heads, dim = q.shape
    padded = ((tokens + 127) // 128) * 128
    mask = sa.MultiHeadMask([sa.LocalMask((padded, padded), (WINDOW - 1, 0), 0)])
    kernel = sa.make_splash_mha_single_device(
        mask, block_sizes=sa.BlockSizes(block_q=128, block_kv=128),
        interpret=jax.default_backend() != "tpu",
        mask_value=float(jnp.finfo(jnp.bfloat16).min),
    )
    q = jnp.pad(q[0], ((0, padded - tokens), (0, 0), (0, 0))).transpose(1, 0, 2)
    k = jnp.pad(k[0], ((0, padded - tokens), (0, 0), (0, 0))).transpose(1, 0, 2)
    v = jnp.pad(v[0], ((0, padded - tokens), (0, 0), (0, 0))).transpose(1, 0, 2)
    q = (q.astype(jnp.float32) * SCALE).astype(jnp.bfloat16)
    out = kernel(q, k, v)
    return out.transpose(1, 0, 2)[None, :tokens]
