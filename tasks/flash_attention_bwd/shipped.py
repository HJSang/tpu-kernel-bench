"""VJP of JAX's shipped Pallas flash attention at its default block sizes."""
import jax
from jax.experimental.pallas.ops.tpu import flash_attention


def _forward(q, k, v):
    return flash_attention.flash_attention(q, k, v, causal=True, sm_scale=q.shape[-1] ** -0.5)


def run(q, k, v, do):
    _, vjp = jax.vjp(_forward, q, k, v)
    dq, dk, dv = vjp(do)
    return dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype)
