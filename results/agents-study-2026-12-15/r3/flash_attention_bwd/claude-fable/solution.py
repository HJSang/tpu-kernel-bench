"""Analytic backward pass of causal attention, in plain JAX, blocked over query rows.

The causal mask makes query row i independent of keys > i, so the queries are cut into a few
row chunks and chunk c only ever touches the key prefix it can see. With n chunks the seq x seq
work (matmuls, softmax, cotangent products) drops to (n + 1) / (2 n) of the dense square. Each
chunk uses the closed-form VJP (no autodiff graph): every matmul has bfloat16 operands with
float32 accumulation, and the softmax-normalisation term comes from sum(o * do) instead of a
second seq x seq reduction.
"""
import jax
import jax.numpy as jnp
from jax import lax

_F32 = jnp.float32


def _mm(eq, a, b):
    return jnp.einsum(eq, a, b, preferred_element_type=_F32)


def _chunk(q, k, v, do, row0, scale):
    """Rows [row0, row0 + c) of q/do against the key prefix k/v[..., :w, :]."""
    c, w = q.shape[2], k.shape[2]
    bf16 = q.dtype

    s = _mm("bhqd,bhkd->bhqk", q, k) * scale                        # f32 [b, h, c, w]
    rows = lax.broadcasted_iota(jnp.int32, (c, w), 0) + row0
    cols = lax.broadcasted_iota(jnp.int32, (c, w), 1)
    s = jnp.where(cols <= rows, s, -jnp.inf)
    m = lax.stop_gradient(jnp.max(s, axis=-1, keepdims=True))
    e = jnp.exp(s - m)
    p = (e / jnp.sum(e, axis=-1, keepdims=True)).astype(bf16)       # bf16 [b, h, c, w]

    o = _mm("bhqk,bhkd->bhqd", p, v)                                # f32 [b, h, c, d]
    dv = _mm("bhqk,bhqd->bhkd", p, do)                              # f32 [b, h, w, d]
    di = jnp.sum(o * do.astype(_F32), axis=-1, keepdims=True)       # f32 [b, h, c, 1]
    dp = _mm("bhqd,bhkd->bhqk", do, v)                              # f32 [b, h, c, w]
    ds = (p.astype(_F32) * (dp - di)).astype(bf16)                  # masked entries: p == 0

    dq = _mm("bhqk,bhkd->bhqd", ds, k) * scale                      # f32 [b, h, c, d]
    dk = _mm("bhqk,bhqd->bhkd", ds, q) * scale                      # f32 [b, h, w, d]
    return dq, dk, dv


def _num_chunks(seq):
    for n in (4, 3, 2):
        if seq % n == 0 and (seq // n) % 128 == 0:
            return n
    return 1


def run(q, k, v, do):
    seq, d = q.shape[2], q.shape[3]
    scale = d ** -0.5
    n = _num_chunks(seq)
    c = seq // n

    dqs = []
    dk = dv = None
    for i in reversed(range(n)):          # widest key prefix first, so the sums only ever slice
        r0, w = i * c, (i + 1) * c
        dq_i, dk_i, dv_i = _chunk(q[:, :, r0:w], k[:, :, :w], v[:, :, :w], do[:, :, r0:w], r0, scale)
        dqs.append(dq_i.astype(q.dtype))
        if dk is None:
            dk, dv = dk_i, dv_i
        else:
            pad = ((0, 0), (0, 0), (0, seq - w), (0, 0))
            dk = dk + jnp.pad(dk_i, pad)
            dv = dv + jnp.pad(dv_i, pad)
    dq = dqs[0] if n == 1 else jnp.concatenate(dqs[::-1], axis=2)
    return dq, dk.astype(k.dtype), dv.astype(v.dtype)
