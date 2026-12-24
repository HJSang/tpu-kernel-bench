"""Causal attention VJP (dq, dk, dv) for TPU v7x.

Two paths, chosen from the static shapes only:

* seq < 4096: the plain-JAX VJP of the forward math (the measured-fastest path at these sizes).
* seq >= 4096: an analytic VJP evaluated per block of query rows.  A block of rows [r0, r0 + R) only
  sees keys [0, r0 + R), so its logits / probabilities / cotangent strips are cropped to that key
  range: with 4 row blocks only 10/16 of the seq x seq elements are ever materialised, and every
  intermediate is small ([heads, 1024, <=4096] float32).  All matmuls take bfloat16 operands and
  accumulate in float32; logits, softmax, P * (A - D) and the dk / dv sums over row blocks are float32.
"""
import jax
import jax.numpy as jnp

_ROW_BLOCK = 1024
_BLOCKED_MIN_SEQ = 4096


def _forward(q, k, v):
    scale = q.shape[-1] ** -0.5
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * scale
    visible = jnp.tril(jnp.ones(logits.shape[-2:], bool))
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)
    o = jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v, preferred_element_type=jnp.float32)
    return o.astype(q.dtype)


def _dense_vjp(q, k, v, do):
    _, vjp = jax.vjp(_forward, q, k, v)
    dq, dk, dv = vjp(do)
    return dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype)


def _row_block_vjp(qc, doc, kc, vc, row0, scale):
    """Analytic VJP for query rows [row0, row0 + R) against keys [0, K), K = row0 + R.

    Returns float32 (dq [.., R, d], dk [.., K, d], dv [.., K, d]).
    """
    rows, keys = qc.shape[-2], kc.shape[-2]
    f32 = jnp.float32
    logits = jnp.einsum("bhqd,bhkd->bhqk", qc, kc, preferred_element_type=f32) * scale
    visible = jnp.tril(jnp.ones((rows, keys), bool), k=row0)  # key <= row0 + row
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)
    # A = dL/dP = do V^T;  D = sum_k P * A;  dL/dS = P * (A - D)  (zero where masked, since P is)
    a = jnp.einsum("bhqd,bhkd->bhqk", doc, vc, preferred_element_type=f32)
    delta = jnp.sum(p * a, axis=-1, keepdims=True)
    ds = (p * (a - delta)).astype(kc.dtype)
    dq = jnp.einsum("bhqk,bhkd->bhqd", ds, kc, preferred_element_type=f32) * scale
    dk = jnp.einsum("bhqk,bhqd->bhkd", ds, qc, preferred_element_type=f32) * scale
    dv = jnp.einsum("bhqk,bhqd->bhkd", p.astype(doc.dtype), doc, preferred_element_type=f32)
    return dq, dk, dv


def _blocked_vjp(q, k, v, do, row_block):
    seq = q.shape[-2]
    scale = q.shape[-1] ** -0.5
    dqs = []
    dk = jnp.zeros(k.shape, jnp.float32)
    dv = jnp.zeros(v.shape, jnp.float32)
    for row0 in range(0, seq, row_block):
        end = min(row0 + row_block, seq)
        dq_c, dk_c, dv_c = _row_block_vjp(
            q[:, :, row0:end], do[:, :, row0:end], k[:, :, :end], v[:, :, :end], row0, scale)
        dqs.append(dq_c.astype(q.dtype))
        pad = ((0, 0), (0, 0), (0, seq - end), (0, 0))
        dk = dk + jnp.pad(dk_c, pad)
        dv = dv + jnp.pad(dv_c, pad)
    dq = jnp.concatenate(dqs, axis=2)
    return dq, dk.astype(k.dtype), dv.astype(v.dtype)


def run(q, k, v, do):
    seq = q.shape[-2]
    if seq >= _BLOCKED_MIN_SEQ and seq > _ROW_BLOCK:
        return _blocked_vjp(q, k, v, do, _ROW_BLOCK)
    return _dense_vjp(q, k, v, do)
