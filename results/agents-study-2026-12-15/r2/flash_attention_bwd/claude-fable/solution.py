"""Causal attention backward (VJP) for TPU v7x.

Two paths, chosen from the static shapes only:

* seq <= 2048: the plain-JAX VJP of the forward math (the measured-fastest baseline program).
* seq  > 2048: an analytic VJP evaluated over row chunks of 1024 queries. Chunk r only touches the
  keys 0..end(r), so the strictly-future part of the seq x seq problem is never computed (62.5% of
  the full square at seq=4096), every seq^2-sized intermediate stays small (<= 16 MiB per head), and
  each one is written/read as few times as possible (probabilities and dS go to the MXU as bf16).

Precision: logits, softmax, p*dP products and all gradient contractions accumulate in float32; the
only bf16 roundings are the MXU operands (P and dS) and the final outputs.
"""
import jax
import jax.numpy as jnp

_ROWS = 1024          # query rows per chunk on the chunked path
_CHUNK_ABOVE = 2048   # sequences longer than this take the chunked path


# ----------------------------------------------------------------------------------------------
# Path 1: plain-JAX VJP (identical program to the XLA baseline).
# ----------------------------------------------------------------------------------------------
def _forward(q, k, v):
    scale = q.shape[-1] ** -0.5
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * scale
    visible = jnp.tril(jnp.ones(logits.shape[-2:], bool))
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)
    o = jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v, preferred_element_type=jnp.float32)
    return o.astype(q.dtype)


def _run_plain(q, k, v, do):
    _, vjp = jax.vjp(_forward, q, k, v)
    dq, dk, dv = vjp(do)
    return dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype)


# ----------------------------------------------------------------------------------------------
# Path 2: analytic VJP over causal row chunks.
# ----------------------------------------------------------------------------------------------
def _chunk_grads(qc, doc, kc, vc, row0, scale):
    """Gradients from query rows [row0, row0 + R) against keys [0, C).

    Returns float32 (dq [b,h,R,d], dk [b,h,C,d], dv [b,h,C,d]).
    """
    f32 = jnp.float32
    rows, cols = qc.shape[2], kc.shape[2]
    logits = jnp.einsum("bhqd,bhkd->bhqk", qc, kc, preferred_element_type=f32) * scale
    visible = jnp.arange(cols)[None, :] <= (row0 + jnp.arange(rows))[:, None]
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)       # f32, 0 where masked
    p16 = p.astype(jnp.bfloat16)

    # dL/dP = do V^T ; dL/dS = P * (dP - sum_j P dP)   (zero where masked because P is zero there)
    dp = jnp.einsum("bhqd,bhkd->bhqk", doc, vc, preferred_element_type=f32)
    delta = jnp.sum(p * dp, axis=-1, keepdims=True)
    ds16 = (p * (dp - delta)).astype(jnp.bfloat16)

    dq = jnp.einsum("bhqk,bhkd->bhqd", ds16, kc, preferred_element_type=f32) * scale
    dk = jnp.einsum("bhqk,bhqd->bhkd", ds16, qc, preferred_element_type=f32) * scale
    dv = jnp.einsum("bhqk,bhqd->bhkd", p16, doc, preferred_element_type=f32)
    return dq, dk, dv


def _run_chunked(q, k, v, do, rows):
    seq = q.shape[2]
    scale = q.shape[-1] ** -0.5
    bounds = list(range(0, seq, rows)) + [seq]
    spans = list(zip(bounds[:-1], bounds[1:]))

    dq_parts, dk_parts, dv_parts = [], [], []
    for r0, r1 in spans:
        dq_c, dk_c, dv_c = _chunk_grads(q[:, :, r0:r1], do[:, :, r0:r1], k[:, :, :r1], v[:, :, :r1],
                                        r0, scale)
        dq_parts.append(dq_c)
        dk_parts.append(dk_c)
        dv_parts.append(dv_c)

    def gather(parts):
        # Key block b receives a float32 contribution from every row chunk at or below it.
        blocks = []
        for b, (c0, c1) in enumerate(spans):
            acc = parts[b][:, :, c0:c1]
            for later in parts[b + 1:]:
                acc = acc + later[:, :, c0:c1]
            blocks.append(acc)
        return jnp.concatenate(blocks, axis=2) if len(blocks) > 1 else blocks[0]

    dq = jnp.concatenate(dq_parts, axis=2) if len(dq_parts) > 1 else dq_parts[0]
    return dq.astype(q.dtype), gather(dk_parts).astype(k.dtype), gather(dv_parts).astype(v.dtype)


def run(q, k, v, do):
    if q.shape[2] > _CHUNK_ABOVE:
        return _run_chunked(q, k, v, do, _ROWS)
    return _run_plain(q, k, v, do)
