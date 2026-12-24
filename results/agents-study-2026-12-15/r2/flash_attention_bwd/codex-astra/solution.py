"""Causal attention VJP for bf16 inputs, with an explicit tiled long-sequence path."""

import jax
import jax.numpy as jnp


def _forward(q, k, v):
    scale = q.shape[-1] ** -0.5
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * scale
    visible = jnp.tril(jnp.ones(logits.shape[-2:], bool))
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)
    o = jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v, preferred_element_type=jnp.float32)
    return o.astype(q.dtype)


def _block(q, k, v, do, scale):
    # q and do cover the last m rows of this length-n prefix.
    m, n = q.shape[-2], k.shape[-2]
    visible = jnp.tri(m, n, k=n - m, dtype=bool)
    logits = jnp.einsum("bhid,bhjd->bhij", q, k, preferred_element_type=jnp.float32)
    p = jax.nn.softmax(jnp.where(visible, logits * scale, -jnp.inf), axis=-1)

    # Differentiate softmax directly. The row correction needs neither O
    # nor a rounded dP. Narrow only the operands of the final MXU products.
    dp = jnp.einsum("bhid,bhjd->bhij", do, v, preferred_element_type=jnp.float32)
    delta = jnp.sum(p * dp, axis=-1, keepdims=True)
    ds = (p * (dp - delta)).astype(q.dtype)
    dq = jnp.einsum("bhij,bhjd->bhid", ds, k, preferred_element_type=jnp.float32)
    dk = jnp.einsum("bhij,bhid->bhjd", ds, q, preferred_element_type=jnp.float32)
    dv = jnp.einsum("bhij,bhid->bhjd", p.astype(do.dtype), do, preferred_element_type=jnp.float32)
    return dq, dk, dv


def _blocked_vjp(q, k, v, do, block):
    scale = q.shape[-1] ** -0.5
    dq_parts, dk_parts, dv_parts = [], [], []
    dk = dv = None

    # Walk backwards. Once rows [start, end) have been processed, no earlier
    # query can contribute to those keys. Retain only the unfinished prefix.
    for end in range(q.shape[-2], 0, -block):
        start = max(0, end - block)
        dq, dk_step, dv_step = _block(
            q[:, :, start:end], k[:, :, :end], v[:, :, :end],
            do[:, :, start:end], scale,
        )
        if dk is None:
            dk, dv = dk_step, dv_step
        else:
            dk = dk[:, :, :end] + dk_step
            dv = dv[:, :, :end] + dv_step

        dq_parts.append((dq * scale).astype(q.dtype))
        dk_parts.append((dk[:, :, start:] * scale).astype(k.dtype))
        dv_parts.append(dv[:, :, start:].astype(v.dtype))

    return tuple(jnp.concatenate(parts[::-1], axis=2)
                 for parts in (dq_parts, dk_parts, dv_parts))


def run(q, k, v, do):
    seq = q.shape[-2]
    if seq in (1024, 2048):
        # The dense XLA VJP is already efficient at these sizes.
        _, vjp = jax.vjp(_forward, q, k, v)
        dq, dk, dv = vjp(do)
        return dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype)
    return _blocked_vjp(q, k, v, do, 512 if seq >= 512 else 128)
