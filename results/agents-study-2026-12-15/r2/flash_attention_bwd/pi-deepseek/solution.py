"""VJP of causal scaled dot-product attention.

Two paths, chosen from shapes alone:

* ``seq < 4096``: the plain-JAX math (identical to ``baseline.py``).  XLA already
  runs that path at near MXU peak for these sizes, and it measures all its
  ``seq x seq`` intermediates with full bandwidth, so it is kept as is.
* ``seq >= 4096`` (and ``seq`` divisible by ``CHUNK``): a block-causal
  implementation.  The lower triangle is split into ``CHUNK x CHUNK`` block
  pairs; only the block pairs on or below the diagonal are computed, which cuts
  the arithmetic by ~1/DIV and -- more important at this length -- removes most
  of the traffic for the ``seq x seq`` intermediates.

Two passes over the block pairs:
  pass 1 (online softmax): ``lse`` and ``delta = rowsum(do * o)`` per query row,
  pass 2: ``dq``, ``dk``, ``dv`` from the normalized probabilities.
Logits, probabilities, cotangent products and gradients are all float32; the
matrix products use bf16 inputs with float32 accumulation, as the shipped
kernel does.
"""

import jax
import jax.numpy as jnp

CHUNK = 512
MIN_CHUNKED_SEQ = 4096


def _forward_plain(q, k, v):
    scale = q.shape[-1] ** -0.5
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * scale
    visible = jnp.tril(jnp.ones(logits.shape[-2:], bool))
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)
    o = jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v, preferred_element_type=jnp.float32)
    return o.astype(q.dtype)


def _run_plain(q, k, v, do):
    _, vjp = jax.vjp(_forward_plain, q, k, v)
    dq, dk, dv = vjp(do)
    return dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype)


def _run_chunked(q, k, v, do, chunk):
    b, h, s, d = q.shape
    bh = b * h
    scale = d ** -0.5
    n = s // chunk

    qf = q.reshape(bh, s, d)
    kf = k.reshape(bh, s, d)
    vf = v.reshape(bh, s, d)
    dof = do.reshape(bh, s, d)

    qc = qf.reshape(bh, n, chunk, d)
    kc = kf.reshape(bh, n, chunk, d)
    vc = vf.reshape(bh, n, chunk, d)
    doc = dof.reshape(bh, n, chunk, d)

    visible = jnp.tril(jnp.ones((chunk, chunk), bool))
    neg_inf = jnp.full((), -jnp.inf, jnp.float32)

    def scores(qi, kj, masked):
        s_ij = jnp.einsum("bqd,bkd->bqk", qi, kj, preferred_element_type=jnp.float32) * scale
        if masked:
            s_ij = jnp.where(visible, s_ij, neg_inf)
        return s_ij

    # ---- pass 1: log-sum-exp and delta = <do, o> per query row -------------
    lse = []
    delta = []
    for i in range(n):
        qi = qc[:, i]
        doi = doc[:, i].astype(jnp.float32)
        oi = jnp.zeros((bh, chunk, d), jnp.float32)
        m = jnp.full((bh, chunk), -jnp.inf, jnp.float32)
        l = jnp.zeros((bh, chunk), jnp.float32)
        for j in range(i + 1):
            s_ij = scores(qi, kc[:, j], j == i)
            m_new = jnp.maximum(m, jnp.max(s_ij, axis=-1))
            p = jnp.exp(s_ij - m_new[..., None])
            corr = jnp.exp(m - m_new)
            l = l * corr + jnp.sum(p, axis=-1)
            oi = oi * corr[..., None] + jnp.einsum(
                "bqk,bkd->bqd", p.astype(jnp.bfloat16), vc[:, j],
                preferred_element_type=jnp.float32)
            m = m_new
        lse.append(m + jnp.log(l))
        delta.append(jnp.sum((oi / l[..., None]) * doi, axis=-1))

    # ---- pass 2: gradients -------------------------------------------------
    dq_acc = [jnp.zeros((bh, chunk, d), jnp.float32) for _ in range(n)]
    dk_acc = [jnp.zeros((bh, chunk, d), jnp.float32) for _ in range(n)]
    dv_acc = [jnp.zeros((bh, chunk, d), jnp.float32) for _ in range(n)]

    for i in range(n):
        qi = qc[:, i]
        doi = doc[:, i]
        lse_i = lse[i][..., None]
        delta_i = delta[i][..., None]
        dq_i = jnp.zeros((bh, chunk, d), jnp.float32)
        for j in range(i + 1):
            kk = kc[:, j]
            vv = vc[:, j]
            s_ij = scores(qi, kk, j == i)
            p = jnp.exp(s_ij - lse_i)
            dp = jnp.einsum("bqd,bkd->bqk", doi, vv, preferred_element_type=jnp.float32)
            ds = p * (dp - delta_i)
            dsb = ds.astype(jnp.bfloat16)
            pb = p.astype(jnp.bfloat16)
            dv_acc[j] = dv_acc[j] + jnp.einsum(
                "bqk,bqd->bkd", pb, doi, preferred_element_type=jnp.float32)
            dk_acc[j] = dk_acc[j] + jnp.einsum(
                "bqk,bqd->bkd", dsb, qi, preferred_element_type=jnp.float32)
            dq_i = dq_i + jnp.einsum(
                "bqk,bkd->bqd", dsb, kk, preferred_element_type=jnp.float32)

        dq_acc[i] = dq_acc[i] + dq_i

    dq = jnp.concatenate(dq_acc, axis=1) * scale
    dk = jnp.concatenate(dk_acc, axis=1) * scale
    dv = jnp.concatenate(dv_acc, axis=1)

    def out(x):
        return x.reshape(b, h, s, d).astype(jnp.bfloat16)

    return out(dq), out(dk), out(dv)


def run(q, k, v, do):
    s = q.shape[2]
    if s >= MIN_CHUNKED_SEQ and s % CHUNK == 0:
        return _run_chunked(q, k, v, do, CHUNK)
    return _run_plain(q, k, v, do)
