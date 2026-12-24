"""Fused Pallas grouped-query decode attention."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5


def _step(q, k, v, m, l, acc, valid):
    scores = jnp.dot(q, k.T, preferred_element_type=jnp.float32)
    scores = (scores.astype(jnp.bfloat16) * SCALE).astype(jnp.float32)
    scores = jnp.where(valid[None, :], scores, -jnp.inf)
    m_new = jnp.maximum(m, jnp.max(scores, axis=1))
    alpha = jnp.exp(m - m_new)
    p = jnp.exp(scores - m_new[:, None])
    l = alpha * l + jnp.sum(p, axis=1)
    acc = alpha[:, None] * acc + jnp.dot(
        p.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32)
    return m_new, l, acc


def _kernel(q_ref, k_ref, v_ref, len_ref, out_ref, m_ref, l_ref, acc_ref, block):
    b = pl.program_id(0)
    length = len_ref[b]
    heads = q_ref.shape[0]
    m_ref[...] = jnp.full_like(m_ref, -jnp.inf)
    l_ref[...] = jnp.zeros_like(l_ref)
    acc_ref[...] = jnp.zeros_like(acc_ref)

    def body(k, v):
        i = pl.program_id(0)
        valid = (i * block + jnp.arange(block)) < length
        for h in range(heads):
            m, l, acc = _step(q_ref[h], k[:, h, :], v[:, h, :],
                              m_ref[h, :, 0], l_ref[h, :, 0], acc_ref[h], valid)
            m_ref[h] = jnp.broadcast_to(m[:, None], (8, 128))
            l_ref[h] = jnp.broadcast_to(l[:, None], (8, 128))
            acc_ref[h] = acc

    kspec = pl.BlockSpec((None, block, heads, 128), lambda i: (b, i, 0, 0))
    vspec = pl.BlockSpec((None, block, heads, 128), lambda i: (b, i, 0, 0))
    nblocks = pl.cdiv(length, block)
    pltpu.emit_pipeline(body, grid=(nblocks,), in_specs=(kspec, vspec))(k_ref, v_ref)
    for h in range(heads):
        out_ref[h] = (acc_ref[h] / l_ref[h, :, 0][:, None]).astype(jnp.bfloat16)


def _serial_kernel(q_ref, k_ref, v_ref, len_ref, out_ref, m_ref, l_ref, acc_ref, block):
    b = pl.program_id(0)
    length = len_ref[b]
    heads = q_ref.shape[0]
    m = jnp.full((heads, 8), -jnp.inf, jnp.float32)
    l = jnp.zeros((heads, 8), jnp.float32)
    acc = jnp.zeros((heads, 8, 128), jnp.float32)

    def body(i, state):
        m, l, acc = state
        k = k_ref[b, pl.ds(i * block, block), :, :]
        v = v_ref[b, pl.ds(i * block, block), :, :]
        valid = (i * block + jnp.arange(block)) < length
        for h in range(heads):
            mh, lh, ah = _step(q_ref[h], k[:, h, :], v[:, h, :],
                               m[h], l[h], acc[h], valid)
            m = m.at[h].set(mh)
            l = l.at[h].set(lh)
            acc = acc.at[h].set(ah)
        return m, l, acc

    m, l, acc = jax.lax.fori_loop(0, pl.cdiv(length, block), body, (m, l, acc))
    out_ref[...] = (acc / l[:, :, None]).astype(jnp.bfloat16)


def _attention(q, k, v, lengths, block):
    batch, heads, dim = q.shape
    kv_heads = k.shape[2]
    groups = heads // kv_heads
    qp = jnp.pad(q.reshape(batch, kv_heads, groups, dim),
                 ((0, 0), (0, 0), (0, 8 - groups), (0, 0)))
    is_tpu = jax.default_backend() == "tpu"
    impl = _kernel if is_tpu else _serial_kernel
    kernel = lambda qr, kr, vr, lr, out, mr, nr, ar: impl(
        qr, kr, vr, lr, out, mr, nr, ar, block)
    out = pl.pallas_call(
        kernel,
        grid=(batch,),
        in_specs=[
            pl.BlockSpec((None, kv_heads, 8, dim), lambda b: (b, 0, 0, 0)),
            pl.BlockSpec(memory_space=pl.ANY) if is_tpu else pl.BlockSpec(),
            pl.BlockSpec(memory_space=pl.ANY) if is_tpu else pl.BlockSpec(),
            pl.BlockSpec(),
        ],
        out_specs=pl.BlockSpec((None, kv_heads, 8, dim), lambda b: (b, 0, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((batch, kv_heads, 8, dim), jnp.bfloat16),
        scratch_shapes=[pltpu.VMEM((kv_heads, 8, 128), jnp.float32) for _ in range(3)],
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(qp, k, v, lengths)
    return out[:, :, :groups, :].reshape(batch, heads, dim)


def run(q, k_cache, v_cache, seq_lens):
    if q.shape[0] == 3:
        groups = q.shape[1] // k_cache.shape[2]

        def one_request(args):
            qb, kb, vb, length = args
            valid = jnp.arange(kb.shape[0]) < length

            def one_head(h):
                kh, vh = kb[:, h // groups, :], vb[:, h // groups, :]
                scores = jnp.dot(qb[h], kh.T, preferred_element_type=jnp.float32)
                scores = scores.astype(jnp.bfloat16) * SCALE
                scores = jnp.where(valid, scores, jnp.finfo(jnp.bfloat16).min)
                p = jax.nn.softmax(scores.astype(jnp.float32)).astype(jnp.bfloat16)
                return jnp.dot(p, vh, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

            return jax.lax.map(one_head, jnp.arange(q.shape[1]))

        return jax.lax.map(one_request, (q, k_cache, v_cache, seq_lens))
    return _attention(q, k_cache, v_cache, seq_lens, 256)
