import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_SCALE = 128.0 ** -0.5
_NEG_INF = -1.0e30


def _reference_path(q, k, v):
    qt = jnp.transpose(q, (2, 0, 1, 3))
    kt = jnp.transpose(k, (2, 0, 1, 3))
    vt = jnp.transpose(v, (2, 0, 1, 3))
    groups = q.shape[2] // k.shape[2]
    tokens = q.shape[1]
    allowed = jnp.arange(tokens)[:, None] >= jnp.arange(tokens)[None, :]

    def one_head(h):
        kh, vh = kt[h // groups], vt[h // groups]
        scores = jnp.einsum("btd,bsd->bts", qt[h], kh,
                            preferred_element_type=jnp.float32)
        scores = scores.astype(jnp.bfloat16) * _SCALE
        scores = jnp.where(allowed, scores, jnp.finfo(jnp.bfloat16).min)
        p = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
        return jnp.einsum("bts,bsd->btd", p, vh,
                          preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    return jnp.transpose(jax.lax.map(one_head, jnp.arange(q.shape[2])), (1, 2, 0, 3))


def _kernel(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref,
            *, block_q: int, group: int):
    qi = pl.program_id(2)
    rows = block_q * group

    # The inputs stay in their native [B, T, H*D] layout.  Adjacent query
    # heads in a GQA group become adjacent rows of one MXU matmul.
    q = q_ref[0].reshape(rows, 128)
    def body(ki, _):
        k = k_ref[0, pl.dslice(ki * 128, 128), :]
        v = v_ref[0, pl.dslice(ki * 128, 128), :]
        s = jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32)
        s = s * _SCALE

        def update(scores):
            @pl.when(ki == 0)
            def _first_tile():
                m_new = jnp.max(scores, axis=1)[:, None]
                p = jnp.exp(scores - m_new)
                acc_ref[...] = jax.lax.dot(
                    p.astype(jnp.bfloat16), v,
                    preferred_element_type=jnp.float32)
                m_ref[...] = jnp.broadcast_to(m_new, (rows, 128))
                l_ref[...] = jnp.broadcast_to(
                    jnp.sum(p, axis=1)[:, None], (rows, 128))

            @pl.when(ki > 0)
            def _later_tile():
                m_old = m_ref[...]
                l_old = l_ref[...]
                m_new = jnp.maximum(m_old, jnp.max(scores, axis=1)[:, None])
                p = jnp.exp(scores - m_new)
                alpha = jnp.exp(m_old - m_new)
                l_new = l_old * alpha + jnp.sum(p, axis=1)[:, None]
                acc_ref[...] = acc_ref[...] * alpha + jax.lax.dot(
                    p.astype(jnp.bfloat16), v,
                    preferred_element_type=jnp.float32)
                m_ref[...] = m_new
                l_ref[...] = l_new

        @pl.when(ki == qi)
        def _diagonal():
            local_r = jax.lax.iota(jnp.int32, block_q)[:, None]
            r = jnp.broadcast_to(local_r, (block_q, group)).reshape(rows, 1)
            r = r + qi * block_q
            c = jax.lax.iota(jnp.int32, 128)[None, :] + ki * 128
            update(jnp.where(c <= r, s, _NEG_INF))

        @pl.when(ki < qi)
        def _full_tile():
            update(s)
        return None

    jax.lax.fori_loop(0, qi + 1, body, None)
    out = acc_ref[...] / l_ref[...]
    o_ref[0] = out.reshape(block_q, group * 128).astype(o_ref.dtype)


def _flash(q, k, v):
    batch, tokens, heads, dim = q.shape
    kv_heads = k.shape[2]
    group = heads // kv_heads
    block_q = 128
    q_blocks = tokens // block_q
    rows = block_q * group

    q2 = q.reshape(batch, tokens, heads * dim)
    k2 = k.reshape(batch, tokens, kv_heads * dim)
    v2 = v.reshape(batch, tokens, kv_heads * dim)

    def q_index(b, h, qi):
        return b, qi, h

    def kv_index(b, h, qi):
        del qi
        return b, 0, h

    kernel = functools.partial(_kernel, block_q=block_q, group=group)
    specs = (
        pl.BlockSpec((1, block_q, group * dim), q_index),
        pl.BlockSpec((1, tokens, dim), kv_index),
        pl.BlockSpec((1, tokens, dim), kv_index),
    )
    out_spec = pl.BlockSpec((1, block_q, group * dim), q_index)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(q2.shape, q2.dtype),
        grid=(batch, kv_heads, q_blocks),
        in_specs=specs,
        out_specs=out_spec,
        scratch_shapes=(
            pltpu.VMEM((rows, 128), jnp.float32),
            pltpu.VMEM((rows, 128), jnp.float32),
            pltpu.VMEM((rows, 128), jnp.float32),
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=32 * 1024 * 1024),
        **kwargs,
    )(q2, k2, v2)
    return out.reshape(q.shape)


def run(q, k, v):
    if q.shape[1] < 128:
        return _reference_path(q, k, v)
    return _flash(q, k, v)
