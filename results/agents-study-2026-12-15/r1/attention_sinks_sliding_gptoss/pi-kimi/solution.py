import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(q_ref, k_ref, v_ref, sink_ref, out_ref, tokens):
    # Rows are token-major, with the eight heads of a KV group adjacent.
    q = q_ref[...].reshape((1024, 64))
    k = k_ref[...].reshape((256, 64))
    v = v_ref[...].reshape((256, 64))
    # 0.125 is a power of two, so scaling bf16 Q before the f32 accumulation
    # is exact and avoids a full score-matrix multiply.
    scores = jnp.matmul(q * 0.125, k.T, preferred_element_type=jnp.float32)
    scores = scores.astype(jnp.bfloat16).astype(jnp.float32)

    rows = jnp.arange(1024)
    qt = rows % 128
    kt = jnp.arange(256) - 128
    kpos = pl.program_id(2) * 128 + kt
    allowed = ((kt[None, :] <= qt[:, None]) &
               (kt[None, :] > qt[:, None] - 128) &
               (kpos[None, :] >= 0))
    scores = jnp.where(allowed, scores, -1.0e30)

    sink = sink_ref[...].reshape((1024,)).astype(jnp.float32)
    maximum = jnp.maximum(jnp.max(scores, axis=1), sink)
    weights = jnp.exp(scores - maximum[:, None])
    denom = jnp.sum(weights, axis=1) + jnp.exp(sink - maximum)
    probs = (weights / denom[:, None]).astype(jnp.bfloat16)
    out = jnp.matmul(probs, v, preferred_element_type=jnp.float32)
    out_ref[...] = out.astype(jnp.bfloat16).reshape((1, 8, 128, 64))


def _partial_blocks(q, k, v, sinks):
    batch, tokens, heads, _ = q.shape
    blocks = []
    for q0 in range(0, tokens, 128):
        q1 = min(q0 + 128, tokens)
        k0 = max(0, q0 - 127)
        qb = q[:, q0:q1].transpose(0, 2, 1, 3)
        kb = jnp.repeat(k[:, k0:q1], 8, axis=2).transpose(0, 2, 1, 3)
        vb = jnp.repeat(v[:, k0:q1], 8, axis=2).transpose(0, 2, 1, 3)
        scores = jnp.matmul(qb, kb.swapaxes(-1, -2),
                            preferred_element_type=jnp.float32).astype(jnp.bfloat16) * 0.125
        qi = jnp.arange(q0, q1)[:, None]
        ki = jnp.arange(k0, q1)[None, :]
        allowed = (ki <= qi) & (ki > qi - 128)
        scores = jnp.where(allowed[None, None], scores, jnp.finfo(jnp.bfloat16).min)
        sink = jnp.broadcast_to(sinks.astype(jnp.float32)[None, :, None, None],
                                (batch, heads, q1 - q0, 1))
        probs = jax.nn.softmax(jnp.concatenate((scores.astype(jnp.float32), sink), axis=-1),
                               axis=-1)[..., :-1].astype(jnp.bfloat16)
        out = jnp.matmul(probs, vb, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        blocks.append(out.transpose(0, 2, 1, 3))
    return jnp.concatenate(blocks, axis=1)


def run(q, k, v, sinks):
    batch, tokens, heads, _ = q.shape
    if tokens % 128:
        return _partial_blocks(q, k, v, sinks)
    kv_heads = k.shape[2]
    blocks = (tokens + 127) // 128
    q = q.transpose(0, 2, 1, 3)
    k = jnp.pad(k.transpose(0, 2, 1, 3), ((0, 0), (0, 0), (128, 128), (0, 0)))
    v = jnp.pad(v.transpose(0, 2, 1, 3), ((0, 0), (0, 0), (128, 128), (0, 0)))

    def q_index(b, h, t):
        return b, h, t, 0

    def k_index(b, h, t):
        return b, h, t * 128, 0

    in_specs = [
        pl.BlockSpec((1, 8, 128, 64), q_index),
        pl.BlockSpec((pl.Element(1), pl.Element(1), pl.Element(256), pl.Element(64)), k_index),
        pl.BlockSpec((pl.Element(1), pl.Element(1), pl.Element(256), pl.Element(64)), k_index),
        pl.BlockSpec((8, 128), lambda b, h, t: (h, 0)),
    ]
    out_specs = pl.BlockSpec((1, 8, 128, 64), q_index)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    sink_blocks = jnp.broadcast_to(sinks[:, None], (heads, 128))
    return pl.pallas_call(
        lambda qr, kr, vr, sr, out: _kernel(qr, kr, vr, sr, out, tokens),
        grid=(batch, kv_heads, blocks),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        **kwargs,
    )(q, k, v, sink_blocks).transpose(0, 2, 1, 3)[:, :tokens]
