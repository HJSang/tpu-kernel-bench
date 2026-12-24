import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _attention_kernel(q_ref, k_ref, v_ref, sinks_ref, out_ref):
    t = pl.program_id(1)
    q = q_ref[0]
    keys = k_ref[0]
    values = v_ref[0]

    qpos = t * 128 + jnp.arange(128)[:, None]
    kpos = jnp.maximum(t - 1, 0) * 128 + jnp.arange(256)[None, :]
    allowed = (kpos <= qpos) & (kpos > qpos - 128)

    for kv in range(k_ref.shape[2]):
        key = keys[:, kv, :]
        value = values[:, kv, :]
        for h in range(8):
            head = kv * 8 + h
            scores = jnp.matmul(q[:, head, :], key.T,
                                preferred_element_type=jnp.float32)
            scores = (scores * 0.125).astype(jnp.bfloat16).astype(jnp.float32)
            scores = jnp.where(allowed, scores, -jnp.inf)
            sink = sinks_ref[head].astype(jnp.float32)
            maximum = jnp.maximum(jnp.max(scores, axis=1), sink)
            weights = jnp.exp(scores - maximum[:, None])
            denominator = jnp.sum(weights, axis=1) + jnp.exp(sink - maximum)
            probs = (weights / denominator[:, None]).astype(jnp.bfloat16)
            result = jnp.matmul(probs, value, preferred_element_type=jnp.float32)
            out_ref[0, :, head, :] = result.astype(jnp.bfloat16)


def run(q, k, v, sinks):
    batch, tokens, heads, dim = q.shape
    kv_heads = k.shape[2]
    group = heads // kv_heads
    if group != 8 or dim != 64:
        raise ValueError("expected eight query heads per KV head and head dimension 64")

    padded_tokens = ((tokens + 255) // 256) * 256
    if padded_tokens != tokens:
        padding = ((0, 0), (0, padded_tokens - tokens), (0, 0), (0, 0))
        q = jnp.pad(q, padding)
        k = jnp.pad(k, padding)
        v = jnp.pad(v, padding)
    grid = (batch, padded_tokens // 128)

    def q_index(b, t):
        return b, t, 0, 0

    def k_index(b, t):
        return b, jnp.maximum(t - 1, 0), 0, 0

    in_specs = [
        pl.BlockSpec((1, 128, heads, 64), q_index),
        pl.BlockSpec((1, 256, kv_heads, 64), k_index),
        pl.BlockSpec((1, 256, kv_heads, 64), k_index),
        pl.BlockSpec((heads,), lambda b, t: (0,)),
    ]
    out_spec = pl.BlockSpec((1, 128, heads, 64), q_index)
    params = None
    if jax.default_backend() != "tpu":
        params = pltpu.InterpretParams(out_of_bounds_reads="zero",
                                       uninitialized_memory="zero")
    out = pl.pallas_call(
        _attention_kernel,
        jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=grid,
        in_specs=in_specs,
        out_specs=out_spec,
        interpret=params,
    )(q, k, v, sinks)
    return out[:, :tokens]
