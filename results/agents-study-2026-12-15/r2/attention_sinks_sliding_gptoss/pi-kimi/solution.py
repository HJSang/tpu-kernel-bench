import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _baseline(q, k, v, sinks):
    batch, tokens, heads, _ = q.shape
    group = heads // k.shape[2]
    blocks = []
    for q0 in range(0, tokens, 128):
        q1 = min(q0 + 128, tokens)
        k0 = max(0, q0 - 127)
        qb = q[:, q0:q1].transpose(0, 2, 1, 3)
        kb = jnp.repeat(k[:, k0:q1], group, axis=2).transpose(0, 2, 1, 3)
        vb = jnp.repeat(v[:, k0:q1], group, axis=2).transpose(0, 2, 1, 3)
        scores = jnp.matmul(qb, kb.swapaxes(-1, -2),
                            preferred_element_type=jnp.float32).astype(jnp.bfloat16) * 0.125
        qi = jnp.arange(q0, q1)[:, None]
        ki = jnp.arange(k0, q1)[None, :]
        allowed = (ki <= qi) & (ki > qi - 128)
        scores = jnp.where(allowed[None, None], scores, jnp.finfo(jnp.bfloat16).min)
        sink = jnp.broadcast_to(sinks.astype(jnp.float32)[None, :, None, None],
                                (batch, heads, q1 - q0, 1))
        logits = jnp.concatenate((scores.astype(jnp.float32), sink), axis=-1)
        probs = jax.nn.softmax(logits, axis=-1)[..., :-1].astype(jnp.bfloat16)
        ob = jnp.matmul(probs, vb, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        blocks.append(ob.transpose(0, 2, 1, 3))
    return jnp.concatenate(blocks, axis=1)


def _kernel(q_ref, k0_ref, k1_ref, v0_ref, v1_ref, sinks_ref, out_ref, groups):
    q_block = pl.program_id(0) * 128
    key_pos = jax.lax.broadcasted_iota(jnp.int32, (256,), 0) + q_block - 128
    query_pos = (jax.lax.broadcasted_iota(jnp.int32, (128, 8), 0) + q_block).reshape(1024, 1)
    allowed = ((key_pos[None, :] >= 0) & (key_pos[None, :] <= query_pos)
               & (key_pos[None, :] > query_pos - 128))

    for group in range(groups):
        width = 512
        q = q_ref[:, group * width:(group + 1) * width]
        q = q.reshape(1024, 64)
        k = jnp.concatenate((k0_ref[:, group * 64:(group + 1) * 64],
                             k1_ref[:, group * 64:(group + 1) * 64]), axis=0)
        v = jnp.concatenate((v0_ref[:, group * 64:(group + 1) * 64],
                             v1_ref[:, group * 64:(group + 1) * 64]), axis=0)
        scores = jnp.dot(q, k.T, preferred_element_type=jnp.float32)
        scores = (scores * 0.125).astype(jnp.bfloat16).astype(jnp.float32)
        scores = jnp.where(allowed, scores, jnp.finfo(jnp.float32).min)
        sink = sinks_ref[group * 8:(group + 1) * 8].astype(jnp.float32)
        sink = jnp.broadcast_to(sink[None, :, None], (128, 8, 1)).reshape(1024, 1)
        maximum = jnp.maximum(jnp.max(scores, axis=1, keepdims=True), sink)
        exp_scores = jnp.exp(scores - maximum)
        denominator = jnp.sum(exp_scores, axis=1, keepdims=True) + jnp.exp(sink - maximum)
        probs = (exp_scores / denominator).astype(jnp.bfloat16)
        out = jnp.dot(probs, v, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        out = out.reshape(128, width)
        out_ref[:, group * width:(group + 1) * width] = out


def _fused(q, k, v, sinks):
    tokens, heads = q.shape[1], q.shape[2]
    kv_heads = k.shape[2]
    groups = kv_heads
    q2 = q.reshape(tokens, heads * 64)
    k2 = k.reshape(tokens, kv_heads * 64)
    v2 = v.reshape(tokens, kv_heads * 64)

    def body(q_ref, k0_ref, k1_ref, v0_ref, v1_ref, sinks_ref, out_ref):
        _kernel(q_ref, k0_ref, k1_ref, v0_ref, v1_ref, sinks_ref, out_ref, groups)

    kv_width = kv_heads * 64
    out = pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((tokens, heads * 64), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(tokens // 128,),
            in_specs=[
                pl.BlockSpec((128, heads * 64), lambda i: (i, 0)),
                pl.BlockSpec((128, kv_width), lambda i: (jnp.maximum(i - 1, 0), 0)),
                pl.BlockSpec((128, kv_width), lambda i: (i, 0)),
                pl.BlockSpec((128, kv_width), lambda i: (jnp.maximum(i - 1, 0), 0)),
                pl.BlockSpec((128, kv_width), lambda i: (i, 0)),
                pl.BlockSpec((heads,), lambda i: 0),
            ],
            out_specs=pl.BlockSpec((128, heads * 64), lambda i: (i, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=64 * 1024 * 1024),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        name="sliding_gqa_sinks",
    )(q2, k2, k2, v2, v2, sinks)
    return out.reshape(1, tokens, heads, 64)


def run(q, k, v, sinks):
    if q.shape[0] == 1 and q.shape[1] % 256 == 0 and q.shape[2] == 64 and k.shape[2] == 8:
        return _fused(q, k, v, sinks)
    return _baseline(q, k, v, sinks)
