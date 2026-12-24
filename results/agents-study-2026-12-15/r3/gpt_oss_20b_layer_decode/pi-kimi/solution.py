"""Plain JAX gpt-oss full-attention decode layer with sink attention and routed experts."""
import math
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (weight * y).astype(BF16)


def rope(x, positions):
    j = jnp.arange(32, dtype=F32)
    correction = lambda rotations: 64 * math.log(4096 / (rotations * 2 * math.pi)) / (2 * math.log(150000))
    low, high = max(correction(32), 0.0), min(correction(1), 63.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    pos_freqs = 150000.0 ** (2 * j / 64)
    inv = (1.0 - ramp) / pos_freqs + ramp / (32.0 * pos_freqs)
    angle = positions.astype(F32)[:, None] * inv[None, :]
    factor = 1.0 + 0.1 * math.log(32.0)
    cos = (factor * jnp.cos(angle)).astype(BF16)[:, None, :]
    sin = (factor * jnp.sin(angle)).astype(BF16)[:, None, :]
    first, second = x[..., :32], x[..., 32:]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


def attention(q, seq_lens, k_cache, v_cache, new_k, new_v, sinks):
    batch, capacity, kv_heads, head_dim = k_cache.shape
    group = q.shape[1] // kv_heads
    block = min(128, capacity)
    qg = q.reshape(batch, kv_heads, group, head_dim)
    k_cache = jnp.transpose(k_cache, (0, 2, 1, 3))
    v_cache = jnp.transpose(v_cache, (0, 2, 1, 3))
    sink2 = sinks.reshape(kv_heads, group)

    def kernel(q_ref, k_ref, v_ref, nk_ref, nv_ref, seq_ref, sink_ref,
               out_ref, m_ref, l_ref, acc_ref):
        b, h, tile = pl.program_id(0), pl.program_id(1), pl.program_id(2)

        @pl.when(tile == 0)
        def initialize():
            m = sink_ref[h, :].astype(F32)[:, None]
            m_ref[0, 0] = jnp.broadcast_to(m, (group, 128))
            l_ref[0, 0] = jnp.ones((group, 128), F32)
            acc_ref[0, 0] = jnp.zeros((group, head_dim), F32)

        @pl.when(tile * block <= seq_ref[b])
        def compute():
            pos = tile * block + jnp.arange(block, dtype=jnp.int32)
            seq = seq_ref[b]
            k = k_ref[0, 0]
            v = v_ref[0, 0]
            is_new = pos == seq
            k = jnp.where(is_new[:, None], nk_ref[0, h][None, :], k)
            v = jnp.where(is_new[:, None], nv_ref[0, h][None, :], v)
            visible = ((pos < seq) & (pos < capacity)) | is_new
            k = jnp.where(visible[:, None], k, 0)
            v = jnp.where(visible[:, None], v, 0)
            scores = jnp.dot(q_ref[0, 0], k.T,
                             preferred_element_type=F32).astype(BF16)
            scores = (scores * jnp.asarray(0.125, BF16)).astype(F32)
            scores = jnp.where(visible[None, :], scores, -jnp.inf)
            m_prev = m_ref[0, 0, :, :1]
            l_prev = l_ref[0, 0, :, :1]
            m_next = jnp.maximum(m_prev, jnp.max(scores, axis=1, keepdims=True))
            alpha = jnp.exp(m_prev - m_next)
            p = jnp.exp(jnp.where(visible[None, :], scores - m_next, -jnp.inf))
            l_next = alpha * l_prev + jnp.sum(p, axis=1, keepdims=True)
            weighted_v = jnp.dot(p.astype(BF16), v, preferred_element_type=F32)
            acc = (acc_ref[0, 0] * (alpha * l_prev) + weighted_v) / l_next
            m_ref[0, 0] = jnp.broadcast_to(m_next, (group, 128))
            l_ref[0, 0] = jnp.broadcast_to(l_next, (group, 128))
            acc_ref[0, 0] = acc
            out_ref[0, 0] = acc.astype(BF16)

    def q_index(b, h, _):
        return b, h, 0, 0

    def kv_index(b, h, tile):
        return b, h, jnp.minimum(tile, (capacity - 1) // block), 0

    def new_index(b, _, __):
        return b, 0, 0

    def seq_index(_, __, ___):
        return 0,

    def sink_index(_, __, ___):
        return 0, 0

    out_shape = jax.ShapeDtypeStruct(qg.shape, BF16)
    grid = (batch, kv_heads, (capacity + 1 + block - 1) // block)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    result = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=grid,
            in_specs=[
                pl.BlockSpec((1, 1, group, head_dim), q_index),
                pl.BlockSpec((1, 1, block, head_dim), kv_index),
                pl.BlockSpec((1, 1, block, head_dim), kv_index),
                pl.BlockSpec((1, kv_heads, head_dim), new_index),
                pl.BlockSpec((1, kv_heads, head_dim), new_index),
                pl.BlockSpec((batch,), seq_index),
                pl.BlockSpec((kv_heads, group), sink_index),
            ],
            out_specs=[pl.BlockSpec((1, 1, group, head_dim), q_index)],
            scratch_shapes=[
                pltpu.VMEM((1, 1, group, 128), F32),
                pltpu.VMEM((1, 1, group, 128), F32),
                pltpu.VMEM((1, 1, group, head_dim), F32),
            ],
        ),
        out_shape=(out_shape,),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        **kwargs,
    )(qg, k_cache, v_cache, new_k, new_v, seq_lens, sink2)[0]
    return result.reshape(batch, kv_heads * group * head_dim)


def run(x, seq_lens, k_cache, v_cache, input_norm, post_attention_norm,
        wq, bq, wk, bk, wv, bv, sinks, wo, bo, router_weight, router_bias,
        w_gate_up, b_gate_up, w_down, b_down):
    batch, hidden = x.shape
    kv_heads, head_dim = k_cache.shape[-2:]
    q_heads = wq.shape[1] // head_dim
    group = q_heads // kv_heads
    a = rms(x, input_norm)
    q = (mm(a, wq) + bq).reshape(batch, q_heads, head_dim)
    k = (mm(a, wk) + bk).reshape(batch, kv_heads, head_dim)
    v = (mm(a, wv) + bv).reshape(batch, kv_heads, head_dim)
    q, k = rope(q, seq_lens), rope(k, seq_lens)

    attn = attention(q, seq_lens, k_cache, v_cache, k, v, sinks)
    projected = mm(attn, wo) + bo
    residual = x + projected
    z = rms(residual, post_attention_norm)

    logits = mm(z, router_weight) + router_bias
    selected, indices = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(selected.astype(F32), axis=-1).astype(BF16)
    moe = jnp.zeros_like(z)
    for expert in range(w_gate_up.shape[0]):
        route = jnp.sum(jnp.where(indices == expert, weights, 0.0), axis=1)
        def apply_expert(_):
            gate_up = mm(z, w_gate_up[expert]) + b_gate_up[expert]
            gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
            gate = jnp.minimum(gate, 7.0)
            up = jnp.clip(up, -7.0, 7.0)
            gated = (up + 1.0) * gate * jax.nn.sigmoid(gate * 1.702)
            out = mm(gated, w_down[expert]) + b_down[expert]
            return (out * route[:, None]).astype(BF16)
        moe = moe + jax.lax.cond(jnp.any(route != 0), apply_expert,
                                 lambda _: jnp.zeros_like(z), operand=None)
    return residual + moe, k, v
