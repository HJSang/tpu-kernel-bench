"""Gemma-3 sliding prefill layer with banded Pallas FlashAttention."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
WINDOW = 1024
F32 = jnp.float32
BF16 = jnp.bfloat16
SCALE = 168 ** -0.5


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (y * (1.0 + weight.astype(F32))).astype(BF16)


def rope(x):
    dim = x.shape[-1]
    inv = (10000.0 ** (-jnp.arange(0, dim, 2, dtype=F32) / dim)).astype(F32)
    angle = jnp.arange(x.shape[-2], dtype=F32)[:, None] * inv[None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[None, None]
    sin = jnp.sin(angle).astype(BF16)[None, None]
    rotated = jnp.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return x * cos + rotated * sin


def _attention_kernel(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref):
    q_block = pl.program_id(2)
    kv_step = pl.program_id(3)
    kv_block = jax.lax.max(q_block - 8, 0) + kv_step

    @pl.when(kv_step == 0)
    def initialize():
        m_ref[0, 0] = jnp.full((128, 128), -jnp.inf, F32)
        l_ref[0, 0] = jnp.zeros((128, 128), F32)
        acc_ref[0, 0] = jnp.zeros((128, 128), F32)

    @pl.when(kv_block <= q_block)
    def accumulate():
        q = q_ref[0, 0]
        k = k_ref[0, 0]
        scores = jax.lax.dot_general(
            q, k, (((1,), (1,)), ((), ())), preferred_element_type=F32)
        scores = (scores.astype(BF16) * jnp.asarray(SCALE, BF16)).astype(F32)
        rows = q_block * 128 + jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
        cols = kv_block * 128 + jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
        allowed = (cols <= rows) & (cols > rows - WINDOW)
        scores = jnp.where(allowed, scores, -1.0e30)

        m_prev = m_ref[0, 0]
        l_prev = l_ref[0, 0]
        m_next = jnp.maximum(m_prev, jnp.max(scores, axis=1)[:, None])
        p = jnp.exp(scores - m_next)
        alpha = jnp.exp(m_prev - m_next)
        l_corr = alpha * l_prev
        l_next = jnp.sum(p, axis=1)[:, None] + l_corr
        inv_l = jnp.where(l_next == 0.0, 1.0, 1.0 / l_next)
        acc = acc_ref[0, 0] * (l_corr * inv_l)
        acc += jax.lax.dot(p.astype(BF16), v_ref[0, 0],
                           preferred_element_type=F32) * inv_l
        m_ref[0, 0] = m_next
        l_ref[0, 0] = l_next
        acc_ref[0, 0] = acc

    @pl.when(kv_step == 8)
    def store():
        o_ref[0, 0] = acc_ref[0, 0].astype(BF16)


def sliding_attention(q, k, v):
    """q is [B,32,T,128]; k/v are [B,16,T,128]."""
    batch, heads, tokens, dim = q.shape
    padded_tokens = pl.cdiv(tokens, 128) * 128
    if padded_tokens != tokens:
        q = jnp.pad(q, ((0, 0), (0, 0), (0, padded_tokens - tokens), (0, 0)))
        k = jnp.pad(k, ((0, 0), (0, 0), (0, padded_tokens - tokens), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, 0), (0, padded_tokens - tokens), (0, 0)))
    q_blocks = padded_tokens // 128

    def q_map(b, h, qi, _):
        return b, h, qi, 0

    def kv_map(b, h, qi, ki):
        block = jax.lax.max(qi - 8, 0) + ki
        block = jax.lax.min(block, pl.cdiv(k.shape[2], 128) - 1)
        return b, h // 2, block, 0

    q_spec = pl.BlockSpec((1, 1, 128, dim), q_map)
    kv_spec = pl.BlockSpec((1, 1, 128, dim), kv_map)
    scratch = lambda: pltpu.VMEM((1, 1, 128, 128), F32)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        _attention_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(batch, heads, q_blocks, 9),
            in_specs=[q_spec, kv_spec, kv_spec],
            out_specs=q_spec,
            scratch_shapes=[scratch(), scratch(), scratch()],
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary")),
        **kwargs,
    )(q, k, v)
    return out[:, :, :tokens]


def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    head_dim = q_norm.shape[0]
    q_heads, kv_heads = wq.shape[1] // head_dim, wk.shape[1] // head_dim
    a = rms(x, input_norm)
    q = rms(mm(a, wq).reshape(batch, tokens, q_heads, head_dim), q_norm)
    k = rms(mm(a, wk).reshape(batch, tokens, kv_heads, head_dim), k_norm)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, head_dim)
    q = rope(q.transpose(0, 2, 1, 3))
    k_t = rope(k.transpose(0, 2, 1, 3))
    k = k_t.transpose(0, 2, 1, 3)
    attn = sliding_attention(q, k_t, v.transpose(0, 2, 1, 3))
    attn = attn.transpose(0, 2, 1, 3)
    projected = mm(attn.reshape(batch * tokens, q_heads * head_dim), wo).reshape(
        batch, tokens, hidden)
    h = x + rms(projected, post_attention_norm)
    residual = h
    m = rms(h, pre_ffn_norm)
    gate, up = mm(m, w_gate), mm(m, w_up)
    feedforward = mm(jax.nn.gelu(gate, approximate=True) * up, w_down)
    return residual + rms(feedforward, post_ffn_norm), k, v
