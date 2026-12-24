import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def inv_freq():
    j = jnp.arange(0, 128, 2, dtype=F32)
    inv = 1.0 / (500000.0 ** (j / 128))
    wavelen = 2.0 * jnp.pi / inv
    scaled = jnp.where(wavelen > 8192.0, inv / 8.0, inv)
    smooth = (8192.0 / wavelen - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled / 8.0 + smooth * scaled
    return jnp.where((wavelen >= 2048.0) & (wavelen <= 8192.0), smoothed, scaled)


def rope(x):
    tokens = x.shape[1]
    angle = jnp.arange(tokens, dtype=F32)[:, None] * inv_freq()[None, :]
    cos = jnp.cos(angle).astype(BF16)
    sin = jnp.sin(angle).astype(BF16)
    cos = jnp.concatenate([cos, cos], axis=-1)[None, :, None, :]
    sin = jnp.concatenate([sin, sin], axis=-1)[None, :, None, :]
    rotated = jnp.concatenate([-x[..., 64:], x[..., :64]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def attention_reference(q, k, v):
    batch, tokens, kv_heads, _ = k.shape
    group = q.shape[2] // kv_heads
    qg = q.reshape(batch, tokens, kv_heads, group, 128).transpose(0, 2, 3, 1, 4)
    keys = k.transpose(0, 2, 1, 3)
    values = v.transpose(0, 2, 1, 3)
    scores = jnp.einsum("bkgtd,bksd->bkgts", qg, keys, preferred_element_type=F32)
    scores = (scores.astype(BF16) * 128 ** -0.5).astype(BF16)
    causal = jnp.arange(tokens)[None, :] <= jnp.arange(tokens)[:, None]
    p = jax.nn.softmax(jnp.where(causal, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
    attn = jnp.einsum("bkgts,bksd->bkgtd", p, values, preferred_element_type=F32).astype(BF16)
    return attn.transpose(0, 3, 1, 2, 4).reshape(batch, tokens, -1)


def flash_kernel(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref, *, block_q, block_k):
    head = pl.program_id(0)
    qi = pl.program_id(1)
    ki = pl.program_id(2)
    del head

    @pl.when(ki == 0)
    def initialize():
        m_ref[...] = jnp.full(m_ref.shape, -jnp.inf, F32)
        l_ref[...] = jnp.zeros(l_ref.shape, F32)
        acc_ref[...] = jnp.zeros(acc_ref.shape, F32)

    @pl.when((ki * k_ref.shape[0]) < ((qi + 1) * block_q))
    def compute():
        @pl.loop(0, k_ref.shape[0], step=block_k, unroll=True)
        def body(start):
            q = q_ref[...]
            k = k_ref[pl.ds(start, block_k), :]
            scores = jax.lax.dot_general(
                q, k, (((1,), (1,)), ((), ())), preferred_element_type=F32)
            scores = (scores.astype(BF16) * (128 ** -0.5)).astype(BF16).astype(F32)
            rows = qi * block_q + jax.lax.broadcasted_iota(jnp.int32, scores.shape, 0)
            cols = ki * k_ref.shape[0] + start + jax.lax.broadcasted_iota(jnp.int32, scores.shape, 1)
            scores = jnp.where(cols <= rows, scores, -0.7 * float(jnp.finfo(F32).max))
            old_m = m_ref[...]
            old_l = l_ref[...]
            new_m = jnp.maximum(old_m, jnp.max(scores, axis=1)[:, None])
            p = jnp.exp(scores - jnp.tile(new_m, (1, block_k // 128)))
            alpha = jnp.exp(old_m - new_m)
            correction = alpha * old_l
            new_l = jnp.sum(p, axis=1)[:, None] + correction
            m_ref[...] = new_m
            l_ref[...] = new_l
            inv_l = jnp.where(new_l == 0.0, 1.0, 1.0 / new_l)
            scale = jnp.tile(correction * inv_l, (1, 1))
            acc_ref[...] *= scale
            value = v_ref[pl.ds(start, block_k), :]
            acc_ref[...] += jax.lax.dot(
                p.astype(BF16), value, preferred_element_type=F32) * jnp.tile(inv_l, (1, 1))

    @pl.when(ki == pl.num_programs(2) - 1)
    def store():
        o_ref[...] = acc_ref[...].astype(BF16)


def attention_flash(q, k, v):
    batch, tokens, kv_heads, _ = k.shape
    q_heads = q.shape[2]
    group = q_heads // kv_heads
    q = q.transpose(0, 2, 1, 3).reshape(batch * q_heads, tokens, 128)
    k = k.transpose(0, 2, 1, 3).reshape(batch * kv_heads, tokens, 128)
    v = v.transpose(0, 2, 1, 3).reshape(batch * kv_heads, tokens, 128)
    block_q = 256 if tokens >= 4096 else 128
    block_k_major = block_q
    block_k = 128

    def q_index(h, i, j):
        del j
        return h, i, 0

    def kv_index(h, i, j):
        del i
        return (h // q_heads) * kv_heads + (h % q_heads) // group, j, 0

    kernel = functools.partial(flash_kernel, block_q=block_q, block_k=block_k)
    out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(batch * q_heads, tokens // block_q, tokens // block_k_major),
            in_specs=[
                pl.BlockSpec((None, block_q, 128), q_index),
                pl.BlockSpec((None, block_k_major, 128), kv_index),
                pl.BlockSpec((None, block_k_major, 128), kv_index),
            ],
            out_specs=pl.BlockSpec((None, block_q, 128), q_index),
            scratch_shapes=[
                pltpu.VMEM((block_q, 128), F32),
                pltpu.VMEM((block_q, 128), F32),
                pltpu.VMEM((block_q, 128), F32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((batch * q_heads, tokens, 128), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(q, k, v)
    return out.reshape(batch, q_heads, tokens, 128).transpose(0, 2, 1, 3).reshape(batch, tokens, -1)


def run(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    kv_heads = wk.shape[1] // 128
    q_heads = wq.shape[1] // 128
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, tokens, q_heads, 128))
    k = rope(mm(a, wk).reshape(batch, tokens, kv_heads, 128))
    v = mm(a, wv).reshape(batch, tokens, kv_heads, 128)
    if tokens >= 128:
        attn = attention_flash(q, k, v)
    else:
        attn = attention_reference(q, k, v)
    h = x + mm(attn, wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
