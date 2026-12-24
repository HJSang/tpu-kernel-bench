"""Llama-3.1-8B decoder layer prefill: plain JAX matmuls + Pallas flash attention on TPU.

The projections and the MLP are the same bf16/f32 JAX ops as the baseline (XLA tiles those
matmuls well).  The attention is replaced by a causal, grouped-query flash attention Pallas
kernel: it never materialises the [tokens, tokens] score matrix and it skips the blocks above
the diagonal, so it does half the attention flops and a small fraction of the HBM traffic.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
THETA = 500000.0
DIM = 128
F32 = jnp.float32
BF16 = jnp.bfloat16
LOG2E = 1.4426950408889634
MASK_VALUE = -1.0e30


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def inv_freq(dim):
    j = jnp.arange(0, dim, 2, dtype=F32)
    inv = 1.0 / (THETA ** (j / dim))
    wavelen = 2.0 * jnp.pi / inv
    scaled = jnp.where(wavelen > 8192.0, inv / 8.0, inv)
    smooth = (8192.0 / wavelen - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled / 8.0 + smooth * scaled
    return jnp.where((wavelen >= 2048.0) & (wavelen <= 8192.0), smoothed, scaled)


def rope(x, positions):
    angle = positions.astype(F32)[..., None] * inv_freq(x.shape[-1])
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


# ---------------------------------------------------------------- flash attention kernel


def _attn_kernel(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref,
                 *, bq, bkc, nkb, scale):
    qi = pl.program_id(1)
    kj = pl.program_id(2)
    lo = qi * bq
    c0 = kj * bkc

    @pl.when(kj == 0)
    def _init():
        m_ref[...] = jnp.full((bq,), -jnp.inf, jnp.float32)
        l_ref[...] = jnp.zeros((bq,), jnp.float32)
        acc_ref[...] = jnp.zeros((bq, DIM), jnp.float32)

    q = q_ref[...]

    def body(masked):
        s = jax.lax.dot_general(
            q, k_ref[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        s = s * scale
        if masked:
            tok = lo + jnp.arange(bq, dtype=jnp.int32)
            col = c0 + jnp.arange(bkc, dtype=jnp.int32)
            s = jnp.where(col[None, :] <= tok[:, None], s, MASK_VALUE)
        m_prev = m_ref[...]
        l_prev = l_ref[...]
        m_new = jnp.maximum(m_prev, jnp.max(s, axis=1))
        alpha = jnp.exp2(m_prev - m_new)
        p = jnp.exp2(s - m_new[:, None])
        acc_ref[...] = acc_ref[...] * alpha[:, None] + jax.lax.dot(
            p.astype(jnp.bfloat16), v_ref[...], preferred_element_type=jnp.float32)
        l_ref[...] = l_prev * alpha + jnp.sum(p, axis=1)
        m_ref[...] = m_new

    @pl.when(c0 + bkc <= lo)
    def _below():
        body(False)

    @pl.when((c0 < lo + bq) & (c0 + bkc > lo))
    def _diag():
        body(True)

    @pl.when(kj == nkb - 1)
    def _store():
        l = l_ref[...]
        linv = jnp.where(l == 0.0, 1.0, 1.0 / l)
        o_ref[...] = (acc_ref[...] * linv[:, None]).astype(jnp.bfloat16)


def _flash_attention(q, k, v, bq, bkc):
    """q [1, T, q_heads, 128], k/v [1, T, kv_heads, 128] -> [1, T, q_heads, 128] bf16."""
    _, tokens, q_heads, _ = q.shape
    kv_heads = k.shape[2]
    nkb = tokens // bkc
    scale = (DIM ** -0.5) * LOG2E
    q2 = q.reshape(tokens, q_heads * DIM)
    k2 = k.reshape(tokens, kv_heads * DIM)
    v2 = v.reshape(tokens, kv_heads * DIM)

    def q_map(head, qi, kj):
        return (qi, head)

    def kv_map(head, qi, kj):
        return (kj, head // (q_heads // kv_heads))

    scratch = [
        pltpu.VMEM((bq,), jnp.float32),
        pltpu.VMEM((bq,), jnp.float32),
        pltpu.VMEM((bq, DIM), jnp.float32),
    ]
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_attn_kernel, bq=bq, bkc=bkc, nkb=nkb, scale=scale),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(q_heads, tokens // bq, nkb),
            in_specs=[
                pl.BlockSpec((bq, DIM), q_map),
                pl.BlockSpec((bkc, DIM), kv_map),
                pl.BlockSpec((bkc, DIM), kv_map),
            ],
            out_specs=pl.BlockSpec((bq, DIM), q_map),
            scratch_shapes=scratch,
        ),
        out_shape=jax.ShapeDtypeStruct((tokens, q_heads * DIM), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        **kwargs,
    )(q2, k2, v2)
    return out.reshape(1, tokens, q_heads, DIM)


# ---------------------------------------------------------------- full layer


def _plain_attention(q, k, v, batch, tokens, kv_heads, q_heads):
    group = q_heads // kv_heads
    qg = q.reshape(batch, tokens, kv_heads, group, DIM).transpose(0, 2, 3, 1, 4)
    keys = k.transpose(0, 2, 1, 3)
    values = v.transpose(0, 2, 1, 3)
    scores = jnp.einsum("bkgtd,bksd->bkgts", qg, keys, preferred_element_type=F32)
    scores = (scores.astype(BF16) * DIM ** -0.5).astype(BF16)
    causal = jnp.arange(tokens)[None, :] <= jnp.arange(tokens)[:, None]
    p = jax.nn.softmax(jnp.where(causal, scores, -jnp.inf).astype(F32), axis=-1)
    p = p.astype(BF16)
    out = jnp.einsum("bkgts,bksd->bkgtd", p, values, preferred_element_type=F32).astype(BF16)
    return out.transpose(0, 3, 1, 2, 4).reshape(batch, tokens, q_heads * DIM)


def _layer(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    kv_heads = wk.shape[1] // DIM
    q_heads = wq.shape[1] // DIM
    positions = jnp.broadcast_to(jnp.arange(tokens), (batch, tokens))
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, tokens, q_heads, DIM), positions)
    k = rope(mm(a, wk).reshape(batch, tokens, kv_heads, DIM), positions)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, DIM)

    bq = 512 if tokens >= 1024 else 256
    if batch == 1 and tokens % bq == 0:
        attn = _flash_attention(q, k, v, bq, bq).reshape(batch, tokens, q_heads * DIM)
    else:
        attn = _plain_attention(q, k, v, batch, tokens, kv_heads, q_heads)

    h = x + mm(attn, wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v


def run(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    return _layer(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down)
