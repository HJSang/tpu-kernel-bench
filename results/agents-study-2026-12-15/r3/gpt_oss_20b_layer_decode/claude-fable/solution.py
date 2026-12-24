"""gpt-oss full-attention decode layer: Pallas sink-attention over the KV cache, XLA for the rest.

The cache attention is one Pallas kernel that reads every K/V cache byte at most once (no
concatenate/transposed copy), computes scores/probabilities only for position chunks that are
visible (seq_lens-driven `pl.when`), and reproduces the reference rounding points (bf16 scores,
bf16 shifted logits, bf16 probabilities, f32 accumulation).  Projections, router and the experts
keep the baseline's XLA formulation, which already streams the expert weights at HBM bandwidth.
"""
import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
F32 = jnp.float32
BF16 = jnp.bfloat16
NEG = -1e30
EXT_W = 128  # lane-padded width of the per-head "extra logits" (new token, sink)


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


def _round_bf16(x):
    return x.astype(BF16).astype(F32)


def _attn_kernel(n_ref, q_ref, ext_ref, k_ref, v_ref, acc_ref, pe_ref, s_ref, m_ref, l_ref,
                 *, heads, ch, nch, nv):
    """One request per grid row.  Step 0: scores + softmax statistics from the whole K block;
    every step: probabilities @ V for the V block of that step, accumulated in the output block."""
    b = pl.program_id(0)
    j = pl.program_id(1)
    n = n_ref[b]
    cpv = nch // nv

    @pl.when(j == 0)
    def _scores():
        ext = ext_ref[0]                                    # [heads, EXT_W] f32: new-token and sink logits
        m_ref[...] = jnp.max(ext, axis=1, keepdims=True)
        q = q_ref[0]                                        # [heads, kv*d] bf16, block-diagonal queries
        for i in range(nch):
            @pl.when(i * ch < n)
            def _chunk(i=i):
                kc = k_ref[0, i * ch:(i + 1) * ch, :]       # [ch, kv*d] bf16
                s = jax.lax.dot_general(q, kc, (((1,), (1,)), ((), ())), preferred_element_type=F32)   # q @ kc.T -> [heads, ch]
                s = _round_bf16(s) * 0.125
                pos = jax.lax.broadcasted_iota(jnp.int32, (heads, ch), 1) + i * ch
                s = jnp.where(pos < n, s, NEG)
                s_ref[i] = s
                m_ref[...] = jnp.maximum(m_ref[...], jnp.max(s, axis=1, keepdims=True))

        m = m_ref[...]
        e_ext = jnp.exp(_round_bf16(ext - m))
        l_ref[...] = jnp.sum(e_ext, axis=1, keepdims=True)
        for i in range(nch):
            @pl.when(i * ch < n)
            def _expo(i=i):
                e = jnp.exp(_round_bf16(s_ref[i] - m))
                s_ref[i] = e
                l_ref[...] += jnp.sum(e, axis=1, keepdims=True)

        r = 1.0 / l_ref[...]
        l_ref[...] = r
        pe_ref[0] = _round_bf16(e_ext * r)
        acc_ref[0] = jnp.zeros(acc_ref.shape[1:], F32)

    r = l_ref[...]
    for jj in range(nv):
        @pl.when(j == jj)
        def _values(jj=jj):
            for ci in range(cpv):
                gi = jj * cpv + ci

                @pl.when(gi * ch < n)
                def _chunk(gi=gi, ci=ci):
                    p = (s_ref[gi] * r).astype(BF16)        # [heads, ch] bf16 probabilities
                    vc = v_ref[0, ci * ch:(ci + 1) * ch, :]  # [ch, kv*d] bf16
                    acc_ref[0] += jnp.dot(p, vc, preferred_element_type=F32)


def _cache_attention(seq_lens, qbd, ext, k_cache, v_cache):
    """qbd [B, H, KD] bf16, ext [B, H, EXT_W] f32, caches [B, C, KD] bf16 ->
    acc [B, H, KD] f32 (sum over cached positions of bf16(p) * v), pe [B, H, EXT_W] f32 (bf16(p) of ext)."""
    batch, cap, kd = k_cache.shape
    heads = qbd.shape[1]
    nch = 8 if (cap % 8 == 0 and (cap // 8) % 128 == 0) else 1
    ch = cap // nch
    nv = 1
    if nch == 8 and cap > 4096:
        nv = 2 if cap <= 8192 else (4 if cap <= 16384 else 8)
    vrows = cap // nv
    kernel = functools.partial(_attn_kernel, heads=heads, ch=ch, nch=nch, nv=nv)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch, nv),
        in_specs=[
            pl.BlockSpec((1, heads, kd), lambda b, j, n: (b, 0, 0)),
            pl.BlockSpec((1, heads, EXT_W), lambda b, j, n: (b, 0, 0)),
            pl.BlockSpec((1, cap, kd), lambda b, j, n: (b, 0, 0)),
            pl.BlockSpec((1, vrows, kd), lambda b, j, n: (b, j, 0)),
        ],
        out_specs=[
            pl.BlockSpec((1, heads, kd), lambda b, j, n: (b, 0, 0)),
            pl.BlockSpec((1, heads, EXT_W), lambda b, j, n: (b, 0, 0)),
        ],
        scratch_shapes=[
            pltpu.VMEM((nch, heads, ch), F32),
            pltpu.VMEM((heads, 1), F32),
            pltpu.VMEM((heads, 1), F32),
        ],
    )
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=[jax.ShapeDtypeStruct((batch, heads, kd), F32),
                   jax.ShapeDtypeStruct((batch, heads, EXT_W), F32)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
        **extra,
    )(seq_lens.astype(jnp.int32), qbd, ext, k_cache, v_cache)


def run(x, seq_lens, k_cache, v_cache, input_norm, post_attention_norm,
        wq, bq, wk, bk, wv, bv, sinks, wo, bo, router_weight, router_bias,
        w_gate_up, b_gate_up, w_down, b_down):
    batch, hidden = x.shape
    cap = k_cache.shape[1]
    kv_heads, head_dim = k_cache.shape[-2:]
    q_heads = wq.shape[1] // head_dim
    group = q_heads // kv_heads
    kd = kv_heads * head_dim
    a = rms(x, input_norm)
    q = (mm(a, wq) + bq).reshape(batch, q_heads, head_dim)
    k = (mm(a, wk) + bk).reshape(batch, kv_heads, head_dim)
    v = (mm(a, wv) + bv).reshape(batch, kv_heads, head_dim)
    q, k = rope(q, seq_lens), rope(k, seq_lens)

    # Block-diagonal queries: head (kv, g) only sees columns of its own KV head.
    q4 = q.reshape(batch, kv_heads, group, head_dim)
    eye = jnp.eye(kv_heads, dtype=bool)[None, :, None, :, None]
    qbd = jnp.where(eye, q4[:, :, :, None, :], jnp.zeros((), BF16)).reshape(batch, q_heads, kd)
    # Extra logits per head: the new token (always visible) and the sink.
    s_new = jnp.einsum("bkgd,bkd->bkg", q4, k, preferred_element_type=F32)
    s_new = (s_new.astype(BF16).astype(F32) * 0.125).reshape(batch, q_heads)
    sink = jnp.broadcast_to(sinks.astype(F32)[None, :], (batch, q_heads))
    ext = jnp.concatenate([s_new[:, :, None], sink[:, :, None],
                           jnp.full((batch, q_heads, EXT_W - 2), NEG, F32)], axis=-1)

    acc, pe = _cache_attention(seq_lens, qbd, ext,
                               k_cache.reshape(batch, cap, kd), v_cache.reshape(batch, cap, kd))
    acc5 = acc.reshape(batch, kv_heads, group, kv_heads, head_dim)
    own = jnp.stack([acc5[:, i, :, i, :] for i in range(kv_heads)], axis=1)   # [B, kv, g, d]
    p_new = pe[:, :, 0].reshape(batch, kv_heads, group, 1)
    attn = (own + p_new * v.astype(F32)[:, :, None, :]).astype(BF16)

    projected = mm(attn.reshape(batch, q_heads * head_dim), wo) + bo
    residual = x + projected
    z = rms(residual, post_attention_norm)

    logits = mm(z, router_weight) + router_bias
    selected, indices = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(selected.astype(F32), axis=-1).astype(BF16)
    moe = jnp.zeros_like(z)
    for expert in range(w_gate_up.shape[0]):
        route = jnp.sum(jnp.where(indices == expert, weights, 0.0), axis=1)
        gate_up = mm(z, w_gate_up[expert]) + b_gate_up[expert]
        gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
        gate = jnp.minimum(gate, 7.0)
        up = jnp.clip(up, -7.0, 7.0)
        gated = (up + 1.0) * gate * jax.nn.sigmoid(gate * 1.702)
        out = mm(gated, w_down[expert]) + b_down[expert]
        moe = moe + (out * route[:, None]).astype(BF16)
    return residual + moe, k, v
