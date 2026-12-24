"""Hybrid GDN + attention decode stack.

Weight matmuls stay in XLA (memory-bound GEMVs).  Two Pallas kernels replace the state/cache heavy parts:
  * GDN recurrence: reads each layer's recurrent state once and writes it once, directly into the
    stacked [gdn_layers, ...] output buffer (chained input_output_aliases, no stack copy).
  * Attention: flash-decode over the KV cache that only touches blocks below seq_lens[b] (no concat
    copy of the cache), with the new token's K/V folded in as the initial softmax state.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
ROPE_THETA = 10000000.0
ROPE_DIM = 64
ATTENTION_EVERY = 4
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST


def _interpret():
    return pltpu.InterpretParams() if jax.default_backend() != "tpu" else None


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def l2_norm(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)


def rope(x, positions):
    half = ROPE_DIM // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / ROPE_DIM)
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2, rest = x[..., :half], x[..., half:ROPE_DIM], x[..., ROPE_DIM:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], axis=-1)


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32)


# ----------------------------------------------------------------------------- GDN recurrence kernel

def _gdn_kernel(q_ref, k_ref, v_ref, beta_ref, dec_ref, s_ref, *rest, hb, aliased):
    if aliased:
        _, o_ref, sout_ref = rest
    else:
        o_ref, sout_ref = rest
    q = q_ref[0]                      # [hb, K]
    k = k_ref[0]
    qT = q.T                          # [K, hb]
    kT = k.T
    qk = jnp.sum(q * k, axis=-1, keepdims=True)   # [hb, 1]
    for h in range(hb):
        s = s_ref[0, 0, h]            # [K, V]
        kc = kT[:, h:h + 1]
        qc = qT[:, h:h + 1]
        ks = jnp.sum(kc * s, axis=0, keepdims=True)   # [1, V]
        qs = jnp.sum(qc * s, axis=0, keepdims=True)
        g = dec_ref[0, h:h + 1, :]    # [1, 1]
        b = beta_ref[0, h:h + 1, :]
        vn = b * (v_ref[0, h:h + 1, :] - g * ks)
        o_ref[0, h:h + 1, :] = g * qs + qk[h:h + 1, :] * vn
        sout_ref[0, 0, h] = g * s + kc * vn


def gdn_recurrence(q, k, v, beta, decay, rec_state, ig, prev):
    """q, k: [B, H, K]; v: [B, H, V]; beta, decay: [B, H, 1]; rec_state: [L, B, H, K, V] (read layer ig).
    prev: None or the [L, B, H, K, V] output buffer of earlier layers (aliased, written at layer ig)."""
    n_layers, batch, nv, dk, dv = rec_state.shape
    hb = 8 if nv % 8 == 0 else nv
    grid = (batch, nv // hb)
    vec = lambda d: pl.BlockSpec((1, hb, d), lambda b, j: (b, j, 0))
    sspec = pl.BlockSpec((1, 1, hb, dk, dv), lambda b, j: (ig, b, j, 0, 0))
    in_specs = [vec(dk), vec(dk), vec(dv), vec(1), vec(1), sspec]
    args = [q, k, v, beta, decay, rec_state]
    aliases = {}
    if prev is not None:
        in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
        args.append(prev)
        aliases = {6: 1}
    return pl.pallas_call(
        functools.partial(_gdn_kernel, hb=hb, aliased=prev is not None),
        grid=grid,
        in_specs=in_specs,
        out_specs=[vec(dv), sspec],
        out_shape=[jax.ShapeDtypeStruct((batch, nv, dv), F32),
                   jax.ShapeDtypeStruct(rec_state.shape, F32)],
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
        interpret=_interpret(),
    )(*args)


# ----------------------------------------------------------------------------- attention kernel

def _attn_kernel(lens_ref, q_ref, gate_ref, kn_ref, vn_ref, kc_ref, vc_ref, o_ref, m_sc, l_sc, acc_sc,
                 *, tc, kvh, group, d, nblk):
    b = pl.program_id(0)
    j = pl.program_id(1)
    n = lens_ref[b]
    qh = kvh * group
    scale = d ** -0.5
    rowgrp = jax.lax.broadcasted_iota(jnp.int32, (qh, 1), 0) // group

    def by_group(fn):
        out = fn(0)
        for g in range(1, kvh):
            out = jnp.where(rowgrp == g, fn(g), out)
        return jnp.broadcast_to(out, (qh,) + out.shape[1:])

    @pl.when(j == 0)
    def _init():
        qf = q_ref[0].astype(F32)                                         # [qh, d]
        kn = by_group(lambda g: kn_ref[0, :, g * d:(g + 1) * d].astype(F32))   # [qh, d]
        vn = by_group(lambda g: vn_ref[0, :, g * d:(g + 1) * d].astype(F32))
        m_sc[...] = jnp.sum(qf * kn, axis=-1, keepdims=True) * scale
        l_sc[...] = jnp.ones_like(l_sc)
        acc_sc[...] = vn

    @pl.when(j * tc < n)
    def _block():
        q = q_ref[0]                                                       # [qh, d] bf16
        dn = (((1,), (1,)), ((), ()))
        s = by_group(lambda g: jax.lax.dot_general(
            q, kc_ref[0, 0, :, g * d:(g + 1) * d], dn, preferred_element_type=F32)) * scale   # [qh, tc]
        pos = j * tc + jax.lax.broadcasted_iota(jnp.int32, (qh, tc), 1)
        s = jnp.where(pos < n, s, -1e30)
        m_old = m_sc[...]
        m_new = jnp.maximum(m_old, jnp.max(s, axis=-1, keepdims=True))
        alpha = jnp.exp(m_old - m_new)
        p = jnp.exp(s - m_new)
        l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=-1, keepdims=True)
        pb = p.astype(BF16)
        pv = by_group(lambda g: jnp.dot(pb, vc_ref[0, 0, :, g * d:(g + 1) * d], preferred_element_type=F32))
        acc_sc[...] = alpha * acc_sc[...] + pv
        m_sc[...] = m_new

    @pl.when(j == nblk - 1)
    def _fin():
        o_ref[0] = acc_sc[...] / l_sc[...] * jax.nn.sigmoid(gate_ref[0])


def attention(q, gate, kn, vn, k_cache, v_cache, ia, seq_lens):
    """q: [B, QH, D] bf16; gate [B, QH, D] f32; kn, vn: [B, 1, KVH*D] bf16;
    caches: [La, B, cap, KVH*D] bf16.  Returns sigmoid(gate) * attention, [B, QH, D] f32."""
    batch, qh, d = q.shape
    _, _, cap, kvd = k_cache.shape
    kvh = kvd // d
    tc = cap
    for cand in (512, 256, 128, 64, 32, 16):
        if cap % cand == 0:
            tc = cand
            break
    nblk = cap // tc

    def cache_map(b, j, lens):
        last = jnp.maximum((lens[b] + tc - 1) // tc - 1, 0)
        return (ia, b, jnp.minimum(j, last), 0)

    qspec = pl.BlockSpec((1, qh, d), lambda b, j, lens: (b, 0, 0))
    nspec = pl.BlockSpec((1, 1, kvd), lambda b, j, lens: (b, 0, 0))
    cspec = pl.BlockSpec((1, 1, tc, kvd), cache_map)
    return pl.pallas_call(
        functools.partial(_attn_kernel, tc=tc, kvh=kvh, group=qh // kvh, d=d, nblk=nblk),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, nblk),
            in_specs=[qspec, qspec, nspec, nspec, cspec, cspec],
            out_specs=qspec,
            scratch_shapes=[pltpu.VMEM((qh, 1), F32), pltpu.VMEM((qh, 1), F32), pltpu.VMEM((qh, d), F32)],
        ),
        out_shape=jax.ShapeDtypeStruct((batch, qh, d), F32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        interpret=_interpret(),
    )(seq_lens, q, gate, kn, vn, k_cache, v_cache)


# ----------------------------------------------------------------------------- stack

def run(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
        w_gate, w_up, w_down):
    layers = attn_norm.shape[0]
    n_attn, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // (2 * head_dim)
    nv, dk, dv = rec_state.shape[2:]
    nkq = (w_qkv.shape[2] - nv * dv) // (2 * dk)
    seq_lens = seq_lens.astype(jnp.int32)
    kc = k_cache.reshape(n_attn, batch, capacity, kv_heads * head_dim)
    vc = v_cache.reshape(n_attn, batch, capacity, kv_heads * head_dim)

    h = x.astype(F32)
    new_k, new_v, new_conv = [], [], []
    rec_buf = None
    ia = ig = 0
    for i in range(layers):
        a = rms_norm(h, attn_norm[i])
        if i % ATTENTION_EVERY == ATTENTION_EVERY - 1:
            qg = mm(a, wq[ia]).reshape(batch, q_heads, 2 * head_dim)
            q = rope(rms_norm(qg[..., :head_dim], q_norm[ia]), seq_lens).astype(BF16)
            gate = qg[..., head_dim:]
            k = mm(a, wk[ia]).reshape(batch, kv_heads, head_dim)
            k = rope(rms_norm(k, k_norm[ia]), seq_lens).astype(BF16)
            v = mm(a, wv[ia]).reshape(batch, kv_heads, head_dim).astype(BF16)
            new_k.append(k)
            new_v.append(v)
            attn = attention(q, gate, k.reshape(batch, 1, -1), v.reshape(batch, 1, -1), kc, vc, ia, seq_lens)
            h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[ia])
            ia += 1
        else:
            qkv = mm(a, w_qkv[ig])
            cw = conv_w[ig].astype(F32)
            cs = conv_state[ig]
            act = jax.nn.silu(cs[:, 0] * cw[:, 0] + cs[:, 1] * cw[:, 1] + cs[:, 2] * cw[:, 2] + qkv * cw[:, 3])
            new_conv.append(jnp.concatenate([cs[:, 1:], qkv[:, None]], axis=1))
            q = jnp.repeat(act[:, :nkq * dk].reshape(batch, nkq, dk), nv // nkq, axis=1)
            kk = jnp.repeat(act[:, nkq * dk:2 * nkq * dk].reshape(batch, nkq, dk), nv // nkq, axis=1)
            vv = act[:, 2 * nkq * dk:].reshape(batch, nv, dv)
            q = l2_norm(q) * dk ** -0.5
            kk = l2_norm(kk)
            beta = jax.nn.sigmoid(mm(a, w_b[ig]))
            decay = jnp.exp(-jnp.exp(a_log[ig]) * jax.nn.softplus(mm(a, w_a[ig]) + dt_bias[ig]))
            out, rec_buf = gdn_recurrence(q, kk, vv, beta[..., None], decay[..., None], rec_state, ig, rec_buf)
            o = rms_norm(out, o_norm[ig]) * jax.nn.silu(mm(a, w_z[ig]).reshape(batch, nv, dv))
            h = h + mm(o.reshape(batch, nv * dv), w_out[ig])
            ig += 1
        f = rms_norm(h, ffn_norm[i])
        h = h + mm(jax.nn.silu(mm(f, w_gate[i])) * mm(f, w_up[i]), w_down[i])
    return (rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v),
            jnp.stack(new_conv), rec_buf)
