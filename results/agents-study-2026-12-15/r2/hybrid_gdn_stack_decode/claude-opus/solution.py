"""Hybrid GDN + attention decode stack: XLA matmuls, Pallas fused GDN state update, cache-copy-free attention."""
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


def _interp():
    if jax.default_backend() != "tpu":
        return dict(interpret=pltpu.InterpretParams())
    return {}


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


# ---------------------------------------------------------------- GDN state update (Pallas)
def _gdn_kernel(cols_ref, rows_ref, s_ref, *rest, hb):
    o_ref, ns_ref = rest[-2], rest[-1]
    cols = cols_ref[0, 0]                       # [K, 2*hb]: q columns then k columns
    for j in range(hb):
        S = s_ref[0, 0, j]                      # [K, V]
        qc = cols[:, j:j + 1]
        kc = cols[:, hb + j:hb + j + 1]
        v = rows_ref[0, 0, j:j + 1, :]          # [1, V]
        beta = rows_ref[0, 1, j:j + 1, :]
        g = rows_ref[0, 2, j:j + 1, :]
        ks = jnp.sum(S * kc, axis=0, keepdims=True)
        qs = jnp.sum(S * qc, axis=0, keepdims=True)
        qk = jnp.sum(qc * kc, axis=0, keepdims=True)   # [1, 1]
        vn = beta * (v - g * ks)
        o_ref[0, j:j + 1, :] = g * qs + qk * vn
        ns_ref[0, 0, j] = g * S + kc * vn


def gdn_state_update(q, k, v, beta, decay, rec_state, ig, rec_out):
    """q, k [B,NV,K]; v [B,NV,V]; beta, decay [B,NV]. Writes layer ig of rec_out; returns o [B,NV,V]."""
    G, B, NV, K, V = rec_state.shape
    hb = 8 if (B < 4 and NV % 8 == 0 and NV > 8) else NV
    nblk = NV // hb
    cols = jnp.concatenate([q.reshape(B, nblk, hb, K), k.reshape(B, nblk, hb, K)], axis=2)
    cols = jnp.swapaxes(cols, 2, 3)                                             # [B, nblk, K, 2hb]
    rows = jnp.stack([v, jnp.broadcast_to(beta[..., None], v.shape),
                      jnp.broadcast_to(decay[..., None], v.shape)], axis=1)    # [B, 3, NV, V]
    in_specs = [
        pl.BlockSpec((1, 1, K, 2 * hb), lambda b, h: (b, h, 0, 0)),
        pl.BlockSpec((1, 3, hb, V), lambda b, h: (b, 0, h, 0)),
        pl.BlockSpec((1, 1, hb, K, V), lambda b, h: (ig, b, h, 0, 0)),
    ]
    args = [cols, rows, rec_state]
    aliases = {}
    if rec_out is not None:
        in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
        args.append(rec_out)
        aliases = {3: 1}
    out_specs = [
        pl.BlockSpec((1, hb, V), lambda b, h: (b, h, 0)),
        pl.BlockSpec((1, 1, hb, K, V), lambda b, h: (ig, b, h, 0, 0)),
    ]
    out_shape = [jax.ShapeDtypeStruct((B, NV, V), F32),
                 jax.ShapeDtypeStruct((G, B, NV, K, V), F32)]
    o, new = pl.pallas_call(
        functools.partial(_gdn_kernel, hb=hb),
        grid=(B, nblk), in_specs=in_specs, out_specs=out_specs, out_shape=out_shape,
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel"),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **_interp(),
    )(*args)
    return o, new


def gdn_layer(a, conv_state, rec_state, ig, rec_out, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias,
              o_norm, w_out):
    batch = a.shape[0]
    nv, dk, dv = rec_state.shape[2:]
    nkq = (w_qkv.shape[1] - nv * dv) // (2 * dk)
    qkv = mm(a, w_qkv)
    window = jnp.concatenate([conv_state, qkv[:, None]], axis=1)                  # [B, 4, C]
    act = jax.nn.silu(jnp.einsum("btc,ct->bc", window, conv_w.astype(F32), precision=HIGHEST))
    q = act[:, :nkq * dk].reshape(batch, nkq, dk)
    k = act[:, nkq * dk:2 * nkq * dk].reshape(batch, nkq, dk)
    v = act[:, 2 * nkq * dk:].reshape(batch, nv, dv)
    q = l2_norm(q) * dk ** -0.5
    k = l2_norm(k)
    q = jnp.repeat(q, nv // nkq, axis=1)
    k = jnp.repeat(k, nv // nkq, axis=1)
    beta = jax.nn.sigmoid(mm(a, w_b))
    decay = jnp.exp(-jnp.exp(a_log) * jax.nn.softplus(mm(a, w_a) + dt_bias))
    out, rec_out = gdn_state_update(q, k, v, beta, decay, rec_state, ig, rec_out)
    o = rms_norm(out, o_norm) * jax.nn.silu(mm(a, w_z).reshape(batch, nv, dv))
    return mm(o.reshape(batch, nv * dv), w_out), window[:, 1:], rec_out


# ---------------------------------------------------------------- attention (no cache copy)
def attn_layer(a, seq_lens, k_cache, v_cache, ia, q_norm, k_norm, wq, wk, wv, wo):
    _, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[1] // (2 * head_dim)
    group = q_heads // kv_heads
    qg = mm(a, wq).reshape(batch, q_heads, 2 * head_dim)
    q = rope(rms_norm(qg[..., :head_dim], q_norm), seq_lens)
    gate = qg[..., head_dim:]
    k = mm(a, wk).reshape(batch, kv_heads, head_dim)
    k = rope(rms_norm(k, k_norm), seq_lens).astype(BF16)
    v = mm(a, wv).reshape(batch, kv_heads, head_dim).astype(BF16)
    qb = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
    scale = head_dim ** -0.5
    sc = jnp.einsum("bkgd,bckd->bkgc", qb, k_cache[ia], preferred_element_type=F32) * scale
    visible = (jnp.arange(capacity)[None, :] < seq_lens[:, None])[:, None, None, :]
    sc = jnp.where(visible, sc, -jnp.inf)
    ss = jnp.einsum("bkgd,bkd->bkg", qb, k, preferred_element_type=F32)[..., None] * scale
    m = jnp.maximum(jnp.max(sc, axis=-1, keepdims=True), ss)
    pc = jnp.exp(sc - m)
    ps = jnp.exp(ss - m)
    inv = 1.0 / (jnp.sum(pc, axis=-1, keepdims=True) + ps)
    attn = jnp.einsum("bkgc,bckd->bkgd", (pc * inv).astype(BF16), v_cache[ia],
                      preferred_element_type=F32)
    attn = attn + (ps * inv).astype(BF16).astype(F32) * v[:, :, None, :].astype(F32)
    attn = attn.reshape(batch, q_heads, head_dim) * jax.nn.sigmoid(gate)
    return mm(attn.reshape(batch, q_heads * head_dim), wo), k, v


def run(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
        w_gate, w_up, w_down):
    layers = attn_norm.shape[0]
    h = x.astype(F32)
    new_k, new_v, new_conv = [], [], []
    rec_out = None
    ia = ig = 0
    for i in range(layers):
        a = rms_norm(h, attn_norm[i])
        if i % ATTENTION_EVERY == ATTENTION_EVERY - 1:
            out, k, v = attn_layer(a, seq_lens, k_cache, v_cache, ia, q_norm[ia], k_norm[ia],
                                   wq[ia], wk[ia], wv[ia], wo[ia])
            new_k.append(k)
            new_v.append(v)
            h = h + out
            ia += 1
        else:
            out, conv, rec_out = gdn_layer(a, conv_state[ig], rec_state, ig, rec_out, w_qkv[ig],
                                           w_z[ig], w_b[ig], w_a[ig], conv_w[ig], a_log[ig],
                                           dt_bias[ig], o_norm[ig], w_out[ig])
            new_conv.append(conv)
            h = h + out
            ig += 1
        f = rms_norm(h, ffn_norm[i])
        h = h + mm(jax.nn.silu(mm(f, w_gate[i])) * mm(f, w_up[i]), w_down[i])
    return (rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v),
            jnp.stack(new_conv), rec_out)
