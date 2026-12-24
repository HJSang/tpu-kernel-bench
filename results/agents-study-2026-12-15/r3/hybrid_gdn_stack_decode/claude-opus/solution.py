"""Hybrid GDN + attention decode stack: XLA projections plus Pallas kernels for the
fused SwiGLU MLP (weight streaming), the GDN recurrence (state read/written once, written
in place into the stacked output) and length-aware decode attention."""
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
        return {"interpret": pltpu.InterpretParams()}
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


# ----------------------------------------------------------------------------------------------
# Fused MLP: h + (silu(f @ wg) * (f @ wu)) @ wd, f = rmsnorm(h) * norm. Weights streamed in
# tiles of the intermediate dim; the layer index is baked into the index maps (no XLA slices).
# ----------------------------------------------------------------------------------------------
def _mlp_kernel(h_ref, nw_ref, wg_ref, wu_ref, wd_ref, o_ref, f_sc, acc_sc):
    j = pl.program_id(0)

    @pl.when(j == 0)
    def _():
        h = h_ref[...]
        f = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + EPS) * nw_ref[0]
        f_sc[...] = f.astype(BF16)
        acc_sc[...] = jnp.zeros_like(acc_sc)

    f = f_sc[...]
    g = jnp.dot(f, wg_ref[...], preferred_element_type=F32)
    u = jnp.dot(f, wu_ref[...], preferred_element_type=F32)
    act = (g * jax.nn.sigmoid(g) * u).astype(BF16)
    acc_sc[...] += jnp.dot(act, wd_ref[...], preferred_element_type=F32)

    @pl.when(j == pl.num_programs(0) - 1)
    def _():
        o_ref[...] = h_ref[...] + acc_sc[...]


def fused_mlp(h, ffn_norm, w_gate, w_up, w_down, layer):
    batch, hidden = h.shape
    inter = w_gate.shape[2]
    tn = 512 if inter % 512 == 0 else inter
    nsteps = inter // tn
    return pl.pallas_call(
        _mlp_kernel,
        grid=(nsteps,),
        in_specs=[
            pl.BlockSpec((batch, hidden), lambda j: (0, 0)),
            pl.BlockSpec((1, 1, hidden), lambda j: (layer, 0, 0)),
            pl.BlockSpec((None, hidden, tn), lambda j: (layer, 0, j)),
            pl.BlockSpec((None, hidden, tn), lambda j: (layer, 0, j)),
            pl.BlockSpec((None, tn, hidden), lambda j: (layer, j, 0)),
        ],
        out_specs=pl.BlockSpec((batch, hidden), lambda j: (0, 0)),
        out_shape=jax.ShapeDtypeStruct((batch, hidden), F32),
        scratch_shapes=[pltpu.VMEM((batch, hidden), BF16), pltpu.VMEM((batch, hidden), F32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **_interp(),
    )(h, ffn_norm.reshape(ffn_norm.shape[0], 1, hidden), w_gate, w_up, w_down)


# ----------------------------------------------------------------------------------------------
# Fused rmsnorm + several projections of the same activation. "tiled" weights are streamed in N
# tiles; "small" weights (e.g. [H, 16]) are fetched once and applied on the first step.
# ----------------------------------------------------------------------------------------------
def _proj_kernel(*refs, nt, ns):
    h_ref, nw_ref = refs[0], refs[1]
    w_refs = refs[2:2 + nt + ns]
    o_refs = refs[2 + nt + ns:2 + 2 * (nt + ns)]
    a_sc = refs[-1]
    j = pl.program_id(0)

    @pl.when(j == 0)
    def _():
        h = h_ref[...]
        a = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + EPS) * nw_ref[0]
        a_sc[...] = a.astype(BF16)
        for t in range(nt, nt + ns):
            o_refs[t][...] = jnp.dot(a_sc[...], w_refs[t][...], preferred_element_type=F32)

    a = a_sc[...]
    for t in range(nt):
        o_refs[t][...] = jnp.dot(a, w_refs[t][...], preferred_element_type=F32)


def fused_proj(h, norm, layer_norm, tiled, small):
    """tiled/small: lists of (stacked weight [L, H, N], layer index)."""
    batch, hidden = h.shape
    nsteps = 1
    for cand in (8, 4, 2):
        if all(w.shape[2] % (cand * 128) == 0 for w, _ in tiled):
            nsteps = cand
            break
    in_specs = [pl.BlockSpec((batch, hidden), lambda j: (0, 0)),
                pl.BlockSpec((1, 1, hidden), lambda j: (layer_norm, 0, 0))]
    out_specs, out_shape = [], []
    for w, l in tiled:
        tn = w.shape[2] // nsteps
        in_specs.append(pl.BlockSpec((None, hidden, tn), lambda j, l=l: (l, 0, j)))
        out_specs.append(pl.BlockSpec((batch, tn), lambda j: (0, j)))
        out_shape.append(jax.ShapeDtypeStruct((batch, w.shape[2]), F32))
    for w, l in small:
        n = w.shape[2]
        in_specs.append(pl.BlockSpec((None, hidden, n), lambda j, l=l: (l, 0, 0)))
        out_specs.append(pl.BlockSpec((batch, n), lambda j: (0, 0)))
        out_shape.append(jax.ShapeDtypeStruct((batch, n), F32))
    kern = functools.partial(_proj_kernel, nt=len(tiled), ns=len(small))
    return pl.pallas_call(
        kern,
        grid=(nsteps,),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=[pltpu.VMEM((batch, hidden), BF16)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **_interp(),
    )(h, norm.reshape(norm.shape[0], 1, hidden), *[w for w, _ in tiled], *[w for w, _ in small])

# ----------------------------------------------------------------------------------------------
# GDN recurrence, float32 on the VPU. One grid step per request (all value heads).
# ----------------------------------------------------------------------------------------------
def _gdn_rec_kernel(scal_ref, qT_ref, kT_ref, v_ref, s_ref, *rest, nv, batch):
    if len(rest) == 3:
        _, so_ref, o_ref = rest
    else:
        so_ref, o_ref = rest
    b = pl.program_id(0)
    qT = qT_ref[0]                                    # [dk, nv]
    kT = kT_ref[0]
    for h in range(nv):
        g = scal_ref[(0 * batch + b) * nv + h]
        beta = scal_ref[(1 * batch + b) * nv + h]
        qk = scal_ref[(2 * batch + b) * nv + h]
        kc = kT[:, h:h + 1]                           # [dk, 1]
        qc = qT[:, h:h + 1]
        S = s_ref[0, h]                               # [dk, dv]
        ks = jnp.sum(kc * S, axis=0, keepdims=True)   # [1, dv]
        qs = jnp.sum(qc * S, axis=0, keepdims=True)
        vn = beta * (v_ref[0, h:h + 1, :] - g * ks)
        o_ref[0, h:h + 1, :] = g * qs + qk * vn
        so_ref[0, h] = g * S + kc * vn


def gdn_recurrence(scal, qT, kT, v, rec_state, out_buf, layer):
    n_gdn, batch, nv, dk, dv = rec_state.shape
    kern = functools.partial(_gdn_rec_kernel, nv=nv, batch=batch)
    in_specs = [
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec((1, dk, nv), lambda b: (b, 0, 0)),
        pl.BlockSpec((1, dk, nv), lambda b: (b, 0, 0)),
        pl.BlockSpec((1, nv, dv), lambda b: (b, 0, 0)),
        pl.BlockSpec((None, 1, nv, dk, dv), lambda b: (layer, b, 0, 0, 0)),
    ]
    args = [scal, qT, kT, v, rec_state]
    aliases = {}
    if out_buf is not None:
        in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
        args.append(out_buf)
        aliases = {5: 0}
    new_rec, o = pl.pallas_call(
        kern,
        grid=(batch,),
        in_specs=in_specs,
        out_specs=[
            pl.BlockSpec((None, 1, nv, dk, dv), lambda b: (layer, b, 0, 0, 0)),
            pl.BlockSpec((1, nv, dv), lambda b: (b, 0, 0)),
        ],
        out_shape=[jax.ShapeDtypeStruct(rec_state.shape, F32),
                   jax.ShapeDtypeStruct((batch, nv, dv), F32)],
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=32 * 1024 * 1024),
        **_interp(),
    )(*args)
    return new_rec, o


# ----------------------------------------------------------------------------------------------
# Decode attention over the cache (only blocks below seq_len are fetched) plus the new token.
# ----------------------------------------------------------------------------------------------
def _attn_kernel(sl_ref, q_ref, kn_ref, vn_ref, kc_ref, vc_ref, o_ref, m_sc, l_sc, acc_sc,
                 *, kvh, group, hd, tc, scale):
    b = pl.program_id(0)
    c = pl.program_id(1)
    sl = sl_ref[b]

    @pl.when(c == 0)
    def _():
        for h in range(kvh):
            q = q_ref[0, h * group:(h + 1) * group, :].astype(F32)          # [G, D]
            k = kn_ref[0, :, h * hd:(h + 1) * hd].astype(F32)              # [1, D]
            v = vn_ref[0, :, h * hd:(h + 1) * hd].astype(F32)
            s = jnp.sum(q * k, axis=-1, keepdims=True) * scale              # [G, 1]
            m_sc[h * group:(h + 1) * group, :] = jnp.broadcast_to(s, (group, 128))
            l_sc[h * group:(h + 1) * group, :] = jnp.ones((group, 128), F32)
            acc_sc[h * group:(h + 1) * group, :] = jnp.broadcast_to(v, (group, hd))

    @pl.when(c * tc < sl)
    def _():
        pos = c * tc + jax.lax.broadcasted_iota(jnp.int32, (group, tc), 1)
        valid = pos < sl
        for h in range(kvh):
            rows = slice(h * group, (h + 1) * group)
            q = q_ref[0, rows, :]                                           # [G, D] bf16
            k = kc_ref[0, :, h * hd:(h + 1) * hd]                           # [tc, D]
            v = vc_ref[0, :, h * hd:(h + 1) * hd]
            s = jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                                    preferred_element_type=F32) * scale     # [G, tc]
            s = jnp.where(valid, s, -jnp.inf)
            m_prev = m_sc[rows, :][:, :1]
            l_prev = l_sc[rows, :][:, :1]
            m_new = jnp.maximum(m_prev, jnp.max(s, axis=-1, keepdims=True))
            alpha = jnp.exp(m_prev - m_new)
            p = jnp.exp(s - m_new)
            l_new = alpha * l_prev + jnp.sum(p, axis=-1, keepdims=True)
            pv = jnp.dot(p.astype(BF16), v, preferred_element_type=F32)    # [G, D]
            acc_sc[rows, :] = alpha * acc_sc[rows, :] + pv
            m_sc[rows, :] = jnp.broadcast_to(m_new, (group, 128))
            l_sc[rows, :] = jnp.broadcast_to(l_new, (group, 128))

    @pl.when(c == pl.num_programs(1) - 1)
    def _():
        o_ref[0] = acc_sc[...] / l_sc[...][:, :1]


def decode_attention(q, k_new, v_new, k_cache, v_cache, seq_lens, layer):
    """q [B, QH, D] bf16; k_new/v_new [B, KVH, D] bf16; caches [L, B, C, KVH, D]."""
    n_attn, batch, cap, kvh, hd = k_cache.shape
    qh = q.shape[1]
    group = qh // kvh
    tc = min(cap, 512 if batch == 1 else 1024)
    if cap % tc:
        tc = cap
    nc = cap // tc
    kc = k_cache.reshape(n_attn, batch, cap, kvh * hd)
    vc = v_cache.reshape(n_attn, batch, cap, kvh * hd)
    kn = k_new.reshape(batch, 1, kvh * hd)
    vn = v_new.reshape(batch, 1, kvh * hd)

    def cache_map(b, c, sl):
        last = jnp.maximum((sl[b] + tc - 1) // tc - 1, 0)
        return (layer, b, jnp.minimum(c, last), 0)

    kern = functools.partial(_attn_kernel, kvh=kvh, group=group, hd=hd, tc=tc, scale=hd ** -0.5)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch, nc),
        in_specs=[
            pl.BlockSpec((1, qh, hd), lambda b, c, sl: (b, 0, 0)),
            pl.BlockSpec((1, 1, kvh * hd), lambda b, c, sl: (b, 0, 0)),
            pl.BlockSpec((1, 1, kvh * hd), lambda b, c, sl: (b, 0, 0)),
            pl.BlockSpec((None, 1, tc, kvh * hd), cache_map),
            pl.BlockSpec((None, 1, tc, kvh * hd), cache_map),
        ],
        out_specs=pl.BlockSpec((1, qh, hd), lambda b, c, sl: (b, 0, 0)),
        scratch_shapes=[pltpu.VMEM((qh, 128), F32), pltpu.VMEM((qh, 128), F32),
                        pltpu.VMEM((qh, hd), F32)],
    )
    return pl.pallas_call(
        kern,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((batch, qh, hd), F32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary"),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **_interp(),
    )(seq_lens.astype(jnp.int32), q, kn, vn, kc, vc)


# ----------------------------------------------------------------------------------------------
def run(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
        w_gate, w_up, w_down):
    layers = attn_norm.shape[0]
    _, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // (2 * head_dim)
    nv, dk, dv = rec_state.shape[2:]
    nkq = (w_qkv.shape[2] - nv * dv) // (2 * dk)
    h = x.astype(F32)
    new_k, new_v, new_conv = [], [], []
    rec_buf = None
    ia = ig = 0
    for i in range(layers):
        if i % ATTENTION_EVERY == ATTENTION_EVERY - 1:
            qg, k, v = fused_proj(h, attn_norm, i, [(wq, ia), (wk, ia), (wv, ia)], [])
            qg = qg.reshape(batch, q_heads, 2 * head_dim)
            q = rope(rms_norm(qg[..., :head_dim], q_norm[ia]), seq_lens)
            gate = qg[..., head_dim:]
            k = k.reshape(batch, kv_heads, head_dim)
            k = rope(rms_norm(k, k_norm[ia]), seq_lens).astype(BF16)
            v = v.reshape(batch, kv_heads, head_dim).astype(BF16)
            new_k.append(k)
            new_v.append(v)
            attn = decode_attention(q.astype(BF16), k, v, k_cache, v_cache, seq_lens, ia)
            attn = attn * jax.nn.sigmoid(gate)
            h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[ia])
            ia += 1
        else:
            qkv, zz, bb, aa = fused_proj(h, attn_norm, i, [(w_qkv, ig), (w_z, ig)],
                                         [(w_b, ig), (w_a, ig)])
            window = jnp.concatenate([conv_state[ig], qkv[:, None]], axis=1)       # [B, 4, C]
            act = jax.nn.silu(jnp.einsum("btc,ct->bc", window, conv_w[ig].astype(F32),
                                         precision=HIGHEST))
            new_conv.append(window[:, 1:])
            q = jnp.repeat(act[:, :nkq * dk].reshape(batch, nkq, dk), nv // nkq, axis=1)
            kk = jnp.repeat(act[:, nkq * dk:2 * nkq * dk].reshape(batch, nkq, dk), nv // nkq, axis=1)
            vv = act[:, 2 * nkq * dk:].reshape(batch, nv, dv)
            q = l2_norm(q) * dk ** -0.5
            kk = l2_norm(kk)
            beta = jax.nn.sigmoid(bb)
            decay = jnp.exp(-jnp.exp(a_log[ig]) * jax.nn.softplus(aa + dt_bias[ig]))
            qk = jnp.sum(q * kk, -1)
            scal = jnp.stack([decay, beta, qk]).reshape(-1)
            rec_buf, out = gdn_recurrence(scal, q.transpose(0, 2, 1), kk.transpose(0, 2, 1), vv,
                                          rec_state, rec_buf, ig)
            o = rms_norm(out, o_norm[ig]) * jax.nn.silu(zz.reshape(batch, nv, dv))
            h = h + mm(o.reshape(batch, nv * dv), w_out[ig])
            ig += 1
        h = fused_mlp(h, ffn_norm, w_gate, w_up, w_down, i)
    return (rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v),
            jnp.stack(new_conv), rec_buf)
