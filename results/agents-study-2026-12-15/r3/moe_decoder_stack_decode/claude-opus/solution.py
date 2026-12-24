"""MoE decoder stack decode.

Attention / projections: XLA, but every f32-activation x bf16-weight matmul is done as ONE bf16 MXU pass
over a [hi; lo] bf16 split of the activation (stacked as extra rows), so weights are read once in bf16
(~2^-17 relative error, far below the 2e-4 routing tie margin).
MoE FFN: a Pallas kernel per layer whose grid walks the *unique* experts picked by the batch
(scalar-prefetched ids), streaming only those experts' gate/up/down slabs from HBM (double buffered by
the Pallas pipeline) and applying them to all tokens with a dense per-token combine weight.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
ROPE_THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1])
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def split2(a):
    hi = a.astype(BF16)
    lo = (a - hi.astype(F32)).astype(BF16)
    return hi, lo


def _moe_kernel(ids_ref, nu_ref, fs_ref, c_ref, h_ref, wg_ref, wu_ref, wd_ref, o_ref, *, bp):
    s = pl.program_id(0)

    @pl.when(s == 0)
    def _():
        o_ref[...] = h_ref[...]

    @pl.when(s < nu_ref[0])
    def _():
        fs = fs_ref[...]                                           # (2bp, H) bf16 [hi; lo]
        g2 = jnp.dot(fs, wg_ref[0], preferred_element_type=F32)    # (2bp, I)
        u2 = jnp.dot(fs, wu_ref[0], preferred_element_type=F32)
        g = g2[:bp] + g2[bp:]
        u = u2[:bp] + u2[bp:]
        act = g * jax.nn.sigmoid(g) * u                             # (bp, I) f32
        hi = act.astype(BF16)
        lo = (act - hi.astype(F32)).astype(BF16)
        a2 = jnp.concatenate([hi.astype(F32), lo.astype(F32)], axis=0).astype(BF16)
        y2 = jnp.dot(a2, wd_ref[0], preferred_element_type=F32)    # (2bp, H)
        y = y2[:bp] + y2[bp:]
        o_ref[...] += c_ref[0] * y


def moe_ffn(h, f, probs, k_top, layer, w_gate, w_up, w_down):
    """Returns h + sum_i weight_i * expert_i(f) for each token."""
    batch, hidden = h.shape
    _, experts, _, inter = w_gate.shape
    weights, ids = jax.lax.top_k(probs, k_top)                     # equal values: lower index first
    weights = weights / weights.sum(axis=-1, keepdims=True)
    onehot = (ids[:, :, None] == jnp.arange(experts)[None, None, :])
    comb = jnp.sum(jnp.where(onehot, weights[:, :, None], 0.0), axis=1)   # (B, E)
    used = jnp.any(onehot, axis=(0, 1))                            # (E,)
    n_slots = min(experts, batch * k_top)
    ar = jnp.arange(experts, dtype=jnp.int32)
    keys = jnp.sort(jnp.where(used, ar, ar + experts))
    n_u = jnp.sum(used.astype(jnp.int32))
    slot = jnp.arange(n_slots, dtype=jnp.int32)
    slot_ids = jnp.where(slot < n_u, keys[:n_slots], keys[n_u - 1]) % experts
    slot_ids = slot_ids.astype(jnp.int32)

    bp = _pad_rows(batch)
    pad = bp - batch
    fpad = jnp.pad(f, ((0, pad), (0, 0)))
    hi, lo = split2(fpad)
    fs = jnp.concatenate([hi, lo], axis=0)                         # (2bp, H) bf16
    hpad = jnp.pad(h, ((0, pad), (0, 0)))
    cs = jnp.where(slot[:, None] < n_u, comb[:, slot_ids].T, 0.0)  # (n_slots, B)
    cs = jnp.pad(cs, ((0, 0), (0, pad)))[:, :, None]               # (n_slots, bp, 1)

    out = pl.pallas_call(
        functools.partial(_moe_kernel, bp=bp),
        out_shape=jax.ShapeDtypeStruct((bp, hidden), F32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(n_slots,),
            in_specs=[
                pl.BlockSpec((2 * bp, hidden), lambda s, ids, nu: (0, 0)),
                pl.BlockSpec((1, bp, 1), lambda s, ids, nu: (s, 0, 0)),
                pl.BlockSpec((bp, hidden), lambda s, ids, nu: (0, 0)),
                pl.BlockSpec((None, 1, hidden, inter), lambda s, ids, nu: (layer, ids[s], 0, 0)),
                pl.BlockSpec((None, 1, hidden, inter), lambda s, ids, nu: (layer, ids[s], 0, 0)),
                pl.BlockSpec((None, 1, inter, hidden), lambda s, ids, nu: (layer, ids[s], 0, 0)),
            ],
            out_specs=pl.BlockSpec((bp, hidden), lambda s, ids, nu: (0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=56 * 1024 * 1024),
        **_interp(),
    )(slot_ids, n_u.reshape(1), fs, cs, hpad, w_gate, w_up, w_down)
    return out[:batch]


def _interp():
    if jax.default_backend() != "tpu":
        return {"interpret": pltpu.InterpretParams()}
    return {}


def _pad_rows(b):
    return max(8, -(-b // 8) * 8)


def _pmm_kernel(a_ref, w_ref, o_ref, *, bp):
    r = jnp.dot(a_ref[...], w_ref[...], preferred_element_type=F32)
    o_ref[...] = r[:bp] + r[bp:]


def pmm(a, w, layer):
    """f32 a (B, K) @ bf16 w[layer] (K, N) -> f32 (B, N); w is the full stacked (L, K, N) array."""
    batch, kdim = a.shape
    n = w.shape[2]
    tn = n
    for cand in (1024, 512, 256, 128):
        if n % cand == 0 and kdim * cand * 2 <= 4 * 1024 * 1024:
            tn = cand
            break
    bp = _pad_rows(batch)
    hi, lo = split2(jnp.pad(a, ((0, bp - batch), (0, 0))))
    a2 = jnp.concatenate([hi, lo], axis=0)
    out = pl.pallas_call(
        functools.partial(_pmm_kernel, bp=bp),
        out_shape=jax.ShapeDtypeStruct((bp, n), F32),
        grid=(n // tn,),
        in_specs=[pl.BlockSpec((2 * bp, kdim), lambda j: (0, 0)),
                  pl.BlockSpec((None, kdim, tn), lambda j: (layer, 0, j))],
        out_specs=pl.BlockSpec((bp, tn), lambda j: (0, j)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=48 * 1024 * 1024),
        **_interp(),
    )(a2, w)
    return out[:batch]


def _attn_kernel(sl_ref, q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, *, kv_heads, group, head_dim, scale):
    b = pl.program_id(0)
    sl = sl_ref[b]
    cap = k_ref.shape[0]
    col = jax.lax.broadcasted_iota(jnp.int32, (group, cap), 1)
    vis = col < sl
    for j in range(kv_heads):
        qj = q_ref[0, j]                                            # (2G, D) bf16
        kj = k_ref[:, j * head_dim:(j + 1) * head_dim]              # (C, D) bf16
        s2 = jax.lax.dot_general(qj, kj, (((1,), (1,)), ((), ())), preferred_element_type=F32)
        s = (s2[:group] + s2[group:]) * scale                       # (G, C)
        m = jnp.max(jnp.where(vis, s, -1e30), axis=-1, keepdims=True)
        p = jnp.where(vis, jnp.exp(s - m), 0.0)
        lsum = jnp.sum(p, axis=-1, keepdims=True)
        ph = p.astype(BF16)
        plo = p - ph.astype(F32)
        p2 = jnp.concatenate([ph.astype(F32), plo], axis=0).astype(BF16)
        vj = v_ref[:, j * head_dim:(j + 1) * head_dim]
        o2 = jnp.dot(p2, vj, preferred_element_type=F32)            # (2G, D)
        o_ref[0, j] = o2[:group] + o2[group:]
        m_ref[0, j] = m
        l_ref[0, j] = lsum


def attention(q, k_new, v_new, k_cache, v_cache, layer, seq_lens, group):
    """q (B, Hq, D) f32; k_new/v_new (B, KV, D) bf16; caches full (L, B, C, KV, D) bf16."""
    batch, q_heads, head_dim = q.shape
    layers, _, capacity, kv_heads, _ = k_cache.shape
    kvd = kv_heads * head_dim
    scale = head_dim ** -0.5
    kc = k_cache.reshape(layers, batch, capacity, kvd)
    vc = v_cache.reshape(layers, batch, capacity, kvd)
    qg = q.reshape(batch, kv_heads, group, head_dim)
    qh, ql = split2(qg)
    q2 = jnp.concatenate([qh, ql], axis=2)                         # (B, KV, 2G, D)
    o_c, m_c, l_c = pl.pallas_call(
        functools.partial(_attn_kernel, kv_heads=kv_heads, group=group, head_dim=head_dim, scale=scale),
        out_shape=(jax.ShapeDtypeStruct((batch, kv_heads, group, head_dim), F32),
                   jax.ShapeDtypeStruct((batch, kv_heads, group, 1), F32),
                   jax.ShapeDtypeStruct((batch, kv_heads, group, 1), F32)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch,),
            in_specs=[pl.BlockSpec((1, kv_heads, 2 * group, head_dim), lambda b, sl: (b, 0, 0, 0)),
                      pl.BlockSpec((None, None, capacity, kvd), lambda b, sl: (layer, b, 0, 0)),
                      pl.BlockSpec((None, None, capacity, kvd), lambda b, sl: (layer, b, 0, 0))],
            out_specs=[pl.BlockSpec((1, kv_heads, group, head_dim), lambda b, sl: (b, 0, 0, 0)),
                       pl.BlockSpec((1, kv_heads, group, 1), lambda b, sl: (b, 0, 0, 0)),
                       pl.BlockSpec((1, kv_heads, group, 1), lambda b, sl: (b, 0, 0, 0))]),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=48 * 1024 * 1024),
        **_interp(),
    )(seq_lens.astype(jnp.int32), q2, kc, vc)
    m_c, l_c = m_c[..., 0], l_c[..., 0]
    s_n = jnp.sum(qg * k_new.astype(F32)[:, :, None, :], axis=-1) * scale   # (B, KV, G)
    mx = jnp.maximum(m_c, s_n)
    a_c = jnp.exp(m_c - mx)
    a_n = jnp.exp(s_n - mx)
    denom = a_c * l_c + a_n
    o = a_c[..., None] * o_c + a_n[..., None] * v_new.astype(F32)[:, :, None, :]
    o = o / denom[..., None]
    return o.reshape(batch, q_heads * head_dim)



def run(x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    k_top = topk_slots.shape[0]
    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = rms_norm(pmm(a, wq, l).reshape(batch, q_heads, head_dim), q_norm[l])
        k = rms_norm(pmm(a, wk, l).reshape(batch, kv_heads, head_dim), k_norm[l])
        q = rope(q, seq_lens)
        k = rope(k, seq_lens).astype(BF16)
        v = pmm(a, wv, l).reshape(batch, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        attn = attention(q, k, v, k_cache, v_cache, l, seq_lens, group)
        h = h + pmm(attn, wo, l)

        f = rms_norm(h, ffn_norm[l])
        probs = jax.nn.softmax(pmm(f, w_router, l), axis=-1)
        h = moe_ffn(h, f, probs, k_top, l, w_gate, w_up, w_down)

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
