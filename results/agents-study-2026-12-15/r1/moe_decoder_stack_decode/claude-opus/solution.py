"""Qwen3-MoE decode stack: XLA attention + Pallas expert-streaming MoE kernel.

Precision: every f32-activation x bf16-weight matmul is done as ONE bf16 MXU matmul whose LHS stacks
the exact 3-way bf16 split of the activation (hi, mid, lo) along rows; since the weights are exactly
bf16, this equals a full-f32 product (bf16*bf16 products are exact, f32 accumulation), but the weights
are pushed through the MXU once instead of the 6 passes of Precision.HIGHEST.

MoE: per layer, the experts picked by any token are listed (sorted, unique); a Pallas kernel walks
that list with scalar-prefetched block indices, so only the picked experts' weights are streamed from
HBM (each once, double-buffered), and all tokens are multiplied with each streamed expert, scaled by a
per-token combine weight (zero for tokens that did not pick it). Padding steps repeat the last expert's
block index (no DMA) and skip compute.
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


def split3(x):
    """Exact split of f32 x into three bf16 parts, hi + mid + lo == x (to f32 rounding)."""
    hi = x.astype(BF16)
    r = x - hi.astype(F32)
    mid = r.astype(BF16)
    lo = (r - mid.astype(F32)).astype(BF16)
    return hi, mid, lo


def mm3(a, w):
    """a: [M, K] f32, w: [K, N] bf16 -> [M, N] f32 at full f32 precision, one MXU pass over w."""
    m = a.shape[0]
    a3 = jnp.concatenate(split3(a), axis=0)
    y = jnp.dot(a3, w, preferred_element_type=F32)
    return (y[:m] + y[m:2 * m]) + y[2 * m:]


# ----------------------------------------------------------------------------- MoE kernel

def _moe_kernel(u_ref, nv_ref, f3_ref, cw_ref, wg_ref, wu_ref, wd_ref, out_ref, *, bp):
    s = pl.program_id(0)
    t = pl.program_id(1)

    @pl.when((s == 0) & (t == 0))
    def _():
        out_ref[...] = jnp.zeros_like(out_ref)

    @pl.when(s < nv_ref[0])
    def _():
        f3 = f3_ref[...]
        g = jnp.dot(f3, wg_ref[...], preferred_element_type=F32)
        g = (g[:bp] + g[bp:2 * bp]) + g[2 * bp:]
        up = jnp.dot(f3, wu_ref[...], preferred_element_type=F32)
        up = (up[:bp] + up[bp:2 * bp]) + up[2 * bp:]
        act = g * jax.nn.sigmoid(g) * up                       # [bp, ti] f32
        hi = act.astype(BF16).astype(F32)
        r = act - hi
        mid = r.astype(BF16).astype(F32)
        lo = r - mid
        a3 = jnp.concatenate([hi, mid, lo], axis=0).astype(BF16)  # exact: each part is bf16-valued
        y = jnp.dot(a3, wd_ref[...], preferred_element_type=F32)
        y = (y[:bp] + y[bp:2 * bp]) + y[2 * bp:]
        out_ref[...] += cw_ref[0] * y


def moe_layer(l, f, ids, weights, w_gate, w_up, w_down):
    """f: [B, H] f32; ids/weights: [B, k]. Returns sum_i weight_i * expert_{ids_i}(f)  [B, H] f32."""
    b, hdim = f.shape
    _, n_exp, _, inter = w_gate.shape
    k_top = ids.shape[1]
    bp = max(8, -(-b // 8) * 8)
    n_steps = min(n_exp, b * k_top)

    if inter <= 768:
        ti = inter
    elif inter % 512 == 0:
        ti = 512
    elif inter % 384 == 0:
        ti = 384
    else:
        ti = inter
    nt = inter // ti

    sel = jnp.zeros((n_exp,), bool).at[ids.reshape(-1)].set(True)
    ar = jnp.arange(n_exp, dtype=jnp.int32)
    u = jnp.sort(jnp.where(sel, ar, n_exp))[:n_steps].astype(jnp.int32)
    nv = jnp.sum(sel).astype(jnp.int32)
    valid = u < n_exp
    last = jnp.max(jnp.where(sel, ar, -1)).astype(jnp.int32)
    u = jnp.where(valid, u, last)
    # combine weights [S, B]: weight of token b for step s's expert
    match = (ids[None, :, :] == u[:, None, None]) & valid[:, None, None]
    cw = jnp.sum(jnp.where(match, weights[None], 0.0), axis=-1)       # [S, B]
    cw = jnp.pad(cw, ((0, 0), (0, bp - b)))[:, :, None]               # [S, bp, 1]

    fp = jnp.pad(f, ((0, bp - b), (0, 0)))
    f3 = jnp.concatenate(split3(fp), axis=0)                          # [3bp, H] bf16

    def w_t(s, t, u_r, nv_r):
        return jnp.where(s < nv_r[0], t, nt - 1)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(n_steps, nt),
        in_specs=[
            pl.BlockSpec((3 * bp, hdim), lambda s, t, u_r, nv_r: (0, 0)),
            pl.BlockSpec((1, bp, 1), lambda s, t, u_r, nv_r: (s, 0, 0)),
            pl.BlockSpec((None, None, hdim, ti),
                         lambda s, t, u_r, nv_r: (l, u_r[s], 0, w_t(s, t, u_r, nv_r))),
            pl.BlockSpec((None, None, hdim, ti),
                         lambda s, t, u_r, nv_r: (l, u_r[s], 0, w_t(s, t, u_r, nv_r))),
            pl.BlockSpec((None, None, ti, hdim),
                         lambda s, t, u_r, nv_r: (l, u_r[s], w_t(s, t, u_r, nv_r), 0)),
        ],
        out_specs=pl.BlockSpec((bp, hdim), lambda s, t, u_r, nv_r: (0, 0)),
    )
    blk_bytes = 3 * hdim * ti * 2
    vmem = int(min(60 * 2**20, max(32 * 2**20, 2 * blk_bytes + 8 * 2**20)))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_moe_kernel, bp=bp),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((bp, hdim), F32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"), vmem_limit_bytes=vmem),
        **kwargs,
    )(u, nv.reshape(1), f3, cw, w_gate, w_up, w_down)
    return out[:b]


# ----------------------------------------------------------------------------- attention

def attention(q, k_new, v_new, kc, vc, seq_lens):
    """q: [B, Hq, D] f32; k_new/v_new: [B, KV, D] bf16; kc/vc: [B, C, KV, D] bf16."""
    b, hq, d = q.shape
    _, cap, kvh, _ = kc.shape
    g = hq // kvh
    scale = d ** -0.5
    qg = q.reshape(b, kvh, g, d)
    q3 = jnp.concatenate(split3(qg), axis=2)                          # [B, KV, 3G, D] bf16
    s3 = jnp.einsum("bkgd,bckd->bkgc", q3, kc, preferred_element_type=F32)
    s = ((s3[:, :, :g] + s3[:, :, g:2 * g]) + s3[:, :, 2 * g:]) * scale   # [B, KV, G, C]
    s_new = jnp.sum(qg * k_new.astype(F32)[:, :, None, :], axis=-1) * scale  # [B, KV, G]
    visible = (jnp.arange(cap)[None, :] < seq_lens[:, None])[:, None, None, :]
    s = jnp.where(visible, s, -jnp.inf)
    m = jnp.maximum(jnp.max(s, axis=-1), s_new)
    p = jnp.where(visible, jnp.exp(s - m[..., None]), 0.0)
    p_new = jnp.exp(s_new - m)
    denom = jnp.sum(p, axis=-1) + p_new
    inv = 1.0 / denom
    p = p * inv[..., None]
    p_new = p_new * inv
    p3 = jnp.concatenate(split3(p), axis=2)                           # [B, KV, 3G, C] bf16
    o3 = jnp.einsum("bkgc,bckd->bkgd", p3, vc, preferred_element_type=F32)
    o = (o3[:, :, :g] + o3[:, :, g:2 * g]) + o3[:, :, 2 * g:]
    o = o + p_new[..., None] * v_new.astype(F32)[:, :, None, :]
    return o.reshape(b, hq * d)


def run(x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    k_top = topk_slots.shape[0]
    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = mm3(a, wq[l])
        kk = mm3(a, wk[l])
        vv = mm3(a, wv[l])
        q = rms_norm(q.reshape(batch, q_heads, head_dim), q_norm[l])
        kk = rms_norm(kk.reshape(batch, kv_heads, head_dim), k_norm[l])
        q = rope(q, seq_lens)
        kk = rope(kk, seq_lens).astype(BF16)
        vv = vv.reshape(batch, kv_heads, head_dim).astype(BF16)
        new_k.append(kk)
        new_v.append(vv)

        attn = attention(q, kk, vv, k_cache[l], v_cache[l], seq_lens)
        h = h + mm3(attn, wo[l])

        f = rms_norm(h, ffn_norm[l])
        logits = mm3(f, w_router[l])
        top_logits, ids = jax.lax.top_k(logits, k_top)     # equal values: lower index first
        e = jnp.exp(top_logits - top_logits[:, :1])
        weights = e / jnp.sum(e, axis=-1, keepdims=True)
        h = h + moe_layer(l, f, ids.astype(jnp.int32), weights, w_gate, w_up, w_down)

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
