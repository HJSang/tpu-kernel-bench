"""Dense decoder stack verify: Pallas weight-streaming matmuls + XLA attention.

Every f32-activation x bf16-weight matmul is computed exactly (to f32 accumulation) by splitting the
activation into three bf16 pieces (hi + mid + lo == x to ~2^-24) stacked along rows, so each weight tile
is loaded into the MXU once and the bf16 weights stream from HBM untouched.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
ROPE_THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
VMEM_LIMIT = 48 * 1024 * 1024


def _interp():
    if jax.default_backend() != "tpu":
        return dict(interpret=pltpu.InterpretParams())
    return {}


def _cparams():
    return pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=VMEM_LIMIT)


def _split3(x):
    """f32 [M, K] -> bf16 [3M, K] with rows (hi; mid; lo), hi + mid + lo == x (to ~2^-24)."""
    hi = x.astype(BF16).astype(F32)
    r = x - hi
    mid = r.astype(BF16).astype(F32)
    lo = r - mid
    return jnp.concatenate([hi, mid, lo], axis=0).astype(BF16)


def _mm3(x3, w, m):
    """x3: bf16 [3m, K] split activation, w: bf16 [K, N] -> f32 [m, N]."""
    r = jnp.dot(x3, w, preferred_element_type=F32)
    return (r[:m] + r[m:2 * m]) + r[2 * m:]


def _rms(x, w):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * w


def _pick(n, pref):
    for t in (pref, 1024, 512, 256, 128):
        if t <= pref and n % t == 0:
            return t
    return n


# ----------------------------------------------------------------------------------------------
# QKV projection with fused RMSNorm. Steps 0..nq-1: q column blocks, nq: k, nq+1: v.
def _qkv(h, norm3, wq, wk, wv, l):
    m, hd = h.shape
    qd, kvd = wq.shape[2], wk.shape[2]
    tq = _pick(qd, 512)
    nq = qd // tq

    def kernel(h_ref, n_ref, wq_ref, wk_ref, wv_ref, q_ref, k_ref, v_ref):
        j = pl.program_id(0)
        a3 = _split3(_rms(h_ref[...], n_ref[...]))

        @pl.when(j < nq)
        def _():
            q_ref[...] = _mm3(a3, wq_ref[...], m)

        @pl.when(j == nq)
        def _():
            k_ref[...] = _mm3(a3, wk_ref[...], m)

        @pl.when(j == nq + 1)
        def _():
            v_ref[...] = _mm3(a3, wv_ref[...], m)

    return pl.pallas_call(
        kernel,
        grid=(nq + 2,),
        in_specs=[
            pl.BlockSpec((m, hd), lambda j: (0, 0)),
            pl.BlockSpec((None, 1, hd), lambda j: (l, 0, 0)),
            pl.BlockSpec((None, hd, tq), lambda j: (l, 0, jnp.minimum(j, nq - 1))),
            pl.BlockSpec((None, hd, kvd), lambda j: (l, 0, 0)),
            pl.BlockSpec((None, hd, kvd), lambda j: (l, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((m, tq), lambda j: (0, jnp.minimum(j, nq - 1))),
            pl.BlockSpec((m, kvd), lambda j: (0, 0)),
            pl.BlockSpec((m, kvd), lambda j: (0, 0)),
        ],
        out_shape=[jax.ShapeDtypeStruct((m, qd), F32), jax.ShapeDtypeStruct((m, kvd), F32),
                   jax.ShapeDtypeStruct((m, kvd), F32)],
        compiler_params=_cparams(),
        **_interp(),
    )(h, norm3, wq, wk, wv)


# ----------------------------------------------------------------------------------------------
# Output projection + residual: h + attn @ wo[l]
def _oproj(attn, h, wo, l):
    m, qd = attn.shape
    hd = wo.shape[2]
    tn = _pick(hd, 512)

    def kernel(a_ref, h_ref, w_ref, o_ref):
        a3 = _split3(a_ref[...])
        o_ref[...] = h_ref[...] + _mm3(a3, w_ref[...], m)

    return pl.pallas_call(
        kernel,
        grid=(hd // tn,),
        in_specs=[
            pl.BlockSpec((m, qd), lambda j: (0, 0)),
            pl.BlockSpec((m, tn), lambda j: (0, j)),
            pl.BlockSpec((None, qd, tn), lambda j: (l, 0, j)),
        ],
        out_specs=pl.BlockSpec((m, tn), lambda j: (0, j)),
        out_shape=jax.ShapeDtypeStruct((m, hd), F32),
        compiler_params=_cparams(),
        **_interp(),
    )(attn, h, wo)


# ----------------------------------------------------------------------------------------------
# SwiGLU FFN with fused RMSNorm and residual, streamed over intermediate chunks.
def _ffn(h, norm3, wg, wu, wd, l):
    m, hd = h.shape
    inter = wg.shape[2]
    ti = _pick(inter, 512)
    ni = inter // ti

    def kernel(h_ref, n_ref, g_ref, u_ref, d_ref, o_ref, f3_ref, acc_ref):
        j = pl.program_id(0)

        @pl.when(j == 0)
        def _():
            f3_ref[...] = _split3(_rms(h_ref[...], n_ref[...]))
            acc_ref[...] = jnp.zeros_like(acc_ref)

        f3 = f3_ref[...]
        g = _mm3(f3, g_ref[...], m)
        u = _mm3(f3, u_ref[...], m)
        a = g / (1.0 + jnp.exp(-g)) * u
        acc_ref[...] += _mm3(_split3(a), d_ref[...], m)

        @pl.when(j == ni - 1)
        def _():
            o_ref[...] = h_ref[...] + acc_ref[...]

    return pl.pallas_call(
        kernel,
        grid=(ni,),
        in_specs=[
            pl.BlockSpec((m, hd), lambda j: (0, 0)),
            pl.BlockSpec((None, 1, hd), lambda j: (l, 0, 0)),
            pl.BlockSpec((None, hd, ti), lambda j: (l, 0, j)),
            pl.BlockSpec((None, hd, ti), lambda j: (l, 0, j)),
            pl.BlockSpec((None, ti, hd), lambda j: (l, j, 0)),
        ],
        out_specs=pl.BlockSpec((m, hd), lambda j: (0, 0)),
        out_shape=jax.ShapeDtypeStruct((m, hd), F32),
        scratch_shapes=[pltpu.VMEM((3 * m, hd), BF16), pltpu.VMEM((m, hd), F32)],
        compiler_params=_cparams(),
        **_interp(),
    )(h, norm3, wg, wu, wd)


# ----------------------------------------------------------------------------------------------
# LM head with fused greedy argmax (lowest id on ties).
def _lm_head(hidden, lm_head):
    m, hd = hidden.shape
    vocab = lm_head.shape[1]
    tn = vocab if vocab <= 1024 else 1024
    nv = pl.cdiv(vocab, tn)
    big = float(2 ** 30)

    def kernel(x_ref, w_ref, o_ref, x3_ref, bv_ref, bi_ref):
        j = pl.program_id(0)

        @pl.when(j == 0)
        def _():
            x3_ref[...] = _split3(x_ref[...])
            bv_ref[...] = jnp.full(bv_ref.shape, -jnp.inf, F32)
            bi_ref[...] = jnp.zeros(bi_ref.shape, jnp.int32)

        logits = _mm3(x3_ref[...], w_ref[...], m)                           # [m, tn]
        col = jax.lax.broadcasted_iota(jnp.int32, logits.shape, 1) + j * tn
        logits = jnp.where(col < vocab, logits, -jnp.inf)
        bmax = jnp.max(logits, axis=1, keepdims=True)                       # [m, 1]
        colf = col.astype(F32)                                              # exact below 2^24
        bidx = jnp.min(jnp.where(logits == bmax, colf, big), axis=1, keepdims=True).astype(jnp.int32)
        better = bmax > bv_ref[...]
        bi_ref[...] = jnp.where(better, bidx, bi_ref[...])
        bv_ref[...] = jnp.where(better, bmax, bv_ref[...])

        @pl.when(j == nv - 1)
        def _():
            o_ref[...] = jnp.broadcast_to(bi_ref[...], o_ref.shape)

    out = pl.pallas_call(
        kernel,
        grid=(nv,),
        in_specs=[
            pl.BlockSpec((m, hd), lambda j: (0, 0)),
            pl.BlockSpec((hd, tn), lambda j: (0, j)),
        ],
        out_specs=pl.BlockSpec((m, 128), lambda j: (0, 0)),
        out_shape=jax.ShapeDtypeStruct((m, 128), jnp.int32),
        scratch_shapes=[pltpu.VMEM((3 * m, hd), BF16), pltpu.VMEM((m, 1), F32),
                        pltpu.VMEM((m, 1), jnp.int32)],
        compiler_params=_cparams(),
        **_interp(),
    )(hidden, lm_head)
    return out[:, 0]


# ----------------------------------------------------------------------------------------------
def _split3_xla(x):
    hi = x.astype(BF16)
    r = x - hi.astype(F32)
    mid = r.astype(BF16)
    lo = (r - mid.astype(F32)).astype(BF16)
    return hi, mid, lo


def _attention(q, k_new, v_new, kc, vc, seq_lens):
    """q: f32 [B, Q, KVH, G, D] (pre-scaled); k_new/v_new: bf16 [B, Q, KVH, D];
    kc/vc: bf16 [B, C, KVH, D]. Returns f32 [B, Q, KVH, G, D]."""
    b, rows, kvh, g, d = q.shape
    cap = kc.shape[1]
    qs = jnp.stack(_split3_xla(q), axis=0)                                   # [3, B, Q, KVH, G, D]
    s_c = jnp.einsum("sbtkgd,bckd->sbkgtc", qs, kc, preferred_element_type=F32)
    s_c = (s_c[0] + s_c[1]) + s_c[2]                                         # [B, KVH, G, Q, C]
    s_n = jnp.einsum("sbtkgd,bckd->sbkgtc", qs, k_new, preferred_element_type=F32)
    s_n = (s_n[0] + s_n[1]) + s_n[2]                                         # [B, KVH, G, Q, Q]
    cached = (jnp.arange(cap)[None, :] < seq_lens[:, None])[:, None, None, None, :]
    causal = jnp.tril(jnp.ones((rows, rows), bool))[None, None, None]
    s_c = jnp.where(cached, s_c, -jnp.inf)
    s_n = jnp.where(causal, s_n, -jnp.inf)
    mx = jnp.maximum(jnp.max(s_c, axis=-1, keepdims=True), jnp.max(s_n, axis=-1, keepdims=True))
    p_c = jnp.exp(s_c - mx)
    p_n = jnp.exp(s_n - mx)
    denom = jnp.sum(p_c, axis=-1, keepdims=True) + jnp.sum(p_n, axis=-1, keepdims=True)
    pcs = jnp.stack(_split3_xla(p_c), axis=0)
    pns = jnp.stack(_split3_xla(p_n), axis=0)
    o_c = jnp.einsum("sbkgtc,bckd->sbkgtd", pcs, vc, preferred_element_type=F32)
    o_n = jnp.einsum("sbkgtc,bckd->sbkgtd", pns, v_new, preferred_element_type=F32)
    o = ((o_c[0] + o_c[1]) + o_c[2] + ((o_n[0] + o_n[1]) + o_n[2])) / denom  # [B, KVH, G, Q, D]
    return jnp.transpose(o, (0, 3, 1, 2, 4))


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    rows, hd = x.shape[1], x.shape[2]
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    m = batch * rows
    mp = max(16, -(-m // 16) * 16)

    h = jnp.pad(x.astype(F32).reshape(m, hd), ((0, mp - m), (0, 0)))
    an3 = attn_norm.reshape(layers, 1, hd)
    fn3 = ffn_norm.reshape(layers, 1, hd)

    positions = seq_lens[:, None] + jnp.arange(rows)[None, :]                # [B, Q]
    half = head_dim // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / head_dim)
    angle = positions[..., None, None].astype(F32) * inv_freq                # [B, Q, 1, half]
    cos, sin = jnp.cos(angle), jnp.sin(angle)

    def rope(t):
        t1, t2 = t[..., :half], t[..., half:]
        return jnp.concatenate([t1 * cos - t2 * sin, t2 * cos + t1 * sin], axis=-1)

    scale = head_dim ** -0.5
    new_k, new_v = [], []
    for l in range(layers):
        q, k, v = _qkv(h, an3, wq, wk, wv, l)
        q = rope(q[:m].reshape(batch, rows, q_heads, head_dim)) * scale
        k = rope(k[:m].reshape(batch, rows, kv_heads, head_dim)).astype(BF16)
        v = v[:m].reshape(batch, rows, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)
        o = _attention(q.reshape(batch, rows, kv_heads, group, head_dim), k, v,
                       k_cache[l], v_cache[l], seq_lens)
        o = jnp.pad(o.reshape(m, q_heads * head_dim), ((0, mp - m), (0, 0)))
        h = _oproj(o, h, wo, l)
        h = _ffn(h, fn3, w_gate, w_up, w_down, l)

    hidden = _rms(h, final_norm)
    tokens = _lm_head(hidden, lm_head)
    return (hidden[:m].reshape(batch, rows, hd), tokens[:m].reshape(batch, rows),
            jnp.stack(new_k), jnp.stack(new_v))
