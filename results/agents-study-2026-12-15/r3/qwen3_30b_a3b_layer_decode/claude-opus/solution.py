"""Qwen3-MoE decode layer: XLA projections + Pallas flash-decode attention + Pallas expert-streaming MoE."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
ROPE_THETA = 1000000.0
TOP_K = 8
F32 = jnp.float32
BF16 = jnp.bfloat16


def _interp():
    if jax.default_backend() != "tpu":
        return dict(interpret=pltpu.InterpretParams())
    return {}


def mm(a, w):
    return jnp.dot(a, w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (weight * normed.astype(BF16)).astype(BF16)


def rope(x, positions):
    half = x.shape[-1] // 2
    exponent = jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1]
    inv_freq = 1.0 / jnp.asarray(ROPE_THETA, F32) ** exponent
    angle = positions.astype(F32)[:, None, None] * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle).astype(BF16), jnp.sin(angle).astype(BF16)
    x1, x2 = x[..., :half], x[..., half:]
    first = (x1 * cos - x2 * sin).astype(BF16)
    second = (x2 * cos + x1 * sin).astype(BF16)
    return jnp.concatenate([first, second], axis=-1)


# ----------------------------------------------------------------------------- attention
def _attn_kernel(sl_ref, q_ref, nk_ref, nv_ref, k_ref, v_ref, o_ref, m_sc, l_sc, acc_sc,
                 *, kv_heads, group, hd, chunk, n_chunks, scale):
    b = pl.program_id(0)
    j = pl.program_id(1)
    seq_len = sl_ref[b]

    def score_round(s):
        s = s.astype(BF16).astype(F32) * scale
        return s.astype(BF16).astype(F32)

    @pl.when(j == 0)
    def _init():
        for h in range(kv_heads):
            qh = q_ref[0, h * group:(h + 1) * group, :].astype(F32)          # (G, D)
            kn = nk_ref[0, :, h * hd:(h + 1) * hd].astype(F32)               # (1, D)
            vn = nv_ref[0, :, h * hd:(h + 1) * hd].astype(F32)               # (1, D)
            s = score_round(jnp.sum(qh * kn, axis=-1, keepdims=True))        # (G, 1)
            m_sc[h * group:(h + 1) * group, :] = jnp.broadcast_to(s, (group, 128))
            l_sc[h * group:(h + 1) * group, :] = jnp.ones((group, 128), F32)
            acc_sc[h * group:(h + 1) * group, :] = jnp.broadcast_to(vn, (group, hd))

    @pl.when(j * chunk < seq_len)
    def _step():
        pos = j * chunk + jax.lax.broadcasted_iota(jnp.int32, (group, chunk), 1)
        valid = pos < seq_len
        for h in range(kv_heads):
            sl = slice(h * group, (h + 1) * group)
            qh = q_ref[0, sl, :]                                              # (G, D) bf16
            kh = k_ref[0, :, h * hd:(h + 1) * hd]                             # (T, D) bf16
            vh = v_ref[0, :, h * hd:(h + 1) * hd]
            s = jax.lax.dot_general(qh, kh, (((1,), (1,)), ((), ())),
                                    preferred_element_type=F32)               # (G, T)
            s = jnp.where(valid, score_round(s), -jnp.inf)
            m_prev = m_sc[sl, :][:, :1]
            l_prev = l_sc[sl, :][:, :1]
            m_new = jnp.maximum(m_prev, jnp.max(s, axis=-1, keepdims=True))
            alpha = jnp.exp(m_prev - m_new)
            p = jnp.exp(s - m_new)
            l_new = alpha * l_prev + jnp.sum(p, axis=-1, keepdims=True)
            pv = jnp.dot(p.astype(BF16), vh, preferred_element_type=F32)
            acc_sc[sl, :] = alpha * acc_sc[sl, :] + pv
            m_sc[sl, :] = jnp.broadcast_to(m_new, (group, 128))
            l_sc[sl, :] = jnp.broadcast_to(l_new, (group, 128))

    @pl.when(j == n_chunks - 1)
    def _fin():
        o_ref[0] = (acc_sc[...] / l_sc[...][:, :1]).astype(o_ref.dtype)


def attention(q, new_k, new_v, k_cache, v_cache, seq_lens):
    batch, capacity, kv_heads, hd = k_cache.shape
    q_heads = q.shape[1]
    group = q_heads // kv_heads
    kv_dim = kv_heads * hd
    chunk = min(capacity, 1024)
    if capacity % chunk:
        chunk = capacity
    n_chunks = capacity // chunk
    kc = k_cache.reshape(batch, capacity, kv_dim)
    vc = v_cache.reshape(batch, capacity, kv_dim)
    nk = new_k.reshape(batch, 1, kv_dim)
    nv = new_v.reshape(batch, 1, kv_dim)

    def kv_map(b, j, sl):
        last = jnp.maximum((sl[b] + chunk - 1) // chunk - 1, 0)
        return (b, jnp.minimum(j, last), 0)

    kernel = functools.partial(_attn_kernel, kv_heads=kv_heads, group=group, hd=hd,
                               chunk=chunk, n_chunks=n_chunks, scale=hd ** -0.5)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((batch, q_heads, hd), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, n_chunks),
            in_specs=[
                pl.BlockSpec((1, q_heads, hd), lambda b, j, sl: (b, 0, 0)),
                pl.BlockSpec((1, 1, kv_dim), lambda b, j, sl: (b, 0, 0)),
                pl.BlockSpec((1, 1, kv_dim), lambda b, j, sl: (b, 0, 0)),
                pl.BlockSpec((1, chunk, kv_dim), kv_map),
                pl.BlockSpec((1, chunk, kv_dim), kv_map),
            ],
            out_specs=pl.BlockSpec((1, q_heads, hd), lambda b, j, sl: (b, 0, 0)),
            scratch_shapes=[pltpu.VMEM((q_heads, 128), F32),
                            pltpu.VMEM((q_heads, 128), F32),
                            pltpu.VMEM((q_heads, hd), F32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **_interp(),
    )(seq_lens.astype(jnp.int32), q, nk, nv, kc, vc)


# ----------------------------------------------------------------------------- MoE
def _moe_kernel(eids_ref, cnt_ref, f_ref, h_ref, w_ref, wgu_ref, wd_ref, o_ref, acc_sc,
                *, inter, n_experts):
    i = pl.program_id(0)

    @pl.when(i == 0)
    def _init():
        acc_sc[...] = jnp.zeros_like(acc_sc)

    @pl.when(i < cnt_ref[0])
    def _step():
        e = eids_ref[i]
        gu = jnp.dot(f_ref[...], wgu_ref[0], preferred_element_type=F32).astype(BF16)
        gate = gu[:, :inter].astype(F32)
        up = gu[:, inter:].astype(F32)
        act = (gate * jax.nn.sigmoid(gate)).astype(BF16).astype(F32)
        hidden = (act * up).astype(BF16)
        y = jnp.dot(hidden, wd_ref[0], preferred_element_type=F32).astype(BF16).astype(F32)
        w = w_ref[...]
        col = jax.lax.broadcasted_iota(jnp.int32, w.shape, 1)
        wcol = jnp.sum(jnp.where(col == e, w, 0.0), axis=1, keepdims=True)  # (B, 1)
        contrib = (y * wcol).astype(BF16).astype(F32)
        acc_sc[...] = (acc_sc[...] + contrib).astype(BF16).astype(F32)

    @pl.when(i == n_experts - 1)
    def _fin():
        o_ref[...] = (h_ref[...].astype(F32) + acc_sc[...]).astype(o_ref.dtype)


def moe(f, h, ids, weights, w_gate_up, w_down):
    batch, hidden = f.shape
    n_experts, _, gu_dim = w_gate_up.shape
    inter = w_down.shape[1]
    bp = max(8, -(-batch // 8) * 8)
    onehot = (ids[:, :, None] == jnp.arange(n_experts)[None, None, :])          # (B, K, E)
    dense_w = jnp.sum(jnp.where(onehot, weights.astype(F32)[:, :, None], 0.0), axis=1)
    used = jnp.any(onehot, axis=(0, 1))
    count = jnp.sum(used.astype(jnp.int32))
    eids = jnp.nonzero(used, size=n_experts, fill_value=0)[0].astype(jnp.int32)
    last = eids[jnp.maximum(count - 1, 0)]
    eids = jnp.where(jnp.arange(n_experts) < count, eids, last)
    pad = bp - batch
    fp = jnp.pad(f, ((0, pad), (0, 0)))
    hp = jnp.pad(h, ((0, pad), (0, 0)))
    wp = jnp.pad(dense_w, ((0, pad), (0, 0)))

    kernel = functools.partial(_moe_kernel, inter=inter, n_experts=n_experts)
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((bp, hidden), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(n_experts,),
            in_specs=[
                pl.BlockSpec((bp, hidden), lambda i, e, c: (0, 0)),
                pl.BlockSpec((bp, hidden), lambda i, e, c: (0, 0)),
                pl.BlockSpec((bp, n_experts), lambda i, e, c: (0, 0)),
                pl.BlockSpec((1, hidden, gu_dim), lambda i, e, c: (e[i], 0, 0)),
                pl.BlockSpec((1, inter, hidden), lambda i, e, c: (e[i], 0, 0)),
            ],
            out_specs=pl.BlockSpec((bp, hidden), lambda i, e, c: (0, 0)),
            scratch_shapes=[pltpu.VMEM((bp, hidden), F32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=56 * 1024 * 1024),
        **_interp(),
    )(eids, count.reshape(1), fp, hp, wp, w_gate_up, w_down)
    return out[:batch]


# ----------------------------------------------------------------------------- layer
def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate_up, w_down):
    batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[1] // head_dim
    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, q_heads, head_dim)
    k = mm(a, wk).reshape(batch, kv_heads, head_dim)
    v = mm(a, wv).reshape(batch, kv_heads, head_dim)
    q, k = rms_norm(q, q_norm), rms_norm(k, k_norm)
    q, new_k = rope(q, seq_lens), rope(k, seq_lens)
    new_v = v

    attn = attention(q, new_k, new_v, k_cache, v_cache, seq_lens)
    h = (x + mm(attn.reshape(batch, q_heads * head_dim), wo)).astype(BF16)

    f = rms_norm(h, ffn_norm)
    probs = jax.nn.softmax(mm(f, w_router).astype(F32), axis=-1)
    weights, ids = jax.lax.top_k(probs, TOP_K)
    weights = (weights / weights.sum(axis=-1, keepdims=True)).astype(BF16)
    out = moe(f, h, ids, weights, w_gate_up, w_down)
    return out, new_k, new_v
