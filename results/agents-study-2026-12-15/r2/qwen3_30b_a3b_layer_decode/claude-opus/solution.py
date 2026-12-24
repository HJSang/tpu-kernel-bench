"""Qwen3-MoE decode layer: XLA attention (no cache concat) + Pallas expert-streaming MoE kernel."""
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


def mm(a, w):
    return jnp.dot(a, w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (weight.astype(F32) * normed.astype(BF16).astype(F32)).astype(BF16)


def rope(x, positions):
    half = x.shape[-1] // 2
    exponent = jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1]
    inv_freq = 1.0 / jnp.asarray(ROPE_THETA, F32) ** exponent
    angle = positions.astype(F32)[:, None, None] * inv_freq[None, None, :]
    cos = jnp.cos(angle).astype(BF16).astype(F32)
    sin = jnp.sin(angle).astype(BF16).astype(F32)
    x1, x2 = x[..., :half].astype(F32), x[..., half:].astype(F32)
    r = lambda t: t.astype(BF16).astype(F32)
    first = (r(x1 * cos) + r(-x2 * sin)).astype(BF16)
    second = (r(x2 * cos) + r(x1 * sin)).astype(BF16)
    return jnp.concatenate([first, second], axis=-1)


def _interpret():
    if jax.default_backend() != "tpu":
        return {"interpret": pltpu.InterpretParams()}
    return {}


# ----------------------------------------------------------------------------- MoE kernel
def _moe_kernel(ids_ref, cnt_ref, f_ref, h_ref, wd_ref, wg_ref, wu_ref, wdn_ref,
                out_ref, acc_ref, y_ref, *, nj, n_steps):
    i = pl.program_id(0)
    j = pl.program_id(1)

    @pl.when((i == 0) & (j == 0))
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    @pl.when(i < cnt_ref[0])
    def _():
        f = f_ref[...]
        g = jnp.dot(f, wg_ref[0], preferred_element_type=F32).astype(BF16).astype(F32)
        u = jnp.dot(f, wu_ref[0], preferred_element_type=F32).astype(BF16).astype(F32)
        s = (g * jax.nn.sigmoid(g)).astype(BF16).astype(F32)
        hid = (s * u).astype(BF16)
        part = jnp.dot(hid, wdn_ref[0], preferred_element_type=F32)

        @pl.when(j == 0)
        def _():
            y_ref[...] = part

        @pl.when(j > 0)
        def _():
            y_ref[...] += part

        @pl.when(j == nj - 1)
        def _():
            e = ids_ref[i]
            wdense = wd_ref[...]
            col = jax.lax.broadcasted_iota(jnp.int32, wdense.shape, 1)
            w = jnp.sum(jnp.where(col == e, wdense, 0.0), axis=1, keepdims=True)
            y = y_ref[...].astype(BF16).astype(F32)
            c = (y * w).astype(BF16).astype(F32)
            acc_ref[...] = (acc_ref[...] + c).astype(BF16).astype(F32)

    @pl.when((i == n_steps - 1) & (j == nj - 1))
    def _():
        out_ref[...] = (h_ref[...].astype(F32) + acc_ref[...]).astype(BF16)


def moe(f, h, ids, weights, w_gate_up, w_down):
    B, H = f.shape
    E, _, GU = w_gate_up.shape
    I = GU // 2
    tn = 384 if I % 384 == 0 else I
    nj = I // tn
    n_steps = min(E, B * TOP_K)

    onehot = ids[:, :, None] == jnp.arange(E, dtype=ids.dtype)[None, None, :]  # [B,K,E]
    wdense = jnp.sum(jnp.where(onehot, weights.astype(F32)[:, :, None], 0.0), axis=1)  # [B,E]
    active = jnp.any(onehot, axis=(0, 1))
    cnt = jnp.sum(active.astype(jnp.int32))
    nz = jnp.nonzero(active, size=E, fill_value=0)[0].astype(jnp.int32)
    last = nz[jnp.maximum(cnt - 1, 0)]
    ar = jnp.arange(E, dtype=jnp.int32)
    act_ids = jnp.where(ar < cnt, nz, last)[:n_steps]
    cnt_arr = cnt.reshape(1)

    def jj(i, j, cnt_ref):
        return jnp.where(i < cnt_ref[0], j, nj - 1)

    def gate_map(i, j, ids_ref, cnt_ref):
        return (ids_ref[i], 0, jj(i, j, cnt_ref))

    def up_map(i, j, ids_ref, cnt_ref):
        return (ids_ref[i], 0, nj + jj(i, j, cnt_ref))

    def down_map(i, j, ids_ref, cnt_ref):
        return (ids_ref[i], jj(i, j, cnt_ref), 0)

    const = lambda i, j, ids_ref, cnt_ref: (0, 0)

    kernel = functools.partial(_moe_kernel, nj=nj, n_steps=n_steps)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((B, H), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(n_steps, nj),
            in_specs=[
                pl.BlockSpec((B, H), const),
                pl.BlockSpec((B, H), const),
                pl.BlockSpec((B, E), const),
                pl.BlockSpec((1, H, tn), gate_map),
                pl.BlockSpec((1, H, tn), up_map),
                pl.BlockSpec((1, tn, H), down_map),
            ],
            out_specs=pl.BlockSpec((B, H), const),
            scratch_shapes=[pltpu.VMEM((B, H), F32), pltpu.VMEM((B, H), F32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **_interpret(),
    )(act_ids, cnt_arr, f, h, wdense, w_gate_up, w_gate_up, w_down)


# ----------------------------------------------------------------------------- attention
def _attn_kernel(sl_ref, q_ref, nk_ref, nv_ref, bias_ref, k_ref, v_ref, o_ref,
                 m_ref, l_ref, acc_ref, *, tc, n_t, scale):
    b = pl.program_id(0)
    t = pl.program_id(1)
    sl = sl_ref[b]

    @pl.when(t == 0)
    def _():
        q = q_ref[...].astype(F32)
        sn = jnp.sum(q * nk_ref[...].astype(F32), axis=1, keepdims=True)
        sn = (sn.astype(BF16).astype(F32) * scale).astype(BF16).astype(F32)
        m_ref[...] = sn
        l_ref[...] = jnp.ones_like(sn)
        acc_ref[...] = nv_ref[...].astype(F32)

    @pl.when(t * tc < sl)
    def _():
        s = jax.lax.dot_general(q_ref[...], k_ref[...], (((1,), (1,)), ((), ())),
                                preferred_element_type=F32)
        s = (s.astype(BF16).astype(F32) * scale).astype(BF16).astype(F32)
        pos = jax.lax.broadcasted_iota(jnp.int32, s.shape, 1) >> 2
        s = jnp.where(pos < sl - t * tc, s + bias_ref[...], -jnp.inf)
        m_old = m_ref[...]
        m_new = jnp.maximum(m_old, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m_old - m_new)
        p = jnp.exp(s - m_new)
        l_ref[...] = alpha * l_ref[...] + jnp.sum(p, axis=1, keepdims=True)
        acc_ref[...] = alpha * acc_ref[...] + jnp.dot(
            p.astype(BF16), v_ref[...], preferred_element_type=F32)
        m_ref[...] = m_new

    @pl.when(t == n_t - 1)
    def _():
        o_ref[...] = (acc_ref[...] / l_ref[...]).astype(BF16)


def attention(q, new_k, new_v, k_cache, v_cache, seq_lens):
    batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = q.shape[1]
    group = q_heads // kv_heads
    tc = min(capacity, 1024)
    while capacity % tc:
        tc //= 2
    n_t = capacity // tc
    R = tc * kv_heads
    kc = k_cache.reshape(batch, capacity * kv_heads, head_dim)
    vc = v_cache.reshape(batch, capacity * kv_heads, head_dim)
    nk = jnp.repeat(new_k, group, axis=1)
    nv = jnp.repeat(new_v, group, axis=1)
    head_of_row = jnp.arange(q_heads, dtype=jnp.int32)[:, None] // group
    col_head = jnp.arange(R, dtype=jnp.int32)[None, :] % kv_heads
    bias = jnp.where(head_of_row == col_head, 0.0, -jnp.inf).astype(F32)

    def kv_map(b, t, sl_ref):
        nb = jnp.maximum((sl_ref[b] + tc - 1) // tc, 1)
        return (b, jnp.minimum(t, nb - 1), 0)

    row = lambda b, t, sl_ref: (b, 0, 0)
    kernel = functools.partial(_attn_kernel, tc=tc, n_t=n_t, scale=float(head_dim ** -0.5))
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((batch, q_heads, head_dim), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, n_t),
            in_specs=[
                pl.BlockSpec((None, q_heads, head_dim), row),
                pl.BlockSpec((None, q_heads, head_dim), row),
                pl.BlockSpec((None, q_heads, head_dim), row),
                pl.BlockSpec((q_heads, R), lambda b, t, sl_ref: (0, 0)),
                pl.BlockSpec((None, R, head_dim), kv_map),
                pl.BlockSpec((None, R, head_dim), kv_map),
            ],
            out_specs=pl.BlockSpec((None, q_heads, head_dim), row),
            scratch_shapes=[pltpu.VMEM((q_heads, 1), F32), pltpu.VMEM((q_heads, 1), F32),
                            pltpu.VMEM((q_heads, head_dim), F32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **_interpret(),
    )(seq_lens.astype(jnp.int32), q, nk, nv, bias, kc, vc)
    return out.reshape(batch, q_heads * head_dim)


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
    h = (x.astype(F32) + mm(attn, wo).astype(F32)).astype(BF16)

    f = rms_norm(h, ffn_norm)
    probs = jax.nn.softmax(mm(f, w_router).astype(F32), axis=-1)
    weights, ids = jax.lax.top_k(probs, TOP_K)
    weights = (weights / weights.sum(axis=-1, keepdims=True)).astype(BF16)
    out = moe(f, h, ids.astype(jnp.int32), weights, w_gate_up, w_down)
    return out, new_k, new_v
