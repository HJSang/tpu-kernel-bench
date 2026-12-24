"""Qwen3-MoE decode layer: XLA projections + Pallas flash-decode attention + Pallas routed-expert streaming."""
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
NEG = -1e30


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


# ---------------------------------------------------------------- attention
def _attn_kernel(lens_ref, q_ref, nk_ref, nv_ref, k_ref, v_ref, o_ref, m_sc, l_sc, acc_sc,
                 *, tc, nj, kv_heads, group, hd, scale):
    b = pl.program_id(0)
    j = pl.program_id(1)
    length = lens_ref[b]

    @pl.when(j == 0)
    def _():
        m_sc[...] = jnp.full(m_sc.shape, NEG, F32)
        l_sc[...] = jnp.zeros(l_sc.shape, F32)
        acc_sc[...] = jnp.zeros(acc_sc.shape, F32)

    def update(kh, s, p_src_v, valid):
        # s: [group, n] f32 scores (already rounded like the reference), valid: mask or None
        rows = slice(kh * group, (kh + 1) * group)
        m_prev = m_sc[rows, :]
        if valid is not None:
            s = jnp.where(valid, s, NEG)
        m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m_prev - m_new)
        p = jnp.exp(s - m_new)
        if valid is not None:
            p = jnp.where(valid, p, 0.0)
        l_sc[rows, :] = alpha * l_sc[rows, :] + jnp.sum(p, axis=1, keepdims=True)
        m_sc[rows, :] = m_new
        return alpha, p

    @pl.when(j * tc < length)
    def _():
        pos = j * tc + jax.lax.broadcasted_iota(jnp.int32, (group, tc), 1)
        valid = pos < length
        for kh in range(kv_heads):
            rows = slice(kh * group, (kh + 1) * group)
            cols = slice(kh * hd, (kh + 1) * hd)
            q = q_ref[0, rows, :]                      # [group, hd] bf16
            k = k_ref[0, :, cols]                      # [tc, hd] bf16
            s = jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())), preferred_element_type=F32)
            s = (s.astype(BF16).astype(F32) * scale).astype(BF16).astype(F32)
            alpha, p = update(kh, s, None, valid)
            v = v_ref[0, :, cols]
            pv = jnp.dot(p.astype(BF16), v, preferred_element_type=F32)
            acc_sc[rows, :] = alpha * acc_sc[rows, :] + pv

    @pl.when(j == nj - 1)
    def _():
        for kh in range(kv_heads):
            rows = slice(kh * group, (kh + 1) * group)
            q = q_ref[0, rows, :].astype(F32)          # [group, hd]
            nk = nk_ref[0, kh:kh + 1, :].astype(F32)   # [1, hd]
            nv = nv_ref[0, kh:kh + 1, :].astype(F32)
            s = jnp.sum(q * nk, axis=1, keepdims=True)  # [group, 1]
            s = (s.astype(BF16).astype(F32) * scale).astype(BF16).astype(F32)
            alpha, p = update(kh, s, None, None)
            pb = p.astype(BF16).astype(F32)
            acc = alpha * acc_sc[rows, :] + pb * nv
            o_ref[0, rows, :] = (acc / l_sc[rows, :]).astype(o_ref.dtype)


def attention(q, new_k, new_v, k_cache, v_cache, seq_lens):
    batch, capacity, kv_heads, hd = k_cache.shape
    q_heads = q.shape[1]
    group = q_heads // kv_heads
    tc = min(capacity, 1024)
    assert capacity % tc == 0
    nj = capacity // tc
    kc = k_cache.reshape(batch, capacity, kv_heads * hd)
    vc = v_cache.reshape(batch, capacity, kv_heads * hd)

    def kv_map(b, j, lens):
        last = jnp.maximum(lens[b] - 1, 0) // tc
        return (b, jnp.minimum(j, last), 0)

    kernel = functools.partial(_attn_kernel, tc=tc, nj=nj, kv_heads=kv_heads, group=group, hd=hd,
                               scale=float(hd) ** -0.5)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((batch, q_heads, hd), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, nj),
            in_specs=[
                pl.BlockSpec((1, q_heads, hd), lambda b, j, lens: (b, 0, 0)),
                pl.BlockSpec((1, kv_heads, hd), lambda b, j, lens: (b, 0, 0)),
                pl.BlockSpec((1, kv_heads, hd), lambda b, j, lens: (b, 0, 0)),
                pl.BlockSpec((1, tc, kv_heads * hd), kv_map),
                pl.BlockSpec((1, tc, kv_heads * hd), kv_map),
            ],
            out_specs=pl.BlockSpec((1, q_heads, hd), lambda b, j, lens: (b, 0, 0)),
            scratch_shapes=[pltpu.VMEM((q_heads, 1), F32), pltpu.VMEM((q_heads, 1), F32),
                            pltpu.VMEM((q_heads, hd), F32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"), vmem_limit_bytes=48 * 1024 * 1024),
        **_interp(),
    )(seq_lens, q, new_k, new_v, kc, vc)


# ---------------------------------------------------------------- experts
def _moe_kernel(eids_ref, nact_ref, f_ref, w_ref, h_ref, wgu_ref, wd_ref, o_ref, acc_sc, *, inter):
    i = pl.program_id(0)

    @pl.when(i == 0)
    def _():
        acc_sc[...] = jnp.zeros(acc_sc.shape, F32)

    @pl.when(i < nact_ref[0])
    def _():
        e = eids_ref[i]
        f = f_ref[...]
        gu = jnp.dot(f, wgu_ref[0], preferred_element_type=F32).astype(BF16).astype(F32)
        gate, up = gu[:, :inter], gu[:, inter:]
        act = (gate * jax.nn.sigmoid(gate)).astype(BF16).astype(F32)
        hidden = (act * up).astype(BF16)
        y = jnp.dot(hidden, wd_ref[0], preferred_element_type=F32).astype(BF16).astype(F32)
        wmat = w_ref[...]
        lane = jax.lax.broadcasted_iota(jnp.int32, wmat.shape, 1)
        wcol = jnp.sum(jnp.where(lane == e, wmat, 0.0), axis=1, keepdims=True)  # [T,1] f32 (bf16 values)
        contrib = (y * wcol).astype(BF16).astype(F32)
        acc_sc[...] = (acc_sc[...] + contrib).astype(BF16).astype(F32)

    @pl.when(i == pl.num_programs(0) - 1)
    def _():
        o_ref[...] = (h_ref[...].astype(F32) + acc_sc[...]).astype(o_ref.dtype)


def moe(f, h, wdense, eids, nact, w_gate_up, w_down):
    tokens, hidden = f.shape
    experts, _, gu_dim = w_gate_up.shape
    inter = w_down.shape[1]
    kernel = functools.partial(_moe_kernel, inter=inter)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(experts,),
            in_specs=[
                pl.BlockSpec((tokens, hidden), lambda i, e, n: (0, 0)),
                pl.BlockSpec((tokens, experts), lambda i, e, n: (0, 0)),
                pl.BlockSpec((tokens, hidden), lambda i, e, n: (0, 0)),
                pl.BlockSpec((1, hidden, gu_dim), lambda i, e, n: (e[i], 0, 0)),
                pl.BlockSpec((1, inter, hidden), lambda i, e, n: (e[i], 0, 0)),
            ],
            out_specs=pl.BlockSpec((tokens, hidden), lambda i, e, n: (0, 0)),
            scratch_shapes=[pltpu.VMEM((tokens, hidden), F32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=48 * 1024 * 1024),
        **_interp(),
    )(eids, nact, f, wdense, h, w_gate_up, w_down)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate_up, w_down):
    batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[1] // head_dim
    experts = w_gate_up.shape[0]
    seq_lens = seq_lens.astype(jnp.int32)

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

    onehot = ids[:, :, None] == jnp.arange(experts, dtype=ids.dtype)[None, None, :]  # [T,K,E]
    wdense = jnp.sum(jnp.where(onehot, weights[:, :, None].astype(F32), 0.0), axis=1)  # [T,E]
    active = jnp.any(onehot, axis=(0, 1))
    nact = jnp.sum(active.astype(jnp.int32))
    ar = jnp.arange(experts, dtype=jnp.int32)
    order = jnp.sort(jnp.where(active, ar, experts + ar)) % experts  # active experts ascending first
    eids = order[jnp.minimum(ar, nact - 1)].astype(jnp.int32)

    out = moe(f, h, wdense, eids, nact.reshape(1), w_gate_up, w_down)
    return out, new_k, new_v
