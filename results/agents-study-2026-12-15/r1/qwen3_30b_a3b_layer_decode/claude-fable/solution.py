"""Qwen3-MoE decode layer for TPU v7x: XLA for the small projections, two Pallas kernels for the
KV-cache attention (one cache row per grid step, fused scores/softmax/context) and for the MoE
(data-dependent expert weight streaming: only routed experts are fetched, in ascending id order)."""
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
VMEM_LIMIT = 56 * 1024 * 1024


def _interp():
    if jax.default_backend() != "tpu":
        return {"interpret": pltpu.InterpretParams()}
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


# ----------------------------------------------------------------------------- attention kernel
def _attn_kernel(seq_ref, q_ref, sx_ref, k_ref, v_ref, o_ref, pn_ref, *, capacity, kv_heads,
                 group, head_dim):
    b = pl.program_id(0)
    n = seq_ref[b]
    scale = head_dim ** -0.5
    visible = jax.lax.broadcasted_iota(jnp.int32, (group, capacity), 1) < n
    for kv in range(kv_heads):
        lo, hi = kv * head_dim, (kv + 1) * head_dim
        r0, r1 = kv * group, (kv + 1) * group
        qk = q_ref[0, r0:r1, :].astype(BF16)                          # [g, d]
        s = jax.lax.dot_general(qk, k_ref[0, :, lo:hi], (((1,), (1,)), ((), ())),
                                preferred_element_type=F32)           # [g, c]
        s = (s.astype(BF16).astype(F32) * scale).astype(BF16).astype(F32)
        s = jnp.where(visible, s, NEG)
        sx = sx_ref[0, r0:r1, :]                                      # [g, 128]: new token in lane 0
        m = jnp.maximum(jnp.max(s, axis=1, keepdims=True), jnp.max(sx, axis=1, keepdims=True))
        p = jnp.exp(s - m)
        px = jnp.exp(sx - m)
        inv = 1.0 / (jnp.sum(p, axis=1, keepdims=True) + jnp.sum(px, axis=1, keepdims=True))
        pb = (p * inv).astype(BF16)
        o_ref[0, r0:r1, :] = jnp.dot(pb, v_ref[0, :, lo:hi], preferred_element_type=F32)
        pn_ref[0, r0:r1, :] = px * inv


def _attention(q, new_k, new_v, k_cache, v_cache, seq_lens):
    batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = q.shape[1]
    group = q_heads // kv_heads
    kd = kv_heads * head_dim
    scale = head_dim ** -0.5
    k2 = k_cache.reshape(batch, capacity, kd)
    v2 = v_cache.reshape(batch, capacity, kd)
    cap = -(-capacity // 128) * 128
    if cap != capacity:  # small odd capacities only; padded slots are masked like unused ones
        k2 = jnp.pad(k2, ((0, 0), (0, cap - capacity), (0, 0)))
        v2 = jnp.pad(v2, ((0, 0), (0, cap - capacity), (0, 0)))

    # Score of the new token itself (bf16 rounding points as for cached positions), in lane 0.
    qg = q.reshape(batch, kv_heads, group, head_dim)
    s_new = jnp.einsum("bkgd,bkd->bkg", qg, new_k, preferred_element_type=F32)
    s_new = (s_new.astype(BF16).astype(F32) * scale).astype(BF16).astype(F32)
    s_new = s_new.reshape(batch, q_heads, 1)
    lane0 = jnp.arange(128)[None, None, :] == 0
    sx = jnp.where(lane0, s_new, NEG).astype(F32)                     # [b, 32, 128]

    kernel = functools.partial(_attn_kernel, capacity=cap, kv_heads=kv_heads, group=group,
                               head_dim=head_dim)
    row = lambda b, s: (b, 0, 0)
    ctx, pn = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch,),
            in_specs=[
                pl.BlockSpec((1, q_heads, head_dim), row),
                pl.BlockSpec((1, q_heads, 128), row),
                pl.BlockSpec((1, cap, kd), row),
                pl.BlockSpec((1, cap, kd), row),
            ],
            out_specs=[
                pl.BlockSpec((1, q_heads, head_dim), row),
                pl.BlockSpec((1, q_heads, 128), row),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((batch, q_heads, head_dim), F32),
            jax.ShapeDtypeStruct((batch, q_heads, 128), F32),
        ],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=VMEM_LIMIT),
        **_interp(),
    )(seq_lens.astype(jnp.int32), q.astype(F32), sx, k2, v2)
    pn = pn[:, :, :1].astype(BF16).astype(F32)                        # [b, 32, 1]
    nv = jnp.repeat(new_v.astype(F32), group, axis=1)                 # [b, 32, d]
    return (ctx + pn * nv).astype(BF16)


# ----------------------------------------------------------------------------------- MoE kernel
def _moe_kernel(eid_ref, nused_ref, f_ref, w_ref, wgu_ref, wd_ref, o_ref, acc_ref, *, n_slots,
                inter):
    i = pl.program_id(0)

    @pl.when(i == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    @pl.when(i < nused_ref[0])
    def _():
        gu = jnp.dot(f_ref[...], wgu_ref[0], preferred_element_type=F32)
        gu = gu.astype(BF16).astype(F32)
        gate = gu[:, :inter]
        up = gu[:, inter:]
        act = (gate * (1.0 / (1.0 + jnp.exp(-gate)))).astype(BF16).astype(F32)
        hidden = (act * up).astype(BF16)
        y = jnp.dot(hidden, wd_ref[0], preferred_element_type=F32).astype(BF16).astype(F32)
        w = jnp.max(w_ref[0], axis=1, keepdims=True)                 # [pb, 1] (lanes are equal)
        contrib = (y * w).astype(BF16).astype(F32)
        acc_ref[...] = (acc_ref[...] + contrib).astype(BF16).astype(F32)

    @pl.when(i == n_slots - 1)
    def _():
        o_ref[...] = acc_ref[...].astype(BF16)


def _moe(f, ids, weights, w_gate_up, w_down):
    batch, hidden = f.shape
    n_exp, _, gate_up = w_gate_up.shape
    inter = gate_up // 2
    n_slots = min(batch * TOP_K, n_exp)

    # Dense routing weights [experts, tokens]; zero where a token did not select the expert.
    onehot = ids[:, :, None] == jnp.arange(n_exp, dtype=ids.dtype)[None, None, :]   # [b, 8, E]
    wdense = jnp.sum(jnp.where(onehot, weights.astype(F32)[:, :, None], 0.0), axis=1)  # [b, E]
    used = jnp.any(onehot, axis=(0, 1))                                               # [E]
    n_used = jnp.sum(used.astype(jnp.int32))
    # Ascending list of used expert ids, padded with the last used id (no refetch, no compute).
    rank = jnp.cumsum(used.astype(jnp.int32)) - 1
    slot = jnp.arange(n_slots, dtype=jnp.int32)
    hit = used[None, :] & (rank[None, :] == slot[:, None])                            # [S, E]
    eids = jnp.sum(jnp.where(hit, jnp.arange(n_exp, dtype=jnp.int32)[None, :], 0), axis=1)
    last = jnp.max(jnp.where(used, jnp.arange(n_exp, dtype=jnp.int32), 0))
    eids = jnp.where(slot < n_used, eids, last).astype(jnp.int32)

    pb = -(-batch // 8) * 8
    wcol = wdense.T                                                                   # [E, b]
    if pb != batch:
        f = jnp.pad(f, ((0, pb - batch), (0, 0)))
        wcol = jnp.pad(wcol, ((0, 0), (0, pb - batch)))
    wcol = jnp.broadcast_to(wcol[:, :, None], (n_exp, pb, 128))                      # [E, pb, 128]

    kernel = functools.partial(_moe_kernel, n_slots=n_slots, inter=inter)
    whole = lambda i, e, n: (0, 0)
    by_expert = lambda i, e, n: (e[i], 0, 0)
    out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(n_slots,),
            in_specs=[
                pl.BlockSpec((pb, hidden), whole),
                pl.BlockSpec((1, pb, 128), by_expert),
                pl.BlockSpec((1, hidden, gate_up), by_expert),
                pl.BlockSpec((1, inter, hidden), by_expert),
            ],
            out_specs=pl.BlockSpec((pb, hidden), whole),
            scratch_shapes=[pltpu.VMEM((pb, hidden), F32)],
        ),
        out_shape=jax.ShapeDtypeStruct((pb, hidden), BF16),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=VMEM_LIMIT),
        **_interp(),
    )(eids, n_used.reshape(1), f, wcol, w_gate_up, w_down)
    return out[:batch]


# ------------------------------------------------------------------------------------------ run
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

    attn = _attention(q, new_k, new_v, k_cache, v_cache, seq_lens)
    h = (x + mm(attn.reshape(batch, q_heads * head_dim), wo)).astype(BF16)

    f = rms_norm(h, ffn_norm)
    probs = jax.nn.softmax(mm(f, w_router).astype(F32), axis=-1)
    weights, ids = jax.lax.top_k(probs, TOP_K)
    weights = (weights / weights.sum(axis=-1, keepdims=True)).astype(BF16)
    moe = _moe(f, ids, weights, w_gate_up, w_down)
    return (h + moe).astype(BF16), new_k, new_v
