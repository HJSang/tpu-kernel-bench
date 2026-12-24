"""Qwen3-30B-A3B decode layer for TPU v7x.

XLA does the small dense prelude (norms, Q/K/V projections, RoPE, router, top-8). Two Pallas kernels do
the memory-bound parts:
  * attention: one grid step per request, the request's K and V cache slabs are streamed HBM->VMEM exactly
    once (no concat / transpose copies), two-pass softmax in VMEM with the contract's bf16 rounding points;
  * MoE: one grid step per *selected* expert (ascending id, chosen through scalar-prefetched block
    indices), the expert's gate/up and down weights are streamed once and applied to the whole batch;
    unselected tokens have routing weight 0, so the bf16 accumulation order is the contract's.
"""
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
VMEM_LIMIT = 48 * 1024 * 1024


def _interpret():
    return {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}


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


def _round(x):
    return x.astype(BF16).astype(F32)


# ----------------------------------------------------------------------------------------------------------
# Attention over the cache: grid over requests, whole [capacity, kv_heads*head_dim] K/V slabs in VMEM.
# ----------------------------------------------------------------------------------------------------------
def _attn_kernel(seq_ref, q_ref, sn_ref, k_ref, v_ref, ctx_ref, pn_ref, *, cap, kv_heads, group, head_dim):
    n = seq_ref[pl.program_id(0)]
    valid = jax.lax.broadcasted_iota(jnp.int32, (group, cap), 1) < n
    scale = head_dim ** -0.5
    reps = cap // 128
    for k in range(kv_heads):
        rows = slice(k * group, (k + 1) * group)
        lanes = slice(k * head_dim, (k + 1) * head_dim)
        qk = q_ref[0, rows, :].astype(BF16)                                   # [group, d]
        kk = k_ref[0, :, lanes]                                               # [cap, d] bf16
        s = jax.lax.dot_general(qk, kk, (((1,), (1,)), ((), ())), preferred_element_type=F32)  # [group, cap]
        s = _round(_round(s) * scale)
        s = jnp.where(valid, s, NEG)
        sn = sn_ref[0, rows, :]                                               # [group, 128], lanes equal
        m = jnp.maximum(jnp.max(s, axis=1)[:, None], sn)                      # [group, 128], lanes equal
        e = jnp.exp(s - jnp.tile(m, (1, reps)))                               # masked slots -> exactly 0
        en = jnp.exp(sn - m)                                                  # [group, 128]
        den = jnp.sum(e, axis=1)[:, None] + en                                # [group, 128], lanes equal
        p = (e / jnp.tile(den, (1, reps))).astype(BF16)
        vk = v_ref[0, :, lanes]                                               # [cap, d] bf16
        ctx_ref[0, rows, :] = jnp.dot(p, vk, preferred_element_type=F32)      # [group, d]
        pn_ref[0, rows, :] = en / den


def _attention(seq_lens, q, s_new, kc, vc, kv_heads, group, head_dim):
    batch, cap, width = kc.shape
    q_heads = kv_heads * group
    small = pl.BlockSpec((1, q_heads, head_dim), lambda b, seq: (b, 0, 0))
    slab = pl.BlockSpec((1, cap, width), lambda b, seq: (b, 0, 0))
    kernel = functools.partial(_attn_kernel, cap=cap, kv_heads=kv_heads, group=group, head_dim=head_dim)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch,),
            in_specs=[small, small, slab, slab],
            out_specs=[small, small],
        ),
        out_shape=[jax.ShapeDtypeStruct((batch, q_heads, head_dim), F32)] * 2,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=VMEM_LIMIT),
        **_interpret(),
    )(seq_lens, q, s_new, kc, vc)


# ----------------------------------------------------------------------------------------------------------
# MoE: grid over the selected experts in ascending id order; weights streamed by scalar-prefetched index.
# ----------------------------------------------------------------------------------------------------------
def _moe_kernel(eid_ref, nv_ref, f_ref, w_ref, wgu_ref, wd_ref, out_ref, acc_ref, *, steps, inter):
    i = pl.program_id(0)

    @pl.when(i == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    @pl.when(i < nv_ref[0])
    def _():
        gu = jnp.dot(f_ref[...], wgu_ref[0], preferred_element_type=F32)      # [bp, 2*inter]
        gate = _round(gu[:, :inter])
        up = _round(gu[:, inter:])
        act = _round(gate / (1.0 + jnp.exp(-gate)))
        hidden = (act * up).astype(BF16)
        y = _round(jnp.dot(hidden, wd_ref[0], preferred_element_type=F32))    # [bp, hidden]
        w = jnp.tile(w_ref[0], (1, y.shape[1] // 128))                        # [bp, hidden]
        acc_ref[...] = _round(acc_ref[...] + _round(y * w))

    @pl.when(i == steps - 1)
    def _():
        out_ref[...] = acc_ref[...]


def _moe(eid, nv, f, wtab, w_gate_up, w_down):
    steps = eid.shape[0]
    bp, hidden = f.shape
    experts, _, gate_up = w_gate_up.shape
    inter = gate_up // 2
    whole = pl.BlockSpec((bp, hidden), lambda i, e, n: (0, 0))
    kernel = functools.partial(_moe_kernel, steps=steps, inter=inter)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(steps,),
            in_specs=[
                whole,
                pl.BlockSpec((1, bp, 128), lambda i, e, n: (e[i], 0, 0)),
                pl.BlockSpec((1, hidden, gate_up), lambda i, e, n: (e[i], 0, 0)),
                pl.BlockSpec((1, inter, hidden), lambda i, e, n: (e[i], 0, 0)),
            ],
            out_specs=whole,
            scratch_shapes=[pltpu.VMEM((bp, hidden), F32)],
        ),
        out_shape=jax.ShapeDtypeStruct((bp, hidden), F32),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=VMEM_LIMIT),
        **_interpret(),
    )(eid, nv, f, wtab, w_gate_up, w_down)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate_up, w_down):
    batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[1] // head_dim
    group = q_heads // kv_heads
    experts = w_gate_up.shape[0]
    seq_lens = seq_lens.astype(jnp.int32)

    # ---- prelude (XLA) ----
    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, q_heads, head_dim)
    k = mm(a, wk).reshape(batch, kv_heads, head_dim)
    v = mm(a, wv).reshape(batch, kv_heads, head_dim)
    q, k = rms_norm(q, q_norm), rms_norm(k, k_norm)
    q, new_k = rope(q, seq_lens), rope(k, seq_lens)
    new_v = v

    # score of the new token against itself, with the contract's two bf16 roundings
    qg = q.reshape(batch, kv_heads, group, head_dim)
    s_new = jnp.einsum("bkgd,bkd->bkg", qg, new_k, preferred_element_type=F32).astype(BF16)
    s_new = _round(s_new.astype(F32) * head_dim ** -0.5).reshape(batch, q_heads)
    s_new = jnp.broadcast_to(s_new[:, :, None], (batch, q_heads, head_dim))

    # ---- attention over the cache (Pallas) ----
    kc = k_cache.reshape(batch, capacity, kv_heads * head_dim)
    vc = v_cache.reshape(batch, capacity, kv_heads * head_dim)
    cap = -(-capacity // 128) * 128
    if cap != capacity:  # small correctness shapes only; padded slots are masked by seq_lens
        kc = jnp.pad(kc, ((0, 0), (0, cap - capacity), (0, 0)))
        vc = jnp.pad(vc, ((0, 0), (0, cap - capacity), (0, 0)))
    ctx, p_new = _attention(seq_lens, q.astype(F32), s_new, kc, vc, kv_heads, group, head_dim)
    p_new = p_new[:, :, :1].astype(BF16).astype(F32).reshape(batch, kv_heads, group, 1)
    attn = ctx.reshape(batch, kv_heads, group, head_dim) + p_new * new_v.astype(F32)[:, :, None, :]
    attn = attn.astype(BF16)
    h = (x + mm(attn.reshape(batch, q_heads * head_dim), wo)).astype(BF16)

    # ---- router (XLA) ----
    f = rms_norm(h, ffn_norm)
    probs = jax.nn.softmax(mm(f, w_router).astype(F32), axis=-1)
    weights, ids = jax.lax.top_k(probs, TOP_K)
    weights = (weights / weights.sum(axis=-1, keepdims=True)).astype(BF16).astype(F32)

    bp = -(-batch // 8) * 8
    steps = min(experts, TOP_K * batch)
    expert_ids = jnp.arange(experts, dtype=jnp.int32)
    onehot = ids[:, :, None] == expert_ids[None, None, :]                     # [batch, 8, experts]
    dense_w = jnp.sum(jnp.where(onehot, weights[:, :, None], 0.0), axis=1)    # [batch, experts]
    used = jnp.any(onehot, axis=(0, 1))                                       # [experts]
    rank = jnp.cumsum(used.astype(jnp.int32)) - 1
    nv = jnp.sum(used.astype(jnp.int32))
    step_ids = jnp.arange(steps, dtype=jnp.int32)
    hit = used[None, :] & (rank[None, :] == step_ids[:, None])                # [steps, experts]
    eid = jnp.sum(jnp.where(hit, expert_ids[None, :], 0), axis=1)
    last = jnp.max(jnp.where(used, expert_ids, 0))
    eid = jnp.where(step_ids < nv, eid, last).astype(jnp.int32)              # padding repeats: no refetch

    wtab = dense_w.T                                                          # [experts, batch]
    fp = f
    if bp != batch:
        wtab = jnp.pad(wtab, ((0, 0), (0, bp - batch)))
        fp = jnp.pad(f, ((0, bp - batch), (0, 0)))
    wtab = jnp.broadcast_to(wtab[:, :, None], (experts, bp, 128))

    # ---- experts (Pallas) ----
    moe = _moe(eid, nv.reshape(1).astype(jnp.int32), fp, wtab, w_gate_up, w_down)[:batch]
    out = (h.astype(F32) + moe).astype(BF16)
    return out, new_k, new_v
