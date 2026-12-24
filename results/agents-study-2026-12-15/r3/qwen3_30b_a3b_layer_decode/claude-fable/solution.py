"""Qwen3-MoE decode layer for TPU v7x: XLA for the small dense parts, two Pallas kernels for the
cache attention (per request, masked, lane-major scores) and the MoE experts (data-dependent weight
streaming: only the experts that some token selected are fetched, each once, for the whole batch)."""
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
GROUP = 8  # query heads per KV head (one sublane tile)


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


def _interpret():
    return {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}


def _round(x):
    return x.astype(BF16).astype(F32)


# ----------------------------------------------------------------------------------------------
# Attention over the cache: one grid step per request.
# ----------------------------------------------------------------------------------------------
def _attn_kernel(seq_ref, q_ref, nk_ref, nv_ref, k_ref, v_ref, o_ref, *, kv_heads, head_dim, cap):
    n = seq_ref[pl.program_id(0)]
    visible = jax.lax.broadcasted_iota(jnp.int32, (GROUP, cap), 1) < n
    scale = head_dim ** -0.5
    for kv in range(kv_heads):
        rows = slice(kv * GROUP, (kv + 1) * GROUP)
        cols = slice(kv * head_dim, (kv + 1) * head_dim)
        qf = q_ref[0, rows, :]                                  # [8, d] f32 holding bf16 values
        q = qf.astype(BF16)
        s = jax.lax.dot_general(q, k_ref[0, :, cols], (((1,), (1,)), ((), ())),
                                preferred_element_type=F32)     # [8, cap]
        s = _round(_round(s) * scale)
        s = jnp.where(visible, s, NEG)
        # the new token (its own rounded key/value), kept out of the cache blocks
        sn = jnp.sum(qf * nk_ref[0, rows, :], axis=1, keepdims=True)
        sn = _round(_round(sn) * scale)                         # [8, 1]
        m = jnp.maximum(jnp.max(s, axis=1, keepdims=True), sn)
        e = jnp.exp(s - m)
        en = jnp.exp(sn - m)
        inv = 1.0 / (jnp.sum(e, axis=1, keepdims=True) + en)
        p = (e * inv).astype(BF16)
        pn = _round(en * inv)
        a = jnp.dot(p, v_ref[0, :, cols], preferred_element_type=F32)   # [8, d]
        a = a + pn * nv_ref[0, rows, :]
        o_ref[0, rows, :] = _round(a)


def _attention(q, new_k, new_v, seq_lens, k_cache, v_cache):
    batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = q.shape[1]
    kv_dim = kv_heads * head_dim
    kc = k_cache.reshape(batch, capacity, kv_dim)
    vc = v_cache.reshape(batch, capacity, kv_dim)
    cap = -(-capacity // 128) * 128
    if cap != capacity:  # small correctness shapes only; padded slots are masked like poison
        pad = ((0, 0), (0, cap - capacity), (0, 0))
        kc, vc = jnp.pad(kc, pad), jnp.pad(vc, pad)
    # small per-request operands travel as f32 (exact) so every 8-row access is one whole tile
    q = q.astype(F32)
    nk = jnp.repeat(new_k.astype(F32), GROUP, axis=1)   # [b, 32, d]
    nv = jnp.repeat(new_v.astype(F32), GROUP, axis=1)

    small = pl.BlockSpec((1, q_heads, head_dim), lambda b, s: (b, 0, 0))
    big = pl.BlockSpec((1, cap, kv_dim), lambda b, s: (b, 0, 0))
    return pl.pallas_call(
        functools.partial(_attn_kernel, kv_heads=kv_heads, head_dim=head_dim, cap=cap),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(batch,),
            in_specs=[small, small, small, big, big],
            out_specs=small),
        out_shape=jax.ShapeDtypeStruct((batch, q_heads, head_dim), F32),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
        **_interpret(),
    )(seq_lens.astype(jnp.int32), q, nk, nv, kc, vc).astype(BF16)


# ----------------------------------------------------------------------------------------------
# MoE experts: one grid step per *used* expert (ascending id), weights streamed by scalar prefetch.
# ----------------------------------------------------------------------------------------------
def _moe_kernel(eid_ref, n_ref, f_ref, w_ref, gu_ref, dn_ref, o_ref, *, inter):
    i = pl.program_id(0)

    @pl.when(i == 0)
    def _():
        o_ref[...] = jnp.zeros_like(o_ref)

    @pl.when(i < n_ref[0])
    def _():
        f = f_ref[...]                                                        # [bp, hidden] bf16
        gate = _round(jnp.dot(f, gu_ref[0, :, :inter], preferred_element_type=F32))
        up = _round(jnp.dot(f, gu_ref[0, :, inter:], preferred_element_type=F32))
        silu = _round(gate * jax.nn.sigmoid(gate))
        hidden = (silu * up).astype(BF16)
        y = _round(jnp.dot(hidden, dn_ref[0], preferred_element_type=F32))  # [bp, hidden]
        w = jnp.max(w_ref[0], axis=1, keepdims=True)            # [bp, 1], 0 if unrouted
        contribution = _round(y * w)
        o_ref[...] = _round(o_ref[...] + contribution)   # bf16 running sum, held in f32


def _experts(f, ids, weights, w_gate_up, w_down):
    batch, hidden = f.shape
    n_exp, _, gate_up = w_gate_up.shape
    inter = gate_up // 2
    slots = min(n_exp, batch * TOP_K)
    bp = -(-batch // 8) * 8

    expert_ids = jnp.arange(n_exp, dtype=jnp.int32)
    onehot = ids[:, :, None] == expert_ids[None, None, :]                    # [b, k, e]
    dense = jnp.sum(jnp.where(onehot, weights.astype(F32)[:, :, None], 0.0), axis=1)   # [b, e]
    used = jnp.any(onehot, axis=(0, 1))                                      # [e]
    n_used = jnp.sum(used.astype(jnp.int32))
    rank = jnp.cumsum(used.astype(jnp.int32)) - 1
    slot_ids = jnp.arange(slots, dtype=jnp.int32)
    sel = (rank[None, :] == slot_ids[:, None]) & used[None, :]               # [slots, e]
    eids = jnp.sum(jnp.where(sel, expert_ids[None, :], 0), axis=1)
    last = jnp.max(jnp.where(used, expert_ids, 0))
    eids = jnp.where(slot_ids < n_used, eids, last).astype(jnp.int32)        # repeats: no refetch
    wslot = jnp.einsum("se,be->sb", sel.astype(F32), dense)                  # [slots, b], exact
    if bp != batch:
        wslot = jnp.pad(wslot, ((0, 0), (0, bp - batch)))
        f = jnp.pad(f, ((0, bp - batch), (0, 0)))
    wslot = jnp.broadcast_to(wslot[:, :, None], (slots, bp, 128))   # bf16 values in f32

    moe = pl.pallas_call(
        functools.partial(_moe_kernel, inter=inter),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2, grid=(slots,),
            in_specs=[
                pl.BlockSpec((bp, hidden), lambda i, e, n: (0, 0)),
                pl.BlockSpec((1, bp, 128), lambda i, e, n: (i, 0, 0)),
                pl.BlockSpec((1, hidden, gate_up), lambda i, e, n: (e[i], 0, 0)),
                pl.BlockSpec((1, inter, hidden), lambda i, e, n: (e[i], 0, 0)),
            ],
            out_specs=pl.BlockSpec((bp, hidden), lambda i, e, n: (0, 0))),
        out_shape=jax.ShapeDtypeStruct((bp, hidden), F32),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
        **_interpret(),
    )(eids, n_used.reshape(1).astype(jnp.int32), f, wslot, w_gate_up, w_down)
    return moe[:batch].astype(BF16)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate_up, w_down):
    batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[1] // head_dim
    assert q_heads == kv_heads * GROUP
    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, q_heads, head_dim)
    k = mm(a, wk).reshape(batch, kv_heads, head_dim)
    v = mm(a, wv).reshape(batch, kv_heads, head_dim)
    q, k = rms_norm(q, q_norm), rms_norm(k, k_norm)
    q, new_k = rope(q, seq_lens), rope(k, seq_lens)
    new_v = v

    attn = _attention(q, new_k, new_v, seq_lens, k_cache, v_cache)
    h = (x + mm(attn.reshape(batch, q_heads * head_dim), wo)).astype(BF16)

    f = rms_norm(h, ffn_norm)
    probs = jax.nn.softmax(mm(f, w_router).astype(F32), axis=-1)
    weights, ids = jax.lax.top_k(probs, TOP_K)
    weights = (weights / weights.sum(axis=-1, keepdims=True)).astype(BF16)
    moe = _experts(f, ids, weights, w_gate_up, w_down)
    return (h + moe).astype(BF16), new_k, new_v
