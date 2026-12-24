"""Sparse routed-expert implementation of the gpt-oss decode layer."""
import math
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.megablox import gmm as megablox
import jax.experimental.pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def ragged_mm(a, w, group_sizes):
    if jax.default_backend() == "tpu":
        tile_m = 8 if a.shape[0] <= 32 else 32
        return megablox.fun(a, w, group_sizes, preferred_element_type=F32,
                            tiling=(tile_m, 128, 128), interpret=False)
    return jax.lax.ragged_dot(a, w, group_sizes, preferred_element_type=F32)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (weight * y).astype(BF16)


def rope(x, positions):
    j = jnp.arange(32, dtype=F32)
    correction = lambda rotations: 64 * math.log(4096 / (rotations * 2 * math.pi)) / (2 * math.log(150000))
    low, high = max(correction(32), 0.0), min(correction(1), 63.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    pos_freqs = 150000.0 ** (2 * j / 64)
    inv = (1.0 - ramp) / pos_freqs + ramp / (32.0 * pos_freqs)
    angle = positions.astype(F32)[:, None] * inv[None, :]
    factor = 1.0 + 0.1 * math.log(32.0)
    cos = (factor * jnp.cos(angle)).astype(BF16)[:, None, :]
    sin = (factor * jnp.sin(angle)).astype(BF16)[:, None, :]
    first, second = x[..., :32], x[..., 32:]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


def _flash_kernel(q_ref, k_ref, v_ref, new_k_ref, new_v_ref, sinks_ref, seq_ref, out_ref):
    b = pl.program_id(0)
    h = pl.program_id(1)
    q = q_ref[b, h]
    seq = seq_ref[b]
    m = jnp.full((8,), -jnp.inf, F32)
    d = jnp.zeros((8,), F32)
    acc = jnp.zeros((8, 64), F32)
    block_size = min(128, k_ref.shape[1])

    def block_body(i, state):
        m, d, acc = state
        start = i * block_size
        keys = k_ref[b, pl.ds(start, block_size), h, :]
        values = v_ref[b, pl.ds(start, block_size), h, :]
        scores = jnp.dot(q, keys.T, preferred_element_type=F32).astype(BF16)
        scores = (scores * jnp.asarray(0.125, BF16)).astype(F32)
        valid = start + jnp.arange(block_size) < seq
        scores = jnp.where(valid[None, :], scores, -jnp.inf)
        new_m = jnp.maximum(m, jnp.max(scores, axis=1))
        alpha = jnp.exp(m - new_m)
        p = jnp.exp(scores - new_m[:, None])
        acc = acc * alpha[:, None] + jnp.dot(p.astype(BF16), values, preferred_element_type=F32)
        d = d * alpha + jnp.sum(p, axis=1)
        return new_m, d, acc

    m, d, acc = jax.lax.fori_loop(0, pl.cdiv(seq, block_size), block_body, (m, d, acc))
    nk = new_k_ref[b, h]
    nv = new_v_ref[b, h]
    ns = jnp.dot(q, nk[:, None], preferred_element_type=F32)[:, 0].astype(BF16)
    ns = (ns * jnp.asarray(0.125, BF16)).astype(F32)
    sink = sinks_ref[pl.ds(h * 8, 8)].astype(F32)
    new_m = jnp.maximum(jnp.maximum(m, ns), sink)
    alpha = jnp.exp(m - new_m)
    pn = jnp.exp(ns - new_m)
    ps = jnp.exp(sink - new_m)
    acc = acc * alpha[:, None] + pn[:, None] * nv.astype(F32)[None, :]
    d = d * alpha + pn + ps
    out_ref[b, h] = (acc / d[:, None]).astype(BF16)


def flash_attention(q, k_cache, v_cache, k, v, sinks, seq_lens):
    batch = q.shape[0]
    qg = q.reshape(batch, 8, 8, 64)
    out = pl.pallas_call(
        _flash_kernel,
        out_shape=jax.ShapeDtypeStruct((batch, 8, 8, 64), BF16),
        grid=(batch, 8),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        name="decode_attention",
    )(qg, k_cache, v_cache, k, v, sinks, seq_lens)
    return out.reshape(batch, 4096)


def run(x, seq_lens, k_cache, v_cache, input_norm, post_attention_norm,
        wq, bq, wk, bk, wv, bv, sinks, wo, bo, router_weight, router_bias,
        w_gate_up, b_gate_up, w_down, b_down):
    batch, hidden = x.shape
    kv_heads, head_dim = k_cache.shape[-2:]
    q_heads = wq.shape[1] // head_dim
    group = q_heads // kv_heads
    a = rms(x, input_norm)
    q = (mm(a, wq) + bq).reshape(batch, q_heads, head_dim)
    k = (mm(a, wk) + bk).reshape(batch, kv_heads, head_dim)
    v = (mm(a, wv) + bv).reshape(batch, kv_heads, head_dim)
    q, k = rope(q, seq_lens), rope(k, seq_lens)

    attn = flash_attention(q, k_cache, v_cache, k, v, sinks, seq_lens)
    projected = mm(attn, wo) + bo
    residual = x + projected
    z = rms(residual, post_attention_norm)

    logits = mm(z, router_weight) + router_bias
    selected, indices = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(selected.astype(F32), axis=-1).astype(BF16)
    flat_indices = indices.reshape(-1)
    order = jnp.argsort(flat_indices)
    rows = batch * 4
    row_tile = 8 if batch <= 8 else 32
    padded_rows = ((rows + row_tile - 1) // row_tile) * row_tile
    padding = padded_rows - rows
    sorted_experts = jnp.pad(flat_indices[order], (0, padding), constant_values=31)
    token_order = jnp.broadcast_to(jnp.arange(batch)[:, None], (batch, 4)).reshape(-1)[order]
    sorted_tokens = jnp.pad(token_order, (0, padding))
    sorted_weights = jnp.pad(weights.reshape(-1)[order], (0, padding))
    group_sizes = jnp.bincount(flat_indices, length=w_gate_up.shape[0])
    group_sizes = group_sizes.at[-1].add(padding)
    zz = jnp.pad(z[token_order], ((0, padding), (0, 0)))
    gate_up = ragged_mm(zz, w_gate_up, group_sizes).astype(BF16)
    gate_up = gate_up + b_gate_up[sorted_experts]
    gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
    gate = jnp.minimum(gate, 7.0)
    up = jnp.clip(up, -7.0, 7.0)
    gated = (up + 1.0) * gate * jax.nn.sigmoid(gate * 1.702)
    out = ragged_mm(gated, w_down, group_sizes).astype(BF16)
    out = out + b_down[sorted_experts]
    contributions = (out * sorted_weights[:, None]).astype(BF16)
    moe = jnp.zeros_like(z).at[sorted_tokens].add(contributions)
    return residual + moe, k, v
