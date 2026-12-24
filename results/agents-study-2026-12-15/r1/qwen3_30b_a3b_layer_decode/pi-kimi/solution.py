"""Qwen3 MoE decode with grouped Pallas expert matrix multiplications."""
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


def es(spec, a, b):
    return jnp.einsum(spec, a, b, preferred_element_type=F32).astype(BF16)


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


def _expert_kernel(ids_ref, f_ref, weights_ref, wgu_ref, wd_ref, out_ref,
                   batch, tile):
    expert = pl.program_id(0)
    block = pl.program_id(1)
    ids = ids_ref[...]
    count = jnp.sum(ids == expert)
    start = jnp.sum(ids < expert)

    @pl.when(block * tile < count)
    def body():
        local = jnp.arange(tile, dtype=jnp.int32)
        pos = start + block * tile + local
        valid = local < count - block * tile
        begin = start + block * tile
        a = f_ref[pl.dslice(begin, tile), :]
        gu = jnp.dot(a, wgu_ref[expert], preferred_element_type=F32).astype(BF16)
        gate = gu[:, :gu.shape[1] // 2]
        up = gu[:, gu.shape[1] // 2:]
        hidden = (jax.nn.silu(gate) * up).astype(BF16)
        y = jnp.dot(hidden, wd_ref[expert], preferred_element_type=F32).astype(BF16)
        w = jnp.where(valid, weights_ref[pl.dslice(begin, tile)], 0).astype(BF16)
        contribution = (y.astype(F32) * w.astype(F32)[:, None]).astype(BF16)
        out_ref[...] = contribution[None, None]


def experts(f, ids, weights, w_gate_up, w_down):
    batch = f.shape[0]
    flat_ids = ids.reshape(-1)
    order = jnp.argsort(flat_ids, stable=True)
    sorted_ids = flat_ids[order]
    tile = 8
    pad = jnp.zeros((tile, f.shape[1]), dtype=BF16)
    sorted_f = jnp.concatenate([f[order // TOP_K], pad], axis=0)
    sorted_weights = jnp.concatenate(
        [weights.reshape(-1)[order], jnp.zeros(tile, BF16)])
    blocks = (batch + tile - 1) // tile
    out = jnp.empty((w_gate_up.shape[0], blocks, tile, f.shape[1]), dtype=BF16)
    interpret = jax.default_backend() != "tpu"
    out = pl.pallas_call(
        lambda *refs: _expert_kernel(*refs, batch=batch, tile=tile),
        grid=(w_gate_up.shape[0], blocks),
        in_specs=[pl.BlockSpec()] * 5,
        out_specs=pl.BlockSpec(
            (1, 1, tile, f.shape[1]), index_map=lambda e, b: (e, b, 0, 0)),
        out_shape=out,
        interpret=pltpu.InterpretParams() if interpret else None,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        name="grouped_moe",
    )(sorted_ids, sorted_f, sorted_weights, w_gate_up, w_down)
    n = batch * TOP_K
    counts = jnp.sum(flat_ids[None, :] == jnp.arange(w_gate_up.shape[0])[:, None], axis=1)
    starts = jnp.concatenate([jnp.zeros(1, jnp.int32), jnp.cumsum(counts)[:-1]])
    local = jnp.arange(n) - starts[sorted_ids]
    source = sorted_ids * (blocks * tile) + local
    sorted_contributions = out.reshape(-1, f.shape[1])[source].astype(BF16)
    inverse = jnp.argsort(order, stable=True)
    contributions = sorted_contributions[inverse].reshape(batch, TOP_K, -1)
    # The reference accumulates contributions in ascending expert-id order.
    slot_order = jnp.argsort(ids, axis=-1, stable=True)
    ordered = jnp.take_along_axis(contributions, slot_order[..., None], axis=1)
    total = jnp.zeros_like(f)
    for slot in range(TOP_K):
        total = (total + ordered[:, slot]).astype(BF16)
    return total


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate_up, w_down):
    batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[1] // head_dim
    group = q_heads // kv_heads
    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, q_heads, head_dim)
    k = mm(a, wk).reshape(batch, kv_heads, head_dim)
    v = mm(a, wv).reshape(batch, kv_heads, head_dim)
    q, k = rms_norm(q, q_norm), rms_norm(k, k_norm)
    q, new_k = rope(q, seq_lens), rope(k, seq_lens)
    new_v = v

    keys = jnp.concatenate([k_cache, new_k[:, None]], axis=1)
    values = jnp.concatenate([v_cache, new_v[:, None]], axis=1)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    visible = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)
    qg = q.reshape(batch, kv_heads, group, head_dim)
    scores = (es("bkgd,bckd->bkgc", qg, keys) * head_dim ** -0.5).astype(BF16)
    scores = jnp.where(visible[:, None, None, :], scores, -jnp.inf)
    probs = jax.nn.softmax(scores.astype(F32), axis=-1).astype(BF16)
    attn = es("bkgc,bckd->bkgd", probs, values)
    h = (x + mm(attn.reshape(batch, q_heads * head_dim), wo)).astype(BF16)

    f = rms_norm(h, ffn_norm)
    probs = jax.nn.softmax(mm(f, w_router).astype(F32), axis=-1)
    weights, ids = jax.lax.top_k(probs, TOP_K)
    weights = (weights / weights.sum(axis=-1, keepdims=True)).astype(BF16)
    moe = experts(f, ids, weights, w_gate_up, w_down)
    return (h + moe).astype(BF16), new_k, new_v
