"""Single-token Qwen3 MoE layer, with an expert-major TPU weight stream."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np


BF16 = jnp.bfloat16
F32 = jnp.float32
TOP_K = 8
ROWS = 16


def _project(x, w):
    return jnp.matmul(x, w, preferred_element_type=F32).astype(BF16)


def _norm(x, weight):
    x = x.astype(F32)
    scale = lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    return (x * scale).astype(BF16) * weight


def _rotate(x, cos, sin):
    a, b = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)


def _attention(q, k, v, k_cache, v_cache, seq_lens):
    batch, capacity, kv_heads, dim = k_cache.shape
    heads = q.shape[1]
    group = heads // kv_heads
    width = kv_heads * dim
    q = q.reshape(batch, kv_heads, group, dim)

    # Keep the cache in its input layout. One dot per sequence processes all
    # heads, with each query zero outside its KV head's 128-column interval.
    diagonal = jnp.eye(kv_heads, dtype=BF16)
    queries = (q[:, :, :, None, :] * diagonal[None, :, None, :, None])
    queries = queries.reshape(batch, heads, width)
    valid = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    keys = jnp.where(valid[:, :, None], k_cache.reshape(batch, capacity, width), 0)
    cached = _project(queries, keys.swapaxes(1, 2))
    cached = jnp.where(valid[:, None, :], cached, -jnp.inf)

    # Handle the new token separately to leave the large dots tile-aligned.
    current = jnp.sum(q.astype(F32) * k[:, :, None, :].astype(F32), axis=-1)
    current = current.reshape(batch, heads, 1).astype(BF16)
    scores = jnp.concatenate((cached, current), axis=-1)
    scaled = (scores.astype(F32) * (dim ** -0.5)).astype(BF16)
    probs = jax.nn.softmax(scaled.astype(F32), axis=-1).astype(BF16)

    values = jnp.where(valid[:, :, None], v_cache.reshape(batch, capacity, width), 0)
    context = jnp.matmul(probs[:, :, :capacity], values, preferred_element_type=F32)
    # Extract only the diagonal blocks, then finish the fp32 accumulation.
    context = jnp.stack([
        context[:, i * group:(i + 1) * group, i * dim:(i + 1) * dim]
        for i in range(kv_heads)
    ], axis=1)
    last = probs[:, :, -1].reshape(batch, kv_heads, group, 1)
    context += last.astype(F32) * v[:, :, None, :].astype(F32)
    return context.astype(BF16).reshape(batch, heads * dim)


def _expert_kernel(expert_ids, x_ref, gu_ref, down_ref, out_ref, hidden_ref):
    # Each program has a complete expert in VMEM. Slice the output channels
    # so the vector working set stays small and reduction dimensions stay whole.
    del expert_ids
    x = x_ref[...]

    def gate_up(i, _):
        cols = pl.ds(i * 256, 256)
        up_cols = pl.ds(i * 256 + hidden_ref.shape[1], 256)
        gate = _project(x, gu_ref[:, cols])
        up = _project(x, gu_ref[:, up_cols])
        hidden_ref[:, cols] = (jax.nn.silu(gate.astype(F32)) * up.astype(F32)).astype(BF16)

    lax.fori_loop(0, hidden_ref.shape[1] // 256, gate_up, None)
    hidden = hidden_ref[...]

    def down(i, _):
        cols = pl.ds(i * 512, 512)
        out_ref[:, cols] = _project(hidden, down_ref[:, cols])

    lax.fori_loop(0, out_ref.shape[1] // 512, down, None)


def _dispatch(f, ids, num_experts):
    # Number each expert's tokens in batch order. Use consecutive blocks of
    # ROWS for popular experts, with no upper bound on load below batch size.
    batch, width = f.shape
    chosen = jnp.any(ids[:, :, None] == jnp.arange(num_experts), axis=1)
    prefix = jnp.cumsum(chosen, axis=0, dtype=jnp.int32)
    rank = jnp.take_along_axis(prefix, ids, axis=1) - 1
    blocks = (batch + ROWS - 1) // ROWS
    live = (prefix[-1, :, None] > ROWS * jnp.arange(blocks)).reshape(-1)
    # At most one partially filled block per expert. Every other block
    # consumes ROWS distinct assignments. top_k breaks ties by lower index.
    limit = min(ids.size, num_experts + ids.size // ROWS, live.size)
    _, order = lax.top_k(live.astype(jnp.int32), limit)
    expert_ids = order // blocks
    block_ids = jnp.cumsum(live, dtype=jnp.int32) - 1
    dest = block_ids[ids * blocks + rank // ROWS] * ROWS + rank % ROWS
    rows = jnp.zeros(limit * ROWS, jnp.int32).at[dest].set(
        jnp.arange(batch)[:, None], unique_indices=True)
    return f[rows].reshape(limit, ROWS, width), expert_ids, block_ids[-1] + 1, dest


def _experts(f, ids, weights, w_gate_up, w_down):
    ids, weights = lax.sort_key_val(ids, weights, dimension=-1)
    packed, experts, count, dest = _dispatch(f, ids, w_gate_up.shape[0])
    _, intermediate, width = w_down.shape

    def token_block(i, expert_ids):
        return i, 0, 0

    def expert_block(i, expert_ids):
        return expert_ids[i], 0, 0

    io = pl.BlockSpec((None, ROWS, width), token_block)
    # Double-buffered weights use 18 MiB, activations and scratch < 1 MiB.
    output = pl.pallas_call(
        _expert_kernel,
        out_shape=jax.ShapeDtypeStruct(packed.shape, BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(count,),
            in_specs=[
                io,
                pl.BlockSpec((None, width, intermediate * 2), expert_block),
                pl.BlockSpec((None, intermediate, width), expert_block),
            ],
            out_specs=io,
            scratch_shapes=[pltpu.VMEM((ROWS, intermediate), BF16)],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(experts, packed, w_gate_up, w_down)
    y = output.reshape(-1, width)[dest]
    contributions = (y.astype(F32) * weights[:, :, None].astype(F32)).astype(BF16)
    total = contributions[:, 0]
    for i in range(1, TOP_K):
        total = (total + contributions[:, i]).astype(BF16)
    return total


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate_up, w_down):
    batch, _, kv_heads, dim = k_cache.shape
    a = _norm(x, attn_norm)
    q = _norm(_project(a, wq).reshape(batch, -1, dim), q_norm)
    k = _norm(_project(a, wk).reshape(batch, kv_heads, dim), k_norm)
    new_v = _project(a, wv).reshape(batch, kv_heads, dim)

    exponent = np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    inv_freq = np.float32(1) / np.float32(1000000) ** exponent
    angles = seq_lens.astype(F32)[:, None, None] * jnp.asarray(inv_freq)
    cos, sin = jnp.cos(angles).astype(BF16), jnp.sin(angles).astype(BF16)
    q, new_k = _rotate(q, cos, sin), _rotate(k, cos, sin)
    attn = _attention(q, new_k, new_v, k_cache, v_cache, seq_lens)
    h = (x + _project(attn, wo)).astype(BF16)

    f = _norm(h, ffn_norm)
    probs = jax.nn.softmax(_project(f, w_router).astype(F32), axis=-1)
    weights, ids = lax.top_k(probs, TOP_K)
    weights = (weights / weights.sum(axis=-1, keepdims=True)).astype(BF16)
    moe = _experts(f, ids, weights, w_gate_up, w_down)
    return (h + moe).astype(BF16), new_k, new_v
