"""One-token Qwen3-MoE decode with expert-major weight streaming."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np

F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(a, b):
    return jnp.dot(a, b, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    x = x.astype(F32)
    inv = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    return (x * inv).astype(BF16) * weight


def rotate(q, k, positions):
    d = q.shape[-1]
    exponent = np.arange(d // 2, dtype=np.float32) * np.float32(2 / d)
    freq = np.float32(1) / np.float32(1000000) ** exponent
    angle = positions.astype(F32)[:, None, None] * jnp.asarray(freq)
    c = jnp.cos(angle).astype(BF16)
    s = jnp.sin(angle).astype(BF16)

    def apply(x):
        lo, hi = jnp.split(x, 2, axis=-1)
        return jnp.concatenate((lo * c - hi * s, hi * c + lo * s), axis=-1)

    return apply(q), apply(k)


# Tile the columns in VMEM so neither the gate/up nor the down projection
# needs to hold an entire expert's products in vector registers.
GATE_TILE = 256
OUT_TILE = 512


def expert_kernel(active_ref, f_ref, gate_up_ref, down_ref, scale_ref,
                  out_ref, hidden_ref):
    del active_ref  # Used by the HBM index maps.
    first = pl.program_id(0) == 0
    inner, width = down_ref.shape

    @pl.when(first)
    def init():
        out_ref[...] = jnp.zeros(out_ref.shape, BF16)

    @pl.loop(0, inner // GATE_TILE)
    def activate(i):
        col = i * GATE_TILE
        gate = mm(f_ref[...], gate_up_ref[:, pl.ds(col, GATE_TILE)])
        up = mm(f_ref[...], gate_up_ref[:, pl.ds(inner + col, GATE_TILE)])
        act = jax.nn.silu(gate.astype(F32)).astype(BF16)
        hidden_ref[:, pl.ds(col, GATE_TILE)] = (act * up).astype(BF16)

    @pl.loop(0, width // OUT_TILE)
    def project(i):
        cols = pl.ds(i * OUT_TILE, OUT_TILE)
        y = mm(hidden_ref[...], down_ref[:, cols])
        contribution = (y * scale_ref[...]).astype(BF16)
        out_ref[:, cols] = (out_ref[:, cols] + contribution).astype(BF16)


def experts(f, ids, weights, w_gate_up, w_down):
    batch, width = f.shape
    n_experts, inner, _ = w_down.shape

    # A token can visit each expert at most once. The matrix of routing
    # weights has a zero for each unselected (token, expert) pair.
    expert = jnp.arange(n_experts, dtype=jnp.int32)
    selected = ids[:, :, None] == expert
    scales = jnp.where(selected, weights[:, :, None], 0).sum(axis=1, dtype=BF16)
    used = jnp.any(selected, axis=(0, 1))
    # Positive keys order the active experts by increasing id.
    _, active = jax.lax.top_k(jnp.where(used, n_experts - expert, 0),
                              min(ids.size, n_experts))
    count = used.sum(dtype=jnp.int32)

    # Even the largest batch fits in a single MXU tile. Reuse an expert
    # across the batch, keeping f and the running bf16 sum in VMEM.
    rows = max(16, batch)
    if rows > batch:
        f = jnp.pad(f, ((0, rows - batch), (0, 0)))
        scales = jnp.pad(scales, ((0, rows - batch), (0, 0)))
    scales = jnp.broadcast_to(scales.T[:, :, None], (n_experts, rows, OUT_TILE))

    def expert_map(i, active_ref):
        return active_ref[i], 0, 0

    token_spec = pl.BlockSpec((rows, width), lambda i, a: (0, 0))
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(count,),
        in_specs=[
            token_spec,
            pl.BlockSpec((None, width, 2 * inner), expert_map),
            pl.BlockSpec((None, inner, width), expert_map),
            pl.BlockSpec((None, rows, OUT_TILE), expert_map),
        ],
        out_specs=token_spec,
        scratch_shapes=[pltpu.VMEM((rows, inner), BF16)],
    )
    interp = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    out = pl.pallas_call(
        expert_kernel,
        grid_spec=grid,
        out_shape=jax.ShapeDtypeStruct((rows, width), BF16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=interp,
    )(active, f, w_gate_up, w_down, scales)
    return out[:batch]


def attention(q, new_k, new_v, k_cache, v_cache, seq_lens):
    batch, capacity, kv_heads, dim = k_cache.shape
    q = q.reshape(batch, kv_heads, -1, dim)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]

    def valid(cache):
        return jnp.where(visible[:, :, None, None], cache, 0)

    # Keep the current token separate from the large aligned cache arrays.
    scores = jnp.einsum("bhgd,bthd->bhgt", q, valid(k_cache),
                        preferred_element_type=F32)
    last = (q.astype(F32) * new_k[:, :, None, :].astype(F32)).sum(
        axis=-1, keepdims=True)
    raw = jnp.concatenate((scores, last), axis=-1).astype(BF16)
    scaled = (raw.astype(F32) * (dim ** -0.5)).astype(BF16)
    mask = jnp.concatenate((visible, jnp.ones((batch, 1), bool)), axis=1)
    logits = jnp.where(mask[:, None, None, :], scaled.astype(F32), -jnp.inf)
    probs = jax.nn.softmax(logits, axis=-1).astype(BF16)
    context = jnp.einsum("bhgt,bthd->bhgd", probs[..., :-1], valid(v_cache),
                         preferred_element_type=F32)
    context += probs[..., -1:].astype(F32) * new_v[:, :, None, :].astype(F32)
    return context.astype(BF16).reshape(batch, -1)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate_up, w_down):
    batch, _, kv_heads, dim = k_cache.shape
    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, -1, dim)
    k = mm(a, wk).reshape(batch, kv_heads, dim)
    new_v = mm(a, wv).reshape(batch, kv_heads, dim)
    q, new_k = rotate(rms_norm(q, q_norm), rms_norm(k, k_norm), seq_lens)

    context = attention(q, new_k, new_v, k_cache, v_cache, seq_lens)
    h = x + mm(context, wo)
    f = rms_norm(h, ffn_norm)
    probs = jax.nn.softmax(mm(f, w_router).astype(F32), axis=-1)
    weights, ids = jax.lax.top_k(probs, 8)
    weights = (weights / weights.sum(axis=-1, keepdims=True)).astype(BF16)
    moe = experts(f, ids, weights, w_gate_up, w_down)
    return h + moe, new_k, new_v
