"""Dense speculative verification, with a weight-streaming fused LM head."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
ROPE_THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=jnp.int32).astype(F32) * 2.0 / x.shape[-1])
    angle = positions[..., None, None].astype(F32) * inv_freq
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def mm(a, w):
    return jnp.dot(a, w, precision=HIGHEST, preferred_element_type=F32)


def es(spec, a, b):
    return jnp.einsum(spec, a, b, precision=HIGHEST, preferred_element_type=F32)


def _qkv_kernel(x_ref, norm_ref, wq_ref, wk_ref, wv_ref, pos_ref,
                q_out, k_out, v_out):
    a = rms_norm(x_ref[:], norm_ref[:])
    def body(wq_tile, wk_tile, wv_tile, q_tile, k_tile, v_tile):
        q = jnp.dot(a, wq_tile[:], precision=HIGHEST,
                    preferred_element_type=F32)
        k = jnp.dot(a, wk_tile[:], precision=HIGHEST,
                    preferred_element_type=F32)
        v = jnp.dot(a, wv_tile[:], precision=HIGHEST,
                    preferred_element_type=F32)
        d = k.shape[-1] // 2
        q = q.reshape(q.shape[0], -1, d)
        k = k.reshape(k.shape[0], -1, d)
        q_tile[:] = rope(q, pos_ref[:]).reshape(q_tile.shape)
        k_tile[:] = rope(k, pos_ref[:]).astype(BF16).reshape(k_tile.shape)
        v_tile[:] = v.astype(BF16)
    tiles = wk_ref.shape[1] // 128
    pltpu.emit_pipeline(
        body, grid=(tiles,),
        in_specs=(
            pl.BlockSpec((x_ref.shape[1], wq_ref.shape[1] // tiles), lambda i: (0, i)),
            pl.BlockSpec((x_ref.shape[1], 128), lambda i: (0, i)),
            pl.BlockSpec((x_ref.shape[1], 128), lambda i: (0, i)),
        ),
        out_specs=(
            pl.BlockSpec((x_ref.shape[0], wq_ref.shape[1] // tiles), lambda i: (0, i)),
            pl.BlockSpec((x_ref.shape[0], 128), lambda i: (0, i)),
            pl.BlockSpec((x_ref.shape[0], 128), lambda i: (0, i)),
        ),
    )(wq_ref, wk_ref, wv_ref, q_out, k_out, v_out)


def qkv_mm(x, norm, wq, wk, wv, positions, head_dim):
    m, k = x.shape
    original_m = m
    m = (m + 7) // 8 * 8
    if m != original_m:
        x = jnp.pad(x, ((0, m - original_m), (0, 0)))
        positions = jnp.pad(positions, (0, m - original_m))
    kv_tiles = wk.shape[1] // 128
    q_tile = wq.shape[1] // kv_tiles
    shape = jax.ShapeDtypeStruct
    call = pl.pallas_call(
        _qkv_kernel,
        out_shape=(shape((m, wq.shape[1]), F32), shape((m, wk.shape[1]), BF16),
                   shape((m, wk.shape[1]), BF16)),
        in_specs=(
            pl.BlockSpec((m, k)),
            pl.BlockSpec((k,)),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            pl.BlockSpec((m,)),
        ),
        out_specs=(pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),) * 3,
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
    )
    q, k_new, v_new = call(x, norm, wq, wk, wv, positions)
    return q[:original_m], k_new[:original_m], v_new[:original_m]


def _swiglu_kernel(x_ref, norm_ref, gate_ref, up_ref, out_ref):
    a = rms_norm(x_ref[:], norm_ref[:])
    def body(gate_tile, up_tile, out_tile):
        gate = jnp.dot(a, gate_tile[:], precision=HIGHEST,
                       preferred_element_type=F32)
        up = jnp.dot(a, up_tile[:], precision=HIGHEST,
                     preferred_element_type=F32)
        out_tile[:] = jax.nn.silu(gate) * up
    pltpu.emit_pipeline(
        body, grid=(out_ref.shape[1] // 128,),
        in_specs=(pl.BlockSpec((x_ref.shape[1], 128), lambda i: (0, i)),) * 2,
        out_specs=pl.BlockSpec((x_ref.shape[0], 128), lambda i: (0, i)),
    )(gate_ref, up_ref, out_ref)


def swiglu_mm(x, norm, w_gate, w_up):
    m, k = x.shape
    n = w_gate.shape[1]
    original_m = m
    m = (m + 7) // 8 * 8
    if m != original_m:
        x = jnp.pad(x, ((0, m - original_m), (0, 0)))
    call = pl.pallas_call(
        _swiglu_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), F32),
        in_specs=(
            pl.BlockSpec((m, k)),
            pl.BlockSpec((k,)),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
        ),
        out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
    )
    return call(x, norm, w_gate, w_up)[:original_m]


def _mm_add_kernel(x_ref, w_ref, residual_ref, out_ref):
    def body(w_tile, residual_tile, out_tile):
        value = jnp.dot(x_ref[:], w_tile[:], precision=HIGHEST,
                        preferred_element_type=F32)
        out_tile[:] = value + residual_tile[:]
    pltpu.emit_pipeline(
        body, grid=(w_ref.shape[1] // 128,),
        in_specs=(
            pl.BlockSpec((x_ref.shape[1], 128), lambda i: (0, i)),
            pl.BlockSpec((x_ref.shape[0], 128), lambda i: (0, i)),
        ),
        out_specs=pl.BlockSpec((x_ref.shape[0], 128), lambda i: (0, i)),
    )(w_ref, residual_ref, out_ref)


def mm_add(x, w, residual):
    m, k = x.shape
    n = w.shape[1]
    original_m = m
    m = (m + 7) // 8 * 8
    if m != original_m:
        x = jnp.pad(x, ((0, m - original_m), (0, 0)))
        residual = jnp.pad(residual, ((0, m - original_m), (0, 0)))
    call = pl.pallas_call(
        _mm_add_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), F32),
        in_specs=(
            pl.BlockSpec((m, k)),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
        ),
        out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
    )
    return call(x, w, residual)[:original_m]


def _lm_kernel(x_ref, w_ref, max_ref, idx_ref):
    def body(w_tile, max_tile, idx_tile):
        logits = jnp.dot(x_ref[:], w_tile[:], precision=HIGHEST,
                         preferred_element_type=F32)
        m = logits.shape[0]
        max_tile[0] = jnp.broadcast_to(jnp.max(logits, axis=-1)[:, None], (m, 128))
        idx_tile[0] = jnp.broadcast_to(jnp.argmax(logits, axis=-1).astype(jnp.int32)[:, None],
                                       (m, 128))
    pltpu.emit_pipeline(
        body, grid=(w_ref.shape[1] // 128,),
        in_specs=pl.BlockSpec((x_ref.shape[1], 128), lambda i: (0, i)),
        out_specs=(pl.BlockSpec((1, x_ref.shape[0], 128), lambda i: (i, 0, 0)),) * 2,
    )(w_ref, max_ref, idx_ref)


def lm_tokens(hidden, lm_head):
    m, k = hidden.shape
    original_m = m
    n = lm_head.shape[1]
    padded_m = (m + 7) // 8 * 8
    if padded_m != m:
        hidden = jnp.pad(hidden, ((0, padded_m - m), (0, 0)))
        m = padded_m
    tiles = n // 128
    shape = jax.ShapeDtypeStruct
    call = pl.pallas_call(
        _lm_kernel,
        out_shape=(shape((tiles, m, 128), F32), shape((tiles, m, 128), jnp.int32)),
        in_specs=(
            pl.BlockSpec((m, k)),
            pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
        ),
        out_specs=(pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),) * 2,
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
    )
    maxima, indices = call(hidden, lm_head)
    maxima = maxima[:, :, 0].T
    indices = indices[:, :, 0].T
    best = jnp.argmax(maxima, axis=-1)
    local = jnp.take_along_axis(indices, best[:, None], axis=-1)[:, 0]
    return (best * 128 + local).astype(jnp.int32)[:original_m]


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    rows = x.shape[1]
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    positions = seq_lens[:, None] + jnp.arange(rows)[None, :]
    cached = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    causal = jnp.tril(jnp.ones((rows, rows), bool))
    mask = jnp.concatenate([jnp.broadcast_to(cached[:, None, :], (batch, rows, capacity)),
                            jnp.broadcast_to(causal[None], (batch, rows, rows))], axis=-1)
    mask = mask[:, None, None]
    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        if (jax.default_backend() == "tpu" and wk.shape[2] % 128 == 0
                and wq.shape[2] % (wk.shape[2] // 128) == 0):
            q, k, v = qkv_mm(h.reshape(batch * rows, -1), attn_norm[l],
                             wq[l], wk[l], wv[l], positions.reshape(-1), head_dim)
            q = q.reshape(batch, rows, q_heads, head_dim)
            k = k.reshape(batch, rows, kv_heads, head_dim)
            v = v.reshape(batch, rows, kv_heads, head_dim)
        else:
            a = rms_norm(h, attn_norm[l])
            q = rope(mm(a, wq[l]).reshape(batch, rows, q_heads, head_dim), positions)
            k = rope(mm(a, wk[l]).reshape(batch, rows, kv_heads, head_dim), positions).astype(BF16)
            v = mm(a, wv[l]).reshape(batch, rows, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)
        qg = q.reshape(batch, rows, kv_heads, group, head_dim)
        cached_scores = es("btkgd,bckd->bkgtc", qg, k_cache[l])
        new_scores = es("btkgd,brkd->bkgtr", qg, k)
        scores = jnp.concatenate([cached_scores, new_scores], axis=-1) * head_dim ** -0.5
        p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
        attn = es("bkgtc,bckd->btkgd", p[..., :capacity], v_cache[l])
        attn += es("bkgtr,brkd->btkgd", p[..., capacity:], v)
        if (jax.default_backend() == "tpu" and q_heads * head_dim % 128 == 0
                and h.shape[-1] % 128 == 0):
            h = mm_add(attn.reshape(batch * rows, q_heads * head_dim), wo[l],
                       h.reshape(batch * rows, -1)).reshape(h.shape)
        else:
            h = h + mm(attn.reshape(batch, rows, q_heads * head_dim), wo[l])
        if (jax.default_backend() == "tpu" and h.shape[-1] % 128 == 0
                and w_gate.shape[2] % 128 == 0):
            gated = swiglu_mm(h.reshape(batch * rows, -1), ffn_norm[l], w_gate[l], w_up[l])
            gated = gated.reshape(batch, rows, -1)
        else:
            f = rms_norm(h, ffn_norm[l])
            gated = jax.nn.silu(mm(f, w_gate[l])) * mm(f, w_up[l])
        if (jax.default_backend() == "tpu" and gated.shape[-1] % 128 == 0
                and h.shape[-1] % 128 == 0):
            h = mm_add(gated.reshape(batch * rows, -1), w_down[l],
                       h.reshape(batch * rows, -1)).reshape(h.shape)
        else:
            h = h + mm(gated, w_down[l])

    hidden = rms_norm(h, final_norm)
    flat = hidden.reshape(batch * rows, -1)
    if (jax.default_backend() == "tpu" and hidden.shape[-1] % 128 == 0
            and lm_head.shape[1] % 128 == 0):
        tokens = lm_tokens(flat, lm_head).reshape(batch, rows)
    else:
        tokens = jnp.argmax(mm(flat, lm_head), axis=-1).astype(jnp.int32).reshape(batch, rows)
    return hidden, tokens, jnp.stack(new_k), jnp.stack(new_v)
