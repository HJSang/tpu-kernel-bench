"""TPU implementation with pipelined, fused FFN and streaming LM-head argmax."""
import functools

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
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1])
    angle = positions[..., None, None].astype(F32) * inv_freq
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def mm(a, w):
    return jnp.dot(a, w, precision=HIGHEST, preferred_element_type=F32)


def es(spec, a, b):
    return jnp.einsum(spec, a, b, precision=HIGHEST, preferred_element_type=F32)


def _ffn_kernel(f_ref, residual_ref, gate_ref, up_ref, down_ref, out_ref, acc_ref,
                block_n):
    f = f_ref[...]
    acc_ref[...] = jnp.zeros(acc_ref.shape, F32)

    def body(g, u, d, acc):
        gate = jnp.dot(f, g[...], precision=HIGHEST, preferred_element_type=F32)
        up = jnp.dot(f, u[...], precision=HIGHEST, preferred_element_type=F32)
        a = jax.nn.silu(gate) * up
        acc[...] += jnp.dot(a, d[...], precision=HIGHEST, preferred_element_type=F32)

    spec = pl.BlockSpec((f.shape[1], block_n), lambda n: (0, n))
    down_spec = pl.BlockSpec((block_n, f.shape[1]), lambda n: (n, 0))
    pltpu.emit_pipeline(
        body, grid=(gate_ref.shape[1] // block_n,),
        in_specs=[spec, spec, down_spec],
    )(gate_ref, up_ref, down_ref, scratches=[acc_ref])
    out_ref[...] = residual_ref[...] + acc_ref[...]


def fused_ffn(f, residual, gate, up, down, block_n):
    shape = f.shape
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_ffn_kernel, block_n=block_n),
        out_shape=jax.ShapeDtypeStruct(shape, F32),
        in_specs=[pl.BlockSpec(), pl.BlockSpec()] + [
            pl.BlockSpec(memory_space=pl.ANY) for _ in range(3)],
        out_specs=pl.BlockSpec(),
        scratch_shapes=[pltpu.VMEM(shape, F32)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        **kwargs,
    )(f, residual, gate, up, down)


def _lm_kernel(h_ref, w_ref, out_ref, best_ref, index_ref, block_n):
    h = h_ref[...]
    best_ref[...] = jnp.full(h.shape[:1], -jnp.inf, F32)
    index_ref[...] = jnp.zeros(h.shape[:1], jnp.int32)

    def body(w, best, index):
        logits = jnp.dot(h, w[...], precision=HIGHEST, preferred_element_type=F32)
        local_best = jnp.max(logits, axis=1)
        local_index = jnp.argmax(logits, axis=1).astype(jnp.int32)
        local_index += pl.program_id(0).astype(jnp.int32) * block_n
        take = local_best > best[...]
        index[...] = jnp.where(take, local_index, index[...])
        best[...] = jnp.maximum(best[...], local_best)

    pltpu.emit_pipeline(
        body, grid=(w_ref.shape[1] // block_n,),
        in_specs=[pl.BlockSpec((h.shape[1], block_n), lambda n: (0, n))],
    )(w_ref, scratches=[best_ref, index_ref])
    out_ref[...] = index_ref[...]


def streaming_argmax(h, w, block_n):
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_lm_kernel, block_n=block_n),
        out_shape=jax.ShapeDtypeStruct(h.shape[:1], jnp.int32),
        in_specs=[pl.BlockSpec(), pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(),
        scratch_shapes=[pltpu.VMEM(h.shape[:1], F32),
                        pltpu.VMEM(h.shape[:1], jnp.int32)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        **kwargs,
    )(h, w)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    rows = x.shape[1]
    hidden_size = x.shape[-1]
    intermediate = w_gate.shape[-1]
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
        a = rms_norm(h, attn_norm[l])
        q = rope(mm(a, wq[l]).reshape(batch, rows, q_heads, head_dim), positions)
        k = rope(mm(a, wk[l]).reshape(batch, rows, kv_heads, head_dim), positions).astype(BF16)
        v = mm(a, wv[l]).reshape(batch, rows, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        qg = q.reshape(batch, rows, kv_heads, group, head_dim)
        if batch == 1:
            keys = jnp.concatenate([k_cache[l], k], axis=1)
            values = jnp.concatenate([v_cache[l], v], axis=1)
            scores = es("btkgd,bckd->bkgtc", qg, keys) * head_dim ** -0.5
            p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
            attn = es("bkgtc,bckd->btkgd", p, values)
        else:
            cached_scores = es("btkgd,bckd->bkgtc", qg, k_cache[l])
            new_scores = es("btkgd,bckd->bkgtc", qg, k)
            scores = jnp.concatenate([cached_scores, new_scores], axis=-1) * head_dim ** -0.5
            p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
            attn = es("bkgtc,bckd->btkgd", p[..., :capacity], v_cache[l])
            attn += es("bkgtc,bckd->btkgd", p[..., capacity:], v)
        h = h + mm(attn.reshape(batch, rows, q_heads * head_dim), wo[l])

        f = rms_norm(h, ffn_norm[l])
        if jax.default_backend() == "tpu":
            block_n = 512 if intermediate % 512 == 0 else 128
        else:
            block_n = intermediate  # One tile avoids device-specific DMA tiling in interpretation.
        h = fused_ffn(f.reshape(-1, hidden_size), h.reshape(-1, hidden_size),
                      w_gate[l], w_up[l], w_down[l], block_n).reshape(h.shape)

    hidden = rms_norm(h, final_norm)
    flat_hidden = hidden.reshape(-1, hidden_size)
    if jax.default_backend() == "tpu":
        if lm_head.shape[1] % 512 == 0:
            tokens = streaming_argmax(flat_hidden, lm_head, 512).reshape(batch, rows)
        else:
            tokens = jnp.argmax(mm(flat_hidden, lm_head), axis=-1).astype(jnp.int32).reshape(batch, rows)
    else:
        tokens = streaming_argmax(flat_hidden, lm_head, lm_head.shape[1]).reshape(batch, rows)
    return hidden, tokens, jnp.stack(new_k), jnp.stack(new_v)
