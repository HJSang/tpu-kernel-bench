"""Llama 3.1 decoder layer with cache-native Pallas decode attention."""
import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def inv_freq(dim):
    j = jnp.arange(0, dim, 2, dtype=F32)
    inv = 1.0 / (THETA ** (j / dim))
    wavelen = 2.0 * jnp.pi / inv
    scaled = jnp.where(wavelen > 8192.0, inv / 8.0, inv)
    smooth = (8192.0 / wavelen - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled / 8.0 + smooth * scaled
    return jnp.where((wavelen >= 2048.0) & (wavelen <= 8192.0), smoothed, scaled)


def rope(x, positions):
    angle = positions.astype(F32)[..., None] * inv_freq(x.shape[-1])[None, None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _attention_kernel(lengths, q_ref, new_k_ref, new_v_ref,
                      k_cache_ref, v_cache_ref, out_ref,
                      k_bufs, v_bufs, k_sems, v_sems, *, block_c):
    b = pl.program_id(0)
    h = pl.program_id(1)
    length = lengths[b]
    blocks = (length + block_c - 1) // block_c
    q = q_ref[...]
    nk = new_k_ref[...]
    nv = new_v_ref[...]

    def copy_kv(i, buf):
        start = i * block_c
        pltpu.make_async_copy(
            k_cache_ref.at[b, pl.dslice(start, block_c), h, :],
            k_bufs.at[buf], k_sems.at[buf]).start()
        pltpu.make_async_copy(
            v_cache_ref.at[b, pl.dslice(start, block_c), h, :],
            v_bufs.at[buf], v_sems.at[buf]).start()

    @pl.when(blocks > 0)
    def prefetch_first():
        copy_kv(0, 0)

    def update(state, scores, values):
        acc, running_l, running_m = state
        scores = (scores.astype(BF16) * 0.08838834764831845).astype(BF16).astype(F32)
        block_m = jnp.max(scores, axis=1)
        next_m = jnp.maximum(running_m, block_m)
        alpha = jnp.exp(running_m - next_m)
        p = jnp.exp(scores - next_m[:, None])
        next_l = alpha * running_l + jnp.sum(p, axis=1)
        next_acc = alpha[:, None] * acc + jnp.dot(
            p.astype(BF16), values, preferred_element_type=F32)
        return next_acc, next_l, next_m

    def body(i, state):
        next_i = i + 1

        @pl.when(next_i < blocks)
        def prefetch_next():
            copy_kv(next_i, next_i % 2)

        buf = i % 2
        pltpu.make_async_copy(k_bufs.at[buf], k_bufs.at[buf],
                              k_sems.at[buf]).wait()
        pltpu.make_async_copy(v_bufs.at[buf], v_bufs.at[buf],
                              v_sems.at[buf]).wait()
        k = k_bufs[buf]
        v = v_bufs[buf]
        scores = jnp.dot(q, k.T, preferred_element_type=F32)
        columns = i * block_c + jax.lax.broadcasted_iota(
            jnp.int32, scores.shape, 1)
        scores = jnp.where(columns < length, scores, -jnp.inf)
        return update(state, scores, v)

    init = (jnp.zeros((q.shape[0], q.shape[1]), F32),
            jnp.zeros((q.shape[0],), F32),
            jnp.full((q.shape[0],), -jnp.inf, F32))
    state = jax.lax.fori_loop(0, blocks, body, init)
    new_scores = jnp.dot(q, nk.T, preferred_element_type=F32)
    state = update(state, new_scores, nv)
    acc, running_l, _ = state
    out_ref[...] = (acc / running_l[:, None]).astype(out_ref.dtype)


def flash_decode(q, new_k, new_v, seq_lens, k_cache, v_cache, block_c=None):
    batch, q_heads, dim = q.shape
    if block_c is None:
        block_c = min(512, k_cache.shape[1])
    kv_heads = new_k.shape[1]
    group = q_heads // kv_heads
    q4 = q.reshape(batch, q_heads, 1, dim)
    nk4 = new_k.reshape(batch, kv_heads, 1, dim)
    nv4 = new_v.reshape(batch, kv_heads, 1, dim)
    q_spec = pl.BlockSpec((None, group, None, dim),
                          lambda b, h, _: (b, h, 0, 0))
    kv_spec = pl.BlockSpec((None, 1, None, dim),
                           lambda b, h, _: (b, h, 0, 0))
    out = pl.pallas_call(
        functools.partial(_attention_kernel, block_c=block_c),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[q_spec, kv_spec, kv_spec,
                      pl.BlockSpec(memory_space=pl.ANY),
                      pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=q_spec,
            grid=(batch, kv_heads),
            scratch_shapes=[pltpu.VMEM((2, block_c, dim), BF16),
                            pltpu.VMEM((2, block_c, dim), BF16),
                            pltpu.SemaphoreType.DMA((2,)),
                            pltpu.SemaphoreType.DMA((2,))]),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=32 * 1024 * 1024),
        out_shape=jax.ShapeDtypeStruct(q4.shape, BF16),
        interpret=(pltpu.InterpretParams()
                   if jax.default_backend() != "tpu" else None),
        name="llama_decode_attention")(
            seq_lens, q4, nk4, nv4, k_cache, v_cache)
    return out.reshape(batch, q_heads, dim)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, 1, q_heads, dim), positions)[:, 0]
    k = rope(mm(a, wk).reshape(batch, 1, kv_heads, dim), positions)[:, 0]
    v = mm(a, wv).reshape(batch, kv_heads, dim)
    if batch >= 64 or capacity <= 64:
        attn = flash_decode(q, k, v, seq_lens, k_cache, v_cache)
    else:
        # XLA is already excellent for the smaller caches; avoid risking their
        # tightly bandwidth-bound total layer time.
        keys = jnp.concatenate([k_cache, k[:, None]], axis=1)
        values = jnp.concatenate([v_cache, v[:, None]], axis=1)
        qg = q.reshape(batch, kv_heads, q_heads // kv_heads, dim)
        scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys,
                            preferred_element_type=F32)
        scores = (scores.astype(BF16) * dim ** -0.5).astype(BF16)
        visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
        mask = jnp.concatenate(
            [visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
        p = jax.nn.softmax(
            jnp.where(mask, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
        attn = jnp.einsum("bkgc,bckd->bkgd", p, values,
                          preferred_element_type=F32).astype(BF16).reshape(
                              batch, q_heads, dim)
    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
