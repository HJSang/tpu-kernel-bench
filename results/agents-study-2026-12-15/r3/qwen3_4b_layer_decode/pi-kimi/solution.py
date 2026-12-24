import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def rope(x, positions):
    dim = x.shape[-1]
    j = jnp.arange(0, dim, 2, dtype=F32)
    freq = 1.0 / (THETA ** (j / dim))
    angle = positions.astype(F32)[..., None] * freq[None, None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = dim // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _attention_kernel(seq_ref, q_ref, nk_ref, nv_ref, kc_ref, vc_ref, o_ref,
                      kbuf, vbuf, ksem, vsem, block_c, capacity):
    b = pl.program_id(0)
    h = pl.program_id(1)
    q = q_ref[...].astype(BF16)
    nk = nk_ref[0, :].astype(BF16)
    nv = nv_ref[0, :].astype(BF16)
    n = seq_ref[b] + 1

    m0 = jnp.full((4, 128), -jnp.inf, F32)
    l0 = jnp.zeros((4, 128), F32)
    o0 = jnp.zeros((4, 128), F32)
    nblocks = (n + block_c - 1) // block_c

    def descriptors(start, buf):
        load_start = jnp.minimum(start, capacity - block_c)
        kc = pltpu.make_async_copy(
            kc_ref.at[b, pl.dslice(load_start, block_c), h, :],
            kbuf.at[buf], ksem.at[buf])
        vc = pltpu.make_async_copy(
            vc_ref.at[b, pl.dslice(load_start, block_c), h, :],
            vbuf.at[buf], vsem.at[buf])
        return kc, vc

    kc, vc = descriptors(0, 0)
    kc.start()
    vc.start()

    def body(i, state):
        m, l, o, buf = state
        start = i * block_c

        @pl.when(i + 1 < nblocks)
        def prefetch():
            next_kc, next_vc = descriptors(start + block_c, 1 - buf)
            next_kc.start()
            next_vc.start()

        kc, vc = descriptors(start, buf)
        kc.wait()
        vc.wait()
        k = kbuf[buf]
        v = vbuf[buf]
        cols = start + jax.lax.broadcasted_iota(jnp.int32, (block_c, 1), 0)
        k = jnp.where(cols == seq_ref[b], nk[None, :], k)
        v = jnp.where(cols == seq_ref[b], nv[None, :], v)
        s = jnp.dot(q, k.T, preferred_element_type=F32)
        s = (s.astype(BF16) * (128.0 ** -0.5)).astype(BF16).astype(F32)
        visible = start + jax.lax.broadcasted_iota(jnp.int32, s.shape, 1) < n
        s = jnp.where(visible, s, -jnp.inf)
        mc = jnp.max(s, axis=1, keepdims=True)
        mn = jnp.maximum(m[:, :1], mc)
        mnb = jnp.broadcast_to(mn, m.shape)
        alpha = jnp.exp(m - mnb)
        p = jnp.exp(s - mn)
        l = l * alpha + jnp.broadcast_to(jnp.sum(p, axis=1, keepdims=True), l.shape)
        o = o * alpha + jnp.dot(p.astype(BF16), v, preferred_element_type=F32)
        return mnb, l, o, 1 - buf

    m, l, o, _ = jax.lax.fori_loop(0, nblocks, body, (m0, l0, o0, 0))
    o_ref[...] = (o / l).astype(BF16)


def attention(q, seq_lens, k_cache, v_cache, new_k, new_v):
    batch, capacity, kv_heads, dim = k_cache.shape
    group = q.shape[1] // kv_heads
    assert group == 4 and dim == 128
    block_c = 64 if capacity == 64 else 256
    qr = q.reshape(batch, kv_heads, group, 1, dim).astype(F32)
    out_shape = jax.ShapeDtypeStruct(qr.shape, BF16)
    nkr = new_k.reshape(batch, kv_heads, 1, dim).astype(F32)
    nvr = new_v.reshape(batch, kv_heads, 1, dim).astype(F32)
    qspec = pl.BlockSpec((None, None, group, None, dim),
                         lambda b, h, *_: (b, h, 0, 0, 0))
    nspec = pl.BlockSpec((None, 1, None, dim),
                         lambda b, h, *_: (b, h, 0, 0))
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    kernel = functools.partial(_attention_kernel, block_c=block_c, capacity=capacity)
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[qspec, nspec, nspec, anyspec, anyspec],
            out_specs=[qspec],
            grid=(batch, kv_heads),
            scratch_shapes=[pltpu.VMEM((2, block_c, dim), BF16),
                            pltpu.VMEM((2, block_c, dim), BF16),
                            pltpu.SemaphoreType.DMA((2,)),
                            pltpu.SemaphoreType.DMA((2,))],
        ),
        out_shape=[out_shape],
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
        name="decode_attention",
    )
    return call(seq_lens, qr, nkr, nvr, k_cache, v_cache)[0].reshape(q.shape)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, 1, q_heads, dim)
    k = mm(a, wk).reshape(batch, 1, kv_heads, dim)
    v = mm(a, wv).reshape(batch, kv_heads, dim)
    q = rope(rms_norm(q, q_norm), positions)[:, 0]
    k = rope(rms_norm(k, k_norm), positions)[:, 0]
    attn = attention(q, seq_lens, k_cache, v_cache, k, v)
    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
