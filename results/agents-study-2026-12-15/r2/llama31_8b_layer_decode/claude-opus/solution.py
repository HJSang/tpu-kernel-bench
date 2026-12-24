"""Llama-3.1-8B decoder layer (decode) for TPU v7x.

Weight-streaming projections/MLP stay in XLA (bandwidth bound, near roofline).  Attention is a Pallas
kernel that streams only the valid part of each request's KV cache (chunks of C tokens) through a
manually pipelined ring of VMEM buffers, instead of the baseline's concat + full-capacity attention.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
NBUF = 3  # KV ring-buffer depth (prefetch NBUF-1 chunks ahead)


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
    """x [B,H,D], positions [B]."""
    angle = positions.astype(F32)[:, None] * inv_freq(x.shape[-1])[None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, None, :]
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _attn_kernel(lens_ref, q_ref, kn_ref, vn_ref, kc_hbm, vc_hbm, o_ref, kbuf, vbuf, sem,
                 *, batch, chunk, kvh, dim, qh, interpret):
    group = qh // kvh
    rows = chunk * kvh
    scale = dim ** -0.5

    def nblk(b):
        return (lens_ref[b] + (chunk - 1)) // chunk

    def advance(pb, pj):
        """Next (batch, chunk) after (pb, pj) in flat order, skipping empty requests."""
        pj = pj + 1

        def cond(s):
            b, j = s
            return (b < batch) & (j >= nblk(jnp.minimum(b, batch - 1)))

        return jax.lax.while_loop(cond, lambda s: (s[0] + 1, jnp.int32(0)), (pb, pj))

    def copies(b, j, slot):
        start = j * chunk
        ck = pltpu.make_async_copy(kc_hbm.at[b, pl.ds(start, chunk)], kbuf.at[slot], sem.at[0, slot])
        cv = pltpu.make_async_copy(vc_hbm.at[b, pl.ds(start, chunk)], vbuf.at[slot], sem.at[1, slot])
        return ck, cv

    def issue(state):
        pb, pj, nprod = state

        @pl.when(pb < batch)
        def _():
            ck, cv = copies(pb, pj, nprod % NBUF)
            ck.start()
            cv.start()

        npb, npj = advance(pb, pj)
        valid = pb < batch
        return (jnp.where(valid, npb, pb), jnp.where(valid, npj, pj),
                jnp.where(valid, nprod + 1, nprod))

    assert kvh & (kvh - 1) == 0 and group & (group - 1) == 0

    def update(m, l, acc, q, kf, vf, n_valid):
        """Online-softmax update with keys kf/vf [(t*kvh + h), dim]; positions t >= n_valid masked."""
        r = kf.shape[0]
        s = jax.lax.dot_general(q, kf, (((1,), (1,)), ((), ())), preferred_element_type=F32)
        s = s.astype(BF16).astype(F32) * scale
        s = s.astype(BF16).astype(F32)
        row = jax.lax.broadcasted_iota(jnp.int32, (qh, r), 0)
        col = jax.lax.broadcasted_iota(jnp.int32, (qh, r), 1)
        kshift, gshift = kvh.bit_length() - 1, group.bit_length() - 1
        valid = ((col & (kvh - 1)) == (row >> gshift)) & ((col >> kshift) < n_valid)
        s = jnp.where(valid, s, -jnp.inf)
        m_new = jnp.maximum(m, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m - m_new)
        p = jnp.exp(s - m_new)
        l_new = alpha * l + jnp.sum(p, axis=1, keepdims=True)
        acc_new = alpha * acc + jnp.dot(p.astype(BF16), vf, preferred_element_type=F32)
        return m_new, l_new, acc_new

    # prologue: issue the first NBUF-1 chunks
    pb0, pj0 = advance(jnp.int32(0), jnp.int32(-1))
    state = (pb0, pj0, jnp.int32(0))
    for _ in range(NBUF - 1):
        state = issue(state)

    def batch_body(b, carry):
        state, ncons = carry
        q = q_ref[b]  # [qh, dim] bf16
        # the new token (keys/values pre-repeated per query head): p = exp(0) = 1
        s0 = jnp.sum(q.astype(F32) * kn_ref[b].astype(F32), axis=1, keepdims=True)
        m = (s0.astype(BF16).astype(F32) * scale).astype(BF16).astype(F32)
        l = jnp.ones((qh, 1), F32)
        acc = vn_ref[b].astype(F32)
        length = lens_ref[b]

        def chunk_body(j, c):
            state, ncons, m, l, acc = c
            state = issue(state)
            slot = ncons % NBUF
            ck, cv = copies(b, j, slot)
            ck.wait()
            cv.wait()
            if interpret:  # interpret mode lacks ref reshape; same row-major merge on the value
                kf = kbuf[slot].reshape(rows, dim)
                vf = vbuf[slot].reshape(rows, dim)
            else:
                kf = kbuf.at[slot].reshape(rows, dim)[...]
                vf = vbuf.at[slot].reshape(rows, dim)[...]
            m, l, acc = update(m, l, acc, q, kf, vf, length - j * chunk)
            return state, ncons + 1, m, l, acc

        state, ncons, m, l, acc = jax.lax.fori_loop(
            0, nblk(b), chunk_body, (state, ncons, m, l, acc))

        out = acc / l  # [qh, dim]
        o_ref[b] = out.astype(o_ref.dtype)
        return state, ncons

    jax.lax.fori_loop(0, batch, batch_body, (state, jnp.int32(0)))


def attention(q, k_new, v_new, k_cache, v_cache, seq_lens):
    """q [B,QH,D], k_new/v_new [B,KVH,D], caches [B,cap,KVH,D] -> [B,QH,D] bf16."""
    batch, cap, kvh, dim = k_cache.shape
    qh = q.shape[1]
    chunk = min(256, cap)
    while cap % chunk:
        chunk //= 2
    interpret = jax.default_backend() != "tpu"
    kernel = functools.partial(_attn_kernel, batch=batch, chunk=chunk, kvh=kvh, dim=dim, qh=qh,
                               interpret=interpret)
    full3 = lambda shape: pl.BlockSpec(shape, lambda i, lens: (0, 0, 0))
    kwargs = {}
    if interpret:
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((batch, qh, dim), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[full3((batch, qh, dim)), full3((batch, qh, dim)), full3((batch, qh, dim)),
                      pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=full3((batch, qh, dim)),
            scratch_shapes=[pltpu.VMEM((NBUF, chunk, kvh, dim), BF16),
                            pltpu.VMEM((NBUF, chunk, kvh, dim), BF16),
                            pltpu.SemaphoreType.DMA((2, NBUF))],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(seq_lens.astype(jnp.int32), q, jnp.repeat(k_new, qh // kvh, axis=1),
      jnp.repeat(v_new, qh // kvh, axis=1), k_cache, v_cache)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, q_heads, dim), seq_lens)
    k = rope(mm(a, wk).reshape(batch, kv_heads, dim), seq_lens)
    v = mm(a, wv).reshape(batch, kv_heads, dim)

    attn = attention(q, k, v, k_cache, v_cache, seq_lens)

    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
