"""Llama-3.1-8B decoder layer decode: XLA weight-streaming GEMVs + a Pallas flash-decoding kernel
that DMAs only the valid prefix of each request's KV cache (manual multi-buffered DMA, one kernel
invocation for the whole batch, no per-request grid-step overhead)."""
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
    """x [B,T,H,D], positions [B,T]."""
    angle = positions.astype(F32)[..., None] * inv_freq(x.shape[-1])[None, None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _rbf(x):
    return x.astype(BF16).astype(F32)


def _attn_kernel(lens_ref, q_ref, kn_ref, vn_ref, k_hbm, v_hbm, o_ref,
                 kbuf, vbuf, sem, qbd_ref, m_ref, l_ref, acc_ref,
                 *, batch, tk, nbuf, kvh, group, dim, scale):
    nq = kvh * group
    width = kvh * dim

    def nch(b):
        return jnp.maximum((lens_ref[b] + (tk - 1)) // tk, 1)

    total = jax.lax.fori_loop(0, batch, lambda b, s: s + nch(b), jnp.int32(0))

    def copies(slot, b, c):
        start = pl.multiple_of(c * tk, tk)
        ck = pltpu.make_async_copy(k_hbm.at[b, pl.ds(start, tk)], kbuf.at[slot], sem.at[0, slot])
        cv = pltpu.make_async_copy(v_hbm.at[b, pl.ds(start, tk)], vbuf.at[slot], sem.at[1, slot])
        return ck, cv

    def issue(slot, b, c):
        ck, cv = copies(slot, b, c)
        ck.start()
        cv.start()

    def advance(b, c):
        last = c + 1 >= nch(jnp.minimum(b, batch - 1))
        return jnp.where(last, b + 1, b), jnp.where(last, 0, c + 1)

    # Prologue: put nbuf-1 chunks in flight.
    ib, ic = jnp.int32(0), jnp.int32(0)
    for j in range(nbuf - 1):
        @pl.when(j < total)
        def _(j=j, ib=ib, ic=ic):
            issue(j, ib, ic)
        ib, ic = advance(ib, ic)

    row_head = jax.lax.broadcasted_iota(jnp.int32, (nq, width), 0) // group
    col_head = jax.lax.broadcasted_iota(jnp.int32, (nq, width), 1) // dim
    bd_mask = row_head == col_head

    def body(i, carry):
        b, c, ib, ic = carry
        slot = i % nbuf

        @pl.when(i + (nbuf - 1) < total)
        def _():
            issue((i + (nbuf - 1)) % nbuf, ib, ic)

        ib, ic = advance(ib, ic)

        @pl.when(c == 0)
        def _():
            q = q_ref[b]  # [nq, dim] bf16
            qt = jnp.concatenate([q] * kvh, axis=1)  # [nq, width]
            qbd = jnp.where(bd_mask, qt, jnp.zeros_like(qt))
            qbd_ref[...] = qbd
            kn = kn_ref[b].astype(F32)  # [1, width]
            s = jnp.sum(qbd.astype(F32) * kn, axis=1, keepdims=True)  # [nq, 1]
            s = _rbf(_rbf(s) * scale)
            m_ref[...] = s
            l_ref[...] = jnp.ones_like(s)
            acc_ref[...] = jnp.broadcast_to(vn_ref[b].astype(F32), (nq, width))

        ck, cv = copies(slot, b, c)
        ck.wait()
        cv.wait()
        k = kbuf[slot]  # [tk, width]
        v = vbuf[slot]
        s = jax.lax.dot_general(qbd_ref[...], k, (((1,), (1,)), ((), ())),
                                preferred_element_type=F32)  # [nq, tk]
        s = _rbf(_rbf(s) * scale)
        pos = c * tk + jax.lax.broadcasted_iota(jnp.int32, (1, tk), 1)
        s = jnp.where(pos < lens_ref[b], s, -jnp.inf)
        m_prev = m_ref[...]
        m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m_prev - m_new)
        p = jnp.exp(s - m_new)
        l_ref[...] = alpha * l_ref[...] + jnp.sum(p, axis=1, keepdims=True)
        acc_ref[...] = alpha * acc_ref[...] + jnp.dot(p.astype(BF16), v, preferred_element_type=F32)
        m_ref[...] = m_new

        is_last = c + 1 >= nch(b)

        @pl.when(is_last)
        def _():
            out = acc_ref[...] / l_ref[...]
            res = jnp.zeros((nq, dim), F32)
            rh = jax.lax.broadcasted_iota(jnp.int32, (nq, dim), 0) // group
            for h in range(kvh):
                res = jnp.where(rh == h, out[:, h * dim:(h + 1) * dim], res)
            o_ref[b] = res.astype(o_ref.dtype)

        nb = jnp.where(is_last, b + 1, b)
        nc = jnp.where(is_last, 0, c + 1)
        return nb, nc, ib, ic

    jax.lax.fori_loop(0, total, body, (jnp.int32(0), jnp.int32(0), ib, ic))


def attention(q, k_new, v_new, seq_lens, k_cache, v_cache):
    """q [B,nq,D] bf16 (roped), k_new/v_new [B,kvh,D]; returns [B,nq,D] bf16."""
    batch, cap, kvh, dim = k_cache.shape
    nq = q.shape[1]
    group = nq // kvh
    width = kvh * dim
    if batch >= 32:
        tk = 256
    else:
        tk = 512
    tk = min(tk, cap)
    while cap % tk:
        tk //= 2
    nbuf = 4 if tk <= 256 else 3
    kc = k_cache.reshape(batch, cap, width)
    vc = v_cache.reshape(batch, cap, width)
    kn = k_new.reshape(batch, 1, width)
    vn = v_new.reshape(batch, 1, width)
    kernel = functools.partial(_attn_kernel, batch=batch, tk=tk, nbuf=nbuf, kvh=kvh,
                               group=group, dim=dim, scale=float(dim) ** -0.5)
    full = lambda shape: pl.BlockSpec(shape, lambda i, lens: (0,) * len(shape))
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(1,),
        in_specs=[full((batch, nq, dim)), full((batch, 1, width)), full((batch, 1, width)),
                  pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=full((batch, nq, dim)),
        scratch_shapes=[
            pltpu.VMEM((nbuf, tk, width), k_cache.dtype),
            pltpu.VMEM((nbuf, tk, width), v_cache.dtype),
            pltpu.SemaphoreType.DMA((2, nbuf)),
            pltpu.VMEM((nq, width), BF16),
            pltpu.VMEM((nq, 1), F32),
            pltpu.VMEM((nq, 1), F32),
            pltpu.VMEM((nq, width), F32),
        ],
    )
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((batch, nq, dim), BF16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **extra,
    )(seq_lens.astype(jnp.int32), q, kn, vn, kc, vc)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, 1, q_heads, dim), positions)[:, 0]
    k = rope(mm(a, wk).reshape(batch, 1, kv_heads, dim), positions)[:, 0]
    v = mm(a, wv).reshape(batch, kv_heads, dim)

    attn = attention(q, k, v, seq_lens, k_cache, v_cache)

    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
