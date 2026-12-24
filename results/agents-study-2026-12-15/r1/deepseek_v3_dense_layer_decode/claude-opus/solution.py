"""DeepSeek-V3 dense MLA decode layer: unabsorbed attention in a Pallas kernel that skips invalid cache."""
import functools
import math

import jax
import ml_dtypes
import numpy as np
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
MSCALE = (1.0 + 0.1 * math.log(40.0)) ** 2
F32 = jnp.float32
BF16 = jnp.bfloat16
HEADS = 128
HB = 16  # heads per kernel block


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (weight * y.astype(BF16)).astype(BF16)


def rope(x, positions):
    j = jnp.arange(32, dtype=F32)
    correction = lambda rotations: 64 * math.log(4096 / (rotations * 2 * math.pi)) / (2 * math.log(10000))
    low, high = max(math.floor(correction(32)), 0), min(math.ceil(correction(1)), 63)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    pos_freqs = 10000.0 ** (2 * j / 64)
    inv = (1.0 - ramp) / pos_freqs + ramp / (40.0 * pos_freqs)
    angle = positions.astype(F32)[:, None] * inv[None, :]
    cos, sin = jnp.cos(angle).astype(BF16), jnp.sin(angle).astype(BF16)
    if x.ndim == 3:
        cos, sin = cos[:, None, :], sin[:, None, :]
    first, second = x[..., 0::2], x[..., 1::2]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


def _attn_kernel(sl_ref, lat_ref, kpe_ref, wk_ref, wv_ref, qn_ref, qpe_ref, nc_ref, npe_ref,
                 o_ref, m_sc, l_sc, acc_sc, *, T, nc, scale):
    b = pl.program_id(1)
    c = pl.program_id(2)
    n = sl_ref[b]
    W = HB * 128

    @pl.when(c == 0)
    def _():
        m_sc[...] = jnp.full(m_sc.shape, -jnp.inf, F32)
        l_sc[...] = jnp.zeros(l_sc.shape, F32)
        acc_sc[...] = jnp.zeros(acc_sc.shape, F32)

    @pl.when(c * T <= n)
    def _():
        pos_col = c * T + jax.lax.broadcasted_iota(jnp.int32, (T, 1), 0)
        is_new = pos_col == n
        lat = jnp.where(is_new, nc_ref[0], lat_ref[0])          # [T, 512]
        kpe = jnp.where(is_new, npe_ref[0], kpe_ref[0])         # [T, 64]
        k = jnp.dot(lat, wk_ref[...], preferred_element_type=F32).astype(BF16)   # [T, W]
        v = jnp.dot(lat, wv_ref[...], preferred_element_type=F32).astype(BF16)   # [T, W]
        rows = jax.lax.broadcasted_iota(jnp.int32, (HB, W), 0)
        cols = jax.lax.broadcasted_iota(jnp.int32, (HB, W), 1) // 128
        qrows = jnp.where(rows == cols, jnp.broadcast_to(qn_ref[0], (HB, W)), 0).astype(BF16)
        nt = (((1,), (1,)), ((), ()))
        s = jax.lax.dot_general(k, qrows, nt, preferred_element_type=F32)
        s = s + jax.lax.dot_general(kpe, qpe_ref[0], nt, preferred_element_type=F32)   # [T, HB]
        s = (s.astype(BF16).astype(F32) * scale).astype(BF16).astype(F32)
        st = s.T                                                  # [HB, T]
        pos_row = c * T + jax.lax.broadcasted_iota(jnp.int32, (HB, T), 1)
        st = jnp.where(pos_row <= n, st, -jnp.inf)
        m_prev = m_sc[...]
        m_new = jnp.maximum(m_prev, jnp.max(st, axis=1, keepdims=True))
        alpha = jnp.exp(m_prev - m_new)
        p = jnp.exp(st - m_new)
        l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=1, keepdims=True)
        m_sc[...] = m_new
        r = jnp.dot(p.astype(BF16), v, preferred_element_type=F32)  # [HB, W]
        acc_sc[...] = alpha * acc_sc[...] + r

    @pl.when(c == nc - 1)
    def _():
        rows = jax.lax.broadcasted_iota(jnp.int32, (HB, W), 0)
        cols = jax.lax.broadcasted_iota(jnp.int32, (HB, W), 1) // 128
        out = acc_sc[...] / l_sc[...]
        out = jnp.where(rows == cols, out, 0.0)
        o_ref[0] = jnp.sum(out, axis=0, keepdims=True).astype(o_ref.dtype)


def attention(seq_lens, c_kv_cache, k_pe_cache, w_kvb, q_nope, q_pe, new_c, new_pe):
    batch, cap, _ = c_kv_cache.shape
    T = 512
    while cap % T:
        T //= 2
    nblk = cap // T
    nc = nblk + 1
    nhb = HEADS // HB
    W = HB * 128
    # Split w_kvb columns into all-heads K block and all-heads V block.
    w2 = w_kvb.reshape(512, HEADS, 2, 128).transpose(0, 2, 1, 3).reshape(512, 2 * HEADS * 128)
    qn = q_nope.reshape(batch, 1, HEADS * 128)
    scale = float(np.float32(np.asarray(192 ** -0.5 * MSCALE).astype(ml_dtypes.bfloat16)))

    def blk(c, n):
        return jnp.minimum(c, jnp.minimum(n // T, nblk - 1))

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(nhb, batch, nc),
        in_specs=[
            pl.BlockSpec((1, T, 512), lambda h, b, c, sl: (b, blk(c, sl[b]), 0)),
            pl.BlockSpec((1, T, 64), lambda h, b, c, sl: (b, blk(c, sl[b]), 0)),
            pl.BlockSpec((512, W), lambda h, b, c, sl: (0, h)),
            pl.BlockSpec((512, W), lambda h, b, c, sl: (0, nhb + h)),
            pl.BlockSpec((1, 1, W), lambda h, b, c, sl: (b, 0, h)),
            pl.BlockSpec((1, HB, 64), lambda h, b, c, sl: (b, h, 0)),
            pl.BlockSpec((1, 1, 512), lambda h, b, c, sl: (b, 0, 0)),
            pl.BlockSpec((1, 1, 64), lambda h, b, c, sl: (b, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, 1, W), lambda h, b, c, sl: (b, 0, h)),
        scratch_shapes=[pltpu.VMEM((HB, 1), F32), pltpu.VMEM((HB, 1), F32), pltpu.VMEM((HB, W), F32)],
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_attn_kernel, T=T, nc=nc, scale=scale),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((batch, 1, HEADS * 128), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(seq_lens.astype(jnp.int32), c_kv_cache, k_pe_cache, w2, w2, qn, q_pe,
      new_c.reshape(batch, 1, 512), new_pe.reshape(batch, 1, 64))
    return out.reshape(batch, HEADS * 128)


def run(x, seq_lens, c_kv_cache, k_pe_cache, input_norm, post_attention_norm,
        w_qa, q_norm, w_qb, w_kva, kv_norm, w_kvb, wo, w_gate, w_up, w_down):
    batch, hidden = x.shape
    a = rms(x, input_norm)
    q = mm(rms(mm(a, w_qa), q_norm), w_qb).reshape(batch, HEADS, 192)
    q_nope = q[..., :128]
    q_pe = rope(q[..., 128:], seq_lens)
    compressed = mm(a, w_kva)
    new_c = rms(compressed[:, :512], kv_norm)
    new_pe = rope(compressed[:, 512:], seq_lens)

    attn = attention(seq_lens, c_kv_cache, k_pe_cache, w_kvb, q_nope, q_pe, new_c, new_pe)
    residual = x + mm(attn, wo)
    z = rms(residual, post_attention_norm)
    gate, up = mm(z, w_gate), mm(z, w_up)
    return residual + mm(jax.nn.silu(gate) * up, w_down), new_c, new_pe
