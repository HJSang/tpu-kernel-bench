"""DeepSeek-V3 dense MLA decode layer: weight-absorbed MLA attention in a Pallas flash-decode kernel
(skips cache blocks beyond seq_lens), projections / MLP as XLA GEMVs streaming the weights."""
import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
MSCALE = (1.0 + 0.1 * math.log(40.0)) ** 2
SCALE = 192 ** -0.5 * MSCALE
F32 = jnp.float32
BF16 = jnp.bfloat16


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


def _attn_kernel(seq_ref, qlat_ref, qpe_ref, snew_ref, cnew_ref, c_ref, pe_ref, out_ref,
                 m_scr, l_scr, acc_scr, *, tc):
    b = pl.program_id(0)
    j = pl.program_id(1)
    n = seq_ref[b]

    @pl.when(j == 0)
    def _():
        # the new token: score s_new, probability weight exp(0) = 1, value = its latent
        m_scr[...] = snew_ref[0]
        l_scr[...] = jnp.ones_like(l_scr)
        acc_scr[...] = jnp.broadcast_to(cnew_ref[0], acc_scr.shape)

    @pl.when(j * tc < n)
    def _():
        c = c_ref[0]                                   # [tc, 512] bf16
        dims = (((1,), (1,)), ((), ()))
        s = jax.lax.dot_general(qlat_ref[0], c, dims, preferred_element_type=F32)
        s = s + jax.lax.dot_general(qpe_ref[0], pe_ref[0], dims, preferred_element_type=F32)
        s = s * SCALE                                  # [H, tc]
        col = j * tc + jax.lax.broadcasted_iota(jnp.int32, s.shape, 1)
        s = jnp.where(col < n, s, -jnp.inf)
        m_old = m_scr[...]
        m_new = jnp.maximum(m_old, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m_old - m_new)
        p = jnp.exp(s - m_new)
        l_scr[...] = alpha * l_scr[...] + jnp.sum(p, axis=1, keepdims=True)
        acc_scr[...] = alpha * acc_scr[...] + jnp.dot(p.astype(BF16), c, preferred_element_type=F32)
        m_scr[...] = m_new

    @pl.when(j == pl.num_programs(1) - 1)
    def _():
        out_ref[0] = acc_scr[...] / l_scr[...]


def latent_attention(seq_lens, q_lat, q_pe, s_new, c_new, c_cache, pe_cache):
    batch, heads, lat = q_lat.shape
    cap = c_cache.shape[1]
    rd = q_pe.shape[-1]
    tc = cap
    for cand in (1024, 512, 256, 128):
        if cap % cand == 0:
            tc = cand
            break
    nblk = cap // tc

    def cache_map(b, j, seq):
        last = jnp.maximum((seq[b] + tc - 1) // tc - 1, 0)
        return (b, jnp.minimum(j, last), 0)

    per_b = lambda b, j, seq: (b, 0, 0)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch, nblk),
        in_specs=[
            pl.BlockSpec((1, heads, lat), per_b),
            pl.BlockSpec((1, heads, rd), per_b),
            pl.BlockSpec((1, heads, 1), per_b),
            pl.BlockSpec((1, 1, lat), per_b),
            pl.BlockSpec((1, tc, lat), cache_map),
            pl.BlockSpec((1, tc, rd), cache_map),
        ],
        out_specs=pl.BlockSpec((1, heads, lat), per_b),
        scratch_shapes=[pltpu.VMEM((heads, 1), F32), pltpu.VMEM((heads, 1), F32),
                        pltpu.VMEM((heads, lat), F32)],
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_attn_kernel, tc=tc),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((batch, heads, lat), F32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary"),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(seq_lens.astype(jnp.int32), q_lat, q_pe, s_new, c_new, c_cache, pe_cache)


def _interp():
    return {"interpret": pltpu.InterpretParams()} if jax.default_backend() != "tpu" else {}


def _absorb_q_kernel(q_ref, w_ref, o_ref, *, hg, lat):
    # q_ref [hg, B, 128]; w_ref [512, hg*256]; o_ref [B, hg*512]
    for h in range(hg):
        w_k = w_ref[:, h * 256:h * 256 + 128]                         # [512, 128]
        r = jax.lax.dot_general(q_ref[h], w_k, (((1,), (1,)), ((), ())), preferred_element_type=F32)
        o_ref[:, h * lat:(h + 1) * lat] = r.astype(o_ref.dtype)


def absorb_q(q_nope_hbd, w_kvb, hg=16):
    heads, batch, dn = q_nope_hbd.shape
    lat = w_kvb.shape[0]
    return pl.pallas_call(
        functools.partial(_absorb_q_kernel, hg=hg, lat=lat),
        grid=(heads // hg,),
        in_specs=[pl.BlockSpec((hg, batch, dn), lambda g: (g, 0, 0)),
                  pl.BlockSpec((lat, hg * 256), lambda g: (0, g))],
        out_specs=pl.BlockSpec((batch, hg * lat), lambda g: (0, g)),
        out_shape=jax.ShapeDtypeStruct((batch, heads * lat), BF16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        **_interp(),
    )(q_nope_hbd, w_kvb)


def _vproj_kernel(x_ref, w_ref, o_ref, *, hg):
    # x_ref [hg, B, 512] f32; w_ref [512, hg*256]; o_ref [B, hg*128]
    for h in range(hg):
        w_v = w_ref[:, h * 256 + 128:(h + 1) * 256]                   # [512, 128]
        x = x_ref[h]
        hi = x.astype(BF16)
        lo = (x - hi.astype(F32)).astype(BF16)
        r = (jnp.dot(hi, w_v, preferred_element_type=F32) + jnp.dot(lo, w_v, preferred_element_type=F32))
        o_ref[:, h * 128:(h + 1) * 128] = r.astype(o_ref.dtype)


def v_proj(out_lat_hbl, w_kvb, hg=16):
    heads, batch, lat = out_lat_hbl.shape
    return pl.pallas_call(
        functools.partial(_vproj_kernel, hg=hg),
        grid=(heads // hg,),
        in_specs=[pl.BlockSpec((hg, batch, lat), lambda g: (g, 0, 0)),
                  pl.BlockSpec((lat, hg * 256), lambda g: (0, g))],
        out_specs=pl.BlockSpec((batch, hg * 128), lambda g: (0, g)),
        out_shape=jax.ShapeDtypeStruct((batch, heads * 128), BF16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        **_interp(),
    )(out_lat_hbl, w_kvb)


def run(x, seq_lens, c_kv_cache, k_pe_cache, input_norm, post_attention_norm,
        w_qa, q_norm, w_qb, w_kva, kv_norm, w_kvb, wo, w_gate, w_up, w_down):
    batch, hidden = x.shape
    heads = w_kvb.shape[1] // 256
    a = rms(x, input_norm)
    q = mm(rms(mm(a, w_qa), q_norm), w_qb).reshape(batch, heads, 192)
    q_nope = q[..., :128]
    q_pe = rope(q[..., 128:], seq_lens)
    compressed = mm(a, w_kva)
    new_c = rms(compressed[:, :512], kv_norm)
    new_pe = rope(compressed[:, 512:], seq_lens)

    # absorb the per-head key up-projection into the query: q_lat[b,h,:] = W_k[h] @ q_nope[b,h]
    q_lat = absorb_q(jnp.transpose(q_nope, (1, 0, 2)), w_kvb).reshape(batch, heads, 512)
    s_new = (jnp.einsum("bhl,bl->bh", q_lat, new_c, preferred_element_type=F32)
             + jnp.einsum("bhr,br->bh", q_pe, new_pe, preferred_element_type=F32)) * SCALE
    out_lat = latent_attention(seq_lens, q_lat, q_pe, s_new[..., None],
                               new_c.astype(F32)[:, None, :], c_kv_cache, k_pe_cache)
    # value up-projection in ~f32 precision (hi/lo bf16 split of the latent output)
    attn = v_proj(jnp.transpose(out_lat, (1, 0, 2)), w_kvb)            # [B, H*128]

    residual = x + mm(attn, wo)
    z = rms(residual, post_attention_norm)
    gate, up = mm(z, w_gate), mm(z, w_up)
    return residual + mm(jax.nn.silu(gate) * up, w_down), new_c, new_pe
