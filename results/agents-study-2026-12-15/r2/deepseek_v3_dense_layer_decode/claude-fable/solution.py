"""DeepSeek-V3 dense MLA decode layer: fused unabsorbed attention in two Pallas TPU kernels.

Pass 1 expands the NoPE keys of 16 heads at a time in VMEM (never in HBM) and reduces them to scores,
pass 2 expands the values and reduces them with the bf16 probabilities. Row blocks that hold only
unused cache slots (at or beyond seq_lens) are skipped. Rounding points are those of the baseline.
"""
import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
MSCALE = (1.0 + 0.1 * math.log(40.0)) ** 2
F32 = jnp.float32
BF16 = jnp.bfloat16

HEADS = 128
HPC = 16                 # heads per chunk (one in-VMEM expansion is [16*128, rows])
NCHUNK = HEADS // HPC    # 8
CW = HPC * 128           # 2048 expanded columns per chunk
NG = 2                   # weight groups (outer grid axis); NCHUNK // NG chunks per kernel step
CPG = NCHUNK // NG
VMEM_LIMIT = 48 * 1024 * 1024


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


def _interp():
    return {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}


def _score_kernel(rows, scale, seq_ref, lat_ref, ps_ref, wkt_ref, qd_ref, out_ref):
    b, j = pl.program_id(1), pl.program_id(2)

    @pl.when(j * rows < seq_ref[b])
    def _():
        lat = lat_ref[0]                                             # [rows, 512] bf16

        def body(c, carry):
            # keys^T for 16 heads: [2048, rows] = w_K^T @ latent^T, rounded to bf16 like kv.
            kt = jax.lax.dot_general(wkt_ref[c], lat, (((1,), (1,)), ((), ())),
                                     preferred_element_type=F32).astype(BF16)
            # Row h of qd holds q_nope[h] in columns h*128..h*128+127 and zeros elsewhere.
            s = jnp.dot(qd_ref[0, c], kt, preferred_element_type=F32) + ps_ref[0, c]
            s = s.astype(BF16).astype(F32) * scale
            out_ref[0, c] = s.astype(BF16)
            return carry

        jax.lax.fori_loop(0, CPG, body, 0)


def _value_kernel(rows, seq_ref, lat_ref, p_ref, wv_ref, out_ref):
    b, j = pl.program_id(1), pl.program_id(2)

    @pl.when(j == 0)
    def _():
        out_ref[...] = jnp.zeros(out_ref.shape, F32)

    @pl.when(j * rows < seq_ref[b])
    def _():
        lat = lat_ref[0]

        def body(c, carry):
            v = jnp.dot(lat, wv_ref[c], preferred_element_type=F32).astype(BF16)   # [rows, 2048]
            out_ref[0, c] += jnp.dot(p_ref[0, c], v, preferred_element_type=F32)   # [16, 2048]
            return carry

        jax.lax.fori_loop(0, CPG, body, 0)


def _attention(seq_lens, lat, pos_scores, wkt, wv, qd, probs_fn, rows):
    """lat [B,Cp,512] bf16, pos_scores [B,8,16,Cp] f32, wkt [8,2048,512], wv [8,512,2048],
    qd [B,8,16,2048]. Returns the f32 cache part of P@V as [B,8,16,2048] (diagonal blocks are used)
    and whatever probs_fn returns besides the cache probabilities."""
    batch, cp, _ = lat.shape
    nrb = cp // rows
    grid = (NG, batch, nrb)
    scale = 192 ** -0.5 * MSCALE

    def blk(j, b, seq_ref):
        return jnp.minimum(j, jnp.maximum(seq_ref[b] - 1, 0) // rows)

    lat_spec = pl.BlockSpec((1, rows, 512), lambda g, b, j, s: (b, blk(j, b, s), 0))
    row_spec = pl.BlockSpec((1, CPG, HPC, rows), lambda g, b, j, s: (b, g, 0, blk(j, b, s)))
    params = pltpu.CompilerParams(vmem_limit_bytes=VMEM_LIMIT)

    scores = pl.pallas_call(
        functools.partial(_score_kernel, rows, scale),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=grid,
            in_specs=[lat_spec, row_spec,
                      pl.BlockSpec((CPG, CW, 512), lambda g, b, j, s: (g, 0, 0)),
                      pl.BlockSpec((1, CPG, HPC, CW), lambda g, b, j, s: (b, g, 0, 0))],
            out_specs=row_spec),
        out_shape=jax.ShapeDtypeStruct((batch, NCHUNK, HPC, cp), BF16),
        compiler_params=params, **_interp(),
    )(seq_lens, lat, pos_scores, wkt, qd)

    probs, extra = probs_fn(scores)

    acc = pl.pallas_call(
        functools.partial(_value_kernel, rows),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=grid,
            in_specs=[lat_spec, row_spec,
                      pl.BlockSpec((CPG, 512, CW), lambda g, b, j, s: (g, 0, 0))],
            out_specs=pl.BlockSpec((1, CPG, HPC, CW), lambda g, b, j, s: (b, g, 0, 0))),
        out_shape=jax.ShapeDtypeStruct((batch, NCHUNK, HPC, CW), F32),
        compiler_params=params, **_interp(),
    )(seq_lens, lat, probs, wv)
    return acc, extra


def run(x, seq_lens, c_kv_cache, k_pe_cache, input_norm, post_attention_norm,
        w_qa, q_norm, w_qb, w_kva, kv_norm, w_kvb, wo, w_gate, w_up, w_down):
    batch, hidden = x.shape
    capacity = c_kv_cache.shape[1]
    seq_lens = seq_lens.astype(jnp.int32)
    scale = 192 ** -0.5 * MSCALE

    a = rms(x, input_norm)
    q = mm(rms(mm(a, w_qa), q_norm), w_qb).reshape(batch, HEADS, 192)
    q_nope, q_rope = q[..., :128], rope(q[..., 128:], seq_lens)
    compressed = mm(a, w_kva)
    new_c = rms(compressed[:, :512], kv_norm)
    new_pe = rope(compressed[:, 512:], seq_lens)

    # New token (position seq_lens[b]): expanded in plain JAX, one row per request.
    kv_new = mm(new_c, w_kvb).reshape(batch, HEADS, 256)
    s_new = (jnp.einsum("bhd,bhd->bh", kv_new[..., :128], q_nope, preferred_element_type=F32)
             + jnp.einsum("be,bhe->bh", new_pe, q_rope, preferred_element_type=F32))
    s_new = (s_new.astype(BF16).astype(F32) * scale).astype(BF16).astype(F32)
    v_new = kv_new[..., 128:].astype(F32)

    # Cache rows, padded to whole (8, 128) tiles when the capacity is not a multiple of 128.
    cp = -(-capacity // 128) * 128
    rows = 512 if cp % 512 == 0 else 128
    lat, pe = c_kv_cache, k_pe_cache
    if cp != capacity:
        lat = jnp.pad(lat, ((0, 0), (0, cp - capacity), (0, 0)))
        pe = jnp.pad(pe, ((0, 0), (0, cp - capacity), (0, 0)))
    pos_scores = jnp.einsum("bhe,bce->bhc", q_rope, pe,
                            preferred_element_type=F32).reshape(batch, NCHUNK, HPC, cp)
    wk = w_kvb.reshape(512, HEADS, 2, 128)
    wkt = wk[:, :, 0, :].reshape(512, NCHUNK, CW).transpose(1, 2, 0)        # [8, 2048, 512]
    wv = wk[:, :, 1, :].reshape(512, NCHUNK, CW).transpose(1, 0, 2)         # [8, 512, 2048]
    eye = jnp.eye(HPC, dtype=BF16)
    qd = (q_nope.reshape(batch, NCHUNK, HPC, 1, 128) * eye[None, None, :, :, None]
          ).reshape(batch, NCHUNK, HPC, CW)
    valid = (jnp.arange(cp, dtype=jnp.int32)[None, :] < seq_lens[:, None])[:, None, None, :]

    def probs_fn(scores):
        s = jnp.where(valid, scores.astype(F32), -jnp.inf)                  # [B, 8, 16, Cp]
        sn = s_new.reshape(batch, NCHUNK, HPC, 1)
        m = jnp.maximum(jnp.max(s, axis=-1, keepdims=True), sn)
        e, en = jnp.exp(s - m), jnp.exp(sn - m)
        inv = 1.0 / (jnp.sum(e, axis=-1, keepdims=True) + en)
        return (e * inv).astype(BF16), (en * inv).astype(BF16)

    acc, p_new = _attention(seq_lens, lat, pos_scores, wkt, wv, qd, probs_fn, rows)
    acc = acc.reshape(batch, NCHUNK, HPC, HPC, 128)
    cache_part = jnp.sum(acc * jnp.eye(HPC, dtype=F32)[None, None, :, :, None], axis=3)
    attn = cache_part.reshape(batch, HEADS, 128) + p_new.reshape(batch, HEADS, 1).astype(F32) * v_new
    attn = attn.astype(BF16)

    residual = x + mm(attn.reshape(batch, HEADS * 128), wo)
    z = rms(residual, post_attention_norm)
    gate, up = mm(z, w_gate), mm(z, w_up)
    return residual + mm(jax.nn.silu(gate) * up, w_down), new_c, new_pe
