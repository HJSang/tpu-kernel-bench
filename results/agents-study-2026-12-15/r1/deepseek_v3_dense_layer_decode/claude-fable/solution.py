"""DeepSeek-V3 dense MLA decode layer: XLA dense path + fused Pallas unabsorbed-attention kernel.

The attention keeps the contract's unabsorbed form and rounding points (kv, scores, probs and the PV
result are each rounded to bf16), but never writes the expanded per-head KV to HBM: one kernel step
holds one request's latent cache in VMEM, expands 8 heads at a time (K and V separately), and skips context chunks that lie
entirely beyond seq_lens[b].
"""
import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
MSCALE = (1.0 + 0.1 * math.log(40.0)) ** 2
SCALE = 192 ** -0.5 * MSCALE
F32 = jnp.float32
BF16 = jnp.bfloat16

HEADS_PER_STEP = 8
CHUNK_ROWS = 256


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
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


def _attn_kernel(sl_ref, lat_ref, wk_ref, wv_ref, q_ref, spe_ref, snew_ref, kvn_ref, out_ref,
                 kv_s, sc_s, pr_s, acc_s, *, hps, rows, chunks, cap):
    n = sl_ref[pl.program_id(0)]

    # Pass 1: expand K and V for `hps` heads chunk by chunk (bf16-rounded; V is kept in VMEM) and take
    # the NoPE part of the scores with a block-diagonal query (zeros on the other heads' columns).
    for i in range(chunks):
        lo, hi = i * rows, (i + 1) * rows

        @pl.when(lo < n)
        def _(lo=lo, hi=hi):
            lat = lat_ref[0, lo:hi, :]
            k = jnp.dot(lat, wk_ref[...], preferred_element_type=F32).astype(BF16)
            sc_s[:, lo:hi] = lax.dot_general(q_ref[0, 0], k, (((1,), (1,)), ((), ())),
                                             preferred_element_type=F32)
            kv_s[lo:hi, :] = jnp.dot(lat, wv_ref[...], preferred_element_type=F32).astype(BF16)

    # Softmax over valid cache positions plus the new token (float32, probabilities rounded to bf16).
    s = (sc_s[...] + spe_ref[0, 0]).astype(BF16).astype(F32) * SCALE
    s = s.astype(BF16).astype(F32)
    pos = lax.broadcasted_iota(jnp.int32, (hps, cap), 1)
    s = jnp.where(pos < n, s, -jnp.inf)
    s_new = snew_ref[0, 0]
    m = jnp.maximum(jnp.max(s, axis=1, keepdims=True), s_new)
    e = jnp.exp(s - m)
    e_new = jnp.exp(s_new - m)
    denom = jnp.sum(e, axis=1, keepdims=True) + e_new
    pr_s[...] = (e / denom).astype(BF16)
    p_new = (e_new / denom).astype(BF16).astype(F32)
    acc_s[...] = p_new * kvn_ref[0, 0].astype(F32)

    # Pass 2: PV against the retained V (only each head's own V columns are used afterwards).
    for i in range(chunks):
        lo, hi = i * rows, (i + 1) * rows

        @pl.when(lo < n)
        def _(lo=lo, hi=hi):
            acc_s[...] += jnp.dot(pr_s[:, lo:hi], kv_s[lo:hi, :], preferred_element_type=F32)

    out_ref[0, 0] = acc_s[...].astype(BF16)


def _attention(q, seq_lens, c_kv_cache, k_pe_cache, new_c, new_pe, w_kvb):
    batch, cap, _ = c_kv_cache.shape
    heads = w_kvb.shape[1] // 256
    hps = HEADS_PER_STEP
    groups = heads // hps
    rows = CHUNK_ROWS if cap % CHUNK_ROWS == 0 else cap
    chunks = cap // rows
    width = 128 * hps

    q_nope, q_rot = q[..., :128], q[..., 128:]
    # Per-head K and V columns of w_kvb, de-interleaved so each is a contiguous [512, 128*heads] matrix.
    w4 = w_kvb.reshape(512, heads, 2, 128)
    w_k = w4[:, :, 0, :].reshape(512, heads * 128)
    w_v = w4[:, :, 1, :].reshape(512, heads * 128)
    # Block-diagonal queries: row j of a group holds head j's NoPE query at columns [128j, 128j+128).
    qpad = q_nope.reshape(batch, groups, hps, 1, 128)
    eye = jnp.eye(hps, dtype=bool)[None, None, :, :, None]
    q_bd = jnp.where(eye, qpad, jnp.zeros((), BF16)).reshape(batch, groups, hps, width)
    # Shared positional part of the scores (float32, added to the NoPE part before bf16 rounding).
    spe = jnp.einsum("bhd,bcd->bhc", q_rot, k_pe_cache, preferred_element_type=F32)
    spe = spe.reshape(batch, groups, hps, cap)
    # New token: its expanded KV and its score.
    kvn = mm(new_c, w_kvb)
    kvn_h = kvn.reshape(batch, heads, 256)
    s_new = (jnp.sum(kvn_h[..., :128].astype(F32) * q_nope.astype(F32), axis=-1)
             + jnp.sum(new_pe[:, None, :].astype(F32) * q_rot.astype(F32), axis=-1))
    s_new = (s_new.astype(BF16).astype(F32) * SCALE).astype(BF16).astype(F32)
    s_new = s_new.reshape(batch, groups, hps, 1)
    kvn = kvn_h[..., 128:].reshape(batch, groups, 1, width)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_attn_kernel, hps=hps, rows=rows, chunks=chunks, cap=cap),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, groups),
            in_specs=[
                pl.BlockSpec((1, cap, 512), lambda b, g, sl: (b, 0, 0)),
                pl.BlockSpec((512, width), lambda b, g, sl: (0, g)),
                pl.BlockSpec((512, width), lambda b, g, sl: (0, g)),
                pl.BlockSpec((1, 1, hps, width), lambda b, g, sl: (b, g, 0, 0)),
                pl.BlockSpec((1, 1, hps, cap), lambda b, g, sl: (b, g, 0, 0)),
                pl.BlockSpec((1, 1, hps, 1), lambda b, g, sl: (b, g, 0, 0)),
                pl.BlockSpec((1, 1, 1, width), lambda b, g, sl: (b, g, 0, 0)),
            ],
            out_specs=pl.BlockSpec((1, 1, hps, width), lambda b, g, sl: (b, g, 0, 0)),
            scratch_shapes=[
                pltpu.VMEM((cap, width), BF16),
                pltpu.VMEM((hps, cap), F32),
                pltpu.VMEM((hps, cap), BF16),
                pltpu.VMEM((hps, width), F32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((batch, groups, hps, width), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(seq_lens.astype(jnp.int32), c_kv_cache, w_k, w_v, q_bd, spe, s_new, kvn)

    out = out.reshape(batch, groups, hps, hps, 128)
    attn = jnp.stack([out[:, :, j, j, :] for j in range(hps)], axis=2)
    return attn.reshape(batch, heads * 128)


def run(x, seq_lens, c_kv_cache, k_pe_cache, input_norm, post_attention_norm,
        w_qa, q_norm, w_qb, w_kva, kv_norm, w_kvb, wo, w_gate, w_up, w_down):
    batch, hidden = x.shape
    heads = w_kvb.shape[1] // 256
    a = rms(x, input_norm)
    q = mm(rms(mm(a, w_qa), q_norm), w_qb).reshape(batch, heads, 192)
    q = jnp.concatenate([q[..., :128], rope(q[..., 128:], seq_lens)], axis=-1)
    compressed = mm(a, w_kva)
    new_c = rms(compressed[:, :512], kv_norm)
    new_pe = rope(compressed[:, 512:], seq_lens)

    attn = _attention(q, seq_lens, c_kv_cache, k_pe_cache, new_c, new_pe, w_kvb)

    residual = x + mm(attn, wo)
    z = rms(residual, post_attention_norm)
    gate, up = mm(z, w_gate), mm(z, w_up)
    return residual + mm(jax.nn.silu(gate) * up, w_down), new_c, new_pe
