"""DeepSeek-V3 dense MLA decode layer: Pallas unabsorbed attention that skips invalid cache blocks."""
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


def round_score(s):
    s = s.astype(BF16).astype(F32)
    return (s * SCALE).astype(BF16).astype(F32)


def _attn_kernel(seq_ref, qn_ref, qpe_ref, snew_ref, vnew_ref, c_ref, kpe_ref, wt_ref,
                 out_ref, m_ref, l_ref, acc_ref, spe_ref, qcol_ref, *, H, TK, NK):
    b = pl.program_id(1)
    k = pl.program_id(2)
    seq = seq_ref[b]

    @pl.when(k == 0)
    def _init():
        snew = snew_ref[0]  # [H, 128] (broadcast over lanes)
        for h in range(H):
            m_ref[h] = snew[h:h + 1, :]
        qT = qn_ref[0].T  # [128, H]
        for h in range(H):
            qcol_ref[h] = qT[:, h:h + 1]
        l_ref[...] = jnp.ones_like(l_ref)
        acc_ref[...] = jnp.zeros_like(acc_ref)

    @pl.when(k * TK < seq)
    def _compute():
        c = c_ref[0]  # [TK, 512] bf16
        kpe = kpe_ref[0]  # [TK, 64] bf16
        spe_ref[...] = jax.lax.dot_general(qpe_ref[0], kpe, (((1,), (1,)), ((), ())),
                                           preferred_element_type=F32)  # [H, TK]
        pos = k * TK + jax.lax.broadcasted_iota(jnp.int32, (1, TK), 1)
        valid = pos < seq

        def body(h, carry):
            w = wt_ref[pl.ds(pl.multiple_of(h * 256, 256), 256), :]  # [256, 512]
            kvT = jax.lax.dot_general(w, c, (((1,), (1,)), ((), ())),
                                      preferred_element_type=F32)  # [256, TK]
            kvT = kvT.astype(BF16).astype(F32)
            kT = kvT[:128]
            vT = kvT[128:]
            qcol = qcol_ref[h]  # [128, 1] f32
            s = jnp.sum(kT * qcol, axis=0, keepdims=True) + spe_ref[pl.ds(h, 1), :]
            s = round_score(s)
            s = jnp.where(valid, s, -jnp.inf)
            m_old = m_ref[h]  # [1, 128]
            m_new = jnp.maximum(m_old, jnp.max(s, axis=1, keepdims=True))
            alpha = jnp.exp(m_old - m_new)
            p = jnp.exp(s - m_new[:, :1])  # [1, TK]
            l_ref[h] = alpha * l_ref[h] + jnp.sum(p, axis=1, keepdims=True)
            m_ref[h] = m_new
            pb = p.astype(BF16).astype(F32)
            contrib = vT * pb  # [128, TK]
            LW = min(TK, 128)
            part = contrib[:, 0:LW]
            for i in range(1, TK // LW):
                part = part + contrib[:, i * LW:(i + 1) * LW]
            acc_ref[h] = alpha[:, :1] * acc_ref[h] + part
            return carry

        jax.lax.fori_loop(0, H, body, 0, unroll=2)

    @pl.when(k == NK - 1)
    def _finish():
        snew = snew_ref[0]
        vnew = vnew_ref[0].astype(F32)  # [H, 128]
        rows = []
        for h in range(H):
            m = m_ref[h]  # [1,128]
            wn = jnp.exp(snew[h:h + 1, :] - m)  # [1,128]
            o = jnp.sum(acc_ref[h].T, axis=0, keepdims=True)  # [1, 128]
            rows.append((o + wn * vnew[h:h + 1, :]) / l_ref[h])
        out_ref[0] = jnp.concatenate(rows, axis=0).astype(BF16)


def attention(seq_lens, qn, qpe, snew, vnew, c_kv_cache, k_pe_cache, wt):
    B, cap, _ = c_kv_cache.shape
    heads = qn.shape[1]
    H = 32 if heads % 32 == 0 else heads
    G = heads // H
    TK = min(512, cap)
    assert cap % TK == 0
    NK = cap // TK

    def cache_map(g, b, k, seq):
        last = jnp.maximum((seq[b] + TK - 1) // TK - 1, 0)
        return (b, jnp.minimum(k, last), 0)

    kernel = functools.partial(_attn_kernel, H=H, TK=TK, NK=NK)
    interpret = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(G, B, NK),
        in_specs=[
            pl.BlockSpec((1, H, 128), lambda g, b, k, seq: (b, g, 0)),
            pl.BlockSpec((1, H, 64), lambda g, b, k, seq: (b, g, 0)),
            pl.BlockSpec((1, H, 128), lambda g, b, k, seq: (b, g, 0)),
            pl.BlockSpec((1, H, 128), lambda g, b, k, seq: (b, g, 0)),
            pl.BlockSpec((1, TK, 512), cache_map),
            pl.BlockSpec((1, TK, 64), cache_map),
            pl.BlockSpec((H * 256, 512), lambda g, b, k, seq: (g, 0)),
        ],
        out_specs=pl.BlockSpec((1, H, 128), lambda g, b, k, seq: (b, g, 0)),
        scratch_shapes=[
            pltpu.VMEM((H, 1, 128), F32),
            pltpu.VMEM((H, 1, 128), F32),
            pltpu.VMEM((H, 128, min(TK, 128)), F32),
            pltpu.VMEM((H, TK), F32),
            pltpu.VMEM((H, 128, 1), F32),
        ],
    )
    return pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((B, heads, 128), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        interpret=interpret,
    )(seq_lens, qn, qpe, snew, vnew, c_kv_cache, k_pe_cache, wt)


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

    # New token's own key/value (always visible).
    kv_new = mm(new_c, w_kvb).reshape(batch, heads, 256)
    s_new = (jnp.einsum("bhd,bhd->bh", q_nope, kv_new[..., :128], preferred_element_type=F32)
             + jnp.einsum("bhd,bd->bh", q_pe, new_pe, preferred_element_type=F32))
    s_new = round_score(s_new)
    s_new = jnp.broadcast_to(s_new[..., None], (batch, heads, 128))
    v_new = kv_new[..., 128:]

    wt = w_kvb.T  # [heads*256, 512]
    qn = q_nope.astype(F32)
    attn = attention(seq_lens.astype(jnp.int32), qn, q_pe, s_new, v_new, c_kv_cache, k_pe_cache, wt)

    residual = x + mm(attn.reshape(batch, heads * 128), wo)
    z = rms(residual, post_attention_norm)
    gate, up = mm(z, w_gate), mm(z, w_up)
    return residual + mm(jax.nn.silu(gate) * up, w_down), new_c, new_pe
