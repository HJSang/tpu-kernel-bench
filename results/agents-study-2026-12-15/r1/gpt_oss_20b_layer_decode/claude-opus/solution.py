"""gpt-oss odd-layer decode: Pallas flash-decode attention (skips cache past seq_len) and a Pallas
MoE kernel that streams only the routed experts' weights."""
import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
F32 = jnp.float32
BF16 = jnp.bfloat16
NEG = -1e30


def _interp():
    if jax.default_backend() != "tpu":
        return dict(interpret=pltpu.InterpretParams())
    return {}


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (weight * y).astype(BF16)


def rope(x, positions):
    j = jnp.arange(32, dtype=F32)
    correction = lambda rotations: 64 * math.log(4096 / (rotations * 2 * math.pi)) / (2 * math.log(150000))
    low, high = max(correction(32), 0.0), min(correction(1), 63.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    pos_freqs = 150000.0 ** (2 * j / 64)
    inv = (1.0 - ramp) / pos_freqs + ramp / (32.0 * pos_freqs)
    angle = positions.astype(F32)[:, None] * inv[None, :]
    factor = 1.0 + 0.1 * math.log(32.0)
    cos = (factor * jnp.cos(angle)).astype(BF16)[:, None, :]
    sin = (factor * jnp.sin(angle)).astype(BF16)[:, None, :]
    first, second = x[..., :32], x[..., 32:]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


# ----------------------------------------------------------------------------------------------
# Attention: flash decode over the cache, block-diagonal Q so all 64 heads share one matmul.
# ----------------------------------------------------------------------------------------------
def _attn_kernel(lens_ref, q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, m_sc, l_sc, acc_sc, *, tc, nc):
    b = pl.program_id(0)
    c = pl.program_id(1)
    n = lens_ref[b]

    @pl.when(c == 0)
    def _():
        m_sc[...] = jnp.full(m_sc.shape, NEG, F32)
        l_sc[...] = jnp.zeros(l_sc.shape, F32)
        acc_sc[...] = jnp.zeros(acc_sc.shape, F32)

    @pl.when(c * tc < n)
    def _():
        q = q_ref[0]                      # [64, 512] bf16, pre-scaled by 0.125 (exact)
        k = k_ref[0]                      # [tc, 512]
        s = jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())), preferred_element_type=F32)
        s = s.astype(BF16).astype(F32)    # [64, tc]
        pos = c * tc + jax.lax.broadcasted_iota(jnp.int32, s.shape, 1)
        valid = pos < n
        s = jnp.where(valid, s, -jnp.inf)
        m_prev = m_sc[...]                # [64, 128]
        m_cur = jnp.max(s, axis=1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_cur)
        d = (s - m_new[:, :1]).astype(BF16).astype(F32)
        p = jnp.exp(d)
        alpha = jnp.exp(m_prev - m_new)
        l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=1, keepdims=True)
        m_sc[...] = m_new
        pv = jnp.dot(p.astype(BF16), v_ref[0], preferred_element_type=F32)   # [64, 512]
        acc_sc[...] = alpha[:, :1] * acc_sc[...] + pv

    @pl.when(c == nc - 1)
    def _():
        acc = acc_sc[...]
        row = jax.lax.broadcasted_iota(jnp.int32, acc.shape, 0)
        col = jax.lax.broadcasted_iota(jnp.int32, acc.shape, 1)
        acc = jnp.where(row // 8 == col // 64, acc, 0.0)
        f = acc[:, 0:128] + acc[:, 128:256] + acc[:, 256:384] + acc[:, 384:512]
        o_ref[0] = f
        m_ref[0] = m_sc[...]
        l_ref[0] = l_sc[...]


def attention(q, k_new, v_new, k_cache, v_cache, seq_lens, sinks):
    batch, cap = k_cache.shape[:2]
    tc = min(cap, 2048 if batch <= 16 else 1024)
    while cap % tc:
        tc //= 2
    nc = cap // tc
    kc = k_cache.reshape(batch, cap, 512)
    vc = v_cache.reshape(batch, cap, 512)
    qs = (q * jnp.asarray(0.125, BF16))                       # [B, 64, 64], exact
    eye = (jnp.arange(64)[:, None] // 8 == jnp.arange(8)[None, :]).astype(BF16)   # [64 heads, 8 kv]
    qbd = (qs[:, :, None, :] * eye[None, :, :, None]).reshape(batch, 64, 512)

    def kv_map(b, c, lens):
        last = jnp.maximum((lens[b] + tc - 1) // tc - 1, 0)
        return (b, jnp.minimum(c, last), 0)

    out_shape = [jax.ShapeDtypeStruct((batch, 64, 128), F32)] * 3
    o, m, l = pl.pallas_call(
        functools.partial(_attn_kernel, tc=tc, nc=nc),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, nc),
            in_specs=[pl.BlockSpec((1, 64, 512), lambda b, c, lens: (b, 0, 0)),
                      pl.BlockSpec((1, tc, 512), kv_map),
                      pl.BlockSpec((1, tc, 512), kv_map)],
            out_specs=[pl.BlockSpec((1, 64, 128), lambda b, c, lens: (b, 0, 0))] * 3,
            scratch_shapes=[pltpu.VMEM((64, 128), F32), pltpu.VMEM((64, 128), F32),
                            pltpu.VMEM((64, 512), F32)]),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary"),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **_interp(),
    )(seq_lens.astype(jnp.int32), qbd, kc, vc)
    o = o[..., :64] + o[..., 64:]                           # [B, 64, 64]
    m = m[..., 0]
    l = l[..., 0]
    # New token and sink logits.
    kn = jnp.repeat(k_new, 8, axis=1)                       # [B, 64, 64]
    vn = jnp.repeat(v_new, 8, axis=1)
    s_new = jnp.sum(q.astype(F32) * kn.astype(F32), axis=-1).astype(BF16)
    s_new = (s_new * jnp.asarray(0.125, BF16)).astype(F32)  # [B, 64]
    sk = jnp.broadcast_to(sinks.astype(F32)[None, :], s_new.shape)
    mf = jnp.maximum(jnp.maximum(m, s_new), sk)
    alpha = jnp.exp(m - mf)
    e_new = jnp.exp((s_new - mf).astype(BF16).astype(F32))
    e_sink = jnp.exp((sk - mf).astype(BF16).astype(F32))
    lf = alpha * l + e_new + e_sink
    num = alpha[..., None] * o + e_new[..., None] * vn.astype(F32)
    return (num / lf[..., None]).astype(BF16)               # [B, 64, 64]


# ----------------------------------------------------------------------------------------------
# MoE: stream only routed experts; gate_up tiled along N (1152 cols = 576 gate/up pairs), the
# matching 576 rows of w_down consumed in the same step.
# ----------------------------------------------------------------------------------------------
TN = 1152
NJ = 5760 // TN
TD = TN // 2


def _act(gate, up):
    gate = jnp.minimum(gate, 7.0)
    up = jnp.clip(up, -7.0, 7.0)
    t = (gate * 1.702).astype(BF16).astype(F32)
    sig = (1.0 / (1.0 + jnp.exp(-t))).astype(BF16).astype(F32)
    glu = (gate * sig).astype(BF16).astype(F32)
    up1 = (up + 1.0).astype(BF16).astype(F32)
    return (up1 * glu).astype(BF16)


def _moe_kernel(ids_ref, nused_ref, z_ref, wgu_ref, bgu_ref, wd_ref, bd_ref, r_ref, p2_ref,
                out_ref, gated_sc, acc_sc, moe_sc):
    i = pl.program_id(0)
    j = pl.program_id(1)
    nused = nused_ref[0]

    @pl.when((i == 0) & (j == 0))
    def _():
        moe_sc[...] = jnp.zeros(moe_sc.shape, F32)

    @pl.when(i < nused)
    def _():
        @pl.when(j == 0)
        def _():
            acc_sc[...] = jnp.zeros(acc_sc.shape, F32)

        gu = jnp.dot(z_ref[...], wgu_ref[0], preferred_element_type=F32)      # [Bp, TN]
        gu = (gu.astype(BF16).astype(F32) + bgu_ref[0].astype(F32)).astype(BF16)
        p2 = p2_ref[...]
        for cc in range(TN // 256):
            r = jnp.dot(gu[:, 256 * cc:256 * (cc + 1)], p2, preferred_element_type=F32)
            gated_sc[:, 128 * cc:128 * (cc + 1)] = _act(r[:, :128], r[:, 128:]).astype(F32)
        rem = TN % 256
        if rem:
            base = TN - rem
            r = jnp.dot(gu[:, base:TN], p2_ref[0:rem, :], preferred_element_type=F32)
            g = _act(r[:, :128], r[:, 128:]).astype(F32)
            gated_sc[:, base // 2:TD] = g[:, :rem // 2]
        acc_sc[...] += jnp.dot(gated_sc[...].astype(BF16), wd_ref[0], preferred_element_type=F32)

        @pl.when(j == NJ - 1)
        def _():
            o = (acc_sc[...].astype(BF16).astype(F32) + bd_ref[0].astype(F32)).astype(BF16)
            w = r_ref[0][:, 0:1]
            wt = (o.astype(F32) * w).astype(BF16).astype(F32)
            moe_sc[...] = (moe_sc[...] + wt).astype(BF16).astype(F32)

    @pl.when((i == pl.num_programs(0) - 1) & (j == NJ - 1))
    def _():
        out_ref[...] = moe_sc[...].astype(BF16)


def moe(z, indices, weights, w_gate_up, b_gate_up, w_down, b_down):
    bp = z.shape[0]
    ne = w_gate_up.shape[0]
    eids = jnp.arange(ne, dtype=jnp.int32)
    route = jnp.sum(jnp.where(indices[:, :, None] == eids[None, None, :],
                              weights.astype(F32)[:, :, None], 0.0), axis=1)        # [Bp, E]
    used = jnp.any(indices[:, :, None] == eids[None, None, :], axis=(0, 1))
    order = jnp.argsort(jnp.where(used, eids, eids + ne)).astype(jnp.int32)
    nused = jnp.sum(used.astype(jnp.int32))
    slot = jnp.arange(ne)
    ids = jnp.where(slot < nused, order, order[jnp.maximum(nused - 1, 0)]).astype(jnp.int32)
    r_sorted = jnp.broadcast_to(route.T[ids][:, :, None], (ne, bp, 128))
    nused_arr = nused.reshape(1)

    rr = jnp.arange(256)[:, None]
    cc = jnp.arange(256)[None, :]
    p2 = (((rr % 2 == 0) & (cc == rr // 2)) | ((rr % 2 == 1) & (cc == 128 + rr // 2))).astype(BF16)

    def jj(i, j, nu):
        return jnp.where(i < nu[0], j, NJ - 1)

    return pl.pallas_call(
        _moe_kernel,
        out_shape=jax.ShapeDtypeStruct((bp, 2880), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(ne, NJ),
            in_specs=[
                pl.BlockSpec((bp, 2880), lambda i, j, ids, nu: (0, 0)),
                pl.BlockSpec((1, 2880, TN), lambda i, j, ids, nu: (ids[i], 0, jj(i, j, nu))),
                pl.BlockSpec((1, 1, TN), lambda i, j, ids, nu: (ids[i], 0, jj(i, j, nu))),
                pl.BlockSpec((1, TD, 2880), lambda i, j, ids, nu: (ids[i], jj(i, j, nu), 0)),
                pl.BlockSpec((1, 1, 2880), lambda i, j, ids, nu: (ids[i], 0, 0)),
                pl.BlockSpec((1, bp, 128), lambda i, j, ids, nu: (i, 0, 0)),
                pl.BlockSpec((256, 256), lambda i, j, ids, nu: (0, 0)),
            ],
            out_specs=pl.BlockSpec((bp, 2880), lambda i, j, ids, nu: (0, 0)),
            scratch_shapes=[pltpu.VMEM((bp, TD), F32), pltpu.VMEM((bp, 2880), F32),
                            pltpu.VMEM((bp, 2880), F32)]),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary"),
                                             vmem_limit_bytes=56 * 1024 * 1024),
        **_interp(),
    )(ids, nused_arr, z, w_gate_up, b_gate_up.reshape(ne, 1, -1), w_down,
      b_down.reshape(ne, 1, -1), r_sorted, p2)


def run(x, seq_lens, k_cache, v_cache, input_norm, post_attention_norm,
        wq, bq, wk, bk, wv, bv, sinks, wo, bo, router_weight, router_bias,
        w_gate_up, b_gate_up, w_down, b_down):
    batch, hidden = x.shape
    a = rms(x, input_norm)
    q = (mm(a, wq) + bq).reshape(batch, 64, 64)
    k = (mm(a, wk) + bk).reshape(batch, 8, 64)
    v = (mm(a, wv) + bv).reshape(batch, 8, 64)
    q, k = rope(q, seq_lens), rope(k, seq_lens)

    attn = attention(q, k, v, k_cache, v_cache, seq_lens, sinks)
    projected = mm(attn.reshape(batch, 4096), wo) + bo
    residual = x + projected
    z = rms(residual, post_attention_norm)

    logits = mm(z, router_weight) + router_bias
    selected, indices = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(selected.astype(F32), axis=-1).astype(BF16)

    bp = -(-batch // 16) * 16
    pad = bp - batch
    zp = jnp.pad(z, ((0, pad), (0, 0)))
    ip = jnp.pad(indices, ((0, pad), (0, 0)), constant_values=-1)
    wp = jnp.pad(weights, ((0, pad), (0, 0)))
    m = moe(zp, ip, wp, w_gate_up, b_gate_up, w_down, b_down)[:batch]
    return residual + m, k, v
