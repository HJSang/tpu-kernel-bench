"""Qwen3.5-27B GDN decoder layer decode: XLA weight-streaming linears + a fused Pallas GDN state step.

The recurrent state (the dominant non-weight traffic, 400 MB at batch 64) is read once and written once
by a Pallas kernel that does decay, k@S, q@S, the delta-rule update and the output in one VMEM pass:
  pk = k@S, pq = q@S (on the old state), delta = beta*v - beta*e*pk,
  S' = e*S + outer(k, delta), o = q@S' = e*pq + (q.k)*delta.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(F32))).astype(BF16)


def l2norm(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)


def _gdn_kernel(s_ref, qk_ref, p_ref, so_ref, o_ref, *, kh):
    for j in range(kh):
        kc = qk_ref[0, 0, :, j:j + 1]            # [128, 1] key head j along sublanes
        qc = qk_ref[0, 0, :, kh + j:kh + j + 1]  # [128, 1]
        for r in range(3):
            h = 3 * j + r
            s = s_ref[0, h]                       # [128, 128] f32
            bv = p_ref[0, 0, 0, h:h + 1, :]       # beta * v
            be = p_ref[0, 0, 1, h:h + 1, :]       # beta * exp(g)
            e = p_ref[0, 0, 2, h:h + 1, :]        # exp(g)
            qk = p_ref[0, 0, 3, h:h + 1, :]       # q . k
            pk = jnp.sum(kc * s, axis=0, keepdims=True)
            pq = jnp.sum(qc * s, axis=0, keepdims=True)
            delta = bv - be * pk
            o_ref[0, 0, h:h + 1, :] = e * pq + qk * delta
            so_ref[0, h] = e * s + kc * delta


def gdn_step(rec_state, q, k, v, beta, eg):
    """q, k: [B,16,128] f32 (normalized/scaled); v: [B,48,128]; beta, eg: [B,48]."""
    batch = rec_state.shape[0]
    groups = 4 if batch <= 16 else 2
    hb = 48 // groups
    kh = 16 // groups
    qkd = jnp.sum(q * k, axis=-1)                         # [B,16]
    qkd = jnp.repeat(qkd, 3, axis=1)                      # [B,48]
    ones = jnp.ones((1, 1, 128), F32)
    p = jnp.stack([
        beta[..., None] * v,
        (beta * eg)[..., None] * ones,
        eg[..., None] * ones,
        qkd[..., None] * ones,
    ], axis=1)                                            # [B,4,48,128]
    p = p.reshape(batch, 4, groups, hb, 128).transpose(0, 2, 1, 3, 4)  # [B,G,4,hb,128]
    kt = k.reshape(batch, groups, kh, 128).transpose(0, 1, 3, 2)       # [B,G,128,kh]
    qt = q.reshape(batch, groups, kh, 128).transpose(0, 1, 3, 2)
    qkt = jnp.concatenate([kt, qt], axis=-1)                           # [B,G,128,2kh]

    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    new_state, o = pl.pallas_call(
        functools.partial(_gdn_kernel, kh=kh),
        grid=(batch, groups),
        in_specs=[
            pl.BlockSpec((1, hb, 128, 128), lambda b, g: (b, g, 0, 0)),
            pl.BlockSpec((1, 1, 128, 2 * kh), lambda b, g: (b, g, 0, 0)),
            pl.BlockSpec((1, 1, 4, hb, 128), lambda b, g: (b, g, 0, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((1, hb, 128, 128), lambda b, g: (b, g, 0, 0)),
            pl.BlockSpec((1, 1, hb, 128), lambda b, g: (b, g, 0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct(rec_state.shape, F32),
            jax.ShapeDtypeStruct((batch, groups, hb, 128), F32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **extra,
    )(rec_state, qkt, p)
    return new_state, o.reshape(batch, 48, 128)


def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down):
    batch = hidden.shape[0]
    n = rms(hidden, input_norm)
    qkv, z = mm(n, w_qkv), mm(n, w_z).reshape(batch, 48, 128)
    b, a = mm(n, w_b), mm(n, w_a)

    raw = jnp.concatenate([conv_state.astype(BF16), qkv[:, None]], axis=1)
    conv = jnp.einsum("btc,ct->bc", raw, conv_w, preferred_element_type=F32).astype(BF16)
    act = jax.nn.silu(conv).astype(BF16)
    q = act[:, :2048].reshape(batch, 16, 128).astype(F32)
    k = act[:, 2048:4096].reshape(batch, 16, 128).astype(F32)
    v = act[:, 4096:].reshape(batch, 48, 128).astype(F32)
    q, k = l2norm(q) / jnp.sqrt(F32(128.0)), l2norm(k)
    beta = jax.nn.sigmoid(b).astype(BF16).astype(F32)
    g = -jnp.exp(a_log.astype(F32)) * jax.nn.softplus(a.astype(F32) + dt_bias.astype(F32))

    state, core = gdn_step(rec_state, q, k, v, beta, jnp.exp(g))
    core = core.astype(BF16)

    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=-1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed * o_norm).astype(BF16)
    gated = (normed.astype(F32) * jax.nn.silu(z.astype(F32))).astype(BF16)
    h = (hidden + mm(gated.reshape(batch, 6144), w_out)).astype(BF16)

    n = rms(h, post_norm)
    activated = (jax.nn.silu(mm(n, w_gate)) * mm(n, w_up)).astype(BF16)
    h = (h + mm(activated, w_down)).astype(BF16)
    return h, raw[:, 1:].astype(F32), state
