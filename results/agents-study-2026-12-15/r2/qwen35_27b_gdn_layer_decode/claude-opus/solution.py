"""Qwen3.5-27B GDN decoder layer decode: XLA weight-streaming linears + fused Pallas GDN state step.

The recurrent state step is a single memory-bound pass: read S0 once, write S_new once.
Using S_new = d*S0 + k (x) delta, the two contractions are taken against S0:
  kS = k@S0, qS = q@S0, delta = beta*(v - d*kS), o = d*qS + (q.k)*delta.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16

NH = 48      # value heads
NK = 16      # q/k heads
DK = 128
GROUP_K = 8  # q/k heads per transposed group (=> 24 value heads)


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(F32))).astype(BF16)


def l2norm(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)


def _gdn_kernel(dec_ref, beta_ref, qk_ref,            # scalar prefetch (SMEM): [B, 48] each
                qT_ref, kT_ref, v_ref, s_ref,         # VMEM inputs
                s_out_ref, o_ref, *, n_groups):
    b = pl.program_id(0)
    hblk = pl.program_id(1)
    hb = n_groups * GROUP_K * 3

    def group_body(g, carry):
        qT = qT_ref[0, g]          # [128, 8]
        kT = kT_ref[0, g]          # [128, 8]
        for jj in range(GROUP_K):
            qc = jnp.broadcast_to(qT[:, jj:jj + 1], (DK, DK))
            kc = jnp.broadcast_to(kT[:, jj:jj + 1], (DK, DK))
            for r in range(3):
                hl = g * (GROUP_K * 3) + jj * 3 + r      # local head index in block
                hg = hblk * hb + hl                       # global head index
                d = dec_ref[b, hg]
                be = beta_ref[b, hg]
                qkv_s = qk_ref[b, hg]
                s0 = s_ref[0, hl]                         # [128, 128]
                ks = jnp.sum(kc * s0, axis=0, keepdims=True)   # [1, 128]
                qs = jnp.sum(qc * s0, axis=0, keepdims=True)
                v = v_ref[0, pl.ds(hl, 1), :]             # [1, 128]
                delta = be * (v - d * ks)
                s_out_ref[0, hl] = d * s0 + kc * delta
                o_ref[0, pl.ds(hl, 1), :] = d * qs + qkv_s * delta
        return carry

    jax.lax.fori_loop(0, n_groups, group_body, 0)


def gdn_step(q, k, v, dec, beta, rec_state):
    """q, k: [B,16,128] f32 (normalized, q scaled); v: [B,48,128] f32; dec, beta: [B,48] f32."""
    batch = q.shape[0]
    qk = jnp.repeat(jnp.sum(q * k, axis=-1), 3, axis=1)                    # [B,48]
    # [B, 2, 128, 8]: group-major, transposed so heads are lanes.
    qT = q.reshape(batch, NK // GROUP_K, GROUP_K, DK).transpose(0, 1, 3, 2)
    kT = k.reshape(batch, NK // GROUP_K, GROUP_K, DK).transpose(0, 1, 3, 2)

    n_groups = 2 if batch >= 32 else 1
    hb = n_groups * GROUP_K * 3
    n_hblk = NH // hb

    kernel = functools.partial(_gdn_kernel, n_groups=n_groups)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
        grid=(batch, n_hblk),
        in_specs=[
            pl.BlockSpec((1, n_groups, DK, GROUP_K), lambda b, h, *_: (b, h, 0, 0)),
            pl.BlockSpec((1, n_groups, DK, GROUP_K), lambda b, h, *_: (b, h, 0, 0)),
            pl.BlockSpec((1, hb, DK), lambda b, h, *_: (b, h, 0)),
            pl.BlockSpec((1, hb, DK, DK), lambda b, h, *_: (b, h, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((1, hb, DK, DK), lambda b, h, *_: (b, h, 0, 0)),
            pl.BlockSpec((1, hb, DK), lambda b, h, *_: (b, h, 0)),
        ],
    )
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    new_state, o = pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=[
            jax.ShapeDtypeStruct(rec_state.shape, F32),
            jax.ShapeDtypeStruct((batch, NH, DK), F32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **extra,
    )(dec, beta, qk, qT, kT, v, rec_state)
    return new_state, o


def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down):
    batch = hidden.shape[0]
    n = rms(hidden, input_norm)
    qkv, z = mm(n, w_qkv), mm(n, w_z).reshape(batch, NH, DK)
    b, a = mm(n, w_b), mm(n, w_a)

    raw = jnp.concatenate([conv_state.astype(BF16), qkv[:, None]], axis=1)
    conv = jnp.einsum("btc,ct->bc", raw, conv_w, preferred_element_type=F32).astype(BF16)
    act = jax.nn.silu(conv).astype(BF16)
    q = act[:, :2048].reshape(batch, NK, DK).astype(F32)
    k = act[:, 2048:4096].reshape(batch, NK, DK).astype(F32)
    v = act[:, 4096:].reshape(batch, NH, DK).astype(F32)
    q, k = l2norm(q) / jnp.sqrt(F32(128.0)), l2norm(k)
    beta = jax.nn.sigmoid(b).astype(BF16).astype(F32)
    g = -jnp.exp(a_log.astype(F32)) * jax.nn.softplus(a.astype(F32) + dt_bias.astype(F32))
    dec = jnp.exp(g)

    state, core = gdn_step(q, k, v, dec, beta, rec_state)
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
