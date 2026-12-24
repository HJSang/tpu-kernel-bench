"""Qwen3.5-27B GDN decoder layer decode.

Linears stay on XLA (weight streaming, already near HBM roofline). The recurrent-state step is a
single-pass Pallas kernel: each state tile is read once and written once, using
  k@S_new-prediction = eg * (k@S_old),   q@S_new = eg * (q@S_old) + (q.k) * delta,
so both reductions run on the old state in the same sweep that produces the new state.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16
NH = 48
DK = 128


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(F32))).astype(BF16)


def l2norm(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)


def _gdn_kernel(q_ref, k_ref, v_ref, eg_ref, beta_ref, s_ref, o_ref, ns_ref):
    hb = s_ref.shape[1]

    def group(gi, carry):
        base = pl.multiple_of(gi * 8, 8)
        q8 = q_ref[0, pl.ds(base, 8), :]
        k8 = k_ref[0, pl.ds(base, 8), :]
        v8 = v_ref[0, pl.ds(base, 8), :]
        eg8 = eg_ref[0, pl.ds(base, 8), :]
        b8 = beta_ref[0, pl.ds(base, 8), :]
        qT = q8.T  # [128, 8]
        kT = k8.T
        qk = jnp.sum(q8 * k8, axis=-1, keepdims=True)  # [8, 1]
        rows = []
        for j in range(8):
            s = s_ref[0, base + j]  # [128, 128] f32, rows indexed by k
            kc = kT[:, j:j + 1]
            qc = qT[:, j:j + 1]
            ks = jnp.sum(kc * s, axis=0, keepdims=True)  # [1, 128]
            qs = jnp.sum(qc * s, axis=0, keepdims=True)
            eg = eg8[j:j + 1, :]
            delta = b8[j:j + 1, :] * (v8[j:j + 1, :] - eg * ks)
            ns_ref[0, base + j] = eg * s + kc * delta
            rows.append(eg * qs + qk[j:j + 1, :] * delta)
        o_ref[0, pl.ds(base, 8), :] = jnp.concatenate(rows, axis=0)
        return carry

    jax.lax.fori_loop(0, hb // 8, group, 0)


def _gdn_step(q, k, v, eg, beta, state):
    batch = state.shape[0]
    hb = 48 if batch >= 32 else 24
    vec_spec = pl.BlockSpec((1, hb, DK), lambda b, h: (b, h, 0))
    st_spec = pl.BlockSpec((1, hb, DK, DK), lambda b, h: (b, h, 0, 0))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _gdn_kernel,
        grid=(batch, NH // hb),
        in_specs=[vec_spec] * 5 + [st_spec],
        out_specs=[vec_spec, st_spec],
        out_shape=[jax.ShapeDtypeStruct((batch, NH, DK), F32),
                   jax.ShapeDtypeStruct(state.shape, F32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(q, k, v, eg, beta, state)


def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down):
    batch = hidden.shape[0]
    n = rms(hidden, input_norm)
    qkv, z = mm(n, w_qkv), mm(n, w_z).reshape(batch, NH, DK)
    b, a = mm(n, w_b), mm(n, w_a)

    raw = jnp.concatenate([conv_state.astype(BF16), qkv[:, None]], axis=1)
    conv = jnp.einsum("btc,ct->bc", raw, conv_w, preferred_element_type=F32).astype(BF16)
    act = jax.nn.silu(conv).astype(BF16)
    q = act[:, :2048].reshape(batch, 16, DK).astype(F32)
    k = act[:, 2048:4096].reshape(batch, 16, DK).astype(F32)
    v = act[:, 4096:].reshape(batch, NH, DK).astype(F32)
    q, k = l2norm(q) / jnp.sqrt(F32(128.0)), l2norm(k)
    q, k = jnp.repeat(q, 3, axis=1), jnp.repeat(k, 3, axis=1)
    beta = jax.nn.sigmoid(b).astype(BF16).astype(F32)
    g = -jnp.exp(a_log.astype(F32)) * jax.nn.softplus(a.astype(F32) + dt_bias.astype(F32))
    eg = jnp.broadcast_to(jnp.exp(g)[..., None], (batch, NH, DK))
    beta = jnp.broadcast_to(beta[..., None], (batch, NH, DK))

    o, state = _gdn_step(q, k, v, eg, beta, rec_state)
    core = o.astype(BF16)

    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=-1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed * o_norm).astype(BF16)
    gated = (normed.astype(F32) * jax.nn.silu(z.astype(F32))).astype(BF16)
    h = (hidden + mm(gated.reshape(batch, 6144), w_out)).astype(BF16)

    n = rms(h, post_norm)
    activated = (jax.nn.silu(mm(n, w_gate)) * mm(n, w_up)).astype(BF16)
    h = (h + mm(activated, w_down)).astype(BF16)
    return h, raw[:, 1:].astype(F32), state
