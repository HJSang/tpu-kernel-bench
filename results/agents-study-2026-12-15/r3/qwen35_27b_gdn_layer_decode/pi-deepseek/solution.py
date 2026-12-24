"""Qwen3.5-27B GDN decoder layer, decode.

The bf16 weight-streaming matmuls are memory bound and already at HBM peak in the plain-JAX
baseline, so they are left alone. The per-head recurrence is not: the [b,48,128,128] float32
state is streamed by the decay kernel, both einsums and the rank-1 update, i.e. about 7
read/write passes over ~1.2 GB at batch 64. For large batches the whole state step (decay,
prediction, rank-1 update, output projection, head gated norm) runs in one Pallas program per
(batch, value head), which reads the state once and writes it once.
A small batch has too little recurrent work to amortize the kernel's per-program cost, so it
keeps the plain-JAX state step (the baseline's own path).
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST
HEAD = 128
SQ128 = F32(128.0)
FUSED_MIN_BATCH = 16


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(F32))).astype(BF16)


def silu(x):
    return x * jax.nn.sigmoid(x)


def l2norm(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)


def _state_body(aux_ref, s_in_ref, s_out_ref, out_ref):
    """One program == one (batch, value head): the whole GDN token update of a 128x128 state.

    aux holds q, k, v, z, o_norm, beta, exp(g) and q.k as the eight rows of one [8,128] tile,
    which doubles as the padded left operand of the single MXU matvec that produces both
    q@s (row 0) and k@s (row 1).
    """
    a = aux_ref[...]                          # [8,128] float32
    s = s_in_ref[...] * a[6]                  # decayed state
    t = jnp.dot(a, s, precision=HIGHEST)      # [8,128]
    delta = a[5] * (a[2] - t[1])              # beta * (v - k@s)
    o = t[0] + a[7] * delta                   # q@s + (q.k) * delta
    core = o.astype(BF16).astype(F32)
    rstd = jax.lax.rsqrt(jnp.sum(core * core) * (1.0 / HEAD) + EPS)
    normed = (core * rstd).astype(BF16).astype(F32)
    z = a[3]
    out_ref[0] = ((normed * a[4]) * (z * jax.nn.sigmoid(z))).astype(BF16)
    s_out_ref[...] = s + a[1][:, None] * delta[None, :]


def state_step(aux, s_in, nheads):
    """aux [nheads,8,128] float32, s_in [nheads,128,128] float32."""
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    sq = pl.Squeezed()
    return pl.pallas_call(
        _state_body,
        out_shape=[jax.ShapeDtypeStruct((nheads, HEAD, HEAD), F32),
                   jax.ShapeDtypeStruct((nheads, 1, HEAD), BF16)],
        in_specs=[pl.BlockSpec((sq, 8, HEAD), lambda i: (i, 0, 0)),
                  pl.BlockSpec((sq, HEAD, HEAD), lambda i: (i, 0, 0))],
        out_specs=[pl.BlockSpec((sq, HEAD, HEAD), lambda i: (i, 0, 0)),
                   pl.BlockSpec((sq, 1, HEAD), lambda i: (i, 0, 0))],
        grid=(nheads,),
        **kw,
    )(aux, s_in)


def _plain_state(q, k, v, z, o_norm, beta, e, rec_state):
    """The baseline's float32 GDN step, used when the batch is too small to fuse."""
    state = rec_state * e[..., None, None]
    prediction = jnp.einsum("bhk,bhkv->bhv", k, state, precision=HIGHEST)
    delta = (v - prediction) * beta[..., None]
    state = state + k[..., :, None] * delta[..., None, :]
    core = jnp.einsum("bhk,bhkv->bhv", q, state, precision=HIGHEST).astype(BF16)
    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=-1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed * o_norm).astype(BF16)
    gated = (normed.astype(F32) * silu(z.astype(F32))).astype(BF16)
    return state, gated


def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down):
    batch = hidden.shape[0]
    n = rms(hidden, input_norm)
    qkv = mm(n, w_qkv)
    z = mm(n, w_z).reshape(batch, 48, HEAD)
    b = mm(n, w_b)
    a = mm(n, w_a)

    # depthwise causal convolution over the four-row window, float32 accumulation
    cs = conv_state.astype(BF16)
    cw = conv_w.astype(F32)
    conv = (cs[:, 0].astype(F32) * cw[:, 0] + cs[:, 1].astype(F32) * cw[:, 1]
            + cs[:, 2].astype(F32) * cw[:, 2] + qkv.astype(F32) * cw[:, 3])
    act = silu(conv.astype(BF16).astype(F32)).astype(BF16)
    new_conv_state = jnp.concatenate([cs[:, 1:].astype(F32), qkv.astype(F32)[:, None]], axis=1)

    q = act[:, :2048].reshape(batch, 16, HEAD).astype(F32)
    k = act[:, 2048:4096].reshape(batch, 16, HEAD).astype(F32)
    v = act[:, 4096:].reshape(batch, 48, HEAD).astype(F32)
    q = jnp.repeat(l2norm(q) / jnp.sqrt(SQ128), 3, axis=1)
    k = jnp.repeat(l2norm(k), 3, axis=1)

    beta = jax.nn.sigmoid(b.astype(F32)).astype(BF16)
    soft = jnp.logaddexp(F32(0.0), a.astype(F32) + dt_bias.astype(F32))
    e = jnp.exp(-jnp.exp(a_log.astype(F32)) * soft)

    if batch < FUSED_MIN_BATCH:
        state, gated = _plain_state(q, k, v, z, o_norm, beta.astype(F32), e, rec_state)
    else:
        beta = beta.astype(F32)
        one = (batch, 48, HEAD)
        aux = jnp.stack([
            q, k, v, z.astype(F32),
            jnp.broadcast_to(o_norm.astype(F32), one),
            jnp.broadcast_to(beta[..., None], one),
            jnp.broadcast_to(e[..., None], one),
            jnp.broadcast_to(jnp.sum(q * k, axis=-1, keepdims=True), one),
        ], axis=2).reshape(batch * 48, 8, HEAD)
        state, gated = state_step(aux, rec_state.reshape(batch * 48, HEAD, HEAD), batch * 48)
        state = state.reshape(batch, 48, HEAD, HEAD)
        gated = gated.reshape(batch, 6144)

    h = (hidden + mm(gated.reshape(batch, 6144), w_out)).astype(BF16)
    n = rms(h, post_norm)
    gate = silu(mm(n, w_gate).astype(F32)).astype(BF16).astype(F32)
    activated = (gate * mm(n, w_up).astype(F32)).astype(BF16)
    h = (h + mm(activated, w_down)).astype(BF16)
    return h, new_conv_state, state
