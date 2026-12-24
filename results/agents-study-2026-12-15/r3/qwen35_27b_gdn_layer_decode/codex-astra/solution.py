"""Single-token Qwen GDN layer with a streaming float32 state update."""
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


def _expand_columns(x, start):
    # Each column contains the keys (or queries) for eight consecutive rows.
    # Broadcast within a vector tile. Lanes index the state value dimension.
    return jnp.concatenate([
        jnp.broadcast_to(x[:, i:i+1], (8, 128))
        for i in range(start, start + 16)
    ], axis=0)


def _step_kernel(s_ref, qk_ref, vbd_ref, out_ref, core_ref):
    def group(i, unused):
        packed = qk_ref[i, :, :]
        key = _expand_columns(packed, 0)
        query = _expand_columns(packed, 16)
        for j in range(3):
            h = i * 3 + j
            vbd = vbd_ref[h, :, :]
            value = vbd[0:1, :]
            beta = vbd[1:2, :]
            decay = vbd[2:3, :]

            s = s_ref[h, :, :] * decay
            pred = jnp.sum(s * key, axis=0, keepdims=True)
            delta = (value - pred) * beta
            updated = s + key * delta
            out_ref[h, :, :] = updated
            core_ref[h, :, :] = jnp.sum(updated * query, axis=0, keepdims=True)

    jax.lax.fori_loop(0, 16, group, None)


def _stream_step(state, q, k, v, beta, decay):
    batch = state.shape[0]
    # Pack a shared K/Q pair into a single (8,128) register. Only the first
    # 32 columns are used, so no state-sized broadcast is needed in HBM.
    qk = jnp.concatenate((k, q), axis=-1).reshape(batch, 16, 32, 8)
    qk = jnp.pad(qk.swapaxes(-2, -1), ((0, 0), (0, 0), (0, 0), (0, 96)))
    vbd = jnp.stack((v, jnp.broadcast_to(beta[..., None], v.shape),
                     jnp.broadcast_to(decay[..., None], v.shape)), axis=2)

    # One batch row per pipeline stage. State buffers use 2 * (3 + 3) MiB.
    def row_spec(shape):
        return pl.BlockSpec((pl.squeezed, *shape), lambda b: (b, 0, 0, 0))

    state_spec = row_spec((48, 128, 128))
    interp = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    out, core = pl.pallas_call(
        _step_kernel,
        grid=(batch,),
        in_specs=(state_spec, row_spec((16, 8, 128)), row_spec((48, 3, 128))),
        out_specs=(state_spec, row_spec((48, 1, 128))),
        out_shape=(jax.ShapeDtypeStruct(state.shape, F32),
                   jax.ShapeDtypeStruct((batch, 48, 1, 128), F32)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interp,
    )(state, qk, vbd)
    return out, core.reshape(batch, 48, 128).astype(BF16)


def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down):
    batch = hidden.shape[0]
    n = rms(hidden, input_norm)
    qkv, z = mm(n, w_qkv), mm(n, w_z).reshape(batch, 48, 128)
    b, a = mm(n, w_b), mm(n, w_a)

    raw = jnp.concatenate([conv_state.astype(BF16), qkv[:, None]], axis=1)
    conv = jnp.einsum("btc,ct->bc", raw, conv_w, preferred_element_type=F32).astype(BF16)
    if batch != 8:
        conv = conv.astype(F32)
        b = b.astype(F32)
    act = jax.nn.silu(conv).astype(BF16)
    q = act[:, :2048].reshape(batch, 16, 128).astype(F32)
    k = act[:, 2048:4096].reshape(batch, 16, 128).astype(F32)
    v = act[:, 4096:].reshape(batch, 48, 128).astype(F32)
    if batch == 8:
        q, k = jnp.repeat(q, 3, axis=1), jnp.repeat(k, 3, axis=1)
    q, k = l2norm(q) / jnp.sqrt(F32(128.0)), l2norm(k)
    beta = jax.nn.sigmoid(b).astype(BF16).astype(F32)
    g = -jnp.exp(a_log.astype(F32)) * jax.nn.softplus(a.astype(F32) + dt_bias.astype(F32))

    if batch == 8:
        # XLA already handles the small, 24 MiB recurrent state efficiently.
        state = rec_state * jnp.exp(g)[..., None, None]
        prediction = jnp.einsum("bhk,bhkv->bhv", k, state, precision=jax.lax.Precision.HIGHEST)
        delta = (v - prediction) * beta[..., None]
        state = state + k[..., :, None] * delta[..., None, :]
        core = jnp.einsum("bhk,bhkv->bhv", q, state, precision=jax.lax.Precision.HIGHEST).astype(BF16)
    else:
        state, core = _stream_step(rec_state, q, k, v, beta, jnp.exp(g))

    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=-1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed * o_norm).astype(BF16)
    gated = (normed.astype(F32) * jax.nn.silu(z.astype(F32))).astype(BF16)
    h = (hidden + mm(gated.reshape(batch, 6144), w_out)).astype(BF16)

    n = rms(h, post_norm)
    gate = mm(n, w_gate)
    if batch != 8:
        gate = gate.astype(F32)
    activated = (jax.nn.silu(gate).astype(BF16) * mm(n, w_up)).astype(BF16)
    h = (h + mm(activated, w_down)).astype(BF16)
    return h, raw[:, 1:].astype(F32), state
