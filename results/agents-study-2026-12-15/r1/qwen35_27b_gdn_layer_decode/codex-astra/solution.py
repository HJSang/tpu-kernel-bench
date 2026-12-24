"""One-token Qwen3.5 Gated DeltaNet layer."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
BF16 = jnp.bfloat16
EPS = 1e-6


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(F32))).astype(BF16)


def l2norm(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)


def _reduce_rows(x):
    # Pair whole 8x128 vector tiles in a tree before summing across
    # sublanes. Each slice boundary falls on a register boundary.
    for half in (64, 32, 16, 8):
        x = x[:half, :] + x[half:, :]
    return jnp.sum(x, axis=0, keepdims=True)


def _recur_kernel(state_ref, params_ref, v_ref, new_ref, core_ref):
    # The leading dimension indexes groups of three consecutive value heads.
    # One iteration consumes 192 KiB of state and produces the same amount.
    @pl.loop(0, state_ref.shape[0])
    def group(i):
        # Replicate rows before transposing to get aligned 128x128 tiles.
        q = jnp.broadcast_to(params_ref[i, 0:1, :], (128, 128)).T
        k = jnp.broadcast_to(params_ref[i, 1:2, :], (128, 128)).T
        for h in range(3):
            beta = params_ref[i, 2 + h:3 + h, :]
            decay = params_ref[i, 5 + h:6 + h, :]
            s = state_ref[i, h, :, :] * decay
            pred = _reduce_rows(k * s)
            delta = (v_ref[i, h:h + 1, :] - pred) * beta
            updated = s + k * delta
            new_ref[i, h, :, :] = updated
            core_ref[i, h:h + 1, :] = _reduce_rows(q * updated)


def _recur(state, q, k, v, beta, decay):
    # Eight groups per DMA block. Both double-buffered state windows together
    # occupy 6 MiB, leaving room for vectors and compiler scratch.
    groups = q.shape[0] * 16
    block = 8
    vectors = (groups, 3, 128)
    params = jnp.concatenate((
        q.reshape(groups, 1, 128), k.reshape(groups, 1, 128),
        jnp.broadcast_to(beta.reshape(groups, 3, 1), vectors),
        jnp.broadcast_to(decay.reshape(groups, 3, 1), vectors),
    ), axis=1)
    state_spec = pl.BlockSpec((block, 3, 128, 128), lambda g: (g, 0, 0, 0))
    param_spec = pl.BlockSpec((block, 8, 128), lambda g: (g, 0, 0))
    vec_spec = pl.BlockSpec((block, 3, 128), lambda g: (g, 0, 0))
    grouped = state.reshape(groups, 3, 128, 128)
    new, core = pl.pallas_call(
        _recur_kernel,
        grid=(groups // block,),
        in_specs=(state_spec, param_spec, vec_spec),
        out_specs=(state_spec, vec_spec),
        out_shape=(jax.ShapeDtypeStruct(grouped.shape, F32),
                   jax.ShapeDtypeStruct(vectors, F32)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(grouped, params, v.reshape(vectors))
    return new.reshape(state.shape), core.reshape(v.shape).astype(BF16)


def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down):
    batch = hidden.shape[0]
    small = batch == 8
    n = rms(hidden, input_norm)
    qkv, z = mm(n, w_qkv), mm(n, w_z).reshape(batch, 48, 128)
    b, a = mm(n, w_b), mm(n, w_a)

    raw = jnp.concatenate([conv_state.astype(BF16), qkv[:, None]], axis=1)
    if small:
        conv = jnp.einsum("btc,ct->bc", raw, conv_w, preferred_element_type=F32).astype(BF16)
        act = jax.nn.silu(conv).astype(BF16)
    else:
        w = conv_w.T.astype(F32)
        terms = [raw[:, t].astype(F32) * w[t] for t in range(4)]
        conv = ((terms[0] + terms[1]) + (terms[2] + terms[3])).astype(BF16)
        act = jax.nn.silu(conv.astype(F32)).astype(BF16)
    q = act[:, :2048].reshape(batch, 16, 128).astype(F32)
    k = act[:, 2048:4096].reshape(batch, 16, 128).astype(F32)
    v = act[:, 4096:].reshape(batch, 48, 128).astype(F32)
    if small:
        q, k = jnp.repeat(q, 3, axis=1), jnp.repeat(k, 3, axis=1)
    q, k = l2norm(q) / jnp.sqrt(F32(128.0)), l2norm(k)
    beta = jax.nn.sigmoid(b if small else b.astype(F32)).astype(BF16).astype(F32)
    g = -jnp.exp(a_log.astype(F32)) * jax.nn.softplus(a.astype(F32) + dt_bias.astype(F32))

    if small:
        state = rec_state * jnp.exp(g)[..., None, None]
        prediction = jnp.einsum("bhk,bhkv->bhv", k, state, precision=jax.lax.Precision.HIGHEST)
        delta = (v - prediction) * beta[..., None]
        state = state + k[..., :, None] * delta[..., None, :]
        core = jnp.einsum("bhk,bhkv->bhv", q, state, precision=jax.lax.Precision.HIGHEST).astype(BF16)
    else:
        state, core = _recur(rec_state, q, k, v, beta, jnp.exp(g))

    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=-1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed * o_norm).astype(BF16)
    gated = (normed.astype(F32) * jax.nn.silu(z.astype(F32))).astype(BF16)
    h = (hidden + mm(gated.reshape(batch, 6144), w_out)).astype(BF16)

    n = rms(h, post_norm)
    gate = mm(n, w_gate)
    activated = (jax.nn.silu(gate if small else gate.astype(F32)).astype(BF16) * mm(n, w_up)).astype(BF16)
    h = (h + mm(activated, w_down)).astype(BF16)
    return h, raw[:, 1:].astype(F32), state
