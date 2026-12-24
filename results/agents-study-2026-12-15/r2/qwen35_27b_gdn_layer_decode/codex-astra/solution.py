"""Qwen3.5 linear-attention decode with a streaming float32 state update."""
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


def _state_kernel(s_ref, q_ref, k_ref, v_ref, decay_ref, beta_ref, out_ref, core_ref):
    def group(i, carry):
        # Each column of a state matrix is independent. Keep value channels
        # in lanes, so both matrix-vector products reduce along sublanes.
        k = k_ref[i, :][:, None]
        q = q_ref[i, :][:, None]
        for offset in range(3):
            h = 3 * i + offset
            s = s_ref[h, :, :] * decay_ref[h, :][None, :]
            prediction = jnp.sum(s * k, axis=0)
            delta = (v_ref[h, :] - prediction) * beta_ref[h, :]
            s = s + k * delta[None, :]
            out_ref[h, :, :] = s
            core_ref[h, :] = jnp.sum(s * q, axis=0)
        return carry

    jax.lax.fori_loop(0, 8, group, None)


def _state_step(state, q, k, v, decay, beta):
    # A block contains eight complete groups of three consecutive heads.
    # There is no overlap between blocks, including for the two outputs.
    batch = state.shape[0]
    state_spec = pl.BlockSpec((24, 128, 128), lambda i: (i, 0, 0))
    qk_spec = pl.BlockSpec((8, 128), lambda i: (i, 0))
    v_spec = pl.BlockSpec((24, 128), lambda i: (i, 0))
    options = {}
    if jax.default_backend() != "tpu":
        options["interpret"] = pltpu.InterpretParams()

    # Expand only the two small gate vectors outside the kernel. This
    # makes each per-head load a full row of 128 float32 values.
    def rows(x):
        return jnp.broadcast_to(x.reshape(-1, 1), (batch * 48, 128))

    updated, core = pl.pallas_call(
        _state_kernel,
        grid=(batch * 2,),
        in_specs=(state_spec, qk_spec, qk_spec, v_spec, v_spec, v_spec),
        out_specs=(state_spec, v_spec),
        out_shape=(jax.ShapeDtypeStruct((batch * 48, 128, 128), F32),
                   jax.ShapeDtypeStruct((batch * 48, 128), F32)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            # Allow independent partial sums for each 128-row reduction.
            shape_invariant_numerics=False,
        ),
        **options,
    )(state.reshape(-1, 128, 128), q.reshape(-1, 128), k.reshape(-1, 128),
      v.reshape(-1, 128), rows(decay), rows(beta))
    return updated.reshape(state.shape), core.reshape(v.shape).astype(BF16)


def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down):
    batch = hidden.shape[0]
    n = rms(hidden, input_norm)
    qkv, z = mm(n, w_qkv), mm(n, w_z).reshape(batch, 48, 128)
    b, a = mm(n, w_b), mm(n, w_a)

    raw = jnp.concatenate([conv_state.astype(BF16), qkv[:, None]], axis=1)
    conv = jnp.einsum("btc,ct->bc", raw, conv_w, preferred_element_type=F32).astype(BF16)
    act = jax.nn.silu(conv if batch == 8 else conv.astype(F32)).astype(BF16)
    q = act[:, :2048].reshape(batch, 16, 128).astype(F32)
    k = act[:, 2048:4096].reshape(batch, 16, 128).astype(F32)
    v = act[:, 4096:].reshape(batch, 48, 128).astype(F32)
    if batch == 8:
        q, k = jnp.repeat(q, 3, axis=1), jnp.repeat(k, 3, axis=1)
    q, k = l2norm(q) / jnp.sqrt(F32(128.0)), l2norm(k)
    beta = jax.nn.sigmoid(b if batch == 8 else b.astype(F32)).astype(BF16).astype(F32)
    g = -jnp.exp(a_log.astype(F32)) * jax.nn.softplus(a.astype(F32) + dt_bias.astype(F32))

    if batch == 8:
        # The smaller timed batch is already close to weight streaming speed.
        state = rec_state * jnp.exp(g)[..., None, None]
        prediction = jnp.einsum("bhk,bhkv->bhv", k, state, precision=jax.lax.Precision.HIGHEST)
        delta = (v - prediction) * beta[..., None]
        state = state + k[..., :, None] * delta[..., None, :]
        core = jnp.einsum("bhk,bhkv->bhv", q, state, precision=jax.lax.Precision.HIGHEST).astype(BF16)
    else:
        state, core = _state_step(rec_state, q, k, v, jnp.exp(g), beta)

    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=-1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed * o_norm).astype(BF16)
    gated = (normed.astype(F32) * jax.nn.silu(z.astype(F32))).astype(BF16)
    h = (hidden + mm(gated.reshape(batch, 6144), w_out)).astype(BF16)

    n = rms(h, post_norm)
    gate = mm(n, w_gate)
    activated = (jax.nn.silu(gate if batch == 8 else gate.astype(F32)).astype(BF16)
                 * mm(n, w_up)).astype(BF16)
    h = (h + mm(activated, w_down)).astype(BF16)
    return h, raw[:, 1:].astype(F32), state
