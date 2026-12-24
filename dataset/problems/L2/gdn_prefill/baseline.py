"""Plain JAX recurrent scan: float32 grouped-head Gated DeltaNet, bf16 token outputs."""
import jax
import jax.numpy as jnp

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST


def l2norm(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)


def run(q, k, v, beta, g, initial_state):
    q = jnp.repeat(q.astype(F32), 3, axis=2)
    k = jnp.repeat(k.astype(F32), 3, axis=2)
    q = l2norm(q) / jnp.sqrt(F32(128.0))
    k = l2norm(k)
    xs = tuple(jnp.swapaxes(x, 0, 1) for x in (q, k, v.astype(F32), beta, g))

    def step(state, values):
        q_t, k_t, v_t, beta_t, g_t = values
        state = state * jnp.exp(g_t)[..., None, None]
        prediction = jnp.einsum("bhk,bhkv->bhv", k_t, state, precision=HIGHEST)
        delta = (v_t - prediction) * beta_t[..., None]
        state = state + k_t[..., :, None] * delta[..., None, :]
        out = jnp.einsum("bhk,bhkv->bhv", q_t, state, precision=HIGHEST)
        return state, out

    final_state, out = jax.lax.scan(step, initial_state, xs)
    return jnp.swapaxes(out, 0, 1).astype(BF16), final_state
