import functools
import jax
import jax.numpy as jnp

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST


def _norm(x, query=False):
    x = x.astype(F32)
    x = x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)
    if query:
        x = x / jnp.sqrt(F32(128.0))
    return x


def _sequential(q, k, v, beta, g, initial_state):
    q = jnp.repeat(_norm(q, True), 3, axis=2)
    k = jnp.repeat(_norm(k), 3, axis=2)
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


def _chunked(q, k, v, beta, g, initial_state):
    b, t, _, d = q.shape
    h = v.shape[2]
    n = t // 64
    q = jnp.repeat(_norm(q, True), 3, axis=2)
    k = jnp.repeat(_norm(k), 3, axis=2)

    def chunks(x):
        return x.reshape(b, n, 64, h, d).transpose(1, 0, 3, 2, 4)

    q = chunks(q)
    k = chunks(k)
    v = chunks(v.astype(F32))

    def scalar_chunks(x):
        return x.reshape(b, n, 64, h).transpose(1, 0, 3, 2)

    beta = scalar_chunks(beta)
    g = scalar_chunks(g)
    xs = (q, k, v, beta, g)
    eye = jnp.eye(64, dtype=F32)
    lower = jnp.tril(jnp.ones((64, 64), dtype=bool), -1)
    lower_inclusive = jnp.tril(jnp.ones((64, 64), dtype=bool))

    def step(state, values):
        q_c, k_c, v_c, beta_c, g_c = values
        c = jnp.cumsum(g_c, axis=-1)
        pair_decay = jnp.exp(c[..., :, None] - c[..., None, :])
        kb = k_c * beta_c[..., None]
        gram = jnp.einsum("bhld,bhsd->bhls", k_c, kb, precision=HIGHEST)
        matrix = eye + jnp.where(lower, pair_decay * gram, F32(0))
        k_initial = k_c * jnp.exp(c)[..., None]
        prediction = jnp.einsum("bhld,bhdv->bhlv", k_initial, state, precision=HIGHEST)
        residual = v_c - prediction
        x = jax.scipy.linalg.solve_triangular(
            matrix, residual, lower=True, unit_diagonal=True, check_finite=False)
        q_initial = q_c * jnp.exp(c)[..., None]
        out = jnp.einsum("bhld,bhdv->bhlv", q_initial, state, precision=HIGHEST)
        attention = jnp.einsum("bhld,bhsd->bhls", q_c, kb, precision=HIGHEST)
        attention = jnp.where(lower_inclusive, pair_decay * attention, F32(0))
        out = out + jnp.einsum("bhls,bhsv->bhlv", attention, x, precision=HIGHEST)
        last_decay = jnp.exp(c[..., -1])
        k_final = kb * jnp.exp(c[..., -1, None] - c)[..., None]
        update = jnp.einsum("bhld,bhlv->bhdv", k_final, x, precision=HIGHEST)
        state = state * last_decay[..., None, None] + update
        return state, out

    final_state, out = jax.lax.scan(step, initial_state, xs)
    out = out.transpose(1, 0, 3, 2, 4).reshape(b, t, h, d)
    return out.astype(BF16), final_state


def run(q, k, v, beta, g, initial_state):
    if q.shape[1] % 64:
        return _sequential(q, k, v, beta, g, initial_state)
    return _chunked(q, k, v, beta, g, initial_state)
