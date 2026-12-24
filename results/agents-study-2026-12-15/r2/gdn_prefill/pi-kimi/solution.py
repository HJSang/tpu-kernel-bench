"""Chunked float32 grouped-head Gated DeltaNet prefill."""
import jax
import jax.numpy as jnp

EPS = 1e-6
F32 = jnp.float32


def _norm(x):
    x = x.astype(F32)
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)


def _small(q, k, v, beta, g, state):
    # The original scan is preferable for the tiny, non-chunked case.
    q = jnp.repeat(_norm(q) / jnp.sqrt(F32(128.0)), 3, axis=2)
    k = jnp.repeat(_norm(k), 3, axis=2)
    xs = tuple(jnp.swapaxes(x, 0, 1)
               for x in (q, k, v.astype(F32), beta, g))

    def step(s, values):
        q_t, k_t, v_t, beta_t, g_t = values
        s = s * jnp.exp(g_t)[..., None, None]
        prediction = jnp.einsum("bhk,bhkv->bhv", k_t, s,
                                precision=jax.lax.Precision.HIGHEST)
        delta = (v_t - prediction) * beta_t[..., None]
        s = s + k_t[..., :, None] * delta[..., None, :]
        out = jnp.einsum("bhk,bhkv->bhv", q_t, s,
                         precision=jax.lax.Precision.HIGHEST)
        return s, out

    state, out = jax.lax.scan(step, state, xs)
    return jnp.swapaxes(out, 0, 1).astype(jnp.bfloat16), state


def _unit_lower_inverse(a):
    """Inverse of I+a, where a is strictly lower triangular."""
    n = a.shape[-1]
    if n == 1:
        return jnp.ones_like(a)
    h = n // 2
    x = _unit_lower_inverse(a[..., :h, :h])
    z = _unit_lower_inverse(a[..., h:, h:])
    y = -jnp.matmul(jnp.matmul(z, a[..., h:, :h]), x)
    zeros = jnp.zeros_like(y)
    top = jnp.concatenate((x, zeros), axis=-1)
    bottom = jnp.concatenate((y, z), axis=-1)
    return jnp.concatenate((top, bottom), axis=-2)


def _chunk_qk(x, n):
    b, t, h, d = x.shape
    c = t // n
    x = x.reshape(b, n, c, h, d).transpose(0, 1, 3, 2, 4)
    return x[:, :, :, None, :, :]


def _chunk_v(x, n):
    b, t, _, d = x.shape
    c = t // n
    return x.reshape(b, n, c, 16, 3, d).transpose(0, 1, 3, 4, 2, 5)


def _chunk_gate(x, n):
    b, t, _ = x.shape
    c = t // n
    return x.reshape(b, n, c, 16, 3).transpose(0, 1, 3, 4, 2)


def _chunked(q, k, v, beta, g, state):
    b, t, _, d = q.shape
    c = 64
    n = t // c
    q = _chunk_qk(_norm(q) / jnp.sqrt(F32(128.0)), n)
    k = _chunk_qk(_norm(k), n)
    v = _chunk_v(v.astype(F32), n)
    beta = _chunk_gate(beta, n)
    cum = jnp.cumsum(_chunk_gate(g, n), axis=-1)

    kt = jnp.swapaxes(k, -1, -2)
    kk = jnp.matmul(k, kt)
    qk = jnp.matmul(q, kt)
    lower = jnp.tril(jnp.ones((c, c), dtype=bool))
    strict = jnp.tril(jnp.ones((c, c), dtype=bool), -1)
    difference = cum[..., :, None] - cum[..., None, :]
    ratio = jnp.where(lower, jnp.exp(difference), F32(0.0))
    strict_ratio = jnp.where(strict, ratio, F32(0.0))

    # (I + strictly_lower) delta = beta * (v - decayed_k @ state).
    a = kk * strict_ratio * beta[..., :, None]
    inverse = _unit_lower_inverse(a)
    solve = inverse * beta[..., None, :]
    local_v = jnp.matmul(solve, v)
    # Inclusive intra-chunk output attention.
    attention = qk * ratio

    # Joining q and k makes the state multiplication a 128-row matmul.
    qk_tokens = jnp.concatenate((q, k), axis=-2)
    xs = tuple(jnp.swapaxes(x, 0, 1) for x in
               (qk_tokens, cum, solve, attention, local_v))

    def step(s, values):
        qk_t, cum_t, solve_t, attention_t, local_v_t = values
        decay = jnp.exp(cum_t)
        pair_decay = jnp.concatenate((decay, decay), axis=-1)
        base = jnp.matmul(qk_t * pair_decay[..., None], s)
        q_base = base[..., :c, :]
        prediction = base[..., c:, :]
        delta = local_v_t - jnp.matmul(solve_t, prediction)
        out = q_base + jnp.matmul(attention_t, delta)
        last = cum_t[..., -1]
        k_t = qk_t[..., c:, :]
        final_k = k_t * jnp.exp(last[..., None] - cum_t)[..., None]
        s = jnp.exp(last)[..., None, None] * s + jnp.matmul(
            jnp.swapaxes(final_k, -1, -2), delta)
        return s, out

    state = state.reshape(b, 16, 3, d, d)
    state, out = jax.lax.scan(step, state, xs)
    # [N,B,16,3,C,D] -> [B,N,C,48,D] -> [B,T,48,D]
    out = out.transpose(1, 0, 4, 2, 3, 5).reshape(b, t, 48, d)
    return out.astype(jnp.bfloat16), state.reshape(b, 48, d, d)


def run(q, k, v, beta, g, initial_state):
    if q.shape[1] % 64:
        return _small(q, k, v, beta, g, initial_state)
    return _chunked(q, k, v, beta, g, initial_state)
