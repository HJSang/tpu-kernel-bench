"""Chunked float32 Gated DeltaNet prefill."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST
C = 64


def _norm(x):
    x = x.astype(F32)
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)


def _chunks(x, batch, tokens, heads, dim):
    pad = (-tokens) % C
    if pad:
        x = jnp.pad(x, ((0, 0), (0, pad)) + ((0, 0),) * (x.ndim - 2))
    if dim is None:
        y = x.reshape(batch, -1, C, heads)
    else:
        y = x.reshape(batch, -1, C, heads, dim)
    return jnp.moveaxis(y, 1, 0)


def _kernel(q_ref, k_ref, v_ref, beta_ref, g_ref, state_ref, out_ref,
            final_ref):
    chunks = q_ref.shape[1] // C
    b = pl.program_id(0)
    h = pl.program_id(1)
    qh = h // 3
    eye = jnp.eye(C, dtype=F32)
    lower = jnp.tril(jnp.ones((C, C), dtype=bool), -1)
    both = jnp.tril(jnp.ones((C, C), dtype=bool))

    def body(c, state):
        ts = pl.ds(c * C, C)
        qt = q_ref[b, ts, qh, :].astype(F32)
        kt = k_ref[b, ts, qh, :].astype(F32)
        qt = qt * jax.lax.rsqrt(jnp.sum(qt * qt, axis=-1, keepdims=True) + EPS)
        qt = qt / jnp.sqrt(F32(128.0))
        kt = kt * jax.lax.rsqrt(jnp.sum(kt * kt, axis=-1, keepdims=True) + EPS)
        vt = v_ref[b, ts, h, :].astype(F32)
        bt = beta_ref[b, ts, h]
        cum = g_ref[b, ts, h]
        weights = jnp.exp(cum[:, None] - cum[None, :])
        kk = jnp.matmul(kt, kt.T, precision=HIGHEST)
        aa = jnp.where(lower, kk * weights * bt[:, None], F32(0))
        qk = jnp.matmul(qt, kt.T, precision=HIGHEST)
        qk = jnp.where(both, qk * weights, F32(0))
        eb = jnp.exp(cum)[:, None]
        prediction = jnp.matmul(kt * eb, state, precision=HIGHEST)
        rhs = (vt - prediction) * bt[:, None]
        # Exact inverse of a unit-lower-triangular 64x64 matrix after six
        # nilpotent doubling steps; all heavy work stays on the MXU.
        mat = eye + aa
        inv = eye - aa
        for _ in range(6):
            inv = jnp.matmul(inv, 2.0 * eye - jnp.matmul(mat, inv, precision=HIGHEST),
                             precision=HIGHEST)
        delta = jnp.matmul(inv, rhs, precision=HIGHEST)
        out = jnp.matmul(qt * eb, state, precision=HIGHEST)
        out += jnp.matmul(qk, delta, precision=HIGHEST)
        last = cum[-1]
        back = kt * jnp.exp(last - cum)[:, None]
        state = state * jnp.exp(last)
        state += jnp.matmul(back.T, delta, precision=HIGHEST)
        out_ref[b, ts, h, :] = out.astype(BF16)
        return state

    initial = state_ref[b, h, :, :]
    final = jax.lax.fori_loop(0, chunks, body, initial)
    final_ref[b, h, :, :] = final


def _pallas_run(q, k, v, beta, g, initial_state):
    batch, tokens = q.shape[:2]
    shapes = (jax.ShapeDtypeStruct((batch, tokens, 48, 128), BF16),
              jax.ShapeDtypeStruct(initial_state.shape, F32))
    params = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    gc = g.reshape(batch, tokens // C, C, 48)
    gc = jnp.cumsum(gc, axis=2).reshape(g.shape)
    call = pl.pallas_call(_kernel, grid=(batch, 48), out_shape=shapes,
                          interpret=params, name="gdn_chunk64")
    return call(q, k, v, beta, gc, initial_state)


def run(q, k, v, beta, g, initial_state):
    batch, tokens = q.shape[:2]
    if tokens % C == 0:
        return _pallas_run(q, k, v, beta, g, initial_state)
    q = _norm(q) / jnp.sqrt(F32(128.0))
    k = _norm(k)
    q = jnp.repeat(q, 3, axis=2)
    k = jnp.repeat(k, 3, axis=2)
    qc = _chunks(q, batch, tokens, 48, 128)
    kc = _chunks(k, batch, tokens, 48, 128)
    vc = _chunks(v.astype(F32), batch, tokens, 48, 128)
    bc = _chunks(beta, batch, tokens, 48, None)
    gc = _chunks(g, batch, tokens, 48, None)
    steps = gc.shape[0]

    def step(state, xs):
        qt, kt, vt, bt, gt = xs
        # Layouts are [B,H,C,D] and [B,H,C].
        qt = jnp.moveaxis(qt, 1, 2)
        kt = jnp.moveaxis(kt, 1, 2)
        vt = jnp.moveaxis(vt, 1, 2)
        bt = jnp.moveaxis(bt, 1, 2)
        gt = jnp.moveaxis(gt, 1, 2)
        cum = jnp.cumsum(gt, axis=-1)
        delta_g = cum[..., :, None] - cum[..., None, :]
        lower = jnp.tril(jnp.ones((C, C), dtype=bool), -1)
        both = jnp.tril(jnp.ones((C, C), dtype=bool))
        weights = jnp.exp(delta_g)
        kk = jnp.einsum("bhcd,bhed->bhce", kt, kt, precision=HIGHEST)
        kk = jnp.where(lower, kk * weights * bt[..., :, None], F32(0))
        qk = jnp.einsum("bhcd,bhed->bhce", qt, kt, precision=HIGHEST)
        qk = jnp.where(both, qk * weights, F32(0))
        qb = qt * jnp.exp(cum)[..., None]
        kb = kt * jnp.exp(cum)[..., None]
        prediction = jnp.einsum("bhcd,bhdv->bhcv", kb, state, precision=HIGHEST)
        rhs = (vt - prediction) * bt[..., None]
        delta = jax.lax.linalg.triangular_solve(
            kk + jnp.eye(C, dtype=F32), rhs,
            left_side=True, lower=True, unit_diagonal=True)
        out = jnp.einsum("bhcd,bhdv->bhcv", qb, state, precision=HIGHEST)
        out += jnp.einsum("bhce,bhev->bhcv", qk, delta, precision=HIGHEST)
        last = cum[..., -1]
        back = kt * jnp.exp(last[..., :, None] - cum)[..., None]
        state = state * jnp.exp(last)[..., None, None]
        state += jnp.einsum("bhcd,bhcv->bhdv", back, delta, precision=HIGHEST)
        out = jnp.moveaxis(out, 1, 2)
        return state, out

    final_state, out = jax.lax.scan(step, initial_state, (qc, kc, vc, bc, gc),
                                    length=steps)
    # out: [chunks,B,C,H,D] -> [B,T,H,D]
    out = jnp.moveaxis(out, 0, 1).reshape(batch, steps * C, 48, 128)
    return out[:, :tokens].astype(BF16), final_state
