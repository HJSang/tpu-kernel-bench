"""Qwen3 QKV projection + per-head Q/K RMSNorm + split-half RoPE.

Prefill (many tokens) keeps the plain-JAX path XLA already schedules well. Small-token batches
(decode) get one fused Pallas kernel: the three projections stream their weights once, the
RMSNorm and RoPE epilogues run in VMEM on the accumulators, so no intermediate ever reaches HBM.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
THETA = 1000000.0
INTERP = jax.default_backend() != "tpu"
LOOP = INTERP  # interpret mode runs a plain K loop; the device runs the pipelined one


# ---------------------------------------------------------------- plain JAX path (prefill)
def mm(x, w):
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def rmsnorm(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def apply_rope(x, cos, sin):
    dim = x.shape[-1]
    rotated = jnp.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return x * cos[:, None, :] + rotated * sin[:, None, :]


def _vanilla(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens, dim = x.shape[0], q_norm.shape[0]
    q = rmsnorm(mm(x, wq).reshape(tokens, -1, dim), q_norm)
    k = rmsnorm(mm(x, wk).reshape(tokens, -1, dim), k_norm)
    v = mm(x, wv).reshape(tokens, -1, dim)
    inv_freq = 1.0 / (THETA ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
    freqs = positions.astype(jnp.float32)[:, None] * inv_freq
    angles = jnp.concatenate([freqs, freqs], axis=-1)
    cos, sin = jnp.cos(angles).astype(jnp.bfloat16), jnp.sin(angles).astype(jnp.bfloat16)
    return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v


# ---------------------------------------------------------------- fused Pallas path (decode)
def _kernel(mp, hidden, nq, nkv, bk):
    """One program: three K-pipelined projections, then norm+RoPE in VMEM."""
    iters = hidden // bk

    def body(x_ref, wq_ref, wk_ref, wv_ref, qn_ref, kn_ref, pos_ref, q_ref, k_ref, v_ref,
             aq, ak, av):
        aq[...] = jnp.zeros((mp, nq), jnp.float32)
        ak[...] = jnp.zeros((mp, nkv), jnp.float32)
        av[...] = jnp.zeros((mp, nkv), jnp.float32)

        def step(xb, wqb, wkb, wvb):
            xi = xb[...]
            aq[...] = aq[...] + jnp.dot(xi, wqb[...], preferred_element_type=jnp.float32)
            ak[...] = ak[...] + jnp.dot(xi, wkb[...], preferred_element_type=jnp.float32)
            av[...] = av[...] + jnp.dot(xi, wvb[...], preferred_element_type=jnp.float32)

        if LOOP:
            for i in range(iters):
                step(x_ref[:, i * bk:(i + 1) * bk],
                     wq_ref[i * bk:(i + 1) * bk, :],
                     wk_ref[i * bk:(i + 1) * bk, :],
                     wv_ref[i * bk:(i + 1) * bk, :])
        else:
            pltpu.emit_pipeline(
                step,
                grid=(iters,),
                in_specs=[
                    pl.BlockSpec((mp, bk), lambda i: (0, i)),
                    pl.BlockSpec((bk, nq), lambda i: (i, 0)),
                    pl.BlockSpec((bk, nkv), lambda i: (i, 0)),
                    pl.BlockSpec((bk, nkv), lambda i: (i, 0)),
                ],
            )(x_ref, wq_ref, wk_ref, wv_ref)

        j = jnp.arange(0, 64).astype(jnp.float32)
        inv_freq = 1.0 / (jnp.float32(THETA) ** (j / jnp.float32(64.0)))
        ang = pos_ref[...].astype(jnp.float32)[:, None] * inv_freq[None, :]
        cos = jnp.cos(ang).astype(jnp.bfloat16)[:, None, :]
        sin = jnp.sin(ang).astype(jnp.bfloat16)[:, None, :]

        def epilogue(acc, w):
            y = acc[...].astype(jnp.bfloat16)
            yf = jnp.reshape(y.astype(jnp.float32), (mp, y.shape[1] // 128, 128))
            ms = jnp.mean(yf * yf, axis=-1, keepdims=True)
            nrm = (yf * jax.lax.rsqrt(ms + EPS)).astype(jnp.bfloat16)
            yy = w[...][None, None, :] * nrm
            lo, hi = yy[..., :64], yy[..., 64:]
            return jnp.concatenate([lo * cos - hi * sin, hi * cos + lo * sin], axis=-1)

        q_ref[...] = epilogue(aq, qn_ref).astype(jnp.bfloat16)
        k_ref[...] = epilogue(ak, kn_ref).astype(jnp.bfloat16)
        v_ref[...] = jnp.reshape(av[...].astype(jnp.bfloat16), (mp, nkv // 128, 128))

    return body


def _fused(x, wq, wk, wv, q_norm, k_norm, positions, mp, bk):
    tokens = x.shape[0]
    hidden, nq = wq.shape
    nkv = wk.shape[1]
    pad = mp - tokens
    if pad:
        x = jnp.pad(x, ((0, pad), (0, 0)))
        positions = jnp.pad(positions, (0, pad))
    q, k, v = pl.pallas_call(
        _kernel(mp, hidden, nq, nkv, bk),
        out_shape=[jax.ShapeDtypeStruct((mp, nq // 128, 128), jnp.bfloat16),
                   jax.ShapeDtypeStruct((mp, nkv // 128, 128), jnp.bfloat16),
                   jax.ShapeDtypeStruct((mp, nkv // 128, 128), jnp.bfloat16)],
        in_specs=[pl.BlockSpec((mp, hidden), lambda i: (0, 0)),
                  pl.BlockSpec((hidden, nq), lambda i: (0, 0)),
                  pl.BlockSpec((hidden, nkv), lambda i: (0, 0)),
                  pl.BlockSpec((hidden, nkv), lambda i: (0, 0)),
                  pl.BlockSpec((128,), lambda i: (0,)),
                  pl.BlockSpec((128,), lambda i: (0,)),
                  pl.BlockSpec((mp,), lambda i: (0,))],
        out_specs=[pl.BlockSpec((mp, nq // 128, 128), lambda i: (0, 0, 0)),
                   pl.BlockSpec((mp, nkv // 128, 128), lambda i: (0, 0, 0)),
                   pl.BlockSpec((mp, nkv // 128, 128), lambda i: (0, 0, 0))],
        scratch_shapes=[pltpu.VMEM((mp, nq), jnp.float32),
                        pltpu.VMEM((mp, nkv), jnp.float32),
                        pltpu.VMEM((mp, nkv), jnp.float32)],
        grid=(1,),
        compiler_params=pltpu.CompilerParams(),
        interpret=None if not INTERP else pltpu.InterpretParams(),
    )(x, wq, wk, wv, q_norm, k_norm, positions)
    return q[:tokens], k[:tokens], v[:tokens]


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens = x.shape[0]
    if tokens <= 128 and wq.shape[0] % 256 == 0:
        mp = max(8, -(-tokens // 8) * 8)
        return _fused(x, wq, wk, wv, q_norm, k_norm, positions, mp, 256)
    return _vanilla(x, wq, wk, wv, q_norm, k_norm, positions)
