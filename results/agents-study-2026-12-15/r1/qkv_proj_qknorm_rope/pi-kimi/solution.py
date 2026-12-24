"""Fused QKV projection, per-head RMSNorm, and RoPE for TPU."""
import math
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
THETA = 1000000.0
DIM = 128
BN = 1024
BK = 1280


def _qk_kernel(x_ref, w_ref, norm_ref, cos_ref, sin_ref, out_ref, acc_ref):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def init():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] = acc_ref[...] + jnp.dot(
        x_ref[...], w_ref[...], preferred_element_type=jnp.float32
    )

    @pl.when(k == 1)
    def finish():
        bm = x_ref.shape[0]
        heads = w_ref.shape[1] // DIM
        y = acc_ref[...].astype(jnp.bfloat16).reshape((bm, heads, DIM))
        xf = y.astype(jnp.float32)
        scale = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
        y = norm_ref[...] * (xf * scale).astype(jnp.bfloat16)
        rotated = jnp.concatenate((-y[..., DIM // 2:], y[..., :DIM // 2]), axis=-1)
        cos = cos_ref[...].reshape((bm, 1, DIM))
        sin = sin_ref[...].reshape((bm, 1, DIM))
        out_ref[...] = (y * cos + rotated * sin).reshape(out_ref.shape)


def _v_kernel(x_ref, w_ref, out_ref, acc_ref):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def init():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] = acc_ref[...] + jnp.dot(
        x_ref[...], w_ref[...], preferred_element_type=jnp.float32
    )

    @pl.when(k == 1)
    def finish():
        out_ref[...] = acc_ref[...].astype(jnp.bfloat16)


def _project(x, w, norm, cos, sin, normalize):
    tokens, hidden = x.shape
    bm = 512 if tokens > 64 else 8 if tokens == 7 else 64
    heads = w.shape[1] // DIM
    grid = (math.ceil(tokens / bm), heads * DIM // BN, hidden // BK)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else None
    params = pltpu.CompilerParams(
        dimension_semantics=("parallel", "parallel", "arbitrary")
    )
    if normalize:
        return pl.pallas_call(
            _qk_kernel,
            out_shape=jax.ShapeDtypeStruct((tokens, heads * DIM), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=[
                    pl.BlockSpec((bm, BK), lambda i, j, k: (i, k)),
                    pl.BlockSpec((BK, BN), lambda i, j, k: (k, j)),
                    pl.BlockSpec((DIM,), lambda i, j, k: (0,)),
                    pl.BlockSpec((bm, DIM), lambda i, j, k: (i, 0)),
                    pl.BlockSpec((bm, DIM), lambda i, j, k: (i, 0)),
                ],
                out_specs=pl.BlockSpec((bm, BN), lambda i, j, k: (i, j)),
                grid=grid,
                scratch_shapes=[pltpu.VMEM((bm, BN), jnp.float32)],
            ),
            compiler_params=params,
            interpret=interpret,
            name="qkv_qk_fused",
        )(x, w, norm, cos, sin)
    return pl.pallas_call(
        _v_kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, heads * DIM), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bm, BK), lambda i, j, k: (i, k)),
                pl.BlockSpec((BK, BN), lambda i, j, k: (k, j)),
            ],
            out_specs=pl.BlockSpec((bm, BN), lambda i, j, k: (i, j)),
            grid=grid,
            scratch_shapes=[pltpu.VMEM((bm, BN), jnp.float32)],
        ),
        compiler_params=params,
        interpret=interpret,
        name="qkv_v_fused",
    )(x, w)


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens = x.shape[0]
    exponent = jnp.arange(0, DIM, 2, dtype=jnp.float32) / DIM
    inv_freq = 1.0 / (THETA ** exponent)
    freqs = positions.astype(jnp.float32)[:, None] * inv_freq
    cos64 = jnp.cos(freqs).astype(jnp.bfloat16)
    sin64 = jnp.sin(freqs).astype(jnp.bfloat16)
    cos = jnp.concatenate((cos64, cos64), axis=-1)
    sin = jnp.concatenate((sin64, sin64), axis=-1)
    q = _project(x, wq, q_norm, cos, sin, True)
    k = _project(x, wk, k_norm, cos, sin, True)
    v = _project(x, wv, k_norm, cos, sin, False)
    return (q.reshape(tokens, -1, DIM), k.reshape(tokens, -1, DIM),
            v.reshape(tokens, -1, DIM))
