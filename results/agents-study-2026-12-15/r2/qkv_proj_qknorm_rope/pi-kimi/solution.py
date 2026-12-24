import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _finish(x, weight, cos, sin):
    """BF16 projection epilogue; x is [m, heads * 128]."""
    m, n = x.shape
    x = x.astype(jnp.bfloat16).reshape(m, n // 128, 128)
    xf = x.astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
    x = (xf * scale).astype(jnp.bfloat16) * weight[None, None, :]
    c = cos[:, None, :]
    s = sin[:, None, :]
    rotated = jnp.concatenate((-x[:, :, 64:], x[:, :, :64]), axis=-1)
    return (x * c + rotated * s).reshape(m, n)


def _q_kernel(x_ref, w_ref, norm_ref, cos_ref, sin_ref, out_ref, acc_ref):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def _init():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] = acc_ref[...] + jnp.dot(
        x_ref[...], w_ref[...], preferred_element_type=jnp.float32
    )

    @pl.when(k == pl.num_programs(2) - 1)
    def _store():
        out_ref[...] = _finish(acc_ref[...], norm_ref[...], cos_ref[...], sin_ref[...])


def _kv_kernel(x_ref, wk_ref, wv_ref, norm_ref, cos_ref, sin_ref,
               k_out_ref, v_out_ref, k_acc_ref, v_acc_ref):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def _init():
        k_acc_ref[...] = jnp.zeros_like(k_acc_ref)
        v_acc_ref[...] = jnp.zeros_like(v_acc_ref)

    x = x_ref[...]
    k_acc_ref[...] = k_acc_ref[...] + jnp.dot(
        x, wk_ref[...], preferred_element_type=jnp.float32
    )
    v_acc_ref[...] = v_acc_ref[...] + jnp.dot(
        x, wv_ref[...], preferred_element_type=jnp.float32
    )

    @pl.when(k == pl.num_programs(2) - 1)
    def _store():
        k_out_ref[...] = _finish(k_acc_ref[...], norm_ref[...], cos_ref[...], sin_ref[...])
        v_out_ref[...] = v_acc_ref[...].astype(jnp.bfloat16)


def _rope_tables(positions):
    freq = 1.0 / (1000000.0 ** (jnp.arange(0, 128, 2, dtype=jnp.float32) / 128))
    angles = positions.astype(jnp.float32)[:, None] * freq
    angles = jnp.concatenate((angles, angles), axis=-1)
    return jnp.cos(angles).astype(jnp.bfloat16), jnp.sin(angles).astype(jnp.bfloat16)


def _qkv(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens = x.shape[0]
    bm = 8 if tokens == 7 else (64 if tokens == 64 else 512)
    bn, bk = 1024, 256
    mt = (tokens + bm - 1) // bm
    nk = x.shape[1] // bk
    cos, sin = _rope_tables(positions)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    parallel = ("parallel", "parallel", "arbitrary")

    q = pl.pallas_call(
        _q_kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, wq.shape[1]), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(mt, wq.shape[1] // bn, nk),
            in_specs=[
                pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
                pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
                pl.BlockSpec((128,), lambda i, j, k: (0,)),
                pl.BlockSpec((bm, 128), lambda i, j, k: (i, 0)),
                pl.BlockSpec((bm, 128), lambda i, j, k: (i, 0)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=parallel),
        interpret=interpret,
    )(x, wq, q_norm, cos, sin)

    k, v = pl.pallas_call(
        _kv_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((tokens, wk.shape[1]), jnp.bfloat16),
            jax.ShapeDtypeStruct((tokens, wv.shape[1]), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(mt, wk.shape[1] // bn, nk),
            in_specs=[
                pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
                pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
                pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
                pl.BlockSpec((128,), lambda i, j, k: (0,)),
                pl.BlockSpec((bm, 128), lambda i, j, k: (i, 0)),
                pl.BlockSpec((bm, 128), lambda i, j, k: (i, 0)),
            ],
            out_specs=(
                pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
                pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
            ),
            scratch_shapes=[
                pltpu.VMEM((bm, bn), jnp.float32),
                pltpu.VMEM((bm, bn), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=parallel),
        interpret=interpret,
    )(x, wk, wv, k_norm, cos, sin)
    return q.reshape(tokens, 32, 128), k.reshape(tokens, 8, 128), v.reshape(tokens, 8, 128)


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    return _qkv(x, wq, wk, wv, q_norm, k_norm, positions)
