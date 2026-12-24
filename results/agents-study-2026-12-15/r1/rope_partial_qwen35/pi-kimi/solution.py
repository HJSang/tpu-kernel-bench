import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _rope_kernel(q_ref, k_ref, pos_ref, freq_ref, q_out_ref, k_out_ref):
    bt = q_ref.shape[0]
    inv_freq = freq_ref[...]
    angles = pos_ref[...].astype(jnp.float32)[:, None] * inv_freq[None, :]
    cos = jnp.cos(angles).astype(jnp.bfloat16)[:, None, :]
    sin = jnp.sin(angles).astype(jnp.bfloat16)[:, None, :]

    q = q_ref[...].reshape((bt, 24, 256))
    q1, q2 = q[..., :32], q[..., 32:64]
    q_first = (q1 * cos).astype(jnp.bfloat16) - (q2 * sin).astype(jnp.bfloat16)
    q_second = (q2 * cos).astype(jnp.bfloat16) + (q1 * sin).astype(jnp.bfloat16)
    q_out = jnp.concatenate([q_first, q_second, q[..., 64:]], axis=-1)
    q_out_ref[...] = q_out.reshape(q_ref.shape)

    k = k_ref[...].reshape((bt, 4, 256))
    k1, k2 = k[..., :32], k[..., 32:64]
    k_first = (k1 * cos).astype(jnp.bfloat16) - (k2 * sin).astype(jnp.bfloat16)
    k_second = (k2 * cos).astype(jnp.bfloat16) + (k1 * sin).astype(jnp.bfloat16)
    k_out = jnp.concatenate([k_first, k_second, k[..., 64:]], axis=-1)
    k_out_ref[...] = k_out.reshape(k_ref.shape)


def _rope(q, k, positions, block_tokens):
    t = q.shape[0]
    q2 = q.reshape((t, 6144))
    k2 = k.reshape((t, 1024))
    grid = (t // block_tokens,)

    def q_index(i):
        return i, 0

    def p_index(i):
        return (i,)

    def freq_index(i):
        return (0,)

    inv_freq = jnp.array([
        1.0, 0.6042963862419128, 0.3651741147041321,
        0.22067339718341827, 0.1333521455526352, 0.08058422058820724,
        0.04869675263762474, 0.02942727319896221, 0.017782794311642647,
        0.010746078565716743, 0.006493816617876291, 0.003924189601093531,
        0.0023713738191872835, 0.0014330126577988267,
        0.0008659643353894353, 0.0005232990952208638,
        0.0003162277862429619, 0.00019109531422145665,
        0.00011547820759005845, 6.978305464144796e-05,
        4.216965317027643e-05, 2.548297015891876e-05,
        1.5399264157167636e-05, 9.305720595875755e-06,
        5.62341347176698e-06, 3.398208264115965e-06,
        2.0535248950181995e-06, 1.2409377632138785e-06,
        7.498942409256415e-07, 4.531583783773385e-07,
        2.7384197665014653e-07, 1.6548170833630138e-07,
    ], dtype=jnp.float32)
    out_shape = (jax.ShapeDtypeStruct(q2.shape, q.dtype),
                 jax.ShapeDtypeStruct(k2.shape, k.dtype))
    blocks = [pl.BlockSpec((block_tokens, 6144), q_index),
              pl.BlockSpec((block_tokens, 1024), q_index),
              pl.BlockSpec((block_tokens,), p_index),
              pl.BlockSpec(None, freq_index)]
    out_blocks = [pl.BlockSpec((block_tokens, 6144), q_index),
                  pl.BlockSpec((block_tokens, 1024), q_index)]
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    qo, ko = pl.pallas_call(
        _rope_kernel,
        grid=grid,
        in_specs=blocks,
        out_specs=out_blocks,
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        **kwargs,
    )(q2, k2, positions, inv_freq)
    return qo.reshape(q.shape), ko.reshape(k.shape)


def run(q, k, positions):
    block_tokens = 128 if q.shape[0] >= 128 else q.shape[0]
    return _rope(q, k, positions, block_tokens)
