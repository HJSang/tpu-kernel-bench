"""Fused MXFP4 decode and the XLA matmul path for large prefills."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


FP4_VALUES = jnp.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], jnp.float32)


def _unpack(code, scales):
    q = code.astype(jnp.uint32) & 7
    sign = (code.astype(jnp.uint32) & 8) << 28
    exponent = (q >> 1) + scales - 1
    mantissa = jnp.where(q == 1, 0, q & 1) << 22
    bits = jnp.where(q == 0, 0, (exponent << 23) | mantissa) | sign
    return bits.view(jnp.float32)


def _decode_kernel(x_ref, blocks_ref, scales_ref, bias_ref, out_ref, acc_ref):
    k_i = pl.program_id(1)

    @pl.when(k_i == 0)
    def init():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    packed = blocks_ref[...]
    scales = scales_ref[...].astype(jnp.uint32).T[:, :, None]
    lo = _unpack(packed & 0x0F, scales)
    hi = _unpack(packed >> 4, scales)
    vals = jnp.stack([lo, hi], axis=-1).reshape(packed.shape[0], packed.shape[1], 32)
    w = vals.reshape(packed.shape[0], -1).astype(jnp.bfloat16)
    acc_ref[...] += jnp.dot(x_ref[...], w.T, preferred_element_type=jnp.float32)

    @pl.when(k_i == pl.num_programs(1) - 1)
    def store():
        out_ref[...] = (acc_ref[...].astype(jnp.bfloat16) + bias_ref[0, :]).astype(jnp.bfloat16)


def _decode(x, w_blocks, w_scales, bias):
    n, groups, _ = w_blocks.shape
    bm, bk, bn = 64, 256, 128
    bg = bk // 32
    padded_groups = ((groups + bg - 1) // bg) * bg
    if padded_groups != groups:
        x = jnp.pad(x, ((0, 0), (0, 32 * (padded_groups - groups))))
        w_blocks = jnp.pad(w_blocks, ((0, 0), (0, padded_groups - groups), (0, 0)))
        w_scales = jnp.pad(w_scales, ((0, 0), (0, padded_groups - groups)))
    return pl.pallas_call(
        _decode_kernel,
        out_shape=jax.ShapeDtypeStruct((x.shape[0], n), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bm, bk), lambda _, k: (0, k)),
                pl.BlockSpec((bn, bg, 16), lambda j, k: (j, k, 0)),
                pl.BlockSpec((bg, bn), lambda j, k: (k, j)),
                pl.BlockSpec((1, bn), lambda j, _: (0, j)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda j, _: (0, j)),
            grid=(n // bn, padded_groups // bg),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")),
        interpret=(pltpu.InterpretParams() if jax.default_backend() != "tpu" else False),
    )(x, w_blocks, w_scales.T, bias[None, :])


def _baseline(x, w_blocks, w_scales, bias):
    n, groups, _ = w_blocks.shape
    lo, hi = FP4_VALUES[w_blocks & 0x0F], FP4_VALUES[w_blocks >> 4]
    vals = jnp.stack([lo, hi], axis=-1).reshape(n, groups, 32)
    w = (vals * jnp.exp2(w_scales.astype(jnp.float32) - 127.0)[..., None]).reshape(n, -1).astype(jnp.bfloat16)
    y = jnp.dot(x, w.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return y + bias


def run(x, w_blocks, w_scales, bias):
    if x.shape[0] == 64:
        return _decode(x, w_blocks, w_scales, bias)
    return _baseline(x, w_blocks, w_scales, bias)
