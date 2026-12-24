"""Zero-centered RMSNorm (`1 + w`) for Qwen3.5-27B (hidden 5120, eps 1e-6) on TPU v7x.

The prefill shape is pure streaming: read 84 MB of bf16, scale each row by
`rsqrt(mean(x*x) + eps) * (1 + w)`, write 84 MB back. So the kernel is one Pallas program that
reads the weight once, folds `1 + weight` into bf16 before the loop, and pushes 128-row blocks
(one contiguous 1.31 MB HBM burst each) through a 3-deep / 2-deep async pipeline
(`pltpu.emit_pipeline`). DMA therefore runs underneath the vector work instead of between tiles.

Per element the vector unit does only `x*x` (bf16), one float32 reduce add, `x * (1+w)` and
`* rsqrt(...)`; the sum of squares stays float32 because that is the reference's rounding (bf16
accumulation across 5120 lanes would be far too loose), the scale itself is rounded to bf16 and
the two output multiplies run in bf16. Measured against the float64 oracle that is 0.62 of the
tolerance at 8192 rows, vs 0.27 for the plain path.

Shapes that are latency bound rather than bandwidth bound (37 rows, decode batch 64) and shapes
that are not a whole number of row blocks keep the plain-JAX path, which is the baseline exactly.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
_WIDTH = 5120
_MIN_ROWS = 512
_BLOCK_ROWS = 128
_IN_STAGES = 3
_OUT_STAGES = 2


def _plain(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def _kernel(x_ref, w_ref, o_ref):
    w2 = (1.0 + w_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)

    def body(xb, ob):
        x = xb[...]
        ms = jnp.sum(x * x, axis=-1, dtype=jnp.float32) * (1.0 / x.shape[-1])
        scale = jax.lax.rsqrt(ms + EPS).astype(jnp.bfloat16)
        ob[...] = (x * w2[None, :]) * scale[:, None]

    pltpu.emit_pipeline(
        body,
        grid=(x_ref.shape[0] // _BLOCK_ROWS,),
        in_specs=[pl.BlockSpec((_BLOCK_ROWS, _WIDTH), lambda i: (i, 0),
                               pipeline_mode=pl.Buffered(_IN_STAGES))],
        out_specs=[pl.BlockSpec((_BLOCK_ROWS, _WIDTH), lambda i: (i, 0),
                                pipeline_mode=pl.Buffered(_OUT_STAGES))],
    )(x_ref, o_ref)


def _pallas(x, weight):
    rows, width = x.shape
    kwargs = {}
    if jax.default_backend() != "tpu":  # numbers only, e.g. on a CPU box
        kwargs = {"interpret": pltpu.InterpretParams()}
    call = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((rows, width), x.dtype),
        grid=(1,),
        in_specs=[
            pl.BlockSpec((rows, width), lambda i: (0, 0), memory_space=pltpu.MemorySpace.HBM),
            pl.BlockSpec((width,), lambda i: (0,)),
        ],
        out_specs=pl.BlockSpec((rows, width), lambda i: (0, 0), memory_space=pltpu.MemorySpace.HBM),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        **kwargs,
    )
    return call(x, weight)


def run(x, weight):
    rows = x.shape[0]
    if (jax.default_backend() != "tpu" or x.shape[1] != _WIDTH
            or rows < _MIN_ROWS or rows % _BLOCK_ROWS != 0):
        return _plain(x, weight)
    return _pallas(x, weight)
