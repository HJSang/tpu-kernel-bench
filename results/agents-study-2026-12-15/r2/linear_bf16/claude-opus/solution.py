"""bf16 linear: XLA dot for compute-bound shapes, a Pallas weight-streaming kernel for small-row decode."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _decode_kernel(x_ref, w_ref, o_ref, acc_ref):
    k = pl.program_id(0)

    @pl.when(k == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] += jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)

    @pl.when(k == pl.num_programs(0) - 1)
    def _():
        o_ref[...] = acc_ref[...].astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("tk",))
def _decode_linear(x, w, tk):
    m, kdim = x.shape
    n = w.shape[1]
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _decode_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        grid=(kdim // tk,),
        in_specs=[
            pl.BlockSpec((m, tk), lambda k: (0, k)),
            # Full-width row slabs of w: each block is one contiguous HBM region.
            pl.BlockSpec((tk, n), lambda k: (k, 0)),
        ],
        out_specs=pl.BlockSpec((m, n), lambda k: (0, 0)),
        scratch_shapes=[pltpu.VMEM((m, n), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **extra,
    )(x, w)


def run(x, w):
    m, kdim = x.shape
    n = w.shape[1]
    # Small-row, weight-bandwidth-bound shapes whose full output row fits in VMEM.
    if (m <= 128 and m % 8 == 0 and n % 128 == 0 and n <= 8192
            and kdim % 256 == 0 and x.dtype == jnp.bfloat16 and w.dtype == jnp.bfloat16):
        tk = 256
        # Keep each streamed w block around 2 MiB.
        while tk * n * 2 > 2 * 1024 * 1024 and tk > 128 and kdim % (tk // 2) == 0:
            tk //= 2
        return _decode_linear(x, w, tk)
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
