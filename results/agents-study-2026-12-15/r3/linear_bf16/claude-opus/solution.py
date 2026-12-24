"""Bias-free bf16 linear: out = bf16(x @ w), f32 accumulation.

Small-batch (decode) shapes whose weight fits a modest column stream use a Pallas weight-streaming
kernel: x stays resident in VMEM, w is streamed in (K, TN) column blocks with double-buffered DMA, and
each grid step writes its own (rows, TN) output block (no accumulator, no K loop). Everything else
keeps XLA's GEMM, which is already near the MXU / HBM roofline on those shapes.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _xla(x, w):
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _stream_kernel(x_ref, w_ref, o_ref):
    o_ref[...] = jnp.dot(x_ref[...], w_ref[...],
                         preferred_element_type=jnp.float32).astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("tn",))
def _stream(x, w, tn):
    m, k = x.shape
    n = w.shape[1]
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _stream_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        grid=(n // tn,),
        in_specs=[
            pl.BlockSpec((m, k), lambda j: (0, 0)),
            pl.BlockSpec((k, tn), lambda j: (0, j)),
        ],
        out_specs=pl.BlockSpec((m, tn), lambda j: (0, j)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        cost_estimate=pl.CostEstimate(
            flops=2 * m * k * n, transcendentals=0,
            bytes_accessed=2 * (m * k + k * n + m * n)),
        **extra,
    )(x, w)


def run(x, w):
    m, k = x.shape
    n = w.shape[1]
    tn = 256
    if (x.dtype == jnp.bfloat16 and w.dtype == jnp.bfloat16
            and m % 16 == 0 and m <= 128
            and k % 128 == 0 and k <= 8192
            and n % tn == 0 and n // tn >= 4 and n <= 16384):
        return _stream(x, w, tn)
    return _xla(x, w)
