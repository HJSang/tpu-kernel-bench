"""Zero-centered RMSNorm (Qwen3.5): out = bf16(x * rsqrt(mean(x^2) + eps) * (1 + w)).

Small row counts (the decode sizes) are launch-latency bound: the plain-JAX form
compiles to two TPU programs (row reduction, then the normalize/store pass), so it
pays two program launches and reads x twice.  For those shapes a single fused
Pallas program loads x into VMEM once, reduces, scales by (1 + w) and stores, i.e.
one launch and one HBM read of x.

The 8192-row prefill shape is already bandwidth bound, and the plain-JAX path is
kept there so that nothing regresses: no experimental launch structure can be
verified on this host, and a large win on one workload cannot pay for a slowdown
on another.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
# Decode-style batches: small enough to be launch-latency bound and to hold the
# whole tile in VMEM.  Only shapes whose tile obeys the Pallas TPU block rules
# (rows a multiple of 8, width a multiple of 128) take this path; every other
# shape uses the plain-JAX path, whose program is identical to the baseline's.
PALLAS_MAX_ROWS = 128
PALLAS_ROW_MULTIPLE = 8


def _norm_kernel(x_ref, w_ref, o_ref):
    # One program holds the whole tile in VMEM: x is read from HBM exactly once.
    xf = x_ref[...].astype(jnp.float32)              # (rows, width) float32
    wf = 1.0 + w_ref[...].astype(jnp.float32)        # (width,)      float32
    width = xf.shape[-1]
    meansq = jnp.sum(xf * xf, axis=-1) * (1.0 / width)   # (rows,)
    scale = jax.lax.rsqrt(meansq + EPS)
    # No bf16 cast of the normalized value before the (1 + w) product, exactly one
    # cast after it: the reference rounding order.
    o_ref[...] = (xf * scale[:, None] * wf[None, :]).astype(jnp.bfloat16)


def _elementwise_path(x, weight):
    """Same computation as the plain-JAX baseline: float32 normalize, one bf16 cast."""
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def run(x, weight):
    rows, width = x.shape
    if (rows <= PALLAS_MAX_ROWS and rows % PALLAS_ROW_MULTIPLE == 0
            and width % 128 == 0):
        extra = {}
        if jax.default_backend() != "tpu":
            extra["interpret"] = pltpu.InterpretParams()
        return pl.pallas_call(
            _norm_kernel,
            out_shape=jax.ShapeDtypeStruct((rows, width), x.dtype),
            grid=(),
            in_specs=[pl.BlockSpec((rows, width)), pl.BlockSpec((width,))],
            out_specs=pl.BlockSpec((rows, width)),
            **extra,
        )(x, weight)
    return _elementwise_path(x, weight)
