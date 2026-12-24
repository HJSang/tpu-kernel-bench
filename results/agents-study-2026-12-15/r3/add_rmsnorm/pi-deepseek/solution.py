"""Fused residual add + LlamaRMSNorm (L2), single-pass Pallas TPU kernel for small row counts.

h    = bf16(residual + x)
out  = weight * bf16(h * rsqrt(mean(h^2) + 1e-5))

The normalize pass reuses h from VMEM, so each input is read exactly once and each output is
written exactly once (4 tensors of traffic instead of XLA's 5, which re-reads h for the norm).
"""

import jax
import jax.lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5


def _on_tpu():
    """True on real TPU hardware; False only for the CPU Pallas interpret path."""
    return jax.default_backend() == "tpu"


def _xla_run(residual, x, weight):
    h = (residual + x).astype(jnp.bfloat16)
    hf = h.astype(jnp.float32)
    normed = hf * jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16), h


def _pallas_run(residual, x, weight, rows, hidden):
    block = (rows, hidden)

    def kernel(res_ref, x_ref, w_ref, h_ref, out_ref):
        # bf16 add: rounding the exact sum of two bf16 values to bf16 is the same as
        # HF's float32 (or float64) add followed by a bf16 cast.
        h = (res_ref[...] + x_ref[...]).astype(jnp.bfloat16)
        h_ref[...] = h  # issued before the norm so its DMA overlaps the normalization
        hf = h.astype(jnp.float32)
        # mean over the last axis in float32; /4096 is exact, rsqrt == 1/sqrt to f32 precision
        mean = jnp.sum(hf * hf, axis=-1, keepdims=True) * (1.0 / hidden)
        scale = jax.lax.rsqrt(mean + EPS)
        normed = (hf * scale).astype(jnp.bfloat16)  # HF casts before multiplying by weight
        out_ref[...] = normed * w_ref[...]

    row_spec = pl.BlockSpec(block, lambda i: (0, 0))
    width_spec = pl.BlockSpec((hidden,), lambda i: (0,))
    kwargs = {}
    if not _on_tpu():
        kwargs["interpret"] = pltpu.InterpretParams()
    # The kernel signature puts `h` before `out` (so the h store is issued as early as
    # possible); `run` returns (out, h), hence the swap below.
    h_out, out_out = pl.pallas_call(
        kernel,
        out_shape=[jax.ShapeDtypeStruct(block, jnp.bfloat16)] * 2,
        grid=(1,),
        in_specs=[row_spec, row_spec, width_spec],
        out_specs=[row_spec, row_spec],
        **kwargs,
    )(residual, x, weight)
    return out_out, h_out


def run(residual, x, weight):
    rows, hidden = residual.shape
    # One program holds the whole tensor in VMEM only while that is small (decode-sized);
    # bigger tiles go through XLA's streaming fused kernel.
    if rows % 8 == 0 and hidden % 128 == 0 and rows * hidden * residual.dtype.itemsize <= 1 << 20:
        return _pallas_run(residual, x, weight, rows, hidden)
    return _xla_run(residual, x, weight)
