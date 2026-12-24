"""Bias-free bf16 linear, float32 accumulation.

Compute-bound shapes (prefill, many rows) go through XLA's MXU GEMM.  Decode
shapes (few rows, up to a few thousand output columns) are bound by weight
traffic instead: a single-program Pallas kernel streams the whole weight matrix
through VMEM in large contiguous blocks with a multi-buffered DMA pipeline,
keeping one fp32 accumulator tile resident and doing one MXU dot per block.
"""
import contextlib

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_BLOCK_BYTES = 8 * 1024 * 1024   # target HBM block of the weight stream
_NBUF = 2                        # weight blocks in flight
_VMEM_BYTES = 24 * 1024 * 1024   # weight blocks kept under this


def _make_kernel(rows, bk, fan_out, n_steps, nbuf):
    def kernel(x_ref, w_ref, o_ref, acc_ref):
        acc_ref[...] = jnp.zeros_like(acc_ref)

        def body(x_blk, w_blk):
            acc_ref[...] = acc_ref[...] + jnp.dot(
                x_blk[...], w_blk[...], preferred_element_type=jnp.float32)

        pltpu.emit_pipeline(
            body,
            grid=(n_steps,),
            in_specs=[
                pl.BlockSpec((rows, bk), lambda k: (0, k),
                             pipeline_mode=pl.Buffered(nbuf)),
                pl.BlockSpec((bk, fan_out), lambda k: (k, 0),
                             pipeline_mode=pl.Buffered(nbuf)),
            ],
        )(x_ref, w_ref)
        o_ref[...] = acc_ref[...].astype(o_ref.dtype)

    return kernel


def _stream_linear(x, w, bk, nbuf):
    rows, fan_in = x.shape
    fan_out = w.shape[1]
    kwargs = {}
    ctx = contextlib.nullcontext()
    if jax.default_backend() != "tpu":
        # Interpret mode on a CPU: name the TPU part so the DMA tiling is known.
        kwargs["interpret"] = pltpu.InterpretParams()
        dev = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1,
                                          platform="tpu")
        ctx = jax.sharding.use_abstract_mesh(
            jax.sharding.AbstractMesh((1,), ("x",), abstract_device=dev))
    with ctx:
        return pl.pallas_call(
            _make_kernel(rows, bk, fan_out, fan_in // bk, nbuf),
            out_shape=jax.ShapeDtypeStruct((rows, fan_out), jnp.bfloat16),
            grid=(1,),
            in_specs=[
                pl.BlockSpec((rows, fan_in), lambda i: (0, 0)),
                pl.BlockSpec((fan_in, fan_out), lambda i: (0, 0)),
            ],
            out_specs=pl.BlockSpec((rows, fan_out), lambda i: (0, 0)),
            scratch_shapes=[pltpu.VMEM((rows, fan_out), jnp.float32)],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",)),
            **kwargs,
        )(x, w)


def run(x, w):
    rows, fan_in = x.shape
    fan_out = w.shape[1]
    if (rows <= 128 and rows % 8 == 0 and fan_out <= 8192
            and fan_in % 128 == 0 and fan_out % 128 == 0):
        bk = min(1024, max(128, (_BLOCK_BYTES // (2 * fan_out) // 128) * 128))
        while bk > 128 and (fan_in % bk or 2 * bk * fan_out * _NBUF > _VMEM_BYTES):
            bk //= 2
        return _stream_linear(x, w, bk, _NBUF)
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
