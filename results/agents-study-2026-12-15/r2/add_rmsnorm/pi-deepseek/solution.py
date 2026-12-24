"""Fused residual add + LlamaRMSNorm (HF rounding points) as one Pallas kernel for TPU.

out = weight * bf16(bf16(residual + x) * rsqrt(mean(h^2) + eps)), h = bf16(residual + x)

One streaming pass over the four [rows, hidden] tensors: each row block adds the two inputs,
stores h, reduces h^2 per row in float32 and stores the scaled result. Row blocks run through
a pipelined grid so the HBM traffic overlaps the vector work.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5


def _plain(residual, x, weight):
  """Fallback for shapes the TPU kernel cannot tile (odd rows / hidden not a lane multiple)."""
  h = (residual + x).astype(jnp.bfloat16)
  hf = h.astype(jnp.float32)
  normed = hf * jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + EPS)
  return weight * normed.astype(jnp.bfloat16), h


def _body(inv_h):
  def body(w_ref, res_ref, x_ref, out_ref, h_ref):
    h = res_ref[...] + x_ref[...]                     # bf16 residual update
    h_ref[...] = h
    sq = (h * h).astype(jnp.float32)                  # bf16 square, f32 accumulate
    ssq = jnp.sum(sq, axis=-1)                        # [rows_block] f32
    inv = jax.lax.rsqrt(ssq * inv_h + EPS).astype(jnp.bfloat16)
    ws = w_ref[...] * inv[:, None]                    # weight * 1/rms, broadcast per row
    out_ref[...] = h * ws
  return body


def _kernel(rows_block, hidden, nblocks, buffers, out_buffers):
  body = _body(1.0 / hidden)
  row_spec = pl.BlockSpec((rows_block, hidden), lambda i: (i, 0),
                          pipeline_mode=pl.Buffered(buffer_count=buffers))
  out_spec = pl.BlockSpec((rows_block, hidden), lambda i: (i, 0),
                          pipeline_mode=pl.Buffered(buffer_count=out_buffers))
  w_spec = pl.BlockSpec((1, hidden), lambda i: (0, 0),
                        pipeline_mode=pl.Buffered(buffer_count=2))

  def kernel(w_ref, res_ref, x_ref, out_ref, h_ref):
    pipe = pltpu.emit_pipeline(
        body,
        grid=(nblocks,),
        in_specs=[w_spec, row_spec, row_spec],
        out_specs=[out_spec, out_spec],
    )
    pipe(w_ref, res_ref, x_ref, out_ref, h_ref)

  return kernel


def _fake_tpu_mesh():
  """Interpret mode on a CPU needs the target TPU kind; only used off-device."""
  device = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
  return jax.sharding.use_abstract_mesh(
      jax.sharding.AbstractMesh((1,), ("x",), abstract_device=device))


def run(residual, x, weight):
  rows, hidden = residual.shape
  if rows % 8 or hidden % 128 or hidden > 8192 or rows > 65536:
    return _plain(residual, x, weight)
  if rows <= 128:  # decode: few row blocks, deep prefetch, latency dominated
    rows_block = 16 if rows % 16 == 0 else 8
    buffers, out_buffers = 4, 2
  else:  # large: 64-row blocks (512 KiB bf16 tiles) with 4-deep input prefetch
    rows_block, buffers, out_buffers = 64, 4, 2
  nblocks = rows // rows_block
  kernel = _kernel(rows_block, hidden, nblocks, buffers, out_buffers)
  full_rows = pl.BlockSpec((rows, hidden), memory_space=pltpu.HBM)
  kwargs = dict(
      grid=(1,),
      in_specs=[
          pl.BlockSpec((1, hidden), memory_space=pltpu.HBM),
          full_rows,
          full_rows,
      ],
      out_specs=[full_rows, full_rows],
      out_shape=[jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16) for _ in range(2)],
  )
  if jax.default_backend() == "tpu":
    return pl.pallas_call(kernel, **kwargs)(weight[None, :], residual, x)
  with _fake_tpu_mesh():
    kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(kernel, **kwargs)(weight[None, :], residual, x)
