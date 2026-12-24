"""Fused packed SiLU-multiply, with a low-overhead small-batch TPU kernel."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _small_kernel(x_ref, out_ref):
    n = out_ref.shape[1]
    gate = x_ref[:, :n].astype(jnp.float32)
    up = x_ref[:, n:]
    out_ref[...] = jax.nn.silu(gate).astype(jnp.bfloat16) * up


def _small(x):
    shape = (x.shape[0], x.shape[1] // 2)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _small_kernel,
        out_shape=jax.ShapeDtypeStruct(shape, x.dtype),
        in_specs=[pl.BlockSpec(x.shape, lambda: (0, 0))],
        out_specs=pl.BlockSpec(shape, lambda: (0, 0)),
        **kwargs,
    )(x)


def run(gate_up):
    # XLA already sustains copy-bandwidth on the large prefills.  For decode,
    # one Pallas program avoids a grid of tiny tiles and its loop/DMA overhead.
    if gate_up.shape[0] <= 64:
        return _small(gate_up)
    gate, up = jnp.split(gate_up, 2, axis=1)
    return jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up
