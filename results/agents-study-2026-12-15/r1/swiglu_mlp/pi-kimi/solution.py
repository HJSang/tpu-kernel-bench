import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _mm(a, w):
    return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _decode_kernel(x_ref, wg_ref, wu_ref, wd_ref, out_ref, acc_ref,
                   steps, hidden_size, block_i_size):
    x = x_ref[...]
    acc_ref[...] = jnp.zeros(acc_ref.shape, dtype=jnp.float32)

    def _body(wg, wu, wd):
        gate = jnp.dot(x, wg[...], preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        up = jnp.dot(x, wu[...], preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        hidden = (jax.nn.silu(gate) * up).astype(jnp.bfloat16)
        acc_ref[...] += jnp.dot(hidden, wd[...], preferred_element_type=jnp.float32)

    pltpu.emit_pipeline(
        _body,
        grid=(steps,),
        in_specs=[
            pl.BlockSpec((hidden_size, block_i_size), lambda k: (0, k)),
            pl.BlockSpec((hidden_size, block_i_size), lambda k: (0, k)),
            pl.BlockSpec((block_i_size, hidden_size), lambda k: (k, 0)),
        ],
    )(wg_ref, wu_ref, wd_ref)
    out_ref[...] = acc_ref[...].astype(jnp.bfloat16)


def _decode(x, w_gate, w_up, w_down):
    m, hidden = x.shape
    intermediate = w_gate.shape[1]
    block_i = 512
    kernel = functools.partial(
        _decode_kernel,
        steps=intermediate // block_i,
        hidden_size=hidden,
        block_i_size=block_i,
    )
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(),
            in_specs=[
                pl.BlockSpec((m, hidden), lambda: (0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec((m, hidden), lambda: (0, 0)),
            scratch_shapes=[pltpu.VMEM((m, hidden), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        interpret=interpret,
    )(x, w_gate, w_up, w_down)


def run(x, w_gate, w_up, w_down):
    if x.shape[0] in (1, 64) and x.shape[1] == 4096 and w_gate.shape[1] == 14336:
        return _decode(x, w_gate, w_up, w_down)
    gate = _mm(x, w_gate)
    up = _mm(x, w_up)
    return _mm(jax.nn.silu(gate) * up, w_down)
