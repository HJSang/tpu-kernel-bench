import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _mm(a, w):
    return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _baseline(x, w_gate, w_up, w_down):
    return _mm(jax.nn.silu(_mm(x, w_gate)) * _mm(x, w_up), w_down)


def _gate_up_kernel(x_ref, wg_ref, wu_ref, out_ref, gate_acc, up_acc):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def _init():
        gate_acc[...] = jnp.zeros_like(gate_acc)
        up_acc[...] = jnp.zeros_like(up_acc)

    x = x_ref[...]
    gate_acc[...] += jnp.dot(x, wg_ref[...], preferred_element_type=jnp.float32)
    up_acc[...] += jnp.dot(x, wu_ref[...], preferred_element_type=jnp.float32)

    @pl.when(k == pl.num_programs(2) - 1)
    def _store():
        out_ref[...] = (jax.nn.silu(gate_acc[...]) * up_acc[...]).astype(jnp.bfloat16)


def _decode_gate_up(x, w_gate, w_up, bm, bn, bk):
    t, h = x.shape
    intermediate = w_gate.shape[1]
    grid = ((t + bm - 1) // bm, intermediate // bn, h // bk)
    return pl.pallas_call(
        _gate_up_kernel,
        out_shape=jax.ShapeDtypeStruct((t, intermediate), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
                pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
                pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
            grid=grid,
            scratch_shapes=[
                pltpu.VMEM((bm, bn), jnp.float32),
                pltpu.VMEM((bm, bn), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(x, w_gate, w_up)


def run(x, w_gate, w_up, w_down):
    t, h = x.shape
    intermediate = w_gate.shape[1]
    if h == 4096 and intermediate == 14336 and t == 64:
        a = _decode_gate_up(x, w_gate, w_up, 64, 512, 256)
        return _mm(a, w_down)
    return _baseline(x, w_gate, w_up, w_down)
