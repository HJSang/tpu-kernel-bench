import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _mm(a, b):
    return jnp.dot(a, b, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _activation_kernel(x_ref, gate_ref, up_ref, out_ref, gate_acc, up_acc):
    k = pl.program_id(2)
    nk = pl.num_programs(2)

    @pl.when(k == 0)
    def init():
        gate_acc[...] = jnp.zeros_like(gate_acc)
        up_acc[...] = jnp.zeros_like(up_acc)

    x = x_ref[...]
    gate_acc[...] += jnp.dot(x, gate_ref[...], preferred_element_type=jnp.float32)
    up_acc[...] += jnp.dot(x, up_ref[...], preferred_element_type=jnp.float32)

    @pl.when(k == nk - 1)
    def finish():
        gate = gate_acc[...]
        out_ref[...] = (gate * jax.nn.sigmoid(gate) * up_acc[...]).astype(jnp.bfloat16)


def _activation(x, w_gate, w_up):
    t, h = x.shape
    intermediate = w_gate.shape[1]
    bm, bn, bk = 1024, 512, 256
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        in_specs=[
            pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
            pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
            pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
        grid=(t // bm, intermediate // bn, h // bk),
        scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32),
                        pltpu.VMEM((bm, bn), jnp.float32)],
    )
    kwargs = {"compiler_params": pltpu.CompilerParams(
        dimension_semantics=("parallel", "parallel", "arbitrary"),
        vmem_limit_bytes=64 * 1024 * 1024,
    )}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _activation_kernel,
        out_shape=jax.ShapeDtypeStruct((t, intermediate), jnp.bfloat16),
        grid_spec=grid_spec,
        **kwargs,
    )(x, w_gate, w_up)


def _baseline(x, w_gate, w_up, w_down):
    gate = _mm(x, w_gate)
    up = _mm(x, w_up)
    return _mm((jax.nn.silu(gate) * up).astype(jnp.bfloat16), w_down)


def run(x, w_gate, w_up, w_down):
    t, h = x.shape
    intermediate = w_gate.shape[1]
    if t % 1024 == 0 and h % 256 == 0 and intermediate % 512 == 0:
        return _mm(_activation(x, w_gate, w_up), w_down)
    return _baseline(x, w_gate, w_up, w_down)
