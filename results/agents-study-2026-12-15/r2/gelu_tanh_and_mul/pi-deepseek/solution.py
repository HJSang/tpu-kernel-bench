"""Fused GELU(tanh) * up for Gemma-3 MLPs, tuned for TPU v7x.

The reference is HF ``GELUTanh(gate) * up``, with the activation and the product
each rounded to bf16:

    gelu(x) = 0.5 * x * (1 + tanh(c * (x + 0.044715 x^3))),  c = sqrt(2/pi)

Using ``1 + tanh(y) = 2 sigmoid(2y)`` and folding ``-log2(e)`` into the
polynomial constants gives a form with no cancellation and few vector ops:

    gelu(x) = x * 1 / (1 + exp2(x * (A * x^2 + B)))
    A = -2c * 0.044715 * log2(e),   B = -2c * log2(e)

which is one square, one fma, one multiply, one exp2, one add, one reciprocal
and one multiply per element, then a bf16 rounding and the bf16 product.

Two paths, chosen from the static shape alone:

* few tokens (decode shapes): a Pallas kernel streaming 8-token slabs from HBM
  through 4x multi-buffered VMEM with ``emit_pipeline``; the gate and up halves
  are two index maps of the same HBM ref, so there is no split copy.
* everything else: plain JAX, where XLA's fusion is already at the memory roof
  and the cheaper activation is the whole win.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# -2*sqrt(2/pi)*0.044715*log2(e) and -2*sqrt(2/pi)*log2(e).
_A = -0.1029432395800235
_B = -2.302208198144325

_ROWS = 8      # token rows per block (>= the 8-lane tile of a TPU vector op)
_BUFS = 4      # multi-buffering depth of the HBM -> VMEM prefetch
_PALLAS_MAX_TOKENS = 512


def _act(gate):
    """bf16 GELU(tanh) of `gate`, computed in float32 and rounded to bf16."""
    x = gate.astype(jnp.float32)
    p = x * (x * x * _A + _B)
    return (x * (1.0 / (1.0 + jnp.exp2(p)))).astype(jnp.bfloat16)


def _plain(gate_up):
    gate, up = jnp.split(gate_up, 2, axis=-1)
    return _act(gate) * up


def _body(g_ref, u_ref, o_ref):
    o_ref[...] = _act(g_ref[...]) * u_ref[...]


def _pallas(gate_up):
    tokens = gate_up.shape[0]
    n = gate_up.shape[-1] // 2
    rows = _ROWS

    def gate_block(i):
        return (i, 0)

    def up_block(i):
        return (i, 1)

    def kernel(x_ref, o_ref):
        pltpu.emit_pipeline(
            _body,
            grid=(tokens // rows,),
            in_specs=[
                pl.BlockSpec((rows, n), gate_block,
                             pipeline_mode=pl.Buffered(buffer_count=_BUFS)),
                pl.BlockSpec((rows, n), up_block,
                             pipeline_mode=pl.Buffered(buffer_count=_BUFS)),
            ],
            out_specs=pl.BlockSpec((rows, n), gate_block,
                                   pipeline_mode=pl.Buffered(buffer_count=2)),
        )(x_ref, x_ref, o_ref)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid=(1,),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((tokens, n), jnp.bfloat16),
        **kwargs,
    )(gate_up)


def run(gate_up):
    tokens = gate_up.shape[0]
    if tokens % _ROWS == 0 and 0 < tokens <= _PALLAS_MAX_TOKENS:
        return _pallas(gate_up)
    return _plain(gate_up)
