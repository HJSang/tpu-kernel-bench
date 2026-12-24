"""SwiGLU MLP for TPU v7x: out = (silu(x @ w_gate) * (x @ w_up)) @ w_down.

Default path: the three XLA matmuls of the plain-JAX formulation (bf16 operands, f32 accumulation).

Long prefills whose hidden size is small enough for a 2048-token block of x to sit in VMEM take a
partly fused path instead: XLA computes gate = x @ w_gate (kept in f32), then one Pallas kernel
computes up = x @ w_up on the MXU and applies silu(gate) * up while the block is still in VMEM,
writing the bf16 hidden activations directly. That removes the standalone elementwise pass over the
[tokens, intermediate] arrays (the f32 `up` is never written to or read back from HBM, and the gate
read / hidden write are hidden under the MXU work). The down projection stays an XLA matmul.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_F32 = jnp.float32
_BF16 = jnp.bfloat16

_TOKEN_BLOCK = 2048          # rows of x streamed through each latched weight tile
_INTER_BLOCK = 256           # intermediate columns per grid step
_MIB = 1024 * 1024
_VMEM_BUDGET = 40 * _MIB     # what the fused kernel may need by the estimate below
_VMEM_LIMIT = 60 * _MIB      # scoped limit given to the compiler (64 MiB on the core)


def _mm(a, w):
    return jnp.dot(a, w, preferred_element_type=_F32).astype(_BF16)


def _plain(x, w_gate, w_up, w_down):
    return _mm(jax.nn.silu(_mm(x, w_gate)) * _mm(x, w_up), w_down)


def _fused_vmem_bytes(hidden, tb, ib):
    x_blk = tb * hidden * 2
    w_blk = hidden * ib * 2
    act_f32 = tb * ib * 4
    # double-buffered x, w_up, gate (f32) and hidden (bf16) blocks, plus f32 temporaries
    return 2 * (x_blk + w_blk + act_f32 + act_f32 // 2) + 3 * act_f32


def _use_fused(tokens, hidden, inter):
    tb, ib = _TOKEN_BLOCK, _INTER_BLOCK
    return (tokens >= 2 * tb and tokens % tb == 0 and hidden % 128 == 0 and inter % ib == 0
            and _fused_vmem_bytes(hidden, tb, ib) <= _VMEM_BUDGET)


def _hidden_kernel(x_ref, wu_ref, gate_ref, h_ref):
    up = jnp.dot(x_ref[...], wu_ref[...], preferred_element_type=_F32)
    gate = gate_ref[...]
    h_ref[...] = ((gate * up) / (1.0 + jnp.exp(-gate))).astype(h_ref.dtype)


def _hidden(x, w_up, gate, tb, ib):
    """silu(gate) * (x @ w_up) as bf16, [tokens, intermediate]."""
    tokens, hidden = x.shape
    inter = w_up.shape[1]
    interpret = False if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    return pl.pallas_call(
        _hidden_kernel,
        grid=(tokens // tb, inter // ib),
        in_specs=[
            pl.BlockSpec((tb, hidden), lambda t, j: (t, 0)),
            pl.BlockSpec((hidden, ib), lambda t, j: (0, j)),
            pl.BlockSpec((tb, ib), lambda t, j: (t, j)),
        ],
        out_specs=pl.BlockSpec((tb, ib), lambda t, j: (t, j)),
        out_shape=jax.ShapeDtypeStruct((tokens, inter), _BF16),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT),
        interpret=interpret,
    )(x, w_up, gate)


def _fused(x, w_gate, w_up, w_down, tb=_TOKEN_BLOCK, ib=_INTER_BLOCK):
    gate = jnp.dot(x, w_gate, preferred_element_type=_F32)
    h = _hidden(x, w_up, gate, tb, ib)
    return _mm(h, w_down)


def run(x, w_gate, w_up, w_down):
    tokens, hidden = x.shape
    inter = w_gate.shape[1]
    if _use_fused(tokens, hidden, inter):
        return _fused(x, w_gate, w_up, w_down)
    return _plain(x, w_gate, w_up, w_down)
