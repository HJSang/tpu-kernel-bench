"""Causal width-4 depthwise conv + SiLU (prefill) for TPU v7x.

Batched prefill (batch > 1) runs as ONE fused Pallas pass over x: every token block is read from HBM
once, the three row-shifted taps are formed in VMEM (history carried in a small scratch), and the bf16
result is written once.  The concatenated `raw` array and the shifted slices are never materialized.
Batch 1 and small/odd shapes keep the plain-XLA path (the baseline program).
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
BF16 = jnp.bfloat16

_TB = 256  # token rows per grid step: (256, 10240) bf16 = 5 MiB per buffer, in and out double-buffered
_R = 16    # token rows per in-kernel loop iteration (one packed bf16 tile row)
_W = 512   # channels per strip: every intermediate is a few vregs, so nothing spills to VMEM
_H = 8     # history rows kept in front of each chunk (one f32 vreg row; only the last 3 are used)


def _xla(x, conv_state, weight):
    tokens = x.shape[1]
    raw = jnp.concatenate([conv_state.astype(BF16), x], axis=1)
    wf = weight.astype(F32)
    acc = raw[:, 0:tokens].astype(F32) * wf[None, :, 0]
    for r in range(1, 4):
        acc += raw[:, r:r + tokens].astype(F32) * wf[None, :, r]
    out = jax.nn.silu(acc.astype(BF16).astype(F32)).astype(BF16)
    return out, raw[:, -3:].astype(F32)


def _kernel(x_ref, st_ref, w_ref, o_ref, ebuf, *, tb, r, w):
    # ebuf rows [0, 8): the 8 raw rows preceding the current chunk; rows [8, 8 + r): the current chunk.
    ch = x_ref.shape[2]

    @pl.when(pl.program_id(1) == 0)
    def _():
        ebuf[0:_H, :] = st_ref[0]

    def body(i, carry):
        r0 = pl.multiple_of(i * r, r)
        for c0 in range(0, ch, w):
            cs = slice(c0, min(c0 + w, ch))
            cur = x_ref[0, pl.ds(r0, r), cs].astype(F32)
            ebuf[_H:_H + r, cs] = cur
            e = ebuf[:, cs]
            acc = cur * w_ref[3, :, cs]
            acc = acc + pltpu.roll(e, 1, 0)[_H:_H + r, :] * w_ref[2, :, cs]
            acc = acc + pltpu.roll(e, 2, 0)[_H:_H + r, :] * w_ref[1, :, cs]
            acc = acc + pltpu.roll(e, 3, 0)[_H:_H + r, :] * w_ref[0, :, cs]
            c = acc.astype(BF16).astype(F32)
            y = c / (1.0 + jnp.exp(-c))
            o_ref[0, pl.ds(r0, r), cs] = y.astype(BF16)
            ebuf[0:_H, cs] = e[r:r + _H, :]
        return carry

    lax.fori_loop(0, tb // r, body, 0)


def _fused(x, conv_state, weight, tb=_TB, r=_R, w=_W):
    batch, tokens, ch = x.shape
    # History as an aligned 8-row tile per batch: rows 5..7 are the three previous raw inputs.
    st = conv_state.astype(BF16).astype(F32)
    st8 = jnp.pad(st, ((0, 0), (_H - 3, 0), (0, 0)))
    wb = jnp.broadcast_to(weight.astype(F32).T[:, None, :], (4, r, ch))  # tap-major, one row per token
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_kernel, tb=tb, r=r, w=w),
        grid=(batch, tokens // tb),
        in_specs=[
            pl.BlockSpec((1, tb, ch), lambda b, j: (b, j, 0)),
            pl.BlockSpec((1, _H, ch), lambda b, j: (b, 0, 0)),
            pl.BlockSpec((4, r, ch), lambda b, j: (0, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, tb, ch), lambda b, j: (b, j, 0)),
        out_shape=jax.ShapeDtypeStruct((batch, tokens, ch), BF16),
        scratch_shapes=[pltpu.VMEM((_H + r, ch), F32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary")),
        **kwargs,
    )(x, st8, wb)
    return out, x[:, tokens - 3:, :].astype(F32)


def run(x, conv_state, weight):
    batch, tokens, ch = x.shape
    if batch >= 2 and tokens >= _TB and tokens % _TB == 0 and ch % 128 == 0:
        return _fused(x, conv_state, weight)
    return _xla(x, conv_state, weight)
