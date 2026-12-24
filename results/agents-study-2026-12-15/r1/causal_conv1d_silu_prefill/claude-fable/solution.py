"""Causal width-4 depthwise conv + SiLU (prefill) for TPU v7x.

Batched long workloads use one fused Pallas pass (x block -> VMEM -> conv+SiLU -> out block); the
three-token history crosses block boundaries in a small VMEM carry. Other shapes keep the plain XLA path.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
BF16 = jnp.bfloat16

ROWS = 256   # tokens per pipelined block: 4 buffers x 256 x 10240 x 2 B = 21 MiB of VMEM
CHUNK = 32   # tokens per inner step (2 packed bf16 vregs per 128 lanes)
STRIP = 128  # lanes per straight-line strip
HIST = 16    # carried tokens (one packed bf16 vreg tall); only the last 3 are used


def _xla(x, conv_state, weight):
    tokens = x.shape[1]
    raw = jnp.concatenate([conv_state.astype(BF16), x], axis=1)
    wf = weight.astype(F32)
    acc = raw[:, 0:tokens].astype(F32) * wf[None, :, 0]
    for r in range(1, 4):
        acc += raw[:, r:r + tokens].astype(F32) * wf[None, :, r]
    out = jax.nn.silu(acc.astype(BF16).astype(F32)).astype(BF16)
    return out, raw[:, -3:].astype(F32)


def _kernel(x_ref, h_ref, w_ref, o_ref, carry_ref, *, rows, channels):
    @pl.when(pl.program_id(1) == 0)
    def _():
        carry_ref[...] = h_ref[...]

    reps = (CHUNK + 8) // 8

    def body(j, carry):
        r = pl.multiple_of(j * CHUNK, CHUNK)
        r_last = pl.multiple_of(j * CHUNK + (CHUNK - HIST), HIST)
        for c in range(0, channels, STRIP):
            cols = slice(c, c + STRIP)
            prev = carry_ref[:, cols].astype(F32)[HIST - 8:HIST]          # tokens r-8 .. r-1
            cur = x_ref[pl.ds(r, CHUNK), cols].astype(F32)                # tokens r .. r+CHUNK-1
            xx = jnp.concatenate([prev, cur], axis=0)                     # [CHUNK+8, STRIP] f32
            w = [jnp.concatenate([w_ref[8 * k:8 * k + 8, cols]] * reps, axis=0) for k in range(4)]
            # Horner in the token shift: row t ends as sum_k w_k * x[t-3+k] (valid for rows >= 3).
            s = pltpu.roll(xx * w[0], 1, 0)
            s = pltpu.roll(s + xx * w[1], 1, 0)
            s = pltpu.roll(s + xx * w[2], 1, 0)
            acc = (s + xx * w[3])[8:]
            z = acc.astype(BF16).astype(F32)
            o_ref[pl.ds(r, CHUNK), cols] = (z / (1.0 + jnp.exp(-z))).astype(BF16)  # silu, one divide
            carry_ref[:, cols] = x_ref[pl.ds(r_last, HIST), cols]
        return carry

    lax.fori_loop(0, rows // CHUNK, body, 0)


def _pallas(x, conv_state, weight):
    batch, tokens, channels = x.shape
    hist = jnp.concatenate(
        [jnp.zeros((batch, HIST - 3, channels), BF16), conv_state.astype(BF16)], axis=1)
    w8 = jnp.repeat(weight.astype(F32).T, 8, axis=0)  # [32, C]: tap k in rows 8k .. 8k+7
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_kernel, rows=ROWS, channels=channels),
        grid=(batch, tokens // ROWS),
        in_specs=[
            pl.BlockSpec((None, ROWS, channels), lambda b, i: (b, i, 0)),
            pl.BlockSpec((None, HIST, channels), lambda b, i: (b, 0, 0)),
            pl.BlockSpec((32, channels), lambda b, i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((None, ROWS, channels), lambda b, i: (b, i, 0)),
        out_shape=jax.ShapeDtypeStruct(x.shape, BF16),
        scratch_shapes=[pltpu.VMEM((HIST, channels), BF16)],
        **kwargs,
    )(x, hist, w8)
    return out, x[:, tokens - 3:].astype(F32)


def run(x, conv_state, weight):
    batch, tokens, channels = x.shape
    if batch > 1 and tokens >= ROWS and tokens % ROWS == 0 and channels % STRIP == 0:
        return _pallas(x, conv_state, weight)
    return _xla(x, conv_state, weight)
