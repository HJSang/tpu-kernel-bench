"""Fused residual add + LlamaRMSNorm.

h = bf16(residual + x); out = weight * bf16(h * rsqrt(mean(h^2) + eps)), mean/rsqrt in float32.

Large inputs (the prefill shape) run in one Pallas TPU kernel that streams each row block through
VMEM once: residual and x are read once, h and out are written once. Small inputs (the decode
shape) keep the plain-JAX path.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
LANES = 128
CHUNK = 16  # rows per inner step: one packed bf16 vector tile is (16, 128)
MAX_BLOCK_ROWS = 256  # 2 MiB per buffer at hidden 4096; 4 operands double-buffered = 16 MiB VMEM
MIN_FUSED_ROWS = 1024  # below this the program is overhead-bound, not memory-bound
N_ACC = 4  # independent sum-of-squares accumulators (short add chains)

F32 = jnp.float32
BF16 = jnp.bfloat16


def _plain(residual, x, weight):
    h = (residual + x).astype(BF16)
    hf = h.astype(F32)
    normed = hf * lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16), h


def _kernel(r_ref, x_ref, w_ref, out_ref, h_ref, *, hidden, block_rows):
    inv = 1.0 / hidden
    tiles = hidden // LANES
    for c in range(block_rows // CHUNK):
        rows = slice(c * CHUNK, (c + 1) * CHUNK)

        # Pass 1 over the chunk: residual add, store h, accumulate the row sums of squares.
        acc = [None] * min(N_ACC, tiles)
        for k in range(tiles):
            cols = slice(k * LANES, (k + 1) * LANES)
            h = r_ref[rows, cols] + x_ref[rows, cols]  # bf16 add: the contract's rounding point
            h_ref[rows, cols] = h
            hf = h.astype(F32)
            sq = hf * hf
            a = k % len(acc)
            acc[a] = sq if acc[a] is None else acc[a] + sq
        while len(acc) > 1:
            acc = [acc[i] + acc[i + 1] if i + 1 < len(acc) else acc[i] for i in range(0, len(acc), 2)]
        ss = jnp.sum(acc[0], axis=1, keepdims=True)  # (CHUNK, 1) float32
        scale = lax.rsqrt(ss * inv + EPS)

        # Pass 2: re-read h from its VMEM output block, normalize in f32, round to bf16, apply
        # the bf16 weight (w_ref holds the weight repeated over CHUNK rows).
        for k in range(tiles):
            cols = slice(k * LANES, (k + 1) * LANES)
            normed = (h_ref[rows, cols].astype(F32) * scale).astype(BF16)
            out_ref[rows, cols] = normed * w_ref[:, cols]


def _block_rows(rows):
    for b in range(min(rows, MAX_BLOCK_ROWS) // CHUNK * CHUNK, 0, -CHUNK):
        if rows % b == 0:
            return b
    return 0


def _fused(residual, x, weight, block_rows):
    rows, hidden = residual.shape
    row_spec = pl.BlockSpec((block_rows, hidden), lambda i: (i, 0))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out, h = pl.pallas_call(
        functools.partial(_kernel, hidden=hidden, block_rows=block_rows),
        grid=(rows // block_rows,),
        in_specs=[row_spec, row_spec, pl.BlockSpec((CHUNK, hidden), lambda i: (0, 0))],
        out_specs=[row_spec, row_spec],
        out_shape=[jax.ShapeDtypeStruct((rows, hidden), BF16)] * 2,
        **kwargs,
    )(residual, x, jnp.broadcast_to(weight, (CHUNK, hidden)))
    return out, h


def run(residual, x, weight):
    rows, hidden = residual.shape
    ok = (rows >= MIN_FUSED_ROWS and hidden % LANES == 0
          and residual.dtype == BF16 and x.dtype == BF16 and weight.dtype == BF16)
    block_rows = _block_rows(rows) if ok else 0
    if block_rows < 64:
        return _plain(residual, x, weight)
    return _fused(residual, x, weight, block_rows)
