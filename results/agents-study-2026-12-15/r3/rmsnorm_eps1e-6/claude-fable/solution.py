"""RMSNorm (eps 1e-6): float32 statistics, bf16 normalized row, bf16 weight multiply.

Per-head norm over 128 (one lane width): a fused single-pass Pallas kernel. Each row's sum of squares is
a lane reduction that stays replicated across the lanes, so the kernel never compresses the per-row
statistic to a vector and broadcasts it back, and x is read from HBM once instead of twice.
Every other shape keeps the plain XLA path of the baseline.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
LANES = 128
CHUNK = 64  # rows handled together inside the kernel: 4 bf16 vregs in, 8 f32 vregs of work
MAX_BLOCK_ROWS = 8192  # 2 MiB of bf16 per block; 4 double-buffered blocks = 8 MiB of VMEM


def _xla(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _make_kernel(block_rows):
    n_chunks = block_rows // CHUNK

    def kernel(x_ref, w_ref, o_ref):
        w = w_ref[...]  # (CHUNK, 128) bf16: the weight row repeated, whole native tiles
        for c in range(n_chunks):
            rows = slice(c * CHUNK, (c + 1) * CHUNK)
            xf = x_ref[rows, :].astype(jnp.float32)
            ms = jnp.sum(xf * xf, axis=1)[:, None] * (1.0 / LANES) + EPS  # float32 mean of squares + eps
            normed = (xf * jax.lax.rsqrt(ms)).astype(jnp.bfloat16)
            o_ref[rows, :] = normed * w

    return kernel


def _block_rows(rows):
    if rows % CHUNK:
        return 0
    block = min(rows, MAX_BLOCK_ROWS)
    while rows % block:
        block -= CHUNK
    return block


def _rmsnorm_lane(x, weight, block_rows):
    rows, hidden = x.shape
    interpret = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    return pl.pallas_call(
        _make_kernel(block_rows),
        grid=(rows // block_rows,),
        in_specs=[
            pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
            pl.BlockSpec((CHUNK, hidden), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        **interpret,
    )(x, jnp.broadcast_to(weight, (CHUNK, hidden)))


def run(x, weight):
    rows, hidden = x.shape
    if hidden == LANES and x.dtype == jnp.bfloat16 and weight.dtype == jnp.bfloat16:
        block_rows = _block_rows(rows)
        if block_rows >= 512 and rows // block_rows <= 64:
            return _rmsnorm_lane(x, weight, block_rows)
    return _xla(x, weight)
