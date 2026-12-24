"""RMSNorm (HF LlamaRMSNorm, eps 1e-5) for TPU v7x.

Large inputs: one-pass Pallas kernel (x is read from HBM once instead of twice by XLA's
reduce + elementwise fusions). Small inputs: the plain XLA path (launch overhead dominates).
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5

STRIP = 16            # rows per inner step: one packed bf16 vreg row, two f32 vreg rows
LANES = 128
GROUP = 4             # strips per inner loop iteration (64 rows; 8 scale vregs stay live)
NUM_ACC = 4           # independent sum-of-squares chains per strip
BLOCK_BYTES = 4 << 20  # per x block; x and out double-buffered -> 16 MiB of VMEM
MIN_ELEMENTS = 1 << 24  # below this the XLA program is kept


def xla_rmsnorm(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def rmsnorm_kernel(x_ref, w_ref, o_ref, *, block_rows, hidden):
    nchunks = hidden // LANES
    inv_hidden = 1.0 / hidden
    step_rows = GROUP * STRIP

    def step(i, carry):
        strips = [pl.ds(pl.multiple_of(i * step_rows + g * STRIP, STRIP), STRIP)
                  for g in range(GROUP)]
        # Phase 1, all strips of the step first so their reduce/rsqrt tails overlap:
        # float32 sum of squares of 16 rows, one 128-lane column chunk at a time.
        scales = []
        for rows in strips:
            accs = [None] * NUM_ACC
            for c in range(nchunks):
                xc = x_ref[rows, pl.ds(c * LANES, LANES)].astype(jnp.float32)
                sq = xc * xc
                k = c % NUM_ACC
                accs[k] = sq if accs[k] is None else accs[k] + sq
            accs = [a for a in accs if a is not None]
            while len(accs) > 1:
                accs = [accs[j] + accs[j + 1] if j + 1 < len(accs) else accs[j]
                        for j in range(0, len(accs), 2)]
            ss = jnp.sum(accs[0], axis=1, keepdims=True)          # (16, 1) f32
            scale = lax.rsqrt(ss * inv_hidden + EPS)
            scales.append(jnp.broadcast_to(scale, (STRIP, LANES)))
        # Phase 2: normalize in f32, round to bf16, multiply by the bf16 weight in bf16.
        for rows, scale in zip(strips, scales):
            for c in range(nchunks):
                cols = pl.ds(c * LANES, LANES)
                xc = x_ref[rows, cols].astype(jnp.float32)
                normed = (xc * scale).astype(jnp.bfloat16)
                o_ref[rows, cols] = w_ref[:, cols] * normed
        return carry

    lax.fori_loop(0, block_rows // step_rows, step, 0)


def pick_block_rows(rows, hidden):
    """Rows per block: a multiple of GROUP * STRIP dividing rows, about BLOCK_BYTES; 0 if none."""
    step_rows = GROUP * STRIP
    if rows % step_rows:
        return 0
    r = max(step_rows, (BLOCK_BYTES // (2 * hidden)) // step_rows * step_rows)
    r = min(r, rows)
    while rows % r:
        r -= step_rows
    return r


def pallas_rmsnorm(x, weight, block_rows):
    rows, hidden = x.shape
    w = jnp.broadcast_to(weight[None, :], (STRIP, hidden))
    on_tpu = jax.default_backend() == "tpu"
    return pl.pallas_call(
        functools.partial(rmsnorm_kernel, block_rows=block_rows, hidden=hidden),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        grid=(rows // block_rows,),
        in_specs=[
            pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
            pl.BlockSpec((STRIP, hidden), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
        interpret=False if on_tpu else pltpu.InterpretParams(),
    )(x, w)


def run(x, weight):
    rows, hidden = x.shape
    if (x.dtype == jnp.bfloat16 and weight.dtype == jnp.bfloat16
            and hidden % LANES == 0 and rows * hidden >= MIN_ELEMENTS):
        block_rows = pick_block_rows(rows, hidden)
        if block_rows:
            return pallas_rmsnorm(x, weight, block_rows)
    return xla_rmsnorm(x, weight)
