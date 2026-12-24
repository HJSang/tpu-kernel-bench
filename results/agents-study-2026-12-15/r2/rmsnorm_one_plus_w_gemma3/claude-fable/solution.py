"""Gemma 3 RMSNorm (1 + weight) for TPU v7x.

Wide, large inputs (the 8192 x 5376 prefill) go through a single-pass Pallas kernel: each row block is
brought into VMEM once, the float32 sum of squares and the scaled output are both computed there, and the
block is written back once. The XLA baseline reads x from HBM twice (reduce fusion, then scale fusion) and
that workload is HBM-bound. Everything else keeps the baseline's XLA program.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6

LANES = 128
STRIP = 16  # one bf16 vector tile is (16, 128); it unpacks to two float32 (8, 128) tiles
BLOCK_ROWS = 256
NUM_ACC = 6  # independent sum-of-squares chains per strip
GROUP = 6  # lane tiles loaded, scaled and stored together in pass 2
MIN_HIDDEN = 1024  # below this the per-row reduction dominates; keep XLA
MIN_ELEMENTS = 1 << 23


def _xla(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def _make_kernel(block_rows, hidden):
    cols = hidden // LANES
    inv_hidden = 1.0 / hidden
    strips = [slice(r, r + STRIP) for r in range(0, block_rows, STRIP)]
    tiles = [slice(c * LANES, (c + 1) * LANES) for c in range(cols)]
    groups = [tiles[g:g + GROUP] for g in range(0, cols, GROUP)]

    def kernel(x_ref, w_ref, o_ref):
        # Pass 1 (VMEM only, no stores): float32 sum of squares per row, one (16, 128) tile at a time,
        # on NUM_ACC independent accumulator chains per strip.
        scales = []
        for rows in strips:
            accs = [None] * NUM_ACC
            for c, lanes in enumerate(tiles):
                t = x_ref[rows, lanes].astype(jnp.float32)
                sq = t * t
                k = c % NUM_ACC
                accs[k] = sq if accs[k] is None else accs[k] + sq
            accs = [a for a in accs if a is not None]
            while len(accs) > 1:
                nxt = [accs[i] + accs[i + 1] for i in range(0, len(accs) - 1, 2)]
                if len(accs) % 2:
                    nxt.append(accs[-1])
                accs = nxt
            ss = jnp.sum(accs[0], axis=1, keepdims=True)  # (16, 1)
            scale = jax.lax.rsqrt(ss * inv_hidden + EPS)
            scales.append(jnp.broadcast_to(scale, (STRIP, LANES)))
        # Pass 2 (VMEM only): scale, multiply by (1 + weight), round once to bf16. Loads of a group of
        # tiles come before its stores, so the groups do not chain through memory.
        for rows, scale in zip(strips, scales):
            for group in groups:
                xs = [x_ref[rows, lanes] for lanes in group]
                ws = [w_ref[:, lanes] for lanes in group]
                outs = [((xt.astype(jnp.float32) * scale) * wt).astype(jnp.bfloat16) for xt, wt in zip(xs, ws)]
                for lanes, out in zip(group, outs):
                    o_ref[rows, lanes] = out

    return kernel


def _pallas(x, weight, block_rows):
    rows, hidden = x.shape
    w1 = 1.0 + weight.astype(jnp.float32)
    w_tile = jnp.broadcast_to(w1[None, :], (STRIP, hidden))
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _make_kernel(block_rows, hidden),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        grid=(rows // block_rows,),
        in_specs=[
            pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
            pl.BlockSpec((STRIP, hidden), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
        **extra,
    )(x, w_tile)


def run(x, weight):
    rows, hidden = x.shape
    if (
        x.dtype == jnp.bfloat16
        and hidden % LANES == 0
        and hidden >= MIN_HIDDEN
        and rows % BLOCK_ROWS == 0
        and rows * hidden >= MIN_ELEMENTS
    ):
        return _pallas(x, weight, BLOCK_ROWS)
    return _xla(x, weight)
