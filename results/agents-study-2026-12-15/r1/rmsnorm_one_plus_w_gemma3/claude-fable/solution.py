"""Gemma 3 RMSNorm (1 + weight): single-pass Pallas kernel for large wide inputs, XLA elsewhere.

out = bf16(x_f32 * rsqrt(mean(x_f32^2, -1) + 1e-6) * (1 + weight_f32)), all in float32 with one
final bf16 rounding.

The XLA baseline reads x from HBM twice (a reduce fusion, then a map fusion) and writes once. For the
memory-bound wide prefill shape the kernel below streams each row block HBM -> VMEM once, reduces and
scales it in VMEM, and writes it once (2/3 of the baseline's HBM traffic). Short or narrow shapes keep
the baseline's exact XLA program.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6

_LANES = 128      # lanes per vector register
_STRIP = 16       # rows per packed bf16 register
_NACC = 4         # independent sum-of-squares accumulators per strip (short add chains)


def _xla_rmsnorm(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def _make_kernel(block_rows, hidden):
    n_strips = block_rows // _STRIP
    n_tiles = hidden // _LANES
    inv_h = 1.0 / hidden

    def rows_of(s):
        return slice(s * _STRIP, (s + 1) * _STRIP)

    def cols_of(k):
        return slice(k * _LANES, (k + 1) * _LANES)

    def kernel(x_ref, w_ref, o_ref):
        def sumsq(s):
            # Pass 1 over one 16-row strip: float32 sum of squares, one register tile at a time.
            rows = rows_of(s)
            acc = [None] * _NACC
            for k in range(n_tiles):
                t = x_ref[rows, cols_of(k)].astype(jnp.float32)
                sq = t * t
                a = k % _NACC
                acc[a] = sq if acc[a] is None else acc[a] + sq
            acc = [a for a in acc if a is not None]
            while len(acc) > 1:
                acc = [acc[i] + acc[i + 1] if i + 1 < len(acc) else acc[i] for i in range(0, len(acc), 2)]
            ss = jnp.sum(acc[0], axis=-1, keepdims=True)            # [16, 1]
            return jax.lax.rsqrt(ss * inv_h + EPS)

        def scale_store(s, scale):
            # Pass 2: x * rsqrt(mean) * (1 + w) in float32, one bf16 rounding, store.
            rows = rows_of(s)
            for k in range(n_tiles):
                cols = cols_of(k)
                t = x_ref[rows, cols].astype(jnp.float32)
                o_ref[rows, cols] = (t * scale * w_ref[:, cols]).astype(jnp.bfloat16)

        # Software-pipelined order: the next strip's reduction is issued between a strip's
        # rsqrt and its scaling pass, so the lane-reduce/rsqrt latency overlaps useful work.
        scale = sumsq(0)
        for s in range(n_strips):
            nxt = sumsq(s + 1) if s + 1 < n_strips else None
            scale_store(s, scale)
            scale = nxt

    return kernel


def _pallas_rmsnorm(x, weight, block_rows):
    rows, hidden = x.shape
    w1 = jnp.broadcast_to((1.0 + weight.astype(jnp.float32))[None, :], (_STRIP, hidden))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _make_kernel(block_rows, hidden),
        grid=(rows // block_rows,),
        in_specs=[
            pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
            pl.BlockSpec((_STRIP, hidden), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        **kwargs,
    )(x, w1)


def _block_rows(rows, hidden):
    """Rows per kernel block, or 0 to keep the XLA path. Shapes only."""
    if hidden % _LANES or hidden < 1024:
        return 0            # narrow rows: the lane reduction dominates, XLA's path is kept
    if rows * hidden < (1 << 24):
        return 0            # small arrays: fixed costs dominate, XLA's path is kept
    # ~2-3 MiB of bf16 per block: double-buffered in + out stays well under the 32 MiB default.
    target = max(_STRIP, (3 << 20) // (2 * hidden))
    best = 0
    for r in range(_STRIP, min(rows, target) + 1, _STRIP):
        if rows % r == 0:
            best = r
    return best


def run(x, weight):
    rows, hidden = x.shape
    block_rows = _block_rows(rows, hidden)
    if block_rows == 0:
        return _xla_rmsnorm(x, weight)
    return _pallas_rmsnorm(x, weight, block_rows)
