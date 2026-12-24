"""RMSNorm (HF LlamaRMSNorm, eps 1e-5) for TPU v7x.

Large inputs: a single-pass Pallas kernel. XLA's plain-JAX program reads x from HBM twice (once for
the row statistics, once for the scaling); here each row block is brought into VMEM once, the float32
statistics and the scaled bf16 output are both computed from that copy, and the result is written back.
Small or oddly shaped inputs keep the plain XLA path (the baseline program).
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5

_STRIP = 16            # rows per inner step: one packed bf16 (16, 128) tile per 128 columns
_LANES = 128
_BLOCK_BYTES = 4 << 20  # bf16 bytes per grid block (x4 with in/out double buffering = 16 MiB VMEM)
_MIN_BYTES = 16 << 20   # below this the XLA program is launch-bound, not HBM-bound: keep it


def _xla(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _make_kernel(block_rows, hidden):
    n_strips = block_rows // _STRIP
    n_cols = hidden // _LANES
    inv_hidden = 1.0 / hidden

    def kernel(x_ref, w_ref, o_ref, wt_ref):
        # wt_ref: the weight tiled to one packed bf16 tile per 128 columns; filled on the first grid
        # step (the grid runs in order on the one TensorCore) and reused by every later step.
        @pl.when(pl.program_id(0) == 0)
        def _():
            for k in range(n_cols):
                cols = slice(k * _LANES, (k + 1) * _LANES)
                wt_ref[:, cols] = jnp.broadcast_to(w_ref[:, cols], (_STRIP, _LANES))

        def strip(s, carry):
            rows = pl.ds(pl.multiple_of(s * _STRIP, _STRIP), _STRIP)
            # Pass 1 (VMEM only): float32 sum of squares, accumulated tile-wise, one lane reduce.
            accs = [None] * 4
            for k in range(n_cols):
                xk = x_ref[rows, k * _LANES:(k + 1) * _LANES].astype(jnp.float32)
                sq = xk * xk
                j = k % 4
                accs[j] = sq if accs[j] is None else accs[j] + sq
            live = [a for a in accs if a is not None]
            while len(live) > 1:
                live = [live[i] + live[i + 1] if i + 1 < len(live) else live[i]
                        for i in range(0, len(live), 2)]
            ss = jnp.sum(live[0], axis=1, keepdims=True)           # (STRIP, 1)
            r = jax.lax.rsqrt(ss * inv_hidden + EPS)                # (STRIP, 1) float32
            r = jnp.broadcast_to(r, (_STRIP, _LANES))
            # Pass 2 (VMEM only): scale, round to bf16, multiply by the bf16 weight.
            for k in range(n_cols):
                cols = slice(k * _LANES, (k + 1) * _LANES)
                xk = x_ref[rows, cols].astype(jnp.float32)
                nb = (xk * r).astype(jnp.bfloat16)
                o_ref[rows, cols] = wt_ref[:, cols] * nb
            return carry

        jax.lax.fori_loop(0, n_strips, strip, 0)

    return kernel


def _pallas(x, weight, block_rows):
    rows, hidden = x.shape
    on_tpu = jax.default_backend() == "tpu"
    return pl.pallas_call(
        _make_kernel(block_rows, hidden),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        grid=(rows // block_rows,),
        in_specs=[
            pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
            pl.BlockSpec((1, hidden), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
        scratch_shapes=[pltpu.VMEM((_STRIP, hidden), jnp.bfloat16)],
        **({} if on_tpu else {"interpret": pltpu.InterpretParams()}),
    )(x, weight.reshape(1, hidden))


def _block_rows(rows, hidden):
    """Rows per grid block for the Pallas path, or None to keep the XLA path."""
    if 2 * rows * hidden < _MIN_BYTES or hidden % _LANES or rows % _STRIP:
        return None
    b = (_BLOCK_BYTES // (2 * hidden)) // _STRIP * _STRIP
    while b >= _STRIP and rows % b:
        b -= _STRIP
    if b < _STRIP or rows // b > 64:
        return None
    return b


def run(x, weight):
    b = None
    if x.ndim == 2 and x.dtype == jnp.bfloat16 and weight.dtype == jnp.bfloat16:
        b = _block_rows(x.shape[0], x.shape[1])
    if b is None:
        return _xla(x, weight)
    return _pallas(x, weight, b)
