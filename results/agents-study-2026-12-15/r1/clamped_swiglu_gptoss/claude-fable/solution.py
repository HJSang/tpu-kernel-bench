"""gpt-oss clamped SwiGLU on interleaved gate/up, as one fused Pallas TPU kernel.

Per 16 rows x 256 interleaved columns (two packed bf16 vregs) the kernel
  * views each packed bf16 vreg as int32 words (two rows per word, a free bitcast),
  * de-interleaves gate/up columns with in-vreg lane gathers (even lanes / odd lanes),
  * evaluates the activation in float32 and rounds once to bf16.

h(g) = g * sigmoid(alpha * g) on the clamped gate is evaluated without exp or a
division: a 128-segment piecewise-linear table over [-7, 7] (one vreg of intercepts,
one of slopes, looked up with in-vreg lane gathers), h ~= Y[i] + g * D[i].
Worst-case table error is 6.6e-4 absolute, about 3% of the task tolerance.
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ALPHA = 1.702
LIMIT = 7.0

IN_COLS = 5760
OUT_COLS = 2880
GROUP = 16      # rows per packed bf16 vreg
BLOCK_ROWS = 256

SEGMENTS = 128          # one table entry per lane
SCALE = 9.0             # segments per unit gate; index stays in [1, 127] under any rounding


def _table():
    """[16, 128] float32: rows 0-7 intercepts, rows 8-15 slopes of the minimax chords of h."""
    k = np.arange(SEGMENTS, dtype=np.float64)[:, None]
    lo = (k - SEGMENTS // 2) / SCALE
    x = lo + np.linspace(0.0, 1.0, 2049)[None, :] / SCALE
    y = x / (1.0 + np.exp(-ALPHA * x))
    slope = (y[:, -1:] - y[:, :1]) * SCALE
    resid = y - slope * x
    icpt = 0.5 * (resid.max(axis=1) + resid.min(axis=1))
    tab = np.concatenate([np.tile(icpt[None, :], (GROUP // 2, 1)),
                          np.tile(slope[:, 0][None, :], (GROUP // 2, 1))], axis=0)
    return tab.astype(np.float32)


def _kernel(x_ref, tab_ref, o_ref):
    block_rows = x_ref.shape[0]
    half = GROUP // 2
    icpt = tab_ref[0:half, :]
    slope = tab_ref[half:GROUP, :]
    lane = lax.broadcasted_iota(jnp.int32, (GROUP // 2, 128), 1)
    idx_gate = (lane + lane) & 127      # even source lanes, wrapping at the vreg
    idx_up = idx_gate + 1               # odd source lanes
    first_half = lane < 64

    def take(words, idx):
        return jnp.take_along_axis(words, idx, axis=1, mode="promise_in_bounds",
                                   wrap_negative_indices=False)

    def widen(words):
        return pltpu.bitcast(words, jnp.bfloat16).astype(jnp.float32)

    def half_activation(g, u):
        # one float32 vreg [8, 128] of gate / up -> (clip(up) + 1) * h(min(gate, 7))
        g = jnp.minimum(jnp.maximum(g, -LIMIT), LIMIT)   # h(g < -7) is below 5e-5
        seg = (g * SCALE + float(SEGMENTS // 2)).astype(jnp.int32)
        h = take(icpt, seg) + g * take(slope, seg)
        v = jnp.minimum(jnp.maximum(u, -LIMIT), LIMIT) + 1.0
        return v * h

    def activation(gw, uw):
        g, u = widen(gw), widen(uw)
        lo = half_activation(g[0:half, :], u[0:half, :])
        hi = half_activation(g[half:GROUP, :], u[half:GROUP, :])
        return jnp.concatenate([lo, hi], axis=0).astype(jnp.bfloat16)

    def body(i, carry):
        rows = pl.ds(pl.multiple_of(i * GROUP, GROUP), GROUP)
        for j in range(OUT_COLS // 128):
            wa = pltpu.bitcast(x_ref[rows, 256 * j:256 * j + 128], jnp.int32)
            wb = pltpu.bitcast(x_ref[rows, 256 * j + 128:256 * j + 256], jnp.int32)
            g = jnp.where(first_half, take(wa, idx_gate), take(wb, idx_gate))
            u = jnp.where(first_half, take(wa, idx_up), take(wb, idx_up))
            o_ref[rows, 128 * j:128 * j + 128] = activation(g, u)
        tail = OUT_COLS % 128
        if tail:
            c0 = IN_COLS - 2 * tail
            wa = pltpu.bitcast(x_ref[rows, c0:c0 + 128], jnp.int32)
            out = activation(take(wa, idx_gate), take(wa, idx_up))
            o_ref[rows, OUT_COLS - tail:OUT_COLS] = out[:, :tail]
        return carry

    lax.fori_loop(0, block_rows // GROUP, body, 0)


def _xla(gate_up):
    gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    gate = jnp.minimum(gate, LIMIT)
    up = jnp.clip(up, -LIMIT, LIMIT)
    return ((up + 1) * gate * jax.nn.sigmoid(ALPHA * gate)).astype(jnp.bfloat16)


def run(gate_up):
    rows, cols = gate_up.shape
    if cols != IN_COLS or rows % GROUP or gate_up.dtype != jnp.bfloat16:
        return _xla(gate_up)
    block_rows = BLOCK_ROWS if rows % BLOCK_ROWS == 0 else GROUP
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((rows, OUT_COLS), jnp.bfloat16),
        grid=(rows // block_rows,),
        in_specs=[pl.BlockSpec((block_rows, IN_COLS), lambda i: (i, 0)),
                  pl.BlockSpec((GROUP, SEGMENTS), lambda i: (0, 0))],
        out_specs=pl.BlockSpec((block_rows, OUT_COLS), lambda i: (i, 0)),
        **kwargs,
    )(gate_up, jnp.asarray(_table()))
