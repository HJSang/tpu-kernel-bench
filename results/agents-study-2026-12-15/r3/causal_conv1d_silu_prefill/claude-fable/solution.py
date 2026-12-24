"""Causal width-4 depthwise conv + SiLU (prefill) as one fused Pallas TPU pass.

One HBM read of x and one HBM write of out.  Per (16 tokens x 128 channels) packed-bf16 tile the kernel
unpacks to two f32 vregs, forms the 4-tap sum with two sublane shifts (Horner in the shift operator, the
rows crossing a tile boundary come from a small VMEM carry), rounds to bf16, applies SiLU as
relu(x) - a/(1+E), a = |x|, E = exp(a) from a cubic and four squarings (abs error < 1e-5 for every
bf16 input), and packs back to bf16.
"""
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
BF16 = jnp.bfloat16

_LANES = 128   # channels per chunk (one vreg wide)
_ROWS = 16     # tokens per chunk (one packed bf16 vreg tall, two f32 vregs)
_UNROLL = 4    # chunks per loop iteration
_TB = 256      # tokens per grid step

# p(a) ~ exp(a/16) so that E = p(a)**16 ~ exp(a); cubic fitted to minimise the error of a/(1+E).
# Max |silu error| over every finite bf16 input: 8.9e-6 absolute (float32 evaluation); the task tolerance
# is 0.02.  About 1.7% of bf16 inputs round to a neighbouring bf16 output (mostly tiny negative results).
_P0 = 0.9999817052879074
_P1 = 0.06254626301828865
_P2 = 0.0019198465993582544
_P3 = 4.918634196027397e-05


def _silu(x):
    """x * sigmoid(x) for float32 x, as relu(x) - a/(1+exp(a)), a = |x|.

    All coefficients are positive, so for large a the power overflows to +inf and a/(1+inf) = 0.
    """
    a = jnp.abs(x)
    p = _P3 * a + _P2
    p = p * a + _P1
    p = p * a + _P0
    p = p * p
    p = p * p
    p = p * p
    p = p * p
    return jnp.maximum(x, 0.0) - a / (1.0 + p)


def _xla(x, conv_state, weight):
    """Plain JAX path (any shape)."""
    tokens = x.shape[1]
    raw = jnp.concatenate([conv_state.astype(BF16), x], axis=1)
    wf = weight.astype(F32)
    acc = raw[:, 0:tokens].astype(F32) * wf[None, :, 0]
    for r in range(1, 4):
        acc += raw[:, r:r + tokens].astype(F32) * wf[None, :, r]
    out = jax.nn.silu(acc.astype(BF16).astype(F32)).astype(BF16)
    return out, raw[:, -3:].astype(F32)


def _make_kernel(tb, channels, lanes):
    n_cols = channels // lanes
    step = _ROWS * _UNROLL
    n_iter = tb // step

    def kernel(x_ref, st_ref, w_ref, o_ref, cy_ref, cv_ref):
        # Carries across 16-row chunks (kept in VMEM between loop iterations and grid steps):
        # cy_ref: roll1 of the previous 8 raw rows    (row 0 = x[t0-1])
        # cv_ref: roll2 of the previous 8 rows of v   (rows 0,1 = v[t0-2], v[t0-1]),
        #         v[t] = w1*x[t] + w0*x[t-1], so conv[t] = w3*x[t] + w2*x[t-1] + v[t-2].
        @pl.when(pl.program_id(1) == 0)
        def _():
            for c in range(n_cols):
                cs = pl.ds(c * lanes, lanes)
                s = st_ref[:, cs]                       # rows 5..7 = x[-3], x[-2], x[-1]
                s1 = pltpu.roll(s, 1, 0)
                cy_ref[:, cs] = s1
                v = w_ref[8:16, cs] * s + w_ref[0:8, cs] * s1
                cv_ref[:, cs] = pltpu.roll(v, 2, 0)

        row = lax.broadcasted_iota(jnp.int32, (8, lanes), 0)
        m1 = row < 1
        m2 = row < 2

        for c in range(n_cols):
            cs = pl.ds(c * lanes, lanes)
            w0 = w_ref[0:8, cs]
            w1 = w_ref[8:16, cs]
            w2 = w_ref[16:24, cs]
            w3 = w_ref[24:32, cs]

            def body(i, carry, cs=cs, w0=w0, w1=w1, w2=w2, w3=w3):
                p1 = cy_ref[:, cs]
                p2 = cv_ref[:, cs]
                for k in range(_UNROLL):
                    rs = pl.ds(pl.multiple_of(i * step + k * _ROWS, _ROWS), _ROWS)
                    xf = x_ref[rs, cs].astype(F32)      # (16, lanes)
                    lo = xf[0:8]
                    hi = xf[8:16]
                    lo1 = pltpu.roll(lo, 1, 0)
                    hi1 = pltpu.roll(hi, 1, 0)
                    y_lo = jnp.where(m1, p1, lo1)       # x[t-1]
                    y_hi = jnp.where(m1, lo1, hi1)
                    v_lo = w1 * lo + w0 * y_lo
                    v_hi = w1 * hi + w0 * y_hi
                    vlo2 = pltpu.roll(v_lo, 2, 0)
                    vhi2 = pltpu.roll(v_hi, 2, 0)
                    c_lo = (w3 * lo + w2 * y_lo) + jnp.where(m2, p2, vlo2)
                    c_hi = (w3 * hi + w2 * y_hi) + jnp.where(m2, vlo2, vhi2)
                    conv = jnp.concatenate([c_lo, c_hi], axis=0)
                    xb = conv.astype(BF16).astype(F32)
                    o_ref[rs, cs] = _silu(xb).astype(BF16)
                    p1 = hi1
                    p2 = vhi2
                cy_ref[:, cs] = p1
                cv_ref[:, cs] = p2
                return carry

            lax.fori_loop(0, n_iter, body, 0)

    return kernel


def _fused(x, conv_state, weight, tb, lanes, interpret):
    batch, tokens, channels = x.shape
    st8 = jnp.pad(conv_state.astype(BF16).astype(F32), ((0, 0), (5, 0), (0, 0)))
    w32 = jnp.repeat(weight.astype(F32).T, 8, axis=0)   # rows 8r..8r+7 = weight[:, r]
    kwargs = {}
    if interpret:
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        _make_kernel(tb, channels, lanes),
        grid=(batch, tokens // tb),
        in_specs=[
            pl.BlockSpec((None, tb, channels), lambda b, j: (b, j, 0)),
            pl.BlockSpec((None, 8, channels), lambda b, j: (b, 0, 0)),
            pl.BlockSpec((32, channels), lambda b, j: (0, 0)),
        ],
        out_specs=pl.BlockSpec((None, tb, channels), lambda b, j: (b, j, 0)),
        out_shape=jax.ShapeDtypeStruct(x.shape, BF16),
        scratch_shapes=[pltpu.VMEM((8, channels), F32), pltpu.VMEM((8, channels), F32)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(x, st8, w32)
    return out, x[:, tokens - 3:, :].astype(F32)


def run(x, conv_state, weight):
    batch, tokens, channels = x.shape
    ok = (
        x.dtype == BF16 and weight.dtype == BF16 and conv_state.dtype == F32
        and tokens >= _TB and tokens % _TB == 0 and _TB % (_ROWS * _UNROLL) == 0 and channels % _LANES == 0
        and weight.shape == (channels, 4) and conv_state.shape == (batch, 3, channels)
    )
    if not ok:
        return _xla(x, conv_state, weight)
    return _fused(x, conv_state, weight, _TB, _LANES, jax.default_backend() != "tpu")
