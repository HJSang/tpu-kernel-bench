"""Qwen3.5 partial RoPE for TPU v7x.

Prefill-sized Q goes through one Pallas kernel that only does vector math on the first 128-lane tile
(the 64 rotating channels live there) and moves the other tile untouched; K and the small shapes keep
the plain XLA path of the baseline.
"""
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 10000000.0
ROTARY_DIM = 64
HALF = ROTARY_DIM // 2
LANES = 128
F32 = jnp.float32
BF16 = jnp.bfloat16

PALLAS_MIN_TOKENS = 1024


def _cos_sin(positions):
    exponent = jnp.arange(0, ROTARY_DIM, 2, dtype=F32) / F32(ROTARY_DIM)
    inv_freq = F32(1.0) / F32(THETA) ** exponent
    angles = positions.astype(F32)[:, None, None] * inv_freq[None, None, :]
    return jnp.cos(angles).astype(BF16), jnp.sin(angles).astype(BF16)  # [T, 1, 32] bf16


def _rope_xla(x, cos, sin):
    x1, x2 = x[..., :HALF], x[..., HALF:ROTARY_DIM]
    first = (x1 * cos).astype(BF16) - (x2 * sin).astype(BF16)
    second = (x2 * cos).astype(BF16) + (x1 * sin).astype(BF16)
    return jnp.concatenate([first.astype(BF16), second.astype(BF16), x[..., ROTARY_DIM:]], axis=-1)


def _make_kernel(tb, heads):
    def kernel(x_ref, c_ref, s_ref, o_ref):
        # Channels 128..255 never rotate: move them as they are.
        o_ref[:, :, LANES:] = x_ref[:, :, LANES:]
        lane = lax.broadcasted_iota(jnp.int32, (heads, LANES), 1)
        low = lane < HALF
        for t in range(tb):
            x = x_ref[t, :, :LANES].astype(F32)  # [heads, 128]
            c = c_ref[t]  # [1, 128]: cos, cos, 1, 1 over the four 32-lane quarters
            s = s_ref[t]  # [1, 128]: -sin, sin, 0, 0
            # rotate_half without the sign: lanes 0..31 take x[32..63], lanes 32..63 take x[0..31].
            swapped = jnp.where(low, pltpu.roll(x, LANES - HALF, 1), pltpu.roll(x, HALF, 1))
            o_ref[t, :, :LANES] = (x * c + swapped * s).astype(BF16)

    return kernel


def _rope_pallas(x, cos, sin, tb):
    tokens, heads, width = x.shape
    cos = cos.astype(F32)  # bf16-rounded table values, held in f32
    sin = sin.astype(F32)
    pad = LANES - ROTARY_DIM
    c_tab = jnp.concatenate([cos, cos, jnp.ones((tokens, 1, pad), F32)], axis=-1)
    s_tab = jnp.concatenate([-sin, sin, jnp.zeros((tokens, 1, pad), F32)], axis=-1)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _make_kernel(tb, heads),
        grid=(tokens // tb,),
        in_specs=[
            pl.BlockSpec((tb, heads, width), lambda i: (i, 0, 0)),
            pl.BlockSpec((tb, 1, LANES), lambda i: (i, 0, 0)),
            pl.BlockSpec((tb, 1, LANES), lambda i: (i, 0, 0)),
        ],
        out_specs=pl.BlockSpec((tb, heads, width), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        **kwargs,
    )(x, c_tab, s_tab)


def _block_tokens(x):
    tokens, heads, width = x.shape
    if tokens < PALLAS_MIN_TOKENS or heads % 8 != 0 or width != 2 * LANES or x.dtype != BF16:
        return 0
    for tb in (256, 128):
        if tokens % tb == 0:
            return tb
    return 0


def run(q, k, positions):
    cos, sin = _cos_sin(positions)
    tb = _block_tokens(q)
    q_out = _rope_pallas(q, cos, sin, tb) if tb else _rope_xla(q, cos, sin)
    return q_out, _rope_xla(k, cos, sin)
