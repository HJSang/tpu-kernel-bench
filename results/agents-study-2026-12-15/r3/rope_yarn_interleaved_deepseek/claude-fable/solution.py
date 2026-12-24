"""DeepSeek-V3 interleaved YaRN RoPE for TPU v7x.

Large token counts: one fused Pallas kernel. q_pe is viewed as [tokens, 64, 128] (two heads per 128-lane
row), each packed bf16 vreg is bitcast to int32 words (two bf16 rows per word), de-interleaved with two
in-register lane gathers, and rotated with native bf16 multiply/add against per-token cos/sin rows.
Small token counts (decode): the plain XLA path.
"""
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 10000.0
FACTOR = 40.0
ORIGINAL_CONTEXT = 4096.0

_HEADS = 128
_DIM = 64
_ROWS = _HEADS * _DIM // 128  # 128-lane rows per token
_MIN_TOKENS = 1024  # below this the XLA path is kept


def _correction(rotations):
    return 64.0 * jnp.log(ORIGINAL_CONTEXT / (rotations * 2.0 * jnp.pi)) / (2.0 * jnp.log(THETA))


def _rotate(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return jnp.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def _cos_sin(positions, dim):
    j = jnp.arange(dim // 2, dtype=jnp.float32)
    pos_freqs = THETA ** (2.0 * j / dim)
    low = jnp.maximum(jnp.floor(_correction(32.0)), 0.0)
    high = jnp.minimum(jnp.ceil(_correction(1.0)), dim - 1.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    inv = (1.0 / (FACTOR * pos_freqs)) * ramp + (1.0 / pos_freqs) * (1.0 - ramp)
    angle = positions.astype(jnp.float32)[:, None] * inv[None, :]
    return jnp.cos(angle).astype(jnp.bfloat16), jnp.sin(angle).astype(jnp.bfloat16)


def _xla_run(q_pe, k_pe, positions):
    cos, sin = _cos_sin(positions, q_pe.shape[-1])
    return _rotate(q_pe, cos[:, None, :], sin[:, None, :]), _rotate(k_pe, cos, sin)


def _pair_words(v):
    """bf16 [n, 128] -> int32 [n, 1, 128]; each word holds the bf16 pattern twice (both packed rows)."""
    bits = lax.bitcast_convert_type(v.astype(jnp.float32), jnp.uint32)  # low 16 bits are zero
    words = bits | (bits >> 16)
    return lax.bitcast_convert_type(words, jnp.int32)[:, None, :]


_GATHER_DNUMS = lax.GatherDimensionNumbers(
    offset_dims=(), collapsed_slice_dims=(1,), start_index_map=(1,),
    operand_batching_dims=(0,), start_indices_batching_dims=(0,))


def _lane_gather(x, idx):
    return lax.gather(x, idx[..., None], _GATHER_DNUMS, slice_sizes=(1, 1),
                      mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS)


def _rope_kernel(x_ref, c_ref, s_ref, o_ref):
    tokens = x_ref.shape[0]
    # Source lane of every output lane, per 64-lane head: [0,2,..,62, 1,3,..,63].
    lane = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    j = lane & 63
    idx_same = (lane & 64) | ((j << 1) & 63) | (j >> 5)  # -> [a | b]
    idx_swap = idx_same ^ 1                               # -> [b | a]

    def body(t, carry):
        c = pltpu.bitcast(jnp.broadcast_to(c_ref[t], (8, 128)), jnp.bfloat16)  # (16,128): [cos | cos] x2
        s = pltpu.bitcast(jnp.broadcast_to(s_ref[t], (8, 128)), jnp.bfloat16)  # (16,128): [-sin | sin] x2
        for k in range(_ROWS // 16):
            rows = pl.ds(16 * k, 16)
            xi = pltpu.bitcast(x_ref[t, rows, :], jnp.int32)  # (8,128): two bf16 rows per word
            g1 = pltpu.bitcast(_lane_gather(xi, idx_same), jnp.bfloat16)
            g2 = pltpu.bitcast(_lane_gather(xi, idx_swap), jnp.bfloat16)
            o_ref[t, rows, :] = g1 * c + g2 * s
        return carry

    lax.fori_loop(0, tokens, body, 0)


def _block_tokens(tokens):
    for t in (256, 128, 64, 32, 16, 8):
        if tokens % t == 0:
            return t
    return 0


def _pallas_run(q_pe, k_pe, positions, block):
    tokens = q_pe.shape[0]
    cos, sin = _cos_sin(positions, _DIM)
    k_out = _rotate(k_pe, cos, sin)
    c_words = _pair_words(jnp.concatenate([cos, cos, cos, cos], axis=-1))
    s_words = _pair_words(jnp.concatenate([-sin, sin, -sin, sin], axis=-1))
    x = q_pe.reshape(tokens, _ROWS, 128)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        _rope_kernel,
        grid=(tokens // block,),
        in_specs=[
            pl.BlockSpec((block, _ROWS, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((block, 1, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((block, 1, 128), lambda i: (i, 0, 0)),
        ],
        out_specs=pl.BlockSpec((block, _ROWS, 128), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((tokens, _ROWS, 128), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        **kwargs,
    )(x, c_words, s_words)
    return out.reshape(tokens, _HEADS, _DIM), k_out


def run(q_pe, k_pe, positions):
    tokens = q_pe.shape[0]
    block = _block_tokens(tokens)
    if (tokens >= _MIN_TOKENS and block and q_pe.shape[1:] == (_HEADS, _DIM)
            and q_pe.dtype == jnp.bfloat16):
        return _pallas_run(q_pe, k_pe, positions, block)
    return _xla_run(q_pe, k_pe, positions)
