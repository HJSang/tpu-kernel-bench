"""DeepSeek dense decode with tiled, unabsorbed latent-cache attention."""

import math

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BF16 = jnp.bfloat16
F32 = jnp.float32
SCALE = (1.0 + 0.1 * math.log(40.0)) ** 2 / math.sqrt(192)
GROUP = 8
WIDTH = 128


def _linear(x, w):
    return jnp.dot(x, w, preferred_element_type=F32).astype(BF16)


def _rms(x, weight):
    x = x.astype(F32)
    inv = lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    return (x * inv).astype(BF16) * weight


def _rotary(x, pos):
    j = jnp.arange(32, dtype=F32)
    ramp = jnp.clip((j - 10) / 13, 0.0, 1.0)
    freqs = 10000.0 ** (j / 32)
    inv = (1 - ramp) / freqs + ramp / (40 * freqs)
    phase = pos.astype(F32)[:, None, None] * inv
    c, s = jnp.cos(phase).astype(BF16), jnp.sin(phase).astype(BF16)
    a, b = x[..., ::2], x[..., 1::2]
    return jnp.concatenate((a * c - b * s, b * c + a * s), axis=-1)


def _dot_t(a, b):
    return lax.dot_general(a, b, (((1,), (1,)), ((), ())),
                           preferred_element_type=F32)


def _attention_kernel(lengths, cache, weights, queries, positional, out,
                      scratch, *, tile):
    # The newly projected row is first, so even an empty request uses one tile.
    blocks = lengths[pl.program_id(0)] // tile + 1
    scratch[...] = jnp.full(scratch.shape, -jnp.inf, F32)

    def keys(i, _):
        rows = pl.ds(i * tile, tile)
        # Transposed projection has contiguous tokens on the QK reduction's
        # output axis. Each row of queries selects just its own 128 channels.
        k = _dot_t(weights[0], cache[rows, :]).astype(BF16)
        dot = lax.dot(queries[...], k, preferred_element_type=F32)
        raw = (dot + positional[:, rows]).astype(BF16)
        scratch[:, rows] = (raw.astype(F32) * SCALE).astype(BF16).astype(F32)

    lax.fori_loop(0, blocks, keys, None)
    logits = scratch[...]
    e = jnp.exp(logits - jnp.max(logits, axis=1, keepdims=True))
    scratch[...] = e / jnp.sum(e, axis=1, keepdims=True)

    def values(i, acc):
        rows = pl.ds(i * tile, tile)
        v = _dot_t(weights[1], cache[rows, :]).astype(BF16)
        p = scratch[:, rows].astype(BF16)
        return acc + _dot_t(p, v)

    # Keeping the cross-head products until after the loop lets PV use one
    # dense MXU operation per tile. Only the diagonal is consumed downstream.
    acc = lax.fori_loop(0, blocks, values, jnp.zeros(out.shape, F32))
    out[...] = acc.astype(BF16)


def _attention(q, lengths, cache, pe_cache, new_c, new_pe, w_kvb):
    batch, capacity, latent = cache.shape
    heads = q.shape[1]
    groups = heads // GROUP
    channels = GROUP * WIDTH
    tile = 512 if capacity >= 512 else 128
    padded = (capacity // tile + 1) * tile

    # Prepend the current token so the visible rows form a prefix. The shared
    # positional part is small enough to contract against all heads at once.
    c = jnp.concatenate((new_c[:, None, :], cache), axis=1)
    c = jnp.pad(c, ((0, 0), (0, padded - capacity - 1), (0, 0)))
    pe = jnp.concatenate((new_pe[:, None, :], pe_cache), axis=1)
    pos = jnp.einsum("bhd,btd->bht", q[..., WIDTH:], pe,
                     preferred_element_type=F32)
    valid = jnp.arange(capacity + 1) <= lengths[:, None, None]
    pos = jnp.where(valid, pos, -jnp.inf)
    pos = jnp.pad(pos, ((0, 0), (0, 0), (0, padded - capacity - 1)),
                  constant_values=-jnp.inf)
    pos = pos.reshape(batch, groups, GROUP, padded)

    # Pack the per-head projection matrices in K and V banks. The query
    # operand is block diagonal within a group, with one row per head.
    w = w_kvb.reshape(latent, groups, GROUP, 2, WIDTH)
    w = w.transpose(1, 3, 2, 4, 0).reshape(groups, 2, channels, latent)
    qn = q[..., :WIDTH].reshape(batch, groups, GROUP, 1, WIDTH)
    diag = jnp.eye(GROUP, dtype=jnp.bool_)[..., None]
    packed = jnp.where(diag, qn, 0).reshape(batch, groups, GROUP, channels)

    def group_index(b, g, lengths):
        return b, g, 0, 0

    group_spec = pl.BlockSpec((None, None, GROUP, channels), group_index)
    spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch, groups),
        in_specs=[
            pl.BlockSpec((None, padded, latent), lambda b, g, l: (b, 0, 0)),
            pl.BlockSpec((None, 2, channels, latent), lambda b, g, l: (g, 0, 0, 0)),
            group_spec,
            pl.BlockSpec((None, None, GROUP, padded), group_index),
        ],
        out_specs=group_spec,
        scratch_shapes=[pltpu.VMEM((GROUP, padded), F32)],
    )
    options = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    result = pl.pallas_call(
        lambda *args: _attention_kernel(*args, tile=tile),
        out_shape=jax.ShapeDtypeStruct(packed.shape, BF16),
        grid_spec=spec,
        name="grouped_mla_decode",
        **options,
    )(lengths, c, w, packed, pos)
    result = result.reshape(batch, groups, GROUP, GROUP, WIDTH)
    idx = jnp.arange(GROUP)
    return result[:, :, idx, idx, :].reshape(batch, heads * WIDTH)


def run(x, seq_lens, c_kv_cache, k_pe_cache, input_norm, post_attention_norm,
        w_qa, q_norm, w_qb, w_kva, kv_norm, w_kvb, wo, w_gate, w_up, w_down):
    a = _rms(x, input_norm)
    q = _linear(_rms(_linear(a, w_qa), q_norm), w_qb).reshape(x.shape[0], -1, 192)
    kv = _linear(a, w_kva)
    new_c = _rms(kv[:, :512], kv_norm)
    rotary = _rotary(jnp.concatenate((q[..., 128:], kv[:, None, 512:]), axis=1),
                     seq_lens)
    new_pe = rotary[:, -1, :]
    q = jnp.concatenate((q[..., :128], rotary[:, :-1, :]), axis=-1)
    attn = _attention(q, seq_lens, c_kv_cache, k_pe_cache, new_c, new_pe, w_kvb)
    residual = x + _linear(attn, wo)
    z = _rms(residual, post_attention_norm)
    mid = jax.nn.silu(_linear(z, w_gate)) * _linear(z, w_up)
    return residual + _linear(mid, w_down), new_c, new_pe
