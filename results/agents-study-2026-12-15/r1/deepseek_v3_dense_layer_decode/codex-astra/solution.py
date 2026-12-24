"""DeepSeek-V3 decode with tiled, unabsorbed MLA on one TPU core."""

import math

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


BF16 = jnp.bfloat16
F32 = jnp.float32
SCALE = (1 + 0.1 * math.log(40)) ** 2 / math.sqrt(192)
HEAD_GROUP = 8
TILE = 256


def linear(x, w):
    return jnp.dot(x, w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    f = x.astype(F32)
    inv = lax.rsqrt(jnp.mean(f * f, axis=-1, keepdims=True) + 1e-6)
    return (f * inv).astype(BF16) * weight


def rope(x, positions):
    j = jnp.arange(32, dtype=F32)
    ramp = jnp.clip((j - 10) / 13, 0.0, 1.0)
    freq = 10000.0 ** (j / 32)
    inv = (1 - ramp) / freq + ramp / (40 * freq)
    angle = positions.astype(F32)[:, None] * inv[None, :]
    cos = jnp.cos(angle).astype(BF16)
    sin = jnp.sin(angle).astype(BF16)
    if x.ndim == 3:
        cos, sin = cos[:, None], sin[:, None]
    a, b = x[..., ::2], x[..., 1::2]
    return jnp.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)


def attention_kernel(lengths, latent, weights, query, positional, out, scores):
    # The current token is at row 0. The last valid row is lengths[b].
    last = lengths[pl.program_id(0)]
    count = lax.div(last, TILE) + 1
    scores[...] = jnp.zeros(scores.shape, F32)

    def compute_scores(i, carry):
        rows = pl.ds(i * TILE, TILE)
        keys = linear(latent[rows, :], weights[0, :, :])
        logits = lax.dot_general(query[...], keys, (((1,), (1,)), ((), ())),
                                 preferred_element_type=F32)
        logits = (logits + positional[:, rows]).astype(BF16)
        scores[:, rows] = (logits.astype(F32) * SCALE).astype(BF16).astype(F32)
        return carry

    lax.fori_loop(0, count, compute_scores, ())

    valid = lax.broadcasted_iota(jnp.int32, scores.shape, 1) <= last
    masked = jnp.where(valid, scores[...], -jnp.inf)
    numerator = jnp.exp(masked - jnp.max(masked, axis=1, keepdims=True))
    scores[...] = numerator / jnp.sum(numerator, axis=1, keepdims=True)

    def accumulate_values(i, acc):
        rows = pl.ds(i * TILE, TILE)
        values = linear(latent[rows, :], weights[1, :, :])
        probabilities = scores[:, rows].astype(BF16)
        return acc + jnp.dot(probabilities, values, preferred_element_type=F32)

    result = lax.fori_loop(0, count, accumulate_values, jnp.zeros(out.shape, F32))
    out[...] = result.astype(BF16)


def attention(q, lengths, c_cache, pe_cache, new_c, new_pe, w_kvb):
    batch, heads, _ = q.shape
    group = HEAD_GROUP
    groups = heads // group
    width = group * 128
    size = (c_cache.shape[1] // TILE + 1) * TILE

    def prepend(cache, current):
        pad = jnp.zeros((batch, size - 1 - cache.shape[1], cache.shape[2]), BF16)
        return jnp.concatenate((current[:, None], cache, pad), axis=1)

    latent = prepend(c_cache, new_c)
    pe = prepend(pe_cache, new_pe)
    positional = lax.dot_general(rope(q[..., 128:], lengths), pe,
                                 (((2,), (2,)), ((0,), (0,))),
                                 preferred_element_type=F32)

    # Each group has one wide matrix of key weights and one of value weights.
    # A block-diagonal query selects only the matching head's keys in QK.
    weights = w_kvb.reshape(512, groups, group, 2, 128)
    weights = weights.transpose(1, 3, 0, 2, 4).reshape(groups, 2, 512, width)
    query = q[..., :128].reshape(batch, groups, group, 1, 128)
    diagonal = jnp.eye(group, dtype=bool)[:, :, None]
    query = jnp.where(diagonal, query, 0).reshape(batch, groups, group, width)

    sq = pl.squeezed
    by_group = pl.BlockSpec((sq, sq, group, width), lambda b, g, lens: (b, g, 0, 0))
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch, groups),
        in_specs=[
            pl.BlockSpec((sq, size, 512), lambda b, g, lens: (b, 0, 0)),
            pl.BlockSpec((sq, 2, 512, width), lambda b, g, lens: (g, 0, 0, 0)),
            by_group,
            pl.BlockSpec((sq, group, size), lambda b, g, lens: (b, g, 0)),
        ],
        out_specs=by_group,
        scratch_shapes=[pltpu.VMEM((group, size), F32)],
    )
    options = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    result = pl.pallas_call(
        attention_kernel,
        grid_spec=grid,
        out_shape=jax.ShapeDtypeStruct(query.shape, BF16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        **options,
    )(lengths, latent, weights, query, positional)
    # The PV product computes all head pairs in a group. Take its diagonal.
    result = result.reshape(batch, groups, group, group, 128)
    matched = jnp.stack([result[:, :, i, i] for i in range(group)], axis=2)
    return matched.reshape(batch, heads * 128)


def run(x, seq_lens, c_kv_cache, k_pe_cache, input_norm, post_attention_norm,
        w_qa, q_norm, w_qb, w_kva, kv_norm, w_kvb, wo, w_gate, w_up, w_down):
    a = rms(x, input_norm)
    qa = rms(linear(a, w_qa), q_norm)
    q = linear(qa, w_qb).reshape(x.shape[0], 128, 192)
    kv = linear(a, w_kva)
    new_c = rms(kv[:, :512], kv_norm)
    new_pe = rope(kv[:, 512:], seq_lens)

    attn = attention(q, seq_lens, c_kv_cache, k_pe_cache, new_c, new_pe, w_kvb)
    residual = x + linear(attn, wo)
    z = rms(residual, post_attention_norm)
    gated = jax.nn.silu(linear(z, w_gate)) * linear(z, w_up)
    return residual + linear(gated, w_down), new_c, new_pe
