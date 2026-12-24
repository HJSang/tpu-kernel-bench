"""DeepSeek V3 dense decode with request-local unabsorbed MLA."""
import math

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


F32 = jnp.float32
BF16 = jnp.bfloat16
SCALE = (1.0 + 0.1 * math.log(40.0)) ** 2 / math.sqrt(192)
GROUP = 8
D = 128
TILE = 512


def mm(a, w):
    return jnp.dot(a, w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
    return weight * y.astype(BF16)


def rope(x, positions):
    j = jnp.arange(32, dtype=F32)
    ramp = jnp.clip((j - 10) / 13, 0.0, 1.0)
    freqs = 10000.0 ** (2 * j / 64)
    inv = (1.0 - ramp) / freqs + ramp / (40.0 * freqs)
    angle = positions.astype(F32)[:, None] * inv[None, :]
    cos, sin = jnp.cos(angle).astype(BF16), jnp.sin(angle).astype(BF16)
    if x.ndim == 3:
        cos, sin = cos[:, None, :], sin[:, None, :]
    first, second = x[..., 0::2], x[..., 1::2]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


def attention_kernel(lengths, c, w, q, pos, partial, scores):
    # Position zero in this local layout is the new token.
    last = lengths[pl.program_id(0)]
    tiles = last // TILE + 1
    scores[...] = jnp.full(scores.shape, -jnp.inf, F32)

    def project(which, span):
        # Transpose the usual projection so time runs along the vector lanes.
        y = lax.dot_general(w[which, :, :], c[span, :],
                            (((1,), (1,)), ((), ())), preferred_element_type=F32)
        return y.astype(BF16).astype(F32)

    def key_step(i, _):
        span = pl.ds(i * TILE, TILE)
        k = project(0, span)
        dots = k * jnp.tile(q[...], (1, TILE // D))
        rows = [jnp.sum(dots[h * D:(h + 1) * D], axis=0, keepdims=True)
                for h in range(GROUP)]
        raw = jnp.concatenate(rows, axis=0) + pos[:, span]
        scaled = (raw.astype(BF16).astype(F32) * SCALE).astype(BF16).astype(F32)
        columns = lax.broadcasted_iota(jnp.int32, (GROUP, TILE), 1)
        scores[:, span] = jnp.where(columns + i * TILE <= last, scaled, -jnp.inf)

    lax.fori_loop(0, tiles, key_step, None)
    # Normalize across the complete request before rounding the probabilities.
    s = scores[...]
    e = jnp.exp(s - jnp.max(s, axis=1, keepdims=True))
    p = e / jnp.sum(e, axis=1, keepdims=True)
    scores[...] = p.astype(BF16).astype(F32)
    partial[...] = jnp.zeros(partial.shape, F32)

    def value_step(i, _):
        span = pl.ds(i * TILE, TILE)
        v = project(1, span)
        probs = scores[:, span]
        # Accumulate along time in 128 independent lanes, then finish the
        # horizontal sum once per output channel outside the kernel.
        for h in range(GROUP):
            channels = slice(h * D, (h + 1) * D)
            weighted = v[channels, :] * probs[h:h + 1, :]
            acc = partial[channels, :]
            for j in range(0, TILE, D):
                acc = acc + weighted[:, j:j + D]
            partial[channels, :] = acc

    lax.fori_loop(0, tiles, value_step, None)


def attention(seq_lens, c_cache, pe_cache, c_new, pe_new, q, q_pe, w_kvb):
    batch, capacity, latent = c_cache.shape
    heads = q.shape[1]
    total = (capacity // TILE + 1) * TILE
    pad = total - capacity - 1
    c = jnp.concatenate([c_new[:, None, :], c_cache], axis=1)
    c = jnp.pad(c, ((0, 0), (0, pad), (0, 0)))
    pe = jnp.concatenate([pe_new[:, None, :], pe_cache], axis=1)
    pos = jnp.einsum('bhd,btd->bht', q_pe, pe, preferred_element_type=F32)
    pos = jnp.pad(pos, ((0, 0), (0, 0), (0, pad)))
    # Each head owns consecutive K then V columns of the original matrix.
    w = w_kvb.reshape(latent, heads, 2, D).transpose(2, 1, 3, 0)
    w = w.reshape(2, heads * D, latent)
    q = jnp.broadcast_to(q.reshape(batch, heads * D, 1), (batch, heads * D, D))
    width = GROUP * D
    spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch, heads // GROUP),
        in_specs=[
            pl.BlockSpec((None, total, latent), lambda b, g, l: (b, 0, 0)),
            pl.BlockSpec((2, width, latent), lambda b, g, l: (0, g, 0)),
            pl.BlockSpec((None, width, D), lambda b, g, l: (b, g, 0)),
            pl.BlockSpec((None, GROUP, total), lambda b, g, l: (b, g, 0)),
        ],
        out_specs=pl.BlockSpec((None, width, D), lambda b, g, l: (b, g, 0)),
        scratch_shapes=[pltpu.VMEM((GROUP, total), F32)],
    )
    partial = pl.pallas_call(
        attention_kernel,
        out_shape=jax.ShapeDtypeStruct((batch, heads * D, D), F32),
        grid_spec=spec,
        compiler_params=pltpu.CompilerParams(dimension_semantics=('parallel', 'parallel')),
        interpret=pltpu.InterpretParams() if jax.default_backend() != 'tpu' else False,
    )(seq_lens, c, w, q.astype(F32), pos)
    return jnp.sum(partial, axis=-1).astype(BF16)


def run(x, seq_lens, c_kv_cache, k_pe_cache, input_norm, post_attention_norm,
        w_qa, q_norm, w_qb, w_kva, kv_norm, w_kvb, wo, w_gate, w_up, w_down):
    a = rms(x, input_norm)
    q = mm(rms(mm(a, w_qa), q_norm), w_qb).reshape(x.shape[0], -1, 192)
    q_pe = rope(q[..., 128:], seq_lens)
    compressed = mm(a, w_kva)
    new_c = rms(compressed[:, :512], kv_norm)
    new_pe = rope(compressed[:, 512:], seq_lens)
    attn = attention(seq_lens, c_kv_cache, k_pe_cache, new_c, new_pe,
                     q[..., :128], q_pe, w_kvb)
    residual = x + mm(attn, wo)
    z = rms(residual, post_attention_norm)
    gate, up = mm(z, w_gate), mm(z, w_up)
    return residual + mm(jax.nn.silu(gate) * up, w_down), new_c, new_pe
