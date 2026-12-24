"""Llama decode with blockwise, token-major grouped-query attention.

Keep the cache in token order. QK selects matching heads after a dense
product, and PV selects them by expanding the probabilities with zeros.
Only the 32 scores per token needed for the global softmax leave the kernel.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BLOCK = 512
EPS = 1e-5
THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def inv_freq(dim):
    j = jnp.arange(0, dim, 2, dtype=F32)
    inv = 1.0 / (THETA ** (j / dim))
    wavelen = 2.0 * jnp.pi / inv
    scaled = jnp.where(wavelen > 8192.0, inv / 8.0, inv)
    smooth = (8192.0 / wavelen - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled / 8.0 + smooth * scaled
    return jnp.where((wavelen >= 2048.0) & (wavelen <= 8192.0), smoothed, scaled)


def rope(x, positions):
    """x [B,T,H,D], positions [B,T]."""
    angle = positions.astype(F32)[..., None] * inv_freq(x.shape[-1])[None, None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _cache_block(b, i, lengths):
    # Keep pointing at the last live block when there is no more KV to read.
    last = jnp.maximum(lengths[b] - 1, 0) >> (BLOCK.bit_length() - 1)
    return b, jnp.minimum(i, last), 0


def _lanes():
    shape = (32, 128)
    h = jax.lax.broadcasted_iota(jnp.int32, shape, 0) >> 2
    lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
    return (lane - h) & 127


def _pair(cache, start):
    # Two sets of 64 tokens, side by side for 256-wide MXU tiles.
    lo = cache[pl.ds(start * 8, 512), :]
    hi = cache[pl.ds(start * 8 + 512, 512), :]
    return jnp.concatenate((lo, hi), axis=1)


def _scores(lengths, q, keys, scores):
    # Read KV as contiguous (token * 8 + kv_head, 128) rows. Each
    # 128-column slice of QK contains 16 tokens with 8 heads each.
    remaining = lengths[pl.program_id(0)] - pl.program_id(1) * BLOCK

    @pl.when(remaining > 0)
    def compute():
        lane = _lanes()
        chunk = lane & 7
        pos = (chunk << 4) + (lane >> 3)
        # A block-diagonal query selects one of the two 128-wide halves.
        x = q[...]
        z = jnp.zeros_like(x)
        query = jnp.concatenate(
            (jnp.concatenate((x, z), axis=1), jnp.concatenate((z, x), axis=1)),
            axis=0,
        )
        # Rotate each slice to put its useful lanes in disjoint positions.
        # For query head r, score for token 16*s+t lands in column
        # (8*t + r//4 + s) mod 128. Only the packed scores go to HBM.
        for start in range(0, BLOCK, 128):
            k = _pair(keys, start)
            dots = jnp.einsum("qd,td->qt", query, k, preferred_element_type=F32)
            slices = jnp.concatenate((dots[:32, :], dots[32:, :]), axis=1)
            packed = slices[:, :128]
            for s in range(1, 8):
                part = slices[:, s * 128:(s + 1) * 128]
                packed = jnp.where(chunk == s, pltpu.roll(part, s, 1), packed)
            raw = jnp.where(pos < remaining - start, packed, -jnp.inf)
            scores[:, pl.ds(start, 128)] = raw.astype(BF16) * (128 ** -0.5)

    @pl.when(remaining <= 0)
    def empty():
        scores[...] = jnp.full(scores.shape, -jnp.inf, BF16)


def _values(lengths, probs, values, acc):
    b, i = pl.program_id(0), pl.program_id(1)

    @pl.when(i == 0)
    def init():
        acc[...] = jnp.zeros(acc.shape, F32)

    @pl.when(i * BLOCK < lengths[b])
    def compute():
        keep = (_lanes() & 7) == 0
        total = jnp.zeros((64, 256), F32)
        for start in range(0, BLOCK, 128):
            # Undo the rotations. Every query uses just its own KV head.
            packed = probs[:, pl.ds(start, 128)].astype(F32)
            parts = [jnp.where(keep, packed, 0.0)]
            for s in range(1, 8):
                parts.append(jnp.where(keep, pltpu.roll(packed, 128 - s, 1), 0.0))
            lo = jnp.concatenate(parts[:4], axis=1)
            hi = jnp.concatenate(parts[4:], axis=1)
            weights = jnp.concatenate((lo, hi), axis=0).astype(BF16)
            total += jnp.dot(weights, _pair(values, start), preferred_element_type=F32)
        # Only the two diagonal quadrants match probabilities with values
        # from the same set of tokens.
        acc[...] += total[:32, :128] + total[32:, 128:]


def _attention(q, k, v, lengths, k_cache, v_cache):
    batch, capacity, heads, dim = k_cache.shape
    grid = (batch, capacity // BLOCK)
    cache = pl.BlockSpec((None, BLOCK * heads, dim), _cache_block)
    rows = pl.BlockSpec((None, 32, dim), lambda b, i, _: (b, 0, 0))
    cols = pl.BlockSpec((None, 32, BLOCK), lambda b, i, _: (b, 0, i))
    params = pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary"))
    opts = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    cached_scores = pl.pallas_call(
        _scores, out_shape=jax.ShapeDtypeStruct((batch, 32, capacity), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=grid, in_specs=[rows, cache], out_specs=cols),
        compiler_params=params, **opts
    )(lengths, q, k_cache.reshape(batch, capacity * heads, dim))

    # Keep the new token separate to avoid appending to the two large caches.
    self_dot = jnp.einsum("bhgd,bhd->bhg", q.reshape(batch, heads, 4, dim), k,
                          preferred_element_type=F32).reshape(batch, 32, 1)
    # Preserve the same two bf16 boundaries for the new token as the
    # scores and probabilities crossing the two Pallas call boundaries.
    scores = cached_scores.astype(F32)
    extra = jax.lax.optimization_barrier(self_dot.astype(BF16) * dim ** -0.5).astype(F32)
    peak = jnp.maximum(jnp.max(scores, axis=-1, keepdims=True), extra)
    exp_cache = jnp.exp(scores - peak)
    exp_new = jnp.exp(extra - peak)
    den = jnp.sum(exp_cache, axis=-1, keepdims=True) + exp_new
    p = (exp_cache / den).astype(BF16)
    p_new = jax.lax.optimization_barrier((exp_new / den).astype(BF16))
    weighted = pl.pallas_call(
        _values, out_shape=jax.ShapeDtypeStruct(q.shape, F32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=grid, in_specs=[cols, cache], out_specs=rows),
        compiler_params=params, **opts
    )(lengths, p, v_cache.reshape(batch, capacity * heads, dim))
    new_term = p_new.reshape(batch, heads, 4, 1).astype(F32) * v[:, :, None, :].astype(F32)
    return (weighted.reshape(batch, heads, 4, dim) + new_term).astype(BF16)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    group = q_heads // kv_heads
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, 1, q_heads, dim), positions)[:, 0]
    k = rope(mm(a, wk).reshape(batch, 1, kv_heads, dim), positions)[:, 0]
    v = mm(a, wv).reshape(batch, kv_heads, dim)

    if batch > 1 and capacity % BLOCK == 0:
        attn = _attention(q, k, v, seq_lens, k_cache, v_cache)
    else:
        keys = jnp.concatenate([k_cache, k[:, None]], axis=1)
        values = jnp.concatenate([v_cache, v[:, None]], axis=1)
        qg = q.reshape(batch, kv_heads, group, dim)
        scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32)
        scores = (scores.astype(BF16) * dim ** -0.5).astype(BF16)
        visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
        mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
        p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
        attn = jnp.einsum("bkgc,bckd->bkgd", p, values, preferred_element_type=F32).astype(BF16)

    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
