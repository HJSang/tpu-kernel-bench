"""Qwen3 decode with ragged, two-pass grouped query attention."""

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


BF16 = jnp.bfloat16
F32 = jnp.float32
TILE = 256
BUFFERS = 4
SCALE = 128 ** -0.5


def linear(x, w):
    return jnp.dot(x, w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    factor = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
    return weight * (xf * factor).astype(BF16)


def rotary_tables(positions):
    j = jnp.arange(0, 128, 2, dtype=F32)
    freq = 1.0 / (1000000.0 ** (j / 128))
    angle = positions[:, None].astype(F32) * freq[None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)[:, None, :]
    return jnp.cos(angle).astype(BF16), jnp.sin(angle).astype(BF16)


def rotate(x, cos, sin):
    rotated = jnp.concatenate([-x[..., 64:], x[..., :64]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def head_pair(buf, slot, pair):
    # Each 32-bit word holds two consecutive bf16 heads at one channel.
    # Load one such pair across the time axis, then put both on the MXU's
    # 256-wide axis. This avoids transposing either cache in HBM.
    if jax.default_backend() == "tpu":
        words = buf.at[slot].bitcast(jnp.uint32)[pair::4, :]
    else:
        # TPU interpret mode supports bitcasts on values but not on refs.
        words = pltpu.bitcast(buf[slot], jnp.uint32)[pair::4, :]
    lo = pltpu.bitcast(words << 16, F32).astype(BF16)
    hi = pltpu.bitcast(words & jnp.uint32(0xFFFF0000), F32).astype(BF16)
    return jnp.concatenate((lo, hi), axis=1)


def attention_kernel(lengths, q, self_score, self_value, keys, values, out,
                     kbuf, vbuf, ksem, vsem, scores, weights):
    b = pl.program_id(0)
    length = lengths[b]

    def block_count(n):
        return jnp.maximum(1, (n + TILE - 1) // TILE)

    count = block_count(length)

    def transfer(cache, buf, sem, batch, block):
        slot = block & (BUFFERS - 1)
        return pltpu.make_async_copy(cache.at[batch, block],
                                     buf.at[slot], sem.at[slot])

    # Start three transfers before each pass. Iteration t can then issue
    # t+3 in the free slot before it waits on t. K and V have separate
    # rings so their transfers can overlap across pass and request boundaries.
    def prime(cache, buf, sem, batch, blocks):
        for t in range(min(BUFFERS - 1, cache.shape[1])):
            @pl.when(t < blocks)
            def start():
                transfer(cache, buf, sem, batch, t).start()

    @pl.when(b == 0)
    def first():
        prime(keys, kbuf, ksem, b, count)

    def qk(t, running_max):
        @pl.when(t + BUFFERS - 1 < count)
        def next_key():
            transfer(keys, kbuf, ksem, b, t + BUFFERS - 1).start()

        @pl.when(t == count - 1)
        def start_values():
            prime(values, vbuf, vsem, b, count)

        transfer(keys, kbuf, ksem, b, t).wait()
        tiles = []
        for p in range(4):
            k = head_pair(kbuf, t & (BUFFERS - 1), p)
            tiles.append(lax.dot_general(q[p], k, (((1,), (1,)), ((), ())),
                                         preferred_element_type=F32))
        raw = jnp.concatenate(tiles, axis=0).astype(BF16)
        valid = lax.broadcasted_iota(jnp.int32, raw.shape, 1) < length - t * TILE
        masked = jnp.where(valid, raw.astype(F32), -jnp.inf)
        logits = (masked * BF16(SCALE).astype(F32)).astype(BF16)
        scores[t] = logits
        return jnp.maximum(running_max, logits.astype(F32))

    # Reduce over blocks before reducing across lanes. Include the new token
    # separately so that no cache slot is ever overwritten or appended.
    maxima = lax.fori_loop(0, count, qk, jnp.full((32, TILE), -jnp.inf, F32))
    last = self_score[...].astype(F32)
    peak = jnp.maximum(jnp.max(maxima, axis=1, keepdims=True), last)

    shift = jnp.concatenate((peak, peak), axis=1)

    def exp_sum(t, running_sum):
        weight = jnp.exp(scores[t].astype(F32) - shift)
        weights[t] = weight
        return running_sum + weight

    sums = lax.fori_loop(0, count, exp_sum, jnp.zeros((32, TILE), F32))
    own_weight = jnp.exp(last - peak)
    inv_sum = 1.0 / (jnp.sum(sums, axis=1, keepdims=True) + own_weight)
    inv = jnp.concatenate((inv_sum, inv_sum), axis=1)

    def pv(t, acc):
        @pl.when(t + BUFFERS - 1 < count)
        def next_value():
            transfer(values, vbuf, vsem, b, t + BUFFERS - 1).start()

        @pl.when((t == count - 1) & (b + 1 < keys.shape[0]))
        def start_next_request():
            prime(keys, kbuf, ksem, b + 1, block_count(lengths[b + 1]))

        prob = weights[t] * inv
        transfer(values, vbuf, vsem, b, t).wait()
        results = []
        for p in range(4):
            v = head_pair(vbuf, t & (BUFFERS - 1), p)
            group_prob = prob[p * 8 : p * 8 + 8].astype(BF16)
            update = jnp.dot(group_prob, v, preferred_element_type=F32)
            results.append(acc[p] + update)
        return tuple(results)

    init = tuple(jnp.zeros((8, 256), F32) for _ in range(4))
    pairs = lax.fori_loop(0, count, pv, init)
    # Rows 0..3 of each result attend to the first head, rows 4..7 to the second.
    low = lax.broadcasted_iota(jnp.int32, (8, 128), 0) < 4
    cached = jnp.concatenate(
        [jnp.where(low, pair[:, :128], pair[:, 128:]) for pair in pairs], axis=0)
    own_prob = (own_weight * inv_sum).astype(BF16)
    out[...] = (cached + own_prob.astype(F32) * self_value[...].astype(F32)).astype(BF16)


def attention(q, k, v, seq_lens, k_cache, v_cache):
    batch, capacity, heads, dim = k_cache.shape
    n_tiles = pl.cdiv(capacity, TILE)

    def blocks(cache):
        if capacity % TILE:
            cache = jnp.pad(cache, ((0, 0), (0, n_tiles * TILE - capacity),
                                    (0, 0), (0, 0)))
        return cache.reshape(batch, n_tiles, TILE * heads, dim)

    qg = q.reshape(batch, heads, 4, dim)
    raw = jnp.einsum("bhgd,bhd->bhg", qg, k, preferred_element_type=F32)
    own = (raw.astype(BF16) * SCALE).astype(BF16)
    own = jnp.broadcast_to(own.reshape(batch, 32, 1), q.shape)
    own_v = jnp.repeat(v, 4, axis=1)

    # One block diagonal 8x256 query tile gives two independent groups
    # of four queries when multiplied by a pair of cache heads.
    low = (jnp.arange(32)[:, None] & 4) == 0
    pair_q = jnp.concatenate((jnp.where(low, q, 0), jnp.where(low, 0, q)), axis=-1)
    pair_q = pair_q.reshape(batch, 4, 8, 256)

    tile_spec = pl.BlockSpec((None, 32, 128), lambda b, _: (b, 0, 0))
    pair_spec = pl.BlockSpec((None, 4, 8, 256), lambda b, _: (b, 0, 0, 0))
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    buf = pltpu.VMEM((BUFFERS, TILE * heads, dim), BF16)
    sem = pltpu.SemaphoreType.DMA((BUFFERS,))
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1, grid=(batch,),
        in_specs=[pair_spec, tile_spec, tile_spec, hbm, hbm],
        out_specs=tile_spec,
        scratch_shapes=[buf, buf, sem, sem, pltpu.VMEM((n_tiles, 32, TILE), BF16),
                        pltpu.VMEM((n_tiles, 32, TILE), F32)])
    options = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    return pl.pallas_call(
        attention_kernel, grid_spec=grid, out_shape=jax.ShapeDtypeStruct(q.shape, BF16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        **options)(seq_lens, pair_q, own, own_v, blocks(k_cache), blocks(v_cache))


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch = x.shape[0]
    a = rms_norm(x, attn_norm)
    q = linear(a, wq).reshape(batch, 32, 128)
    k = linear(a, wk).reshape(batch, 8, 128)
    v = linear(a, wv).reshape(batch, 8, 128)
    cos, sin = rotary_tables(seq_lens)
    q = rotate(rms_norm(q, q_norm), cos, sin)
    k = rotate(rms_norm(k, k_norm), cos, sin)
    attn = attention(q, k, v, seq_lens, k_cache, v_cache)
    h = x + linear(attn.reshape(batch, -1), wo)
    f = rms_norm(h, ffn_norm)
    hidden = h + linear(jax.nn.silu(linear(f, w_gate)) * linear(f, w_up), w_down)
    return hidden, k, v
