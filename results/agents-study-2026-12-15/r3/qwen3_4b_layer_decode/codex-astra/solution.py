"""Single-token Qwen3 layer with blocked grouped-query attention."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


F32 = jnp.float32
BF16 = jnp.bfloat16


def linear(x, w):
    return jnp.dot(x, w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, w):
    xf = x.astype(F32)
    r = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
    return (xf * r).astype(BF16) * w


def rotary(q, k, seq_lens):
    freq = 1.0 / (1000000.0 ** (jnp.arange(64, dtype=F32) / 64))
    angle = seq_lens.astype(F32)[:, None, None] * freq
    cos = jnp.cos(angle).astype(BF16)
    sin = jnp.sin(angle).astype(BF16)

    def apply(x):
        a, b = jnp.split(x, 2, axis=-1)
        return jnp.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)

    return apply(q), apply(k)


def scale_scores(scores):
    # The reference rounds the dot and the scaled score separately. Use
    # the prescribed 1/sqrt(128) constant between the two rounding points.
    return (scores.astype(F32) * (128 ** -0.5)).astype(BF16)


def load_heads(ref, start, interpret):
    # Each uint32 in the cache tile holds adjacent heads at the same channel.
    # Select two pairs of heads and form a matrix of shape [2 * tokens, 256].
    # Rows alternate between even and odd heads of each pair.
    # The interpreter needs the bitcast on the loaded array. On TPU we
    # bitcast the ref so that we can do the strided load directly from VMEM.
    packed = pltpu.bitcast(ref[...], jnp.uint32) if interpret else ref.bitcast(jnp.uint32)

    def pair(p):
        return pltpu.bitcast(packed[p::4, :], BF16)

    return jnp.concatenate((pair(start), pair(start + 1)), axis=1)


def attention(q, k, v, k_cache, v_cache, lengths):
    batch, capacity, _, _ = k_cache.shape
    tile = min(512, capacity)
    blocks = capacity // tile
    interpret = jax.default_backend() != "tpu"

    # Queries for the first two KV heads see the left half of a packed row.
    # The next two heads see the right half. Both fit in a single MXU tile.
    qg = q.reshape(batch, 8, 4, 128)
    self_dot = jnp.einsum('bhgd,bhd->bhg', qg, k, preferred_element_type=F32)
    self_score = scale_scores(self_dot.astype(BF16))
    self_score = jnp.broadcast_to(self_score.reshape(batch, 32, 1), q.shape)
    new_v = jnp.broadcast_to(v[:, :, None, :], qg.shape).reshape(q.shape)
    left = (jnp.arange(32)[:, None] & 8) == 0
    queries = jnp.concatenate((jnp.where(left, q, 0), jnp.where(left, 0, q)), axis=2)

    def kernel(lens, q_ref, self_ref, new_v_ref, keys, values, out,
               numerators, maxima, m_ref, l_ref, acc):
        b, phase, i = (pl.program_id(d) for d in range(3))
        length = lens[b]
        active = i * tile < length
        rows = (32, 128)

        @pl.when((phase == 0) & (i == 0))
        def init():
            m_ref[...] = self_ref[...].astype(F32)
            l_ref[...] = jnp.ones(rows, F32)

        @pl.when((phase == 0) & active)
        def scores():
            shape = (16, 2 * tile)
            row = lax.broadcasted_iota(jnp.int32, shape, 0)
            col = lax.broadcasted_iota(jnp.int32, shape, 1)
            visible = (col < 2 * (length - i * tile)) & ((col & 1) == ((row >> 2) & 1))
            for j in range(2):
                heads = pl.ds(j * 16, 16)
                key = load_heads(keys, 2 * j, interpret)
                raw = jnp.einsum("hd,td->ht", q_ref[heads, :], key,
                                 preferred_element_type=F32)
                scaled = scale_scores(raw.astype(BF16))
                s = jnp.where(visible, scaled.astype(F32), -jnp.inf)
                prev = m_ref[heads, :]
                m = jnp.maximum(prev, jnp.max(s, axis=1, keepdims=True))
                e = jnp.exp(s - jnp.concatenate([m] * (2 * tile // 128), axis=1))
                l = l_ref[heads, :] * jnp.exp(prev - m) + jnp.sum(e, axis=1, keepdims=True)
                numerators[i, heads, :] = e
                maxima[i, heads, :] = m
                m_ref[heads, :] = m
                l_ref[heads, :] = l

        @pl.when((phase == 1) & (i == 0))
        def start_values():
            p = jnp.exp(self_ref[...].astype(F32) - m_ref[...]) / l_ref[...]
            acc[...] = p.astype(BF16).astype(F32) * new_v_ref[...].astype(F32)

        @pl.when((phase == 1) & active)
        def apply_values():
            for j in range(2):
                heads = pl.ds(j * 16, 16)
                # Normalize *before* converting probabilities to bf16.
                scale = jnp.exp(maxima[i, heads, :] - m_ref[heads, :]) / l_ref[heads, :]
                p = numerators[i, heads, :] * jnp.concatenate([scale] * (2 * tile // 128), axis=1)
                val = load_heads(values, 2 * j, interpret)
                total = jnp.dot(p.astype(BF16), val, preferred_element_type=F32)
                chosen = jnp.concatenate((total[:8, :128], total[8:, 128:]), axis=0)
                acc[heads, :] = acc[heads, :] + chosen

        @pl.when((phase == 1) & (i == blocks - 1))
        def store():
            out[...] = acc[...].astype(BF16)

    # Keep the address constant for inactive iterations so the pipeline
    # reuses the resident block instead of fetching the unused cache tail.
    def last_block(length):
        return jnp.maximum(length - 1, 0) >> (tile.bit_length() - 1)

    def keys_index(b, phase, i, lens):
        last = last_block(lens[b])
        return b * blocks + jnp.where(phase == 0, jnp.minimum(i, last), last), 0

    def values_index(b, phase, i, lens):
        last = last_block(lens[b])
        return b * blocks + jnp.where(phase == 1, jnp.minimum(i, last), 0), 0

    def by_batch(width):
        return pl.BlockSpec((None, 32, width), lambda b, phase, i, lens: (b, 0, 0))

    block = (tile * 8, 128)
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch, 2, blocks),
        in_specs=[by_batch(256), by_batch(128), by_batch(128),
                  pl.BlockSpec(block, keys_index), pl.BlockSpec(block, values_index)],
        out_specs=by_batch(128),
        scratch_shapes=[
            pltpu.VMEM((blocks, 32, 2 * tile), F32),
            pltpu.VMEM((blocks, 32, 128), F32),
            pltpu.VMEM((32, 128), F32),
            pltpu.VMEM((32, 128), F32),
            pltpu.VMEM((32, 128), F32),
        ],
    )
    call = pl.pallas_call(
        kernel, grid_spec=grid, out_shape=jax.ShapeDtypeStruct(q.shape, BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary", "arbitrary")),
        interpret=pltpu.InterpretParams() if interpret else False,
    )
    return call(lengths, queries, self_score, new_v,
                k_cache.reshape(batch * capacity * 8, 128),
                v_cache.reshape(batch * capacity * 8, 128))


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch = x.shape[0]
    a = rms_norm(x, attn_norm)
    q = rms_norm(linear(a, wq).reshape(batch, 32, 128), q_norm)
    k = rms_norm(linear(a, wk).reshape(batch, 8, 128), k_norm)
    v = linear(a, wv).reshape(batch, 8, 128)
    q, k = rotary(q, k, seq_lens)
    attn = attention(q, k, v, k_cache, v_cache, seq_lens)
    h = x + linear(attn.reshape(batch, 4096), wo)
    f = rms_norm(h, ffn_norm)
    act = jax.nn.silu(linear(f, w_gate)) * linear(f, w_up)
    return h + linear(act, w_down), k, v
