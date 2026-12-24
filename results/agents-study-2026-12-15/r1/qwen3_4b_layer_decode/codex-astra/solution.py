"""Single-token Qwen3 layer with length-aware streaming of the interleaved KV cache."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np


F32 = jnp.float32
BF16 = jnp.bfloat16
BLOCK = 512


def _linear(x, w):
    return jnp.dot(x, w, preferred_element_type=F32).astype(BF16)


def _rms(x, w):
    x = x.astype(F32)
    inv = lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    return (x * inv).astype(BF16) * w


def _rope(x, cos, sin):
    left, right = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((left * cos - right * sin,
                            right * cos + left * sin), axis=-1)


def _head_pair(cache, pair):
    # Each uint32 in VMEM holds the same channel of two neighboring heads.
    # Read a whole pair in one strided load, then form a 256-wide MXU operand.
    if jax.default_backend() == "tpu":
        packed = cache.reshape(BLOCK * 8, 128).bitcast(jnp.uint32)
    else:
        # The TPU interpreter only supports these transforms on values.
        packed = pltpu.bitcast(cache[...].reshape(BLOCK * 8, 128), jnp.uint32)
    bits = packed[pair::4, :]
    lo = pltpu.bitcast(bits << 16, F32).astype(BF16)
    hi = pltpu.bitcast(bits & jnp.uint32(0xffff0000), F32).astype(BF16)
    return jnp.concatenate((lo, hi), axis=1)


def _scores_kernel(lengths, query, keys, scores):
    start = pl.program_id(1) * BLOCK
    remaining = lengths[pl.program_id(0)] - start

    def score():
        col = lax.broadcasted_iota(jnp.int32, (8, BLOCK), 1)
        for i in range(4):
            keys_i = _head_pair(keys, i)
            raw = lax.dot_general(query[i, :, :], keys_i,
                                  (((1,), (1,)), ((), ())),
                                  preferred_element_type=F32)
            scores[i, :, :] = jnp.where(col < remaining, raw, -jnp.inf).astype(BF16)

    def empty():
        scores[...] = jnp.full(scores.shape, -jnp.inf, BF16)

    lax.cond(remaining > 0, score, empty)


def _values_kernel(lengths, probs, values, acc):
    block = pl.program_id(1)

    @pl.when(block == 0)
    def init():
        acc[...] = jnp.zeros(acc.shape, F32)

    @pl.when(block * BLOCK < lengths[pl.program_id(0)])
    def accumulate():
        for i in range(4):
            v = _head_pair(values, i)
            acc[i, :, :] += jnp.dot(probs[i, :, :], v, preferred_element_type=F32)


def _stream(lengths, operand, cache, *, scores):
    batch, capacity, _, _ = cache.shape

    def cache_index(b, t, n):
        # Reusing the same input window across the masked tail suppresses DMA.
        last = lax.div(jnp.maximum(n[b] - 1, 0), BLOCK)
        return b, jnp.minimum(t, last), 0, 0

    # Per buffer: 1 MiB for KV, 32 KiB for scores/probs, <=32 KiB for
    # queries/accumulators. Double buffering uses at most 2.125 MiB.
    cache_spec = pl.BlockSpec((1, BLOCK, 8, 128), cache_index)
    heads_spec = pl.BlockSpec((None, 4, 8, 256), lambda b, t, n: (b, 0, 0, 0))
    token_spec = pl.BlockSpec((None, 4, 8, BLOCK), lambda b, t, n: (b, 0, 0, t))
    in_spec, out_spec = (heads_spec, token_spec) if scores else (token_spec, heads_spec)
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch, capacity // BLOCK),
        in_specs=(in_spec, cache_spec),
        out_specs=out_spec,
    )
    shape = (batch, 4, 8, capacity if scores else 256)
    return pl.pallas_call(
        _scores_kernel if scores else _values_kernel,
        grid_spec=grid,
        out_shape=jax.ShapeDtypeStruct(shape, BF16 if scores else F32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(lengths, operand, cache)


def _attention(q, k, v, lengths, k_cache, v_cache):
    batch, capacity, _, dim = k_cache.shape
    if capacity % BLOCK:
        padding = ((0, 0), (0, -capacity % BLOCK), (0, 0), (0, 0))
        k_cache = jnp.pad(k_cache, padding)
        v_cache = jnp.pad(v_cache, padding)

    # The first four queries in each pair see only the first 128 columns,
    # and the other four see only the second half.
    q = q.reshape(batch, 4, 2, 4, dim)
    paired = jnp.where(jnp.eye(2, dtype=bool)[:, None, :, None], q[..., None, :], 0)
    paired = paired.reshape(batch, 4, 8, 2 * dim)
    cached = _stream(lengths, paired, k_cache, scores=True)

    # Include the new token in both reductions without extending the caches.
    current = jnp.einsum("bphgd,bphd->bphg", q, k.reshape(batch, 4, 2, dim),
                         preferred_element_type=F32)
    current = current.reshape(batch, 4, 8, 1).astype(BF16)
    scale = jnp.asarray(dim ** -0.5, BF16)
    cached = (cached * scale).astype(F32)
    current = (current * scale).astype(F32)
    mx = jnp.maximum(jnp.max(cached, axis=-1, keepdims=True), current)
    u = jnp.exp(cached - mx)
    u_new = jnp.exp(current - mx)
    denom = jnp.sum(u, axis=-1, keepdims=True) + u_new
    p = (u / denom).astype(BF16)
    p_new = (u_new / denom).astype(BF16)

    # Each row now contains both heads' value sums. Keep the matching
    # half and accumulate the new value before rounding the result.
    both = _stream(lengths, p, v_cache, scores=False)
    both = both.reshape(batch, 4, 8, 2, dim)
    past = jnp.concatenate((both[:, :, :4, 0], both[:, :, 4:, 1]), axis=2)
    past = past.reshape(batch, 8, 4, dim)
    last = p_new.reshape(batch, 8, 4, 1).astype(F32) * v[:, :, None, :].astype(F32)
    return (past + last).astype(BF16).reshape(batch, -1)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch = x.shape[0]
    a = _rms(x, attn_norm)
    q = _linear(a, wq).reshape(batch, 32, 128)
    k = _linear(a, wk).reshape(batch, 8, 128)
    v = _linear(a, wv).reshape(batch, 8, 128)
    exponent = np.arange(64, dtype=np.float32) / np.float32(64)
    freqs = np.float32(1) / (np.float32(1e6) ** exponent)
    angle = seq_lens[:, None, None].astype(F32) * jnp.asarray(freqs)
    cos, sin = jnp.cos(angle).astype(BF16), jnp.sin(angle).astype(BF16)
    q = _rope(_rms(q, q_norm), cos, sin)
    k = _rope(_rms(k, k_norm), cos, sin)

    attn = _attention(q, k, v, seq_lens, k_cache, v_cache)
    h = x + _linear(attn, wo)
    f = _rms(h, ffn_norm)
    gate, up = _linear(f, w_gate), _linear(f, w_up)
    # Round SiLU as a single operation, then multiply the two bf16 branches.
    act = jax.nn.silu(gate.astype(F32)).astype(BF16) * up
    return h + _linear(act, w_down), k, v
