"""Llama-3.1-8B decode with tiled GQA for batched requests."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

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


def _head_pair(cache, pair, tile):
    # In [token * head, 128], the two bf16 values packed in each
    # 32-bit word are the same channel of adjacent KV heads.
    if jax.default_backend() == "tpu":
        words = cache.bitcast(jnp.uint32)[pl.ds(pair, tile, 4), :]
    else:
        # Interpret mode lacks bitcast on Refs. Apply it after the read.
        words = pltpu.bitcast(cache[...], jnp.uint32)[pair::4, :]
    return pltpu.bitcast(words, BF16)


def _decode_kernel(lengths, q, k, v, keys, vals, out,
                   logits, row_max, denom, acc, *, tile, blocks):
    """One request spans two sweeps of the grid, over K then V."""
    b, step = pl.program_id(0), pl.program_id(1)
    n = lengths[b]

    # Start the softmax with the (always visible) current token.
    @pl.when(step == 0)
    def initialize():
        score = jnp.sum(q[...].astype(F32) * k[...].astype(F32), axis=1, keepdims=True)
        score = score.astype(BF16) * (128 ** -0.5)
        current = jnp.broadcast_to(score.astype(F32), (32, 128))
        # Save the current logit here until value accumulation begins.
        acc[...] = current
        row_max[...] = current
        denom[...] = jnp.ones((32, 128), F32)

    @pl.when((step < blocks) & (step * tile < n))
    def score_block():
        dots = []
        for pair in range(4):
            ks = _head_pair(keys, pair, tile)
            qs = q[pl.ds(pair * 8, 8), :]
            dots.append(jnp.dot(qs, ks.T, preferred_element_type=F32))
        s = jnp.concatenate(dots, axis=0).astype(BF16) * (128 ** -0.5)
        # Even columns are the first KV head of each pair, odd the second.
        row = jax.lax.broadcasted_iota(jnp.int32, s.shape, 0)
        col = jax.lax.broadcasted_iota(jnp.int32, s.shape, 1)
        valid = ((col & 1) == ((row >> 2) & 1)) & (col < (n - step * tile) * 2)
        s = jnp.where(valid, s, -jnp.inf)
        logits[step, :, :] = s

        # Combine this block's contribution with the previous denominator
        # in the new max's scale. The current token keeps the max finite.
        sf = s.astype(F32)
        prev = row_max[:, :1]
        m = jnp.maximum(prev, jnp.max(sf, axis=1, keepdims=True))
        z = denom[:, :1] * jnp.exp(prev - m) + jnp.sum(jnp.exp(sf - m), axis=1, keepdims=True)
        row_max[...] = jnp.broadcast_to(m, (32, 128))
        denom[...] = jnp.broadcast_to(z, (32, 128))

    @pl.when(step == blocks)
    def start_values():
        inv_z = 1.0 / denom[...]
        denom[...] = inv_z
        p = (jnp.exp(acc[...] - row_max[...]) * inv_z).astype(BF16)
        acc[...] = p.astype(F32) * v[...].astype(F32)

    block = step - blocks

    @pl.when((block >= 0) & (block * tile < n))
    def value_block():
        s = logits[block, :, :].astype(F32)
        p = (jnp.exp(s - row_max[:, :1]) * denom[:, :1]).astype(BF16)
        for pair in range(4):
            vs = _head_pair(vals, pair, tile)
            rows = pl.ds(pair * 8, 8)
            a = jnp.dot(p[rows, :], vs, preferred_element_type=F32)
            acc[rows, :] = acc[rows, :] + a

    @pl.when(step == 2 * blocks - 1)
    def finish():
        out[...] = acc[...].astype(BF16)


def decode(q, k, v, k_cache, v_cache, seq_lens):
    batch, capacity, heads, dim = k_cache.shape
    tile = min(256, capacity)
    blocks = capacity // tile

    def kv_spec(offset):
        def index(b, step, lengths):
            # Hold the same input block outside its active sweep so the
            # pipeline can reuse it without streaming the masked suffix.
            last = jnp.maximum(0, lengths[b] - 1) >> (tile.bit_length() - 1)
            i = jnp.minimum(last, jnp.maximum(0, step - offset))
            return b * blocks + i, 0
        return pl.BlockSpec((tile * heads, dim), index)

    token = pl.BlockSpec((32, dim), lambda b, step, lengths: (b, 0))
    state = pltpu.VMEM((32, 128), F32)
    kernel = functools.partial(_decode_kernel, tile=tile, blocks=blocks)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, 2 * blocks),
            in_specs=[token, token, token, kv_spec(0), kv_spec(blocks)],
            out_specs=token,
            scratch_shapes=[pltpu.VMEM((blocks, 32, 2 * tile), BF16), state, state, state],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        out_shape=jax.ShapeDtypeStruct((batch * 32, dim), BF16),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(seq_lens, q.reshape(-1, dim), jnp.repeat(k, 4, axis=1).reshape(-1, dim),
      jnp.repeat(v, 4, axis=1).reshape(-1, dim), k_cache.reshape(-1, dim),
      v_cache.reshape(-1, dim))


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

    if batch == 1:
        keys = jnp.concatenate([k_cache, k[:, None]], axis=1)
        values = jnp.concatenate([v_cache, v[:, None]], axis=1)
        qg = q.reshape(batch, kv_heads, group, dim)
        scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32)
        scores = (scores.astype(BF16) * dim ** -0.5).astype(BF16)
        visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
        mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
        p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
        attn = jnp.einsum("bkgc,bckd->bkgd", p, values, preferred_element_type=F32).astype(BF16)
    else:
        attn = decode(q, k, v, k_cache, v_cache, seq_lens)

    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
