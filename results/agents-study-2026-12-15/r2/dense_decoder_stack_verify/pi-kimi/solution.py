"""Dense speculative verification with a fused, tiled LM-head reduction."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
ROPE_THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1])
    angle = positions[..., None, None].astype(F32) * inv_freq
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def mm(a, w):
    return jnp.dot(a, w, precision=HIGHEST, preferred_element_type=F32)


def _attention(q, k_cache, v_cache, new_k, new_v, seq_lens):
    """Online-softmax attention without concatenating or copying the caches."""
    batch, rows, kv_heads, group, dim = q.shape
    capacity = k_cache.shape[1]
    block = min(128, capacity)
    qg = rows * group

    def kernel(q_ref, kc_ref, vc_ref, nk_ref, nv_ref, seq_ref, out_ref):
        queries = q_ref[0]
        acc = [jnp.zeros((qg, dim), F32) for _ in range(kv_heads)]
        maxes = [jnp.full((qg,), -jnp.inf, F32) for _ in range(kv_heads)]
        sums = [jnp.zeros((qg,), F32) for _ in range(kv_heads)]
        query_rows = jnp.arange(qg) // group

        def update(kv, keys, values, valid, old_max, old_sum, old_acc):
            qq = queries[:, kv].reshape(qg, dim)
            scores = jnp.dot(qq, keys.T, precision=HIGHEST,
                             preferred_element_type=F32) * (dim ** -0.5)
            scores = jnp.where(valid, scores, -jnp.inf)
            new_max = jnp.maximum(old_max, jnp.max(scores, axis=1))
            safe_old = jnp.where(jnp.isinf(old_max), 0.0, old_max)
            safe_new = jnp.where(jnp.isinf(new_max), 0.0, new_max)
            alpha = jnp.where(jnp.isinf(old_max), 0.0, jnp.exp(safe_old - safe_new))
            probs = jnp.exp(scores - safe_new[:, None])
            new_sum = old_sum * alpha + jnp.sum(probs, axis=1)
            new_acc = old_acc * alpha[:, None] + jnp.dot(
                probs, values, precision=HIGHEST, preferred_element_type=F32)
            return new_max, new_sum, new_acc

        for start in range(0, capacity, block):
            positions = start + jnp.arange(block)
            valid = positions < seq_ref[pl.program_id(0)]
            for kv in range(kv_heads):
                keys = kc_ref[0, start:start + block, kv, :]
                values = vc_ref[0, start:start + block, kv, :]
                maxes[kv], sums[kv], acc[kv] = update(
                    kv, keys, values, valid[None, :], maxes[kv], sums[kv], acc[kv])

        key_rows = jnp.arange(block)
        valid = (key_rows[None, :] < rows) & (query_rows[:, None] >= key_rows[None, :])
        for kv in range(kv_heads):
            keys = jnp.pad(nk_ref[0, :, kv, :], ((0, block - rows), (0, 0)))
            values = jnp.pad(nv_ref[0, :, kv, :], ((0, block - rows), (0, 0)))
            maxes[kv], sums[kv], acc[kv] = update(
                kv, keys, values, valid, maxes[kv], sums[kv], acc[kv])
        out_ref[0] = (jnp.stack([a.reshape(rows, group, dim) for a in acc], axis=1) /
                      jnp.stack([s.reshape(rows, group) for s in sums], axis=1)[..., None])

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        grid=(batch,),
        in_specs=[
            pl.BlockSpec((1, rows, kv_heads, group, dim), lambda b: (b, 0, 0, 0, 0)),
            pl.BlockSpec((1, capacity, kv_heads, dim), lambda b: (b, 0, 0, 0)),
            pl.BlockSpec((1, capacity, kv_heads, dim), lambda b: (b, 0, 0, 0)),
            pl.BlockSpec((1, rows, kv_heads, dim), lambda b: (b, 0, 0, 0)),
            pl.BlockSpec((1, rows, kv_heads, dim), lambda b: (b, 0, 0, 0)),
            pl.BlockSpec((batch,), lambda b: (0,)),
        ],
        out_specs=pl.BlockSpec((1, rows, kv_heads, group, dim), lambda b: (b, 0, 0, 0, 0)),
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct(q.shape, F32),
        grid_spec=grid_spec, **kwargs)(q, k_cache, v_cache, new_k, new_v, seq_lens)


def _lm_argmax(hidden, weight):
    """Stream the LM head once and retain only a small per-tile top one."""
    h = hidden.shape[-1]
    m = hidden.size // h
    vocab = weight.shape[1]
    mp = max(8, ((m + 7) // 8) * 8)
    hp = jnp.pad(hidden.reshape(m, h), ((0, mp - m), (0, 0)))
    tile = 1024
    tiles = (vocab + tile - 1) // tile

    def kernel(x_ref, w_ref, max_ref, idx_ref):
        x = x_ref[...]
        w = w_ref[...]
        logits = jnp.dot(x, w, precision=HIGHEST, preferred_element_type=F32)
        v = pl.program_id(0) * tile + jnp.arange(tile)
        logits = jnp.where(v[None, :] < vocab, logits, -jnp.inf)
        max_ref[:, 0] = jnp.max(logits, axis=1)
        idx_ref[:, 0] = (jnp.argmax(logits, axis=1).astype(jnp.int32)
                         + pl.program_id(0) * tile)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        grid=(tiles,),
        in_specs=[
            pl.BlockSpec((mp, h), lambda i: (0, 0)),
            pl.BlockSpec((h, tile), lambda i: (0, i)),
        ],
        out_specs=[
            pl.BlockSpec((mp, 128), lambda i: (0, i)),
            pl.BlockSpec((mp, 128), lambda i: (0, i)),
        ],
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    partial_max, partial_idx = pl.pallas_call(
        kernel,
        out_shape=[jax.ShapeDtypeStruct((mp, tiles * 128), F32),
                   jax.ShapeDtypeStruct((mp, tiles * 128), jnp.int32)],
        grid_spec=grid_spec,
        **kwargs,
    )(hp, weight)
    partial_max = partial_max.reshape(mp, tiles, 128)[:, :, 0]
    partial_idx = partial_idx.reshape(mp, tiles, 128)[:, :, 0]
    best = jnp.argmax(partial_max, axis=1)
    tokens = jnp.take_along_axis(partial_idx, best[:, None], axis=1)[:, 0]
    return tokens[:m].reshape(hidden.shape[:-1])


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    rows = x.shape[1]
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    positions = seq_lens[:, None] + jnp.arange(rows)[None, :]
    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = rope(mm(a, wq[l]).reshape(batch, rows, q_heads, head_dim), positions)
        k = rope(mm(a, wk[l]).reshape(batch, rows, kv_heads, head_dim), positions).astype(BF16)
        v = mm(a, wv[l]).reshape(batch, rows, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        qg = q.reshape(batch, rows, kv_heads, group, head_dim)
        attn = _attention(qg, k_cache[l], v_cache[l], k, v, seq_lens)
        h = h + mm(attn.reshape(batch, rows, q_heads * head_dim), wo[l])

        f = rms_norm(h, ffn_norm[l])
        h = h + mm(jax.nn.silu(mm(f, w_gate[l])) * mm(f, w_up[l]), w_down[l])

    hidden = rms_norm(h, final_norm)
    tokens = _lm_argmax(hidden, lm_head).astype(jnp.int32)
    return hidden, tokens, jnp.stack(new_k), jnp.stack(new_v)
