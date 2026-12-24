"""Unrolled decoder with flat projections and a separate current-token term."""

import jax
import jax.numpy as jnp


BF16 = jnp.bfloat16
F32 = jnp.float32


def rms_norm(x, weight):
    mean_square = jnp.mean(x * x, axis=-1, keepdims=True)
    return x * jax.lax.rsqrt(mean_square + 1e-5) * weight


def project(x, weight):
    return jnp.dot(x.astype(BF16), weight, preferred_element_type=F32)


def rotate(x, cos, sin):
    first, second = jnp.split(x, 2, axis=-1)
    return jnp.concatenate(
        (first * cos - second * sin, second * cos + first * sin), axis=-1
    ).astype(BF16)


def attention(q, k, v, keys, values, visible):
    # Keep the cache contractions at exactly 'capacity' columns. This lets
    # XLA fuse each layer slice into its dot without retiling the stack.
    scale = q.shape[-1] ** -0.5
    scores = jnp.einsum("bkgd,bckd->bkgc", q, keys, preferred_element_type=F32)
    current = jnp.einsum("bkgd,bkd->bkg", q, k, preferred_element_type=F32)
    scores = jnp.where(visible, scores, -jnp.inf) * scale
    current = current[..., None] * scale

    # A single softmax over both parts. The current score is always valid,
    # including when the entire cached part is masked.
    peak = jnp.maximum(jnp.max(scores, axis=-1, keepdims=True), current)
    weights = jnp.exp(scores - peak)
    current_weight = jnp.exp(current - peak)
    total = jnp.sum(weights, axis=-1, keepdims=True) + current_weight
    p = (weights / total).astype(BF16)
    current_p = (current_weight / total).astype(BF16)

    cached = jnp.einsum("bkgc,bckd->bkgd", p, values, preferred_element_type=F32)
    return cached + current_p.astype(F32) * v[:, :, None, :].astype(F32)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[-1] // dim
    group = q_heads // kv_heads
    visible = (jnp.arange(capacity) < seq_lens[:, None])[:, None, None, :]
    freq = 500000.0 ** (-jnp.arange(dim // 2, dtype=F32) * 2.0 / dim)
    angle = seq_lens[:, None, None].astype(F32) * freq
    cos, sin = jnp.cos(angle), jnp.sin(angle)

    h = x.astype(F32)
    new_k, new_v = [], []
    for layer in range(layers):
        a = rms_norm(h, attn_norm[layer])
        # Join only the small, flat activations before introducing the head
        # dimension. This keeps head reshapes out of the large weight reads.
        qk = jnp.concatenate((project(a, wq[layer]), project(a, wk[layer])), axis=-1)
        qk = rotate(qk.reshape(batch, q_heads + kv_heads, dim), cos, sin)
        q, k = jnp.split(qk, (q_heads,), axis=1)
        v = project(a, wv[layer]).astype(BF16).reshape(batch, kv_heads, dim)
        new_k.append(k)
        new_v.append(v)

        q = q.reshape(batch, kv_heads, group, dim)
        out = attention(q, k, v, k_cache[layer], v_cache[layer], visible)
        h = h + project(out.reshape(batch, q_heads * dim), wo[layer])

        f = rms_norm(h, ffn_norm[layer])
        gate = jax.nn.silu(project(f, w_gate[layer]))
        h = h + project(gate * project(f, w_up[layer]), w_down[layer])

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
