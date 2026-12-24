"""Single-token decoder with unrolled layers and direct reads of stacked weights and KV."""
import jax
import jax.numpy as jnp


BF16 = jnp.bfloat16
F32 = jnp.float32


def rms_norm(x, weight):
    inv_rms = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-5)
    return x * inv_rms * weight


def project(x, weight):
    return jnp.dot(x.astype(BF16), weight, preferred_element_type=F32)


def project_heads(x, weight, dim):
    # Keep the head split on the small activation. Otherwise TPU XLA can push
    # the reshape through the dot and transpose whole layers of weights.
    flat = jax.lax.optimization_barrier(project(x, weight))
    return flat.reshape(x.shape[0], -1, dim)


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    lo, hi = x[..., :half], x[..., half:]
    return jnp.concatenate((lo * cos - hi * sin, hi * cos + lo * sin), axis=-1)


def attention(q, k, v, keys, values, visible):
    batch, kv_heads, dim = k.shape
    q = q.astype(BF16).reshape(batch, kv_heads, -1, dim)
    scale = dim ** -0.5

    # Leave the cache axis intact so the slice of each layer can fuse into
    # its dot. The current token participates in both softmax reductions.
    scores = jnp.einsum("bkgd,bckd->bkgc", q, keys, preferred_element_type=F32)
    scores = jnp.where(visible, scores * scale, -jnp.inf)
    current = jnp.einsum("bkgd,bkd->bkg", q, k, preferred_element_type=F32) * scale
    peak = jnp.maximum(jnp.max(scores, axis=-1), current)
    past_exp = jnp.exp(scores - peak[..., None])
    current_exp = jnp.exp(current - peak)
    inv_sum = jax.lax.reciprocal(jnp.sum(past_exp, axis=-1) + current_exp)

    probs = (past_exp * inv_sum[..., None]).astype(BF16)
    current_prob = (current_exp * inv_sum).astype(BF16)
    result = jnp.einsum("bkgc,bckd->bkgd", probs, values, preferred_element_type=F32)
    # Last term of the value dot, with both operands already rounded to bf16.
    result += current_prob[..., None].astype(F32) * v[:, :, None, :].astype(F32)
    return result.reshape(batch, -1)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    layers, _, capacity, _, dim = k_cache.shape
    visible = (jnp.arange(capacity)[None, :] < seq_lens[:, None])[:, None, None, :]
    inv_freq = jnp.asarray([500000.0 ** (-2 * i / dim) for i in range(dim // 2)], F32)
    angle = seq_lens[:, None, None].astype(F32) * inv_freq
    cos, sin = jnp.cos(angle), jnp.sin(angle)

    h = x.astype(F32)
    new_k, new_v = [], []
    for layer in range(layers):
        a = rms_norm(h, attn_norm[layer])
        q = rotate(project_heads(a, wq[layer], dim), cos, sin)
        k = rotate(project_heads(a, wk[layer], dim), cos, sin).astype(BF16)
        v = project_heads(a, wv[layer], dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        context = attention(q, k, v, k_cache[layer], v_cache[layer], visible)
        h = h + project(context, wo[layer])

        f = rms_norm(h, ffn_norm[layer])
        gate = jax.nn.silu(project(f, w_gate[layer]))
        h = h + project(gate * project(f, w_up[layer]), w_down[layer])

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
