"""dense_decoder_stack_decode in plain JAX with lax.scan over layers (the other XLA form of the baseline).

Same math and cast points as tasks/dense_decoder_stack_decode/baseline.py; only the layer loop differs.
"""
import jax
import jax.numpy as jnp

EPS = 1e-5
ROPE_THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1])
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    _, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]

    def layer(h, p):
        kc, vc, an, fn, lq, lk, lv, lo, lg, lu, ld = p
        a = rms_norm(h, an)
        q = rope(mm(a, lq).reshape(batch, q_heads, head_dim), seq_lens)
        k = rope(mm(a, lk).reshape(batch, kv_heads, head_dim), seq_lens).astype(BF16)
        v = mm(a, lv).reshape(batch, kv_heads, head_dim).astype(BF16)
        keys = jnp.concatenate([kc, k[:, None]], axis=1)
        values = jnp.concatenate([vc, v[:, None]], axis=1)
        qg = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
        scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32) * head_dim ** -0.5
        p_ = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
        attn = jnp.einsum("bkgc,bckd->bkgd", p_.astype(BF16), values, preferred_element_type=F32)
        h = h + mm(attn.reshape(batch, q_heads * head_dim), lo)
        f = rms_norm(h, fn)
        h = h + mm(jax.nn.silu(mm(f, lg)) * mm(f, lu), ld)
        return h, (k, v)

    h, (new_k, new_v) = jax.lax.scan(
        layer, x.astype(F32),
        (k_cache, v_cache, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down))
    return rms_norm(h, final_norm), new_k, new_v
