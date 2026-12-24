"""One Qwen3-4B decoder layer. Only the projection callable varies between arms."""

import jax
import jax.numpy as jnp

from dataset.problems.L3.qwen3_4b_layer_decode.baseline import BF16, F32, mm, rms_norm


def attention(q, k, v, positions, k_cache, v_cache):
    n, heads, dim = q.shape
    kv = k.shape[1]
    q = q.reshape(n, kv, heads // kv, dim)
    if k_cache is None:
        # Single causal sequence. Key and value heads are shared by each group of queries.
        scores = jnp.einsum("tkgd,skd->kgts", q, k, preferred_element_type=F32)
        visible = positions[None, :] <= positions[:, None]
        product = "kgts,skd->tkgd"
    else:
        # One query per request. The final slot is the current token, after padded history.
        k = jnp.concatenate([k_cache, k[:, None]], axis=1)
        v = jnp.concatenate([v_cache, v[:, None]], axis=1)
        scores = jnp.einsum("bkgd,bskd->bkgs", q, k, preferred_element_type=F32)
        history = jnp.arange(k_cache.shape[1])[None, :] < positions[:, None]
        visible = jnp.concatenate([history, jnp.ones((n, 1), bool)], axis=1)[:, None, None, :]
        product = "bkgs,bskd->bkgd"
    scores = (scores.astype(BF16) * dim ** -0.5).astype(BF16)
    p = jax.nn.softmax(jnp.where(visible, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
    return jnp.einsum(product, p, v, preferred_element_type=F32).astype(BF16).reshape(n, -1)


def layer(project):
    def run(x, seq_lens, attn_norm, ffn_norm, q_norm, k_norm, wq, wk, wv, wo,
            w_gate, w_up, w_down, k_cache=None, v_cache=None):
        a = rms_norm(x, attn_norm)
        q, k, v = project(a, wq, wk, wv, q_norm, k_norm, seq_lens)
        h = x + mm(attention(q, k, v, seq_lens, k_cache, v_cache), wo)
        f = rms_norm(h, ffn_norm)
        hidden = h + mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
        return hidden, k, v

    return run
