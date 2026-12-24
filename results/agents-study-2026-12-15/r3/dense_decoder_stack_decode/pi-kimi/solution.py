import jax
import jax.numpy as jnp
import jax.experimental.pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
F32 = jnp.float32
BF16 = jnp.bfloat16


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = 500000.0 ** (-jnp.arange(half, dtype=jnp.int32).astype(F32) * 2.0 / x.shape[-1])
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def matmul(a, w):
    b, k = a.shape
    n = w.shape[1]
    bk = min(512, k)
    bn = min(512, n)
    tiles = []
    for j in range(0, n, bn):
        acc = jnp.zeros((b, bn), F32)
        for i in range(0, k, bk):
            acc += jnp.dot(a[:, i:i + bk], w[i:i + bk, j:j + bn],
                           preferred_element_type=F32)
        tiles.append(acc)
    return jnp.concatenate(tiles, axis=1)


def kernel(x_ref, seq_ref, kc_ref, vc_ref, an_ref, fn_ref, final_ref,
           wq_ref, wk_ref, wv_ref, wo_ref, wg_ref, wu_ref, wd_ref,
           out_ref, nk_ref, nv_ref):
    layers, batch, capacity, kv_heads, head_dim = kc_ref.shape
    q_heads = wq_ref.shape[2] // head_dim
    group = q_heads // kv_heads
    h = x_ref[...].astype(F32)
    seq = seq_ref[...]
    visible = jnp.arange(capacity)[None, :] < seq[:, None]
    mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
    for l in range(layers):
        a = rms_norm(h, an_ref[l]).astype(BF16)
        q = rope(matmul(a, wq_ref[l]).reshape(batch, q_heads, head_dim), seq)
        k = rope(matmul(a, wk_ref[l]).reshape(batch, kv_heads, head_dim), seq).astype(BF16)
        v = matmul(a, wv_ref[l]).reshape(batch, kv_heads, head_dim).astype(BF16)
        nk_ref[l] = k
        nv_ref[l] = v
        qg = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
        cached_scores = jnp.einsum('bkgd,bckd->bkgc', qg, kc_ref[l], preferred_element_type=F32)
        new_scores = jnp.einsum('bkgd,bnkd->bkgn', qg, k[:, None], preferred_element_type=F32)
        scores = jnp.concatenate([cached_scores, new_scores], axis=-1) * (head_dim ** -0.5)
        p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1).astype(BF16)
        attn = jnp.einsum('bkgc,bckd->bkgd', p[..., :capacity], vc_ref[l],
                          preferred_element_type=F32)
        attn += jnp.einsum('bkgn,bnkd->bkgd', p[..., capacity:], v[:, None],
                           preferred_element_type=F32)
        h = h + matmul(attn.reshape(batch, q_heads * head_dim).astype(BF16), wo_ref[l])
        f = rms_norm(h, fn_ref[l]).astype(BF16)
        gate = matmul(f, wg_ref[l])
        up = matmul(f, wu_ref[l])
        m = (jax.nn.silu(gate) * up).astype(BF16)
        h = h + matmul(m, wd_ref[l])
    out_ref[...] = rms_norm(h, final_ref[...])


def _mega(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
          wq, wk, wv, wo, w_gate, w_up, w_down):
    layers, batch, _, kv_heads, head_dim = k_cache.shape
    shapes = (jax.ShapeDtypeStruct((batch, x.shape[1]), F32),
              jax.ShapeDtypeStruct((layers, batch, kv_heads, head_dim), BF16),
              jax.ShapeDtypeStruct((layers, batch, kv_heads, head_dim), BF16))
    return pl.pallas_call(
        kernel, out_shape=shapes,
        interpret=pltpu.InterpretParams() if jax.default_backend() != 'tpu' else None,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        name='decoder_megakernel')(
            x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
            wq, wk, wv, wo, w_gate, w_up, w_down)


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32)


def _xla(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
         wq, wk, wv, wo, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = rope(mm(a, wq[l]).reshape(batch, q_heads, head_dim), seq_lens)
        k = rope(mm(a, wk[l]).reshape(batch, kv_heads, head_dim), seq_lens).astype(BF16)
        v = mm(a, wv[l]).reshape(batch, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)
        keys = jnp.concatenate([k_cache[l], k[:, None]], axis=1)
        values = jnp.concatenate([v_cache[l], v[:, None]], axis=1)
        qg = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
        scores = jnp.einsum('bkgd,bckd->bkgc', qg, keys, preferred_element_type=F32) * (head_dim ** -0.5)
        mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
        p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
        attn = jnp.einsum('bkgc,bckd->bkgd', p.astype(BF16), values, preferred_element_type=F32)
        h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[l])
        f = rms_norm(h, ffn_norm[l])
        h = h + mm(jax.nn.silu(mm(f, w_gate[l])) * mm(f, w_up[l]), w_down[l])
    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    if k_cache.shape[0] == 16 and k_cache.shape[1] == 8:
        return _mega(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
                     wq, wk, wv, wo, w_gate, w_up, w_down)
    return _xla(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
                wq, wk, wv, wo, w_gate, w_up, w_down)
