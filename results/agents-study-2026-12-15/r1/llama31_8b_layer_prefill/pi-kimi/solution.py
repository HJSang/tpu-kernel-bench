"""Llama-3.1 decoder-layer prefill with tiled causal attention on TPU."""
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu import splash_attention

EPS = 1e-5
THETA = 500000.0
DIM = 128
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
    angle = positions.astype(F32)[..., None] * inv_freq(x.shape[-1])
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def dense_attention(q, k, v, batch, tokens, kv_heads, q_heads, group):
    qg = q.reshape(batch, tokens, kv_heads, group, DIM).transpose(0, 2, 3, 1, 4)
    keys = k.transpose(0, 2, 1, 3)
    values = v.transpose(0, 2, 1, 3)
    scores = jnp.einsum("bkgtd,bksd->bkgts", qg, keys, preferred_element_type=F32)
    scores = (scores.astype(BF16) * DIM ** -0.5).astype(BF16)
    causal = jnp.arange(tokens)[None, :] <= jnp.arange(tokens)[:, None]
    p = jax.nn.softmax(jnp.where(causal, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
    attn = jnp.einsum("bkgts,bksd->bkgtd", p, values, preferred_element_type=F32).astype(BF16)
    return attn.transpose(0, 3, 1, 2, 4).reshape(batch, tokens, q_heads * DIM)


def tiled_attention(q, k, v, batch, tokens, kv_heads, q_heads):
    # Splash natively implements grouped-query attention, avoiding K/V replication.
    mask = splash_attention.make_causal_mask((tokens, tokens))[None, :, :]
    blocks = splash_attention.BlockSizes(block_q=512, block_kv=512, block_kv_compute=128)
    kernel = splash_attention.make_splash_mha_single_device(
        mask, block_sizes=blocks, head_shards=1, q_seq_shards=1,
        interpret=jax.default_backend() != "tpu")
    outs = []
    for b in range(batch):
        qb = q[b].transpose(1, 0, 2)
        # Folding the scale into Q keeps all attention matmuls in bf16.
        qb = (qb.astype(F32) * DIM ** -0.5).astype(BF16)
        kb = k[b].transpose(1, 0, 2)
        vb = v[b].transpose(1, 0, 2)
        out = kernel(qb, kb, vb)
        outs.append(out.transpose(1, 0, 2))
    return jnp.stack(outs).reshape(batch, tokens, q_heads * DIM)


def run(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    kv_heads = wk.shape[1] // DIM
    q_heads = wq.shape[1] // DIM
    group = q_heads // kv_heads
    positions = jnp.broadcast_to(jnp.arange(tokens), (batch, tokens))
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, tokens, q_heads, DIM), positions)
    k = rope(mm(a, wk).reshape(batch, tokens, kv_heads, DIM), positions)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, DIM)

    if tokens % 512 == 0:
        attn = tiled_attention(q, k, v, batch, tokens, kv_heads, q_heads)
    else:
        attn = dense_attention(q, k, v, batch, tokens, kv_heads, q_heads, group)

    h = x + mm(attn, wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
