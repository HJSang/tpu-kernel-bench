"""Speculative verification for a GQA decoder."""
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np


F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = lax.Precision.HIGHEST


def _rms(x, scale):
    inv = lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-5)
    return (x * inv) * scale


def _pack(x):
    """Represent each float32 row by three bf16 rows for the MXU.

    Rounding to nearest leaves at most 16 significant bits in the first
    residual and at most 8 in the second. Keep both residual terms.
    """
    hi = x.astype(BF16)
    rem = x - hi.astype(F32)
    mid = rem.astype(BF16)
    lo = (rem - mid.astype(F32)).astype(BF16)
    return jnp.concatenate((hi, mid, lo), axis=0)


def _project(packed, weight):
    # All three parts use the same RHS tile. Accumulate each in float32
    # and combine the small contributions first.
    parts = lax.dot(packed, weight, precision=HIGHEST, preferred_element_type=F32)
    hi, mid, lo = jnp.split(parts, 3, axis=0)
    return hi + (mid + lo)


def _rotation(seq_lens, capacity, rows, dim):
    # Static frequencies and phases. Round the trig functions to f32 once
    # and gather just the entries used by this block, including overflow.
    freq = 500000.0 ** (-np.arange(dim // 2, dtype=np.float64) * (2.0 / dim))
    phase = np.arange(capacity + rows)[:, None] * freq
    table = np.concatenate((np.cos(phase), np.sin(phase)), axis=-1)
    pos = seq_lens[:, None] + jnp.arange(rows, dtype=jnp.int32)
    trig = jnp.asarray(table, F32)[pos.reshape(-1), None, :]
    return jnp.split(trig, 2, axis=-1)


def _rotate(x, cos, sin):
    x = x.reshape(x.shape[0], -1, 2 * cos.shape[-1])
    l, r = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((l * cos - r * sin, r * cos + l * sin), axis=-1)


def _batched_dot(x, kv, axis):
    # [B,KVH,T*G,K] times [B,C,KVH,D], reducing over D or C.
    return lax.dot_general(x, kv, (((3,), (axis,)), ((0, 1), (0, 2))),
                           precision=HIGHEST, preferred_element_type=F32)


def _attention(q, k, v, kc, vc, prefix_mask, causal_mask):
    b, t, heads, d = k.shape
    g = q.shape[1] // heads
    q = q.reshape(b, t, heads, g, d).swapaxes(1, 2).reshape(b, heads, t * g, d)
    # Separate the short causal block so the cache stays in place and
    # the long contraction remains a multiple of the MXU tile size.
    old = jnp.where(prefix_mask, _batched_dot(q, kc, 3), -jnp.inf)
    new = jnp.where(causal_mask, _batched_dot(q, k, 3), -jnp.inf)
    # One softmax. The causal block always has a finite entry, including
    # when the prefix is empty. Apply the denominator after the V dots.
    top = jnp.maximum(jnp.max(old, -1, keepdims=True),
                      jnp.max(new, -1, keepdims=True))
    po = jnp.exp((old - top) * (d ** -0.5))
    pn = jnp.exp((new - top) * (d ** -0.5))
    z = jnp.sum(po, -1, keepdims=True) + jnp.sum(pn, -1, keepdims=True)
    out = (_batched_dot(po, vc, 1) + _batched_dot(pn, v, 1)) / z
    return out.reshape(b, heads, t, g * d).swapaxes(1, 2).reshape(b * t, -1)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    layers, batch, capacity, heads, dim = k_cache.shape
    rows = x.shape[1]
    group = wq.shape[-1] // (heads * dim)
    cos, sin = _rotation(seq_lens, capacity, rows, dim)
    prefix = jnp.arange(capacity) < seq_lens[:, None, None, None]
    causal = jnp.arange(rows)[None, :] <= jnp.arange(rows * group)[:, None] // group

    h = x.reshape(batch * rows, -1).astype(F32)
    new_k, new_v = [], []
    for i in range(layers):
        a = _pack(_rms(h, attn_norm[i]))
        q = _rotate(_project(a, wq[i]), cos, sin)
        k = _rotate(_project(a, wk[i]), cos, sin).astype(BF16)
        k = k.reshape(batch, rows, heads, dim)
        v = _project(a, wv[i]).astype(BF16).reshape(k.shape)
        new_k.append(k)
        new_v.append(v)

        ctx = _attention(q, k, v, k_cache[i], v_cache[i], prefix, causal)
        h = h + _project(_pack(ctx), wo[i])

        f = _pack(_rms(h, ffn_norm[i]))
        gate = _project(f, w_gate[i])
        up = _project(f, w_up[i])
        h = h + _project(_pack(jax.nn.silu(gate) * up), w_down[i])

    hidden = _rms(h, final_norm)
    logits = _project(_pack(hidden), lm_head)
    tokens = jnp.argmax(logits, axis=-1).astype(jnp.int32)
    return (hidden.reshape(x.shape), tokens.reshape(batch, rows),
            jnp.stack(new_k), jnp.stack(new_v))
