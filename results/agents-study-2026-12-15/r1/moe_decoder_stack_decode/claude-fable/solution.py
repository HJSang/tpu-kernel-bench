"""MoE decoder stack, one decode token: XLA with exact three-way bf16 splits of the f32 activations.

Every matmul in the contract is (float32 activation) x (bf16 weight) at full float32 precision. A float32
splits exactly into three bf16 pieces (hi + mid + lo, 8 significand bits each), and a bf16 x bf16 product
is exact in float32, so each matmul runs as ONE bf16 MXU pass with float32 accumulation over the native
bf16 weights, with three times the (tiny) activation rows, instead of a multi-pass float32 product over
weights converted to float32. Routing uses an exact rank (same order as top_k: larger value first, lower
id on equal values). Expert weights are gathered per token while that reads less than all experts, and all
experts are multiplied densely (no gather) once batch * k exceeds the expert count.
"""
import jax
import jax.numpy as jnp

EPS = 1e-6
ROPE_THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def _rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def _split3(x, axis):
    """Exact split of float32 x into three bf16 pieces stacked on a new `axis` (hi, mid, lo)."""
    hi = x.astype(BF16)
    r = x - hi.astype(F32)
    mid = r.astype(BF16)
    lo = (r - mid.astype(F32)).astype(BF16)
    return jnp.stack([hi, mid, lo], axis=axis)


def _join3(y, axis):
    """Sum the three piece results along `axis` (small pieces first)."""
    hi, mid, lo = (jnp.squeeze(p, axis) for p in jnp.split(y, 3, axis=axis))
    return (lo + mid) + hi


def _mm(a, w):
    """a: [B, K] float32, w: [K, N] bf16 -> [B, N] float32, exact products, float32 accumulation."""
    b = a.shape[0]
    a3 = _split3(a, 0).reshape(3 * b, a.shape[1])
    y = jnp.dot(a3, w, preferred_element_type=F32)
    return _join3(y.reshape(3, b, w.shape[1]), 0)


def _rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def _route(logits, k_top):
    """rank[b, e] = position of expert e in the top_k order; dense renormalized weights [b, E]."""
    experts = logits.shape[-1]
    idx = jnp.arange(experts, dtype=jnp.int32)
    lj = logits[:, None, :]
    le = logits[:, :, None]
    before = (lj > le) | ((lj == le) & (idx[None, None, :] < idx[None, :, None]))
    rank = jnp.sum(before.astype(jnp.int32), axis=-1)                    # [b, E]
    ex = jnp.exp(logits - jnp.max(logits, axis=-1, keepdims=True))
    w = jnp.where(rank < k_top, ex, 0.0)
    w = w / jnp.sum(w, axis=-1, keepdims=True)
    return rank, w


def _moe_gather(f, rank, wdense, l, w_gate, w_up, w_down, k_top):
    layers, experts, hidden, inter = w_gate.shape
    batch = f.shape[0]
    n = batch * k_top
    onehot = rank[:, None, :] == jnp.arange(k_top, dtype=jnp.int32)[None, :, None]     # [b, k, E]
    ids = jnp.sum(jnp.where(onehot, jnp.arange(experts, dtype=jnp.int32)[None, None, :], 0), axis=-1)
    wts = jnp.sum(jnp.where(onehot, wdense[:, None, :], 0.0), axis=-1)                 # [b, k]
    flat = (ids + l * experts).reshape(n)
    wg = w_gate.reshape(layers * experts, hidden, inter).at[flat].get(mode="clip")     # [n, h, i]
    wu = w_up.reshape(layers * experts, hidden, inter).at[flat].get(mode="clip")
    wd = w_down.reshape(layers * experts, inter, hidden).at[flat].get(mode="clip")     # [n, i, h]

    f3 = _split3(f, 1)                                                                 # [b, 3, h]
    f3n = jnp.broadcast_to(f3[:, None], (batch, k_top, 3, hidden)).reshape(n, 3, hidden)
    gate = _join3(jnp.einsum("nph,nhi->npi", f3n, wg, preferred_element_type=F32), 1)  # [n, i]
    up = _join3(jnp.einsum("nph,nhi->npi", f3n, wu, preferred_element_type=F32), 1)
    act = jax.nn.silu(gate) * up * wts.reshape(n, 1)
    act3 = _split3(act.reshape(batch, k_top, inter), 1).reshape(batch, 3, k_top * inter)
    y = jnp.einsum("bpm,bmh->bph", act3, wd.reshape(batch, k_top * inter, hidden),
                   preferred_element_type=F32)
    return _join3(y, 1)


def _moe_dense(f, wdense, l, w_gate, w_up, w_down):
    layers, experts, hidden, inter = w_gate.shape
    batch = f.shape[0]
    f3 = _split3(f, 0).reshape(3 * batch, hidden)
    f3e = jnp.broadcast_to(f3[None], (experts, 3 * batch, hidden))
    gate = jnp.einsum("emh,ehi->emi", f3e, w_gate[l], preferred_element_type=F32)
    up = jnp.einsum("emh,ehi->emi", f3e, w_up[l], preferred_element_type=F32)
    gate = _join3(gate.reshape(experts, 3, batch, inter), 1)                           # [E, b, i]
    up = _join3(up.reshape(experts, 3, batch, inter), 1)
    act = jax.nn.silu(gate) * up * wdense.T[:, :, None]
    act3 = _split3(jnp.transpose(act, (1, 0, 2)), 0).reshape(3 * batch, experts * inter)
    y = jnp.dot(act3, w_down[l].reshape(experts * inter, hidden), preferred_element_type=F32)
    return _join3(y.reshape(3, batch, hidden), 0)


def _run(dense, x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm, q_norm,
         k_norm, wq, wk, wv, wo, w_router, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    k_top = topk_slots.shape[0]
    scale = head_dim ** -0.5

    half = head_dim // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / head_dim)
    angle = seq_lens[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    visible = (jnp.arange(capacity)[None, :] < seq_lens[:, None])[:, None, None, :]    # [b, 1, 1, c]

    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = _rms_norm(h, attn_norm[l])
        a3 = _split3(a, 0).reshape(3 * batch, a.shape[1])

        def proj(w, a3=a3):
            y = jnp.dot(a3, w, preferred_element_type=F32)
            return _join3(y.reshape(3, batch, w.shape[1]), 0)

        q = _rms_norm(proj(wq[l]).reshape(batch, q_heads, head_dim), q_norm[l])
        k = _rms_norm(proj(wk[l]).reshape(batch, kv_heads, head_dim), k_norm[l])
        q = _rope(q, cos, sin)
        k = _rope(k, cos, sin).astype(BF16)
        v = proj(wv[l]).reshape(batch, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        qg = q.reshape(batch, kv_heads, group, head_dim)
        q3 = _split3(qg, 2).reshape(batch, kv_heads, 3 * group, head_dim)
        sc = jnp.einsum("bkgd,bckd->bkgc", q3, k_cache[l], preferred_element_type=F32)
        sc = _join3(sc.reshape(batch, kv_heads, 3, group, capacity), 2) * scale
        sc = jnp.where(visible, sc, -jnp.inf)
        sn = jnp.sum(qg * k.astype(F32)[:, :, None, :], axis=-1, keepdims=True) * scale  # own K, rounded
        m = jnp.maximum(jnp.max(sc, axis=-1, keepdims=True), sn)
        ec = jnp.exp(sc - m)
        en = jnp.exp(sn - m)
        inv = 1.0 / (jnp.sum(ec, axis=-1, keepdims=True) + en)
        pc = ec * inv
        p3 = _split3(pc, 2).reshape(batch, kv_heads, 3 * group, capacity)
        at = jnp.einsum("bkgc,bckd->bkgd", p3, v_cache[l], preferred_element_type=F32)
        at = _join3(at.reshape(batch, kv_heads, 3, group, head_dim), 2)
        at = at + (en * inv) * v.astype(F32)[:, :, None, :]
        h = h + _mm(at.reshape(batch, q_heads * head_dim), wo[l])

        f = _rms_norm(h, ffn_norm[l])
        rank, wdense = _route(_mm(f, w_router[l]), k_top)
        if dense:
            h = h + _moe_dense(f, wdense, l, w_gate, w_up, w_down)
        else:
            h = h + _moe_gather(f, rank, wdense, l, w_gate, w_up, w_down, k_top)

    return _rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)


def run(x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate, w_up, w_down):
    batch = x.shape[0]
    experts = w_gate.shape[1]
    k_top = topk_slots.shape[0]
    # Per-token gathers copy batch * k expert slabs; reading all experts once is cheaper beyond that.
    dense = batch * k_top > experts
    return _run(dense, x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
                q_norm, k_norm, wq, wk, wv, wo, w_router, w_gate, w_up, w_down)
