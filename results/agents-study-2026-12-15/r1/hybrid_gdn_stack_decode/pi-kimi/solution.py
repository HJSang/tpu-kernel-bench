"""Hybrid Gated DeltaNet + attention decode, with a single-pass recurrent update."""
import jax
import jax.numpy as jnp
import jax.experimental.pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
ROPE_THETA = 10000000.0
ROPE_DIM = 64
ATTENTION_EVERY = 4
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def l2_norm(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)


def rope(x, positions):
    half = ROPE_DIM // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / ROPE_DIM)
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2, rest = x[..., :half], x[..., half:ROPE_DIM], x[..., ROPE_DIM:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], axis=-1)


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32)


def _rec_kernel(q_ref, k_ref, v_ref, beta_ref, decay_ref, s_ref, o_ref, out_s_ref):
    q = q_ref[:]
    k = k_ref[:]
    v = v_ref[:]
    s = s_ref[:]
    beta = beta_ref[:, 0]
    decay = decay_ref[:, 0]
    ks = jnp.sum(k[:, :, None] * s, axis=1)
    qs = jnp.sum(q[:, :, None] * s, axis=1)
    vn = beta[:, None] * (v - decay[:, None] * ks)
    o_ref[:] = decay[:, None] * qs + jnp.sum(q * k, axis=1)[:, None] * vn
    out_s_ref[:] = decay[:, None, None] * s + k[:, :, None] * vn[:, None, :]


def recurrent_update(q, k, v, beta, decay, state):
    batch, heads, dk = q.shape
    dv = v.shape[-1]
    if batch == 1 or dk != 128 or dv != 128:
        ks = jnp.einsum("bhk,bhkv->bhv", k, state, precision=HIGHEST)
        qs = jnp.einsum("bhk,bhkv->bhv", q, state, precision=HIGHEST)
        vn = beta[..., None] * (v - decay[..., None] * ks)
        out = decay[..., None] * qs + jnp.sum(q * k, -1)[..., None] * vn
        rec_new = decay[..., None, None] * state + k[..., :, None] * vn[..., None, :]
        return out, rec_new
    n = batch * heads
    kw = dict(interpret=pltpu.InterpretParams()) if jax.default_backend() != "tpu" else {}
    out, rec_new = pl.pallas_call(
        _rec_kernel,
        out_shape=(jax.ShapeDtypeStruct((n, dv), F32),
                   jax.ShapeDtypeStruct((n, dk, dv), F32)),
        grid=(n // 8,),
        in_specs=(
            pl.BlockSpec((8, dk), lambda p: (p, 0)),
            pl.BlockSpec((8, dk), lambda p: (p, 0)),
            pl.BlockSpec((8, dv), lambda p: (p, 0)),
            pl.BlockSpec((8, 1), lambda p: (p, 0)),
            pl.BlockSpec((8, 1), lambda p: (p, 0)),
            pl.BlockSpec((8, dk, dv), lambda p: (p, 0, 0)),
        ),
        out_specs=(
            pl.BlockSpec((8, dv), lambda p: (p, 0)),
            pl.BlockSpec((8, dk, dv), lambda p: (p, 0, 0)),
        ),
        **kw,
    )(q.reshape(n, dk), k.reshape(n, dk), v.reshape(n, dv),
      beta.reshape(n, 1), decay.reshape(n, 1), state.reshape(n, dk, dv))
    return out.reshape(batch, heads, dv), rec_new.reshape(state.shape)


def _attention_kernel(seq_ref, q_ref, k_ref, v_ref, o_ref, stats_ref,
                      block_c: int, scale: float):
    q = q_ref[0]
    length = seq_ref[pl.program_id(0)]
    kv_heads, group, dim = q.shape
    m = tuple(jnp.full((group,), -jnp.inf, F32) for _ in range(kv_heads))
    l = tuple(jnp.zeros((group,), F32) for _ in range(kv_heads))
    acc = tuple(jnp.zeros((group, dim), F32) for _ in range(kv_heads))

    for start in range(0, k_ref.shape[1], block_c):
        def body(carry):
            m, l, acc = carry
            keys = k_ref[0, start:start + block_c, :].reshape(block_c, kv_heads, dim)
            values = v_ref[0, start:start + block_c, :].reshape(block_c, kv_heads, dim)
            positions = start + jnp.arange(block_c)
            new_m, new_l, new_acc = [], [], []
            for h in range(kv_heads):
                scores = jnp.einsum("gd,td->gt", q[h], keys[:, h], preferred_element_type=F32) * scale
                scores = jnp.where(positions[None, :] < length, scores, -1.0e30)
                tile_m = jnp.max(scores, axis=1)
                head_m = jnp.maximum(m[h], tile_m)
                alpha = jnp.exp(m[h] - head_m)
                p = jnp.exp(scores - head_m[:, None]).astype(BF16)
                beta = jnp.exp(tile_m - head_m)
                head_acc = acc[h] * alpha[:, None] + beta[:, None] * jnp.einsum(
                    "gt,td->gd", p, values[:, h], preferred_element_type=F32)
                head_l = l[h] * alpha + beta * jnp.sum(p.astype(F32), axis=1)
                new_m.append(head_m)
                new_l.append(head_l)
                new_acc.append(head_acc)
            return tuple(new_m), tuple(new_l), tuple(new_acc)

        m, l, acc = jax.lax.cond(start < length, body, lambda carry: carry, (m, l, acc))
    for h in range(kv_heads):
        o_ref[0, h] = acc[h]
        stats_ref[0, h, :, 0] = m[h]
        stats_ref[0, h, :, 1] = l[h]


def flash_attention(q, k, v, k_cache, v_cache, seq_lens):
    batch, kv_heads, group, dim = q.shape
    capacity = k_cache.shape[1]
    padded_group = 8
    block_c = 128 if capacity >= 128 else capacity
    qp = jnp.pad(q, ((0, 0), (0, 0), (0, padded_group - group), (0, 0)))
    kw = dict(interpret=pltpu.InterpretParams()) if jax.default_backend() != "tpu" else {}
    acc, stats = pl.pallas_call(
        lambda *refs: _attention_kernel(*refs, block_c=block_c, scale=dim ** -0.5),
        out_shape=(jax.ShapeDtypeStruct((batch, kv_heads, padded_group, dim), F32),
                   jax.ShapeDtypeStruct((batch, kv_heads, padded_group, 2), F32)),
        grid=(batch,),
        in_specs=(
            pl.BlockSpec((seq_lens.shape[0],), lambda b: (0,)),
            pl.BlockSpec((1, kv_heads, padded_group, dim), lambda b: (b, 0, 0, 0)),
            pl.BlockSpec((1, capacity, kv_heads * dim), lambda b: (b, 0, 0)),
            pl.BlockSpec((1, capacity, kv_heads * dim), lambda b: (b, 0, 0)),
        ),
        out_specs=(
            pl.BlockSpec((1, kv_heads, padded_group, dim), lambda b: (b, 0, 0, 0)),
            pl.BlockSpec((1, kv_heads, padded_group, 2), lambda b: (b, 0, 0, 0)),
        ),
        **kw,
    )(seq_lens, qp, k_cache.reshape(batch, capacity, kv_heads * dim),
      v_cache.reshape(batch, capacity, kv_heads * dim))
    m = stats[:, :, :group, 0]
    l = stats[:, :, :group, 1]
    acc = acc[:, :, :group]
    self_score = jnp.sum(q.astype(F32) * k[:, :, None, :].astype(F32), axis=-1) * dim ** -0.5
    new_m = jnp.maximum(m, self_score)
    old_weight = jnp.exp(m - new_m)
    self_weight = jnp.exp(self_score - new_m)
    denominator = l * old_weight + self_weight
    numerator = acc * old_weight[..., None] + self_weight[..., None] * v[:, :, None, :].astype(F32)
    return numerator / denominator[..., None]


def gdn_layer(a, conv_state, rec_state, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out):
    batch = a.shape[0]
    nv, dk, dv = rec_state.shape[1:]
    nkq = (w_qkv.shape[1] - nv * dv) // (2 * dk)
    qkv = mm(a, w_qkv)
    window = jnp.concatenate([conv_state, qkv[:, None]], axis=1)
    act = jax.nn.silu(jnp.einsum("btc,ct->bc", window, conv_w.astype(F32), precision=HIGHEST))
    q = jnp.repeat(act[:, :nkq * dk].reshape(batch, nkq, dk), nv // nkq, axis=1)
    k = jnp.repeat(act[:, nkq * dk:2 * nkq * dk].reshape(batch, nkq, dk), nv // nkq, axis=1)
    v = act[:, 2 * nkq * dk:].reshape(batch, nv, dv)
    q = l2_norm(q) * dk ** -0.5
    k = l2_norm(k)
    beta = jax.nn.sigmoid(mm(a, w_b))
    decay = jnp.exp(-jnp.exp(a_log) * jax.nn.softplus(mm(a, w_a) + dt_bias))
    out, rec_new = recurrent_update(q, k, v, beta, decay, rec_state)
    o = rms_norm(out, o_norm) * jax.nn.silu(mm(a, w_z).reshape(batch, nv, dv))
    return mm(o.reshape(batch, nv * dv), w_out), window[:, 1:], rec_new


def run(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
        w_gate, w_up, w_down):
    layers = attn_norm.shape[0]
    _, batch, _, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // (2 * head_dim)
    group = q_heads // kv_heads
    h = x.astype(F32)
    new_k, new_v, new_conv, new_rec = [], [], [], []
    ia = ig = 0
    for i in range(layers):
        a = rms_norm(h, attn_norm[i])
        if i % ATTENTION_EVERY == ATTENTION_EVERY - 1:
            qg = mm(a, wq[ia]).reshape(batch, q_heads, 2 * head_dim)
            q = rope(rms_norm(qg[..., :head_dim], q_norm[ia]), seq_lens)
            gate = qg[..., head_dim:]
            k = mm(a, wk[ia]).reshape(batch, kv_heads, head_dim)
            k = rope(rms_norm(k, k_norm[ia]), seq_lens).astype(BF16)
            v = mm(a, wv[ia]).reshape(batch, kv_heads, head_dim).astype(BF16)
            new_k.append(k)
            new_v.append(v)
            qg = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
            if batch == 1:
                capacity = k_cache.shape[2]
                visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
                mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
                keys = jnp.concatenate([k_cache[ia], k[:, None]], axis=1)
                values = jnp.concatenate([v_cache[ia], v[:, None]], axis=1)
                scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32) * head_dim ** -0.5
                p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
                attn = jnp.einsum("bkgc,bckd->bkgd", p.astype(BF16), values, preferred_element_type=F32)
            else:
                attn = flash_attention(qg, k, v, k_cache[ia], v_cache[ia], seq_lens)
            attn = attn.reshape(batch, q_heads, head_dim) * jax.nn.sigmoid(gate)
            h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[ia])
            ia += 1
        else:
            out, conv, rec = gdn_layer(a, conv_state[ig], rec_state[ig], w_qkv[ig], w_z[ig], w_b[ig],
                                       w_a[ig], conv_w[ig], a_log[ig], dt_bias[ig], o_norm[ig], w_out[ig])
            new_conv.append(conv)
            new_rec.append(rec)
            h = h + out
            ig += 1
        f = rms_norm(h, ffn_norm[i])
        h = h + mm(jax.nn.silu(mm(f, w_gate[i])) * mm(f, w_up[i]), w_down[i])
    return (rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v),
            jnp.stack(new_conv), jnp.stack(new_rec))
