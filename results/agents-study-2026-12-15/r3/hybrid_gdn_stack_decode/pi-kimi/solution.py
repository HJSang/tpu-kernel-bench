"""Hybrid GDN/attention decode, with a fused recurrent-state update."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
ROPE_THETA = 10000000.0
ROPE_DIM = 64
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


def _rec_kernel(q_ref, k_ref, v_ref, beta_ref, decay_ref, state_ref, out_ref, new_state_ref):
    q = q_ref[...]
    k = k_ref[...]
    state = state_ref[...]
    row = pl.program_id(0) * 8
    beta = beta_ref[pl.dslice(row, 8)]
    decay = decay_ref[pl.dslice(row, 8)]
    ks = jnp.sum(k[:, :, None] * state, axis=1)
    qs = jnp.sum(q[:, :, None] * state, axis=1)
    v_new = beta[:, None] * (v_ref[...] - decay[:, None] * ks)
    out_ref[...] = decay[:, None] * qs + jnp.sum(q * k, axis=1)[:, None] * v_new
    new_state_ref[...] = decay[:, None, None] * state + k[:, :, None] * v_new[:, None, :]


def recurrent(q, k, v, beta, decay, state):
    batch, heads, dk = q.shape
    dv = v.shape[-1]
    bh = batch * heads
    # Eight independent head rows make a full TPU vector tile in the leading dimension.
    if bh % 8 or dk % 128 or dv % 128:
        ks = jnp.einsum("bhk,bhkv->bhv", k, state, precision=HIGHEST)
        qs = jnp.einsum("bhk,bhkv->bhv", q, state, precision=HIGHEST)
        v_new = beta[..., None] * (v - decay[..., None] * ks)
        out = decay[..., None] * qs + jnp.sum(q * k, -1)[..., None] * v_new
        new_state = decay[..., None, None] * state + k[..., :, None] * v_new[..., None, :]
        return out, new_state
    kwargs = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    out, new_state = pl.pallas_call(
        _rec_kernel,
        grid=(bh // 8,),
        in_specs=[
            pl.BlockSpec((8, dk), lambda i: (i, 0)),
            pl.BlockSpec((8, dk), lambda i: (i, 0)),
            pl.BlockSpec((8, dv), lambda i: (i, 0)),
            pl.BlockSpec(),
            pl.BlockSpec(),
            pl.BlockSpec((8, dk, dv), lambda i: (i, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((8, dv), lambda i: (i, 0)),
            pl.BlockSpec((8, dk, dv), lambda i: (i, 0, 0)),
        ],
        out_shape=[jax.ShapeDtypeStruct((bh, dv), F32), jax.ShapeDtypeStruct((bh, dk, dv), F32)],
        **kwargs,
    )(q.reshape(bh, dk), k.reshape(bh, dk), v.reshape(bh, dv), beta.reshape(bh), decay.reshape(bh),
      state.reshape(bh, dk, dv))
    return out.reshape(batch, heads, dv), new_state.reshape(batch, heads, dk, dv)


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
    out, rec_new = recurrent(q, k, v, beta, decay, rec_state)
    o = rms_norm(out, o_norm) * jax.nn.silu(mm(a, w_z).reshape(batch, nv, dv))
    return mm(o.reshape(batch, nv * dv), w_out), window[:, 1:], rec_new


def run(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
        w_gate, w_up, w_down):
    layers = attn_norm.shape[0]
    _, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // (2 * head_dim)
    group = q_heads // kv_heads
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
    h = x.astype(F32)
    new_k, new_v, new_conv, new_rec = [], [], [], []
    ia = ig = 0
    for i in range(layers):
        a = rms_norm(h, attn_norm[i])
        if i % 4 == 3:
            qg = mm(a, wq[ia]).reshape(batch, q_heads, 2 * head_dim)
            q = rope(rms_norm(qg[..., :head_dim], q_norm[ia]), seq_lens)
            gate = qg[..., head_dim:]
            k = mm(a, wk[ia]).reshape(batch, kv_heads, head_dim)
            k = rope(rms_norm(k, k_norm[ia]), seq_lens).astype(BF16)
            v = mm(a, wv[ia]).reshape(batch, kv_heads, head_dim).astype(BF16)
            new_k.append(k)
            new_v.append(v)
            qg = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
            scores = jnp.einsum("bkgd,bckd->bkgc", qg, k_cache[ia], preferred_element_type=F32)
            self_score = jnp.einsum("bkgd,bkd->bkg", qg, k.astype(BF16), preferred_element_type=F32)
            scores = jnp.concatenate([scores, self_score[..., None]], axis=-1) * head_dim ** -0.5
            p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
            attn = jnp.einsum("bkgc,bckd->bkgd", p[..., :-1].astype(BF16), v_cache[ia],
                              preferred_element_type=F32)
            attn += jnp.einsum("bkg,bkd->bkgd", p[..., -1].astype(BF16), v, preferred_element_type=F32)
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
