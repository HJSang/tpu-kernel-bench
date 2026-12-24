"""Plain JAX, layer loop unrolled: Gated DeltaNet layers with every 4th layer full attention."""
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


def _recurrence_kernel(q_ref, k_ref, v_ref, beta_ref, decay_ref, s_ref, o_ref, new_s_ref):
    q = q_ref[0]
    k = k_ref[0]
    v = v_ref[0]
    beta = beta_ref[0, :, 0]
    decay = decay_ref[0, :, 0]
    s = s_ref[0]
    ks = jnp.sum(k[:, :, None] * s, axis=1)
    qs = jnp.sum(q[:, :, None] * s, axis=1)
    v_new = beta[:, None] * (v - decay[:, None] * ks)
    o_ref[0] = decay[:, None] * qs + jnp.sum(q * k, axis=1)[:, None] * v_new
    new_s_ref[0] = decay[:, None, None] * s + k[:, :, None] * v_new[:, None, :]


def _recurrence(q, k, v, beta, decay, rec_state):
    batch, nv, dk = q.shape
    dv = v.shape[-1]
    groups = nv // 8
    vec = pl.BlockSpec((1, 8, dk), lambda b, h: (b, h * 8, 0))
    val = pl.BlockSpec((1, 8, dv), lambda b, h: (b, h * 8, 0))
    scalar = pl.BlockSpec((1, 8, 1), lambda b, h: (b, h * 8, 0))
    state = pl.BlockSpec((1, 8, dk, dv), lambda b, h: (b, h * 8, 0, 0))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _recurrence_kernel,
        out_shape=(jax.ShapeDtypeStruct(v.shape, F32), jax.ShapeDtypeStruct(rec_state.shape, F32)),
        grid=(batch, groups),
        in_specs=(vec, vec, val, scalar, scalar, state),
        out_specs=(val, state),
        name="gdn_recurrence",
        **kwargs)(q, k, v, beta[..., None], decay[..., None], rec_state)


def _attention_kernel(q_ref, gate_ref, k_ref, v_ref, new_k_ref, new_v_ref, pos_ref, out_ref):
    q = q_ref[0]
    k = k_ref[0]
    v = v_ref[0]
    nk = new_k_ref[0]
    nv = new_v_ref[0]
    n = pos_ref[pl.program_id(0)]
    visible = jnp.arange(k.shape[0]) < n
    outputs = []
    for h in range(q.shape[0]):
        scores = jnp.dot(q[h], k[:, h, :].T, preferred_element_type=F32) * (q.shape[-1] ** -0.5)
        self_score = jnp.sum(q[h].astype(F32) * nk[h].astype(F32), axis=-1) * (q.shape[-1] ** -0.5)
        scores = jnp.where(visible[None, :], scores, -jnp.inf)
        mx = jnp.maximum(jnp.max(scores, axis=-1), self_score)
        p = jnp.exp(scores - mx[:, None])
        ps = jnp.exp(self_score - mx)
        denom = jnp.sum(p, axis=-1) + ps
        p = p / denom[:, None]
        ps = ps / denom
        acc = jnp.dot(p.astype(BF16), v[:, h, :], preferred_element_type=F32)
        acc += ps.astype(BF16)[:, None] * nv[h].astype(F32)
        outputs.append(acc * jax.nn.sigmoid(gate_ref[0, h]))
    out_ref[0] = jnp.stack(outputs)


def _attention(q, gate, keys, values, new_k, new_v, seq_lens):
    batch, kv, group, dim = q.shape
    capacity = keys.shape[1]
    qspec = pl.BlockSpec((1, kv, group, dim), lambda b: (b, 0, 0, 0))
    cache = pl.BlockSpec((1, capacity, kv, dim), lambda b: (b, 0, 0, 0))
    current = pl.BlockSpec((1, kv, dim), lambda b: (b, 0, 0))
    pos = pl.BlockSpec((batch,), lambda b: (0,))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _attention_kernel,
        out_shape=jax.ShapeDtypeStruct(q.shape, F32),
        grid=(batch,),
        in_specs=(qspec, qspec, cache, cache, current, current, pos),
        out_specs=qspec,
        name="gqa_decode",
        **kwargs)(q, gate, keys, values, new_k, new_v, seq_lens)


def gdn_layer(a, conv_state, rec_state, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out):
    batch = a.shape[0]
    nv, dk, dv = rec_state.shape[1:]
    nkq = (w_qkv.shape[1] - nv * dv) // (2 * dk)
    qkv = mm(a, w_qkv)
    window = jnp.concatenate([conv_state, qkv[:, None]], axis=1)                  # [B, 4, C]
    act = jax.nn.silu(jnp.einsum("btc,ct->bc", window, conv_w.astype(F32), precision=HIGHEST))
    q = jnp.repeat(act[:, :nkq * dk].reshape(batch, nkq, dk), nv // nkq, axis=1)
    k = jnp.repeat(act[:, nkq * dk:2 * nkq * dk].reshape(batch, nkq, dk), nv // nkq, axis=1)
    v = act[:, 2 * nkq * dk:].reshape(batch, nv, dv)
    q = l2_norm(q) * dk ** -0.5
    k = l2_norm(k)
    beta = jax.nn.sigmoid(mm(a, w_b))
    decay = jnp.exp(-jnp.exp(a_log) * jax.nn.softplus(mm(a, w_a) + dt_bias))
    if dk == 128 and dv == 128:
        out, rec_new = _recurrence(q, k, v, beta, decay, rec_state)
    else:
        ks = jnp.einsum("bhk,bhkv->bhv", k, rec_state, precision=HIGHEST)
        qs = jnp.einsum("bhk,bhkv->bhv", q, rec_state, precision=HIGHEST)
        v_new = beta[..., None] * (v - decay[..., None] * ks)
        out = decay[..., None] * qs + jnp.sum(q * k, -1)[..., None] * v_new
        rec_new = decay[..., None, None] * rec_state + k[..., :, None] * v_new[..., None, :]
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
        if i % ATTENTION_EVERY == ATTENTION_EVERY - 1:
            qg = mm(a, wq[ia]).reshape(batch, q_heads, 2 * head_dim)
            q = rope(rms_norm(qg[..., :head_dim], q_norm[ia]), seq_lens)
            gate = qg[..., head_dim:]
            k = mm(a, wk[ia]).reshape(batch, kv_heads, head_dim)
            k = rope(rms_norm(k, k_norm[ia]), seq_lens).astype(BF16)
            v = mm(a, wv[ia]).reshape(batch, kv_heads, head_dim).astype(BF16)
            new_k.append(k)
            new_v.append(v)
            if head_dim == 256:
                qg = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
                gate = gate.reshape(batch, kv_heads, group, head_dim)
                attn = _attention(qg, gate, k_cache[ia], v_cache[ia], k, v, seq_lens)
            else:
                keys = jnp.concatenate([k_cache[ia], k[:, None]], axis=1)
                values = jnp.concatenate([v_cache[ia], v[:, None]], axis=1)
                qg = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
                scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32) * head_dim ** -0.5
                p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
                attn = jnp.einsum("bkgc,bckd->bkgd", p.astype(BF16), values, preferred_element_type=F32)
                attn = attn * jax.nn.sigmoid(gate.reshape(batch, kv_heads, group, head_dim))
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
