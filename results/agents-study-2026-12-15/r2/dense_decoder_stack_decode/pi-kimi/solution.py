import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
ROPE_THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
IS_TPU = jax.default_backend() == "tpu"
BK = 512


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=jnp.int32).astype(F32) * 2.0 / x.shape[-1])
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def mm_ref(a, w, layer):
    batch, depth = a.shape
    width = w.shape[2]
    bn = min(1024, width)
    bk = min(BK, depth)
    ab = a.astype(BF16)
    if not IS_TPU:
        parts = []
        for j in range(width // bn):
            acc = jnp.zeros((batch, bn), F32)
            for i in range(depth // bk):
                rhs = w[layer, i * bk:(i + 1) * bk, j * bn:(j + 1) * bn]
                acc += jnp.dot(ab[:, i * bk:(i + 1) * bk], rhs,
                               preferred_element_type=F32)
            parts.append(acc)
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)
    kt = depth // bk
    nt = width // bn
    def scoped(a_buf, out_buf):
        a_buf[...] = ab
        spec = pl.BlockSpec((1, bk, bn),
                            lambda t: (layer, t % kt, t // kt))
        def body(w_buf):
            t = pl.program_id(0)
            i = t % kt
            j = t // kt
            lhs = a_buf[:, pl.ds(i * bk, bk)]
            old = out_buf[:, pl.ds(j * bn, bn)]
            old = jnp.where(i == 0, 0.0, old)
            acc = old + jnp.dot(lhs, w_buf[0], preferred_element_type=F32)
            out_buf[:, pl.ds(j * bn, bn)] = acc
        pltpu.emit_pipeline(body, grid=(kt * nt,), in_specs=[spec])(w)
        return out_buf[...]
    return pl.run_scoped(scoped, pltpu.VMEM((batch, depth), BF16),
                         pltpu.VMEM((batch, width), F32))


def kernel(x_ref, seq_ref, kc_ref, vc_ref, an_ref, fn_ref, final_ref,
           wq_ref, wk_ref, wv_ref, wo_ref, wg_ref, wu_ref, wd_ref,
           out_ref, newk_ref, newv_ref):
    layers, batch, capacity, kv_heads, head_dim = kc_ref.shape
    q_heads = wq_ref.shape[2] // head_dim
    group = q_heads // kv_heads
    seq = seq_ref[...]
    visible = jnp.arange(capacity)[None, :] < seq[:, None]

    def layer_loop(l, h):
        a = rms_norm(h, an_ref[l])
        q = rope(mm_ref(a, wq_ref, l).reshape(batch, q_heads, head_dim), seq)
        k = rope(mm_ref(a, wk_ref, l).reshape(batch, kv_heads, head_dim), seq).astype(BF16)
        v = mm_ref(a, wv_ref, l).reshape(batch, kv_heads, head_dim).astype(BF16)
        newk_ref[l] = k
        newv_ref[l] = v
        qg = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
        scores = jnp.einsum("bkgd,bckd->bkgc", qg, kc_ref[l], preferred_element_type=F32)
        scores = scores * (head_dim ** -0.5)
        new_scores = jnp.einsum("bkgd,bkd->bkg", qg, k, preferred_element_type=F32)
        new_scores = new_scores[..., None] * (head_dim ** -0.5)
        scores = jnp.concatenate([jnp.where(visible[:, None, None, :], scores, -jnp.inf), new_scores], axis=-1)
        p = jax.nn.softmax(scores, axis=-1).astype(BF16)
        attn = jnp.einsum("bkgc,bckd->bkgd", p[..., :capacity], vc_ref[l], preferred_element_type=F32)
        attn = attn + p[..., capacity:].astype(F32) * v.astype(F32)[:, :, None, :]
        h = h + mm_ref(attn.reshape(batch, q_heads * head_dim), wo_ref, l)
        f = rms_norm(h, fn_ref[l])
        gate = mm_ref(f, wg_ref, l)
        up = mm_ref(f, wu_ref, l)
        h = h + mm_ref(jax.nn.silu(gate) * up, wd_ref, l)
        return h

    h = x_ref[...].astype(F32)
    for l in range(layers):
        h = layer_loop(l, h)
    out_ref[...] = rms_norm(h, final_ref[...])


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    layers, batch, _, kv_heads, head_dim = k_cache.shape
    shapes = (jax.ShapeDtypeStruct((batch, x.shape[1]), F32),
              jax.ShapeDtypeStruct((layers, batch, kv_heads, head_dim), BF16),
              jax.ShapeDtypeStruct((layers, batch, kv_heads, head_dim), BF16))
    kwargs = {}
    if not IS_TPU:
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(kernel, out_shape=shapes,
                          compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
                          **kwargs)(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
                                    wq, wk, wv, wo, w_gate, w_up, w_down)
