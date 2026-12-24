import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
BLOCK = 256


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def rope(x, positions):
    dim = x.shape[-1]
    j = jnp.arange(0, dim, 2, dtype=F32)
    freq = 1.0 / (THETA ** (j / dim))
    angle = positions.astype(F32)[..., None] * freq[None, None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = dim // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _attention(q, new_k, new_v, seq_lens, k_cache, v_cache):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = q.shape[1]
    group = q_heads // kv_heads
    block = min(BLOCK, capacity)

    def kernel(q_ref, nk_ref, nv_ref, seq_ref, k_ref, v_ref, out_ref, kbuf, vbuf, sem):
        b = pl.program_id(0)
        n = seq_ref[b]
        q_all = q_ref[0]
        nv_all = nv_ref[0]
        nk_all = nk_ref[0]
        # The new token is always visible and is the initial softmax entry.
        ms = []
        for h in range(kv_heads):
            qh = q_all[h * group:(h + 1) * group].astype(F32)
            kh = nk_all[h].astype(F32)
            score = jnp.sum(qh * kh[None, :], axis=-1)
            score = (score.astype(BF16) * (dim ** -0.5)).astype(BF16).astype(F32)
            ms.append(score)
        m = jnp.concatenate(ms)
        l = jnp.ones((q_heads,), dtype=F32)
        acc = jnp.repeat(nv_all, group, axis=0).astype(F32)

        num_blocks = jnp.maximum(1, (n + block - 1) // block)

        def start_copy(i):
            buf = i % 2
            start = i * block
            pltpu.async_copy(k_ref.at[b, pl.ds(start, block), :, :],
                             kbuf.at[buf], sem.at[buf])
            pltpu.async_copy(v_ref.at[b, pl.ds(start, block), :, :],
                             vbuf.at[buf], sem.at[buf])

        def wait_copy(i):
            buf = i % 2
            start = i * block
            pltpu.make_async_copy(k_ref.at[b, pl.ds(start, block), :, :],
                                  kbuf.at[buf], sem.at[buf]).wait()
            pltpu.make_async_copy(v_ref.at[b, pl.ds(start, block), :, :],
                                  vbuf.at[buf], sem.at[buf]).wait()

        start_copy(0)

        def body(i, state):
            m, l, acc = state
            start = i * block
            buf = i % 2
            jax.lax.cond(i + 1 < num_blocks, lambda: start_copy(i + 1), lambda: None)
            wait_copy(i)
            kb = kbuf[buf]
            vb = vbuf[buf]
            new_ms = []
            new_ls = []
            new_accs = []
            for h in range(kv_heads):
                sl = slice(h * group, (h + 1) * group)
                qh = q_all[sl]
                kh = kb[:, h, :]
                vh = vb[:, h, :]
                scores = jnp.dot(qh, kh.T, preferred_element_type=F32)
                scores = (scores.astype(BF16) * (dim ** -0.5)).astype(BF16).astype(F32)
                valid = (start + jnp.arange(block)) < n
                scores = jnp.where(valid[None, :], scores, -jnp.inf)
                old_m = m[sl]
                old_l = l[sl]
                old_acc = acc[sl]
                next_m = jnp.maximum(old_m, jnp.max(scores, axis=-1))
                alpha = jnp.exp(old_m - next_m)
                p = jnp.exp(scores - next_m[:, None])
                next_l = old_l * alpha + jnp.sum(p, axis=-1)
                next_acc = old_acc * alpha[:, None] + jnp.dot(
                    p.astype(BF16), vh, preferred_element_type=F32)
                new_ms.append(next_m)
                new_ls.append(next_l)
                new_accs.append(next_acc)
            return jnp.concatenate(new_ms), jnp.concatenate(new_ls), jnp.concatenate(new_accs)

        m, l, acc = jax.lax.fori_loop(0, num_blocks, body, (m, l, acc))
        out_ref[0] = (acc / l[:, None]).astype(BF16)

    out_shape = jax.ShapeDtypeStruct((batch, q_heads, dim), BF16)
    specs = [
        pl.BlockSpec((1, q_heads, dim), lambda b: (b, 0, 0)),
        pl.BlockSpec((1, kv_heads, dim), lambda b: (b, 0, 0)),
        pl.BlockSpec((1, kv_heads, dim), lambda b: (b, 0, 0)),
        pl.BlockSpec((batch,), lambda b: (0,)),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid=(batch,),
        in_specs=specs,
        out_specs=pl.BlockSpec((1, q_heads, dim), lambda b: (b, 0, 0)),
        scratch_shapes=(pltpu.VMEM((2, block, kv_heads, dim), BF16),
                        pltpu.VMEM((2, block, kv_heads, dim), BF16),
                        pltpu.SemaphoreType.DMA((2,))),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        name="streaming_gqa_decode",
    )(q, new_k, new_v, seq_lens, k_cache, v_cache)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, 1, q_heads, dim)
    k = mm(a, wk).reshape(batch, 1, kv_heads, dim)
    v = mm(a, wv).reshape(batch, kv_heads, dim)
    q = rope(rms_norm(q, q_norm), positions)[:, 0]
    k = rope(rms_norm(k, k_norm), positions)[:, 0]
    attn = _attention(q, k, v, seq_lens, k_cache, v_cache)
    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
