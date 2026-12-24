import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = 1000000.0 ** (-jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1])
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def mm(a, w):
    return jnp.dot(a, w, precision=HIGHEST, preferred_element_type=F32)


def es(spec, a, b):
    return jnp.einsum(spec, a, b, precision=HIGHEST, preferred_element_type=F32)


def expert_kernel(f_ref, ids_ref, wg_ref, wu_ref, wd_ref, out_ref, tile_ref, sem_ref):
    slot = pl.program_id(0)
    expert = ids_ref[slot]
    width = wg_ref.shape[2]
    hidden = wg_ref.shape[1]
    acts = []
    for i in range(width // 128):
        gate = jnp.zeros((8, 128), F32)
        up = jnp.zeros((8, 128), F32)
        steps = 2 * (hidden // 128)
        desc = pltpu.async_copy(wg_ref.at[expert, pl.ds(0, 128), pl.ds(i * 128, 128)], tile_ref.at[0], sem_ref.at[0])
        for step in range(steps):
            j = (step // 2) * 128
            if step + 1 < steps:
                next_ref = wg_ref if step % 2 else wu_ref
                next_j = ((step + 1) // 2) * 128
                next_desc = pltpu.async_copy(
                    next_ref.at[expert, pl.ds(next_j, 128), pl.ds(i * 128, 128)], tile_ref.at[(step + 1) % 2],
                    sem_ref.at[(step + 1) % 2])
            desc.wait()
            fv = f_ref[:, pl.ds(j, 128)]
            if step % 2:
                up += jnp.dot(fv, tile_ref[step % 2], precision=HIGHEST, preferred_element_type=F32)
            else:
                gate += jnp.dot(fv, tile_ref[step % 2], precision=HIGHEST, preferred_element_type=F32)
            if step + 1 < steps:
                desc = next_desc
        acts.append(jax.nn.silu(gate) * up)
    for j in range(hidden // 128):
        y = jnp.zeros((8, 128), F32)
        desc = pltpu.async_copy(wd_ref.at[expert, pl.ds(0, 128), pl.ds(j * 128, 128)], tile_ref.at[0], sem_ref.at[0])
        for i in range(width // 128):
            if i + 1 < width // 128:
                next_desc = pltpu.async_copy(
                    wd_ref.at[expert, pl.ds((i + 1) * 128, 128), pl.ds(j * 128, 128)], tile_ref.at[(i + 1) % 2],
                    sem_ref.at[(i + 1) % 2])
            desc.wait()
            y += jnp.dot(acts[i], tile_ref[i % 2], precision=HIGHEST, preferred_element_type=F32)
            if i + 1 < width // 128:
                desc = next_desc
        out_ref[slot, pl.ds(j * 128, 128)] = y[0]


def sparse_experts_b1(f, ids, wg, wu, wd):
    hidden = f.shape[1]
    slots = ids.shape[1]
    f8 = jnp.broadcast_to(f, (8, hidden))
    shape = jax.ShapeDtypeStruct((slots, hidden), F32)
    specs = [pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM)] + [
        pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(3)]
    scratch = [pltpu.VMEM((2, 128, 128), BF16), pltpu.SemaphoreType.DMA((2,))]
    if jax.default_backend() == "tpu":
        y = pl.pallas_call(expert_kernel, out_shape=shape, grid=(slots,), in_specs=specs,
                           scratch_shapes=scratch)(f8, ids[0], wg, wu, wd)
    else:
        y = pl.pallas_call(expert_kernel, out_shape=shape, grid=(slots,), in_specs=specs,
                           scratch_shapes=scratch, interpret=pltpu.InterpretParams())(f8, ids[0], wg, wu, wd)
    return y


def run(x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    k_top = topk_slots.shape[0]
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = rms_norm(mm(a, wq[l]).reshape(batch, q_heads, head_dim), q_norm[l])
        k = rms_norm(mm(a, wk[l]).reshape(batch, kv_heads, head_dim), k_norm[l])
        q = rope(q, seq_lens)
        k = rope(k, seq_lens).astype(BF16)
        v = mm(a, wv[l]).reshape(batch, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        keys = jnp.concatenate([k_cache[l], k[:, None]], axis=1)
        values = jnp.concatenate([v_cache[l], v[:, None]], axis=1)
        qg = q.reshape(batch, kv_heads, group, head_dim)
        scores = es("bkgd,bckd->bkgc", qg, keys) * head_dim ** -0.5
        p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
        attn = es("bkgc,bckd->bkgd", p, values)
        h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[l])

        f = rms_norm(h, ffn_norm[l])
        probs = jax.nn.softmax(mm(f, w_router[l]), axis=-1)
        weights, ids = jax.lax.top_k(probs, k_top)
        weights = weights / weights.sum(axis=-1, keepdims=True)
        if batch >= 8:
            # At these batches, one dense weight stream beats repeated per-token expert gathers.
            gate = es("bh,ehi->bei", f, w_gate[l])
            up = es("bh,ehi->bei", f, w_up[l])
            y = es("bei,eih->beh", jax.nn.silu(gate) * up, w_down[l])
            selected = jnp.sum(jax.nn.one_hot(ids, w_gate.shape[1], dtype=F32) * weights[..., None], axis=1)
            h = h + jnp.einsum("be,beh->bh", selected, y, precision=HIGHEST,
                               preferred_element_type=F32)
        elif batch == 1 and w_gate.shape[2] >= 2048:
            y = sparse_experts_b1(f, ids, w_gate[l], w_up[l], w_down[l])
            h = h + weights[0] @ y
        else:
            gate = es("bh,bkhi->bki", f, w_gate[l][ids])
            up = es("bh,bkhi->bki", f, w_up[l][ids])
            y = es("bki,bkih->bkh", jax.nn.silu(gate) * up, w_down[l][ids])
            h = h + jnp.einsum("bk,bkh->bh", weights, y, precision=HIGHEST)

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
