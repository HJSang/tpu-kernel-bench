import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
F32 = jnp.float32
BF16 = jnp.bfloat16


def _kernel(xr, sr, kcr, vcr, anr, fnr, finalr, wqr, wkr, wvr, wor, wgr, wur, wdr,
            hiddenr, newkr, newvr, *t):
    t = dict(zip(('x', 'seq', 'h', 'a', 'norm', 'qf', 'kf', 'vf', 'qg', 'know', 'vnow',
                  'selfs', 'scores', 'p', 'ps', 'attn', 'kt', 'vt', 'wq', 'wg', 'wu', 'wd',
                  'kt2', 'vt2', 'wq2', 'wg2', 'wu2', 'wd2', 'sem', 'sem0', 'sem1'), t))
    L, B, C, KVH, D = kcr.shape
    H = xr.shape[1]
    QD = wqr.shape[2]
    KVD = wkr.shape[2]
    I = wgr.shape[2]
    QH = QD // D
    G = QH // KVH
    WT = 512 if KVD == 512 else 128
    sem = t['sem']

    def cp(src, dst):
        pltpu.async_copy(src, dst, sem).wait()

    def pipe1(count, src, bufs, compute):
        sems = (t['sem0'], t['sem1'])
        pltpu.async_copy(src(0), bufs[0], sems[0])
        def body(j, _):
            i = 2 * j
            pltpu.make_async_copy(src(i), bufs[0], sems[0]).wait()
            pltpu.async_copy(src(i + 1), bufs[1], sems[1])
            compute(i, bufs[0])
            pltpu.make_async_copy(src(i + 1), bufs[1], sems[1]).wait()
            def prefetch(_):
                pltpu.async_copy(src(i + 2), bufs[0], sems[0])
                return None
            jax.lax.cond(i + 2 < count, prefetch, lambda _: None, None)
            compute(i + 1, bufs[1])
            return None
        jax.lax.fori_loop(0, count // 2, body, None)
        if count % 2:
            i = count - 1
            pltpu.make_async_copy(src(i), bufs[0], sems[0]).wait()
            compute(i, bufs[0])

    def pipe3(count, srcs, bufs, compute):
        sems = (t['sem0'], t['sem1'])
        for r in range(3):
            pltpu.async_copy(srcs[r](0), bufs[r][0], sems[0])
        def body(j, _):
            i = 2 * j
            for r in range(3):
                pltpu.make_async_copy(srcs[r](i), bufs[r][0], sems[0]).wait()
            for r in range(3):
                pltpu.async_copy(srcs[r](i + 1), bufs[r][1], sems[1])
            compute(i, tuple(b[0] for b in bufs))
            for r in range(3):
                pltpu.make_async_copy(srcs[r](i + 1), bufs[r][1], sems[1]).wait()
            def prefetch(_):
                for r in range(3):
                    pltpu.async_copy(srcs[r](i + 2), bufs[r][0], sems[0])
                return None
            jax.lax.cond(i + 2 < count, prefetch, lambda _: None, None)
            compute(i + 1, tuple(b[1] for b in bufs))
            return None
        jax.lax.fori_loop(0, count // 2, body, None)
        if count % 2:
            i = count - 1
            for r in range(3):
                pltpu.make_async_copy(srcs[r](i), bufs[r][0], sems[0]).wait()
            compute(i, tuple(b[0] for b in bufs))

    cp(xr, t['x'])
    cp(sr, t['seq'])
    h = t['h']
    h[...] = jnp.pad(t['x'][...].astype(F32), ((0, 8 - B), (0, 0)))
    pos = jnp.pad(t['seq'][...].astype(F32), (0, 8 - B))
    inv = 500000.0 ** (-jnp.arange(D // 2, dtype=jnp.int32).astype(F32) * 2.0 / D)
    angle = pos[:, None] * inv[None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)

    def norm(weight):
        return h[...] * jax.lax.rsqrt(jnp.mean(h[...] * h[...], axis=1, keepdims=True) + EPS) * weight[None, :]

    def rope(z):
        z1, z2 = z[..., :D // 2], z[..., D // 2:]
        co, si = cos[:, None, :], sin[:, None, :]
        return jnp.concatenate([z1 * co - z2 * si, z2 * co + z1 * si], axis=-1)

    for l in range(L):
        cp(anr.at[l], t['norm'])
        t['a'][...] = norm(t['norm'][...]).astype(BF16)
        # Q, K and V projections.
        def q_compute(i, wt):
            n = i * WT
            t['qf'].at[:, pl.ds(n, WT)].set(jnp.dot(t['a'][...], wt[...], preferred_element_type=F32))
        pipe1(QD // WT, lambda i: wqr.at[l, :, pl.ds(i * WT, WT)],
              (t['wq'], t['wq2']), q_compute)
        def k_compute(i, wt):
            n = i * WT
            t['kf'].at[:, pl.ds(n, WT)].set(jnp.dot(t['a'][...], wt[...], preferred_element_type=F32))
        pipe1(KVD // WT, lambda i: wkr.at[l, :, pl.ds(i * WT, WT)],
              (t['wq'], t['wq2']), k_compute)
        def v_compute(i, wt):
            n = i * WT
            t['vf'].at[:, pl.ds(n, WT)].set(jnp.dot(t['a'][...], wt[...], preferred_element_type=F32))
        pipe1(KVD // WT, lambda i: wvr.at[l, :, pl.ds(i * WT, WT)],
              (t['wq'], t['wq2']), v_compute)
        q = rope(t['qf'][...].reshape(8, QH, D)).astype(BF16)
        k = rope(t['kf'][...].reshape(8, KVH, D)).astype(BF16)
        v = t['vf'][...].reshape(8, KVH, D).astype(BF16)
        newkr[l] = k[:B]
        newvr[l] = v[:B]
        t['qg'][...] = jnp.pad(q.reshape(8, KVH, G, D), ((0, 0), (0, 0), (0, 8 - G), (0, 0)))
        t['know'][...] = k
        t['vnow'][...] = v
        ss = jnp.sum(t['qg'][...].astype(F32) * k[:, :, None, :].astype(F32), axis=-1) * (D ** -0.5)
        t['selfs'][...] = ss

        # Scores for all cached positions. Each K tile is shared by all KV heads.
        def score_b(b, _):
            def compute(ci, kt):
                def score_kv(kv, _):
                    keys = kt.at[:, kv, :][...]
                    sc = jnp.dot(t['qg'][b, kv], keys.T, preferred_element_type=F32) * (D ** -0.5)
                    t['scores'].at[b, kv, :, pl.ds(ci * 128, 128)].set(sc)
                    return None
                jax.lax.fori_loop(0, KVH, score_kv, None)
            pipe1(C // 128, lambda ci: kcr.at[l, b, pl.ds(ci * 128, 128)],
                  (t['kt'], t['kt2']), compute)
            return None
        jax.lax.fori_loop(0, B, score_b, None)

        cols = jnp.arange(C)[None, None, None, :]
        valid = cols < pos[:, None, None, None]
        masked = jnp.where(valid, t['scores'][...], -jnp.inf)
        mx = jnp.maximum(jnp.max(masked, axis=-1), ss)
        ex = jnp.where(valid, jnp.exp(masked - mx[..., None]), 0.0)
        se = jnp.exp(ss - mx)
        den = jnp.sum(ex, axis=-1) + se
        t['p'][...] = (ex / den[..., None]).astype(BF16)
        t['ps'][...] = (se / den).astype(BF16)
        t['attn'][...] = jnp.zeros((8, KVH, 8, D), F32)

        def value_b(b, _):
            def compute(ci, vt):
                def value_kv(kv, _):
                    vals = vt.at[:, kv, :][...]
                    av = jnp.dot(t['p'][b, kv, :, pl.ds(ci * 128, 128)], vals, preferred_element_type=F32)
                    t['attn'].at[b, kv].set(t['attn'][b, kv] + av)
                    return None
                jax.lax.fori_loop(0, KVH, value_kv, None)
            pipe1(C // 128, lambda ci: vcr.at[l, b, pl.ds(ci * 128, 128)],
                  (t['vt'], t['vt2']), compute)
            def self_kv(kv, _):
                av = t['ps'][b, kv][..., None].astype(F32) * t['vnow'][b, kv][None, :].astype(F32)
                t['attn'].at[b, kv].set(t['attn'][b, kv] + av)
                return None
            jax.lax.fori_loop(0, KVH, self_kv, None)
            return None
        jax.lax.fori_loop(0, B, value_b, None)
        t['a'][...] = t['attn'][...][:, :, :G, :].reshape(8, QD).astype(BF16)

        def wo_compute(i, wt):
            n = i * WT
            z = jnp.dot(t['a'][...], wt[...], preferred_element_type=F32)
            t['h'].at[:, pl.ds(n, WT)].set(t['h'].at[:, pl.ds(n, WT)][...] + z)
        pipe1(H // WT, lambda i: wor.at[l, :, pl.ds(i * WT, WT)],
              (t['wq'], t['wq2']), wo_compute)

        cp(fnr.at[l], t['norm'])
        t['a'][...] = norm(t['norm'][...]).astype(BF16)

        def mlp_compute(i, wts):
            gate = jnp.dot(t['a'][...], wts[0][...], preferred_element_type=F32)
            up = jnp.dot(t['a'][...], wts[1][...], preferred_element_type=F32)
            z = (jax.nn.silu(gate) * up).astype(BF16)
            t['h'][...] = t['h'][...] + jnp.dot(z, wts[2][...], preferred_element_type=F32)
        pipe3(I // WT,
              (lambda i: wgr.at[l, :, pl.ds(i * WT, WT)],
               lambda i: wur.at[l, :, pl.ds(i * WT, WT)],
               lambda i: wdr.at[l, pl.ds(i * WT, WT), :]),
              ((t['wg'], t['wg2']), (t['wu'], t['wu2']), (t['wd'], t['wd2'])), mlp_compute)

    cp(finalr, t['norm'])
    hiddenr[...] = norm(t['norm'][...])[:B]


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    L, B, C, KVH, D = k_cache.shape
    H = x.shape[1]
    QD, KVD, I = wq.shape[2], wk.shape[2], w_gate.shape[2]
    QH = QD // D
    WT = 512 if KVD == 512 else 128
    shapes = dict(
        x=pltpu.VMEM((B, H), BF16), seq=pltpu.VMEM((B,), jnp.int32),
        h=pltpu.VMEM((8, H), F32), a=pltpu.VMEM((8, H), BF16), norm=pltpu.VMEM((H,), F32),
        qf=pltpu.VMEM((8, QD), F32), kf=pltpu.VMEM((8, KVD), F32), vf=pltpu.VMEM((8, KVD), F32),
        qg=pltpu.VMEM((8, KVH, 8, D), BF16), know=pltpu.VMEM((8, KVH, D), BF16),
        vnow=pltpu.VMEM((8, KVH, D), BF16), selfs=pltpu.VMEM((8, KVH, 8), F32),
        scores=pltpu.VMEM((8, KVH, 8, C), F32), p=pltpu.VMEM((8, KVH, 8, C), BF16),
        ps=pltpu.VMEM((8, KVH, 8), BF16), attn=pltpu.VMEM((8, KVH, 8, D), F32),
        kt=pltpu.VMEM((128, KVH, D), BF16), vt=pltpu.VMEM((128, KVH, D), BF16),
        wq=pltpu.VMEM((H, WT), BF16), wg=pltpu.VMEM((H, WT), BF16),
        wu=pltpu.VMEM((H, WT), BF16), wd=pltpu.VMEM((WT, H), BF16),
        kt2=pltpu.VMEM((128, KVH, D), BF16), vt2=pltpu.VMEM((128, KVH, D), BF16),
        wq2=pltpu.VMEM((H, WT), BF16), wg2=pltpu.VMEM((H, WT), BF16),
        wu2=pltpu.VMEM((H, WT), BF16), wd2=pltpu.VMEM((WT, H), BF16),
        sem=pltpu.SemaphoreType.DMA, sem0=pltpu.SemaphoreType.DMA, sem1=pltpu.SemaphoreType.DMA)
    shapes = tuple(shapes.values())
    args = (x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
            wq, wk, wv, wo, w_gate, w_up, w_down)
    ins = [pl.BlockSpec(memory_space=pltpu.HBM) for _ in args]
    outs = (jax.ShapeDtypeStruct((B, H), F32), jax.ShapeDtypeStruct((L, B, KVH, D), BF16),
            jax.ShapeDtypeStruct((L, B, KVH, D), BF16))
    return pl.pallas_call(_kernel, out_shape=outs,
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=0, grid=(), in_specs=ins,
            out_specs=[pl.BlockSpec() for _ in outs], scratch_shapes=shapes),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        interpret=pltpu.InterpretParams() if jax.default_backend() != 'tpu' else False)(*args)
