"""Dense decoder stack verify: Pallas weight-streaming matmuls with an exact 3-way bf16 split of the
float32 activations (hi/mid/lo stacked along rows -> ONE bf16 MXU pass per weight tile, summed in f32),
fused SwiGLU, and an LM head with fused argmax (logits never hit HBM)."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
ROPE_THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST
VMEM_LIMIT = 56 * 1024 * 1024


def _interp():
    return {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}


def _params(sem):
    return pltpu.CompilerParams(dimension_semantics=sem, vmem_limit_bytes=VMEM_LIMIT)


def _split3(a):
    """f32 [M, k] -> bf16 [3M, k] with hi + mid + lo == a (to f32 precision)."""
    hi = a.astype(BF16).astype(F32)
    r = a - hi
    mid = r.astype(BF16).astype(F32)
    lo = r - mid
    return jnp.concatenate([hi, mid, lo], axis=0).astype(BF16)


def _mm3(s, w, m):
    r = jnp.dot(s, w, preferred_element_type=F32)
    return r[:m] + r[m:2 * m] + r[2 * m:]


def _wspec(shape, index_map, steps):
    """Weight stream block (double-buffered; this Pallas only supports 1 or 2 buffers)."""
    return pl.BlockSpec(shape, index_map)


def _pick(n, cands):
    for c in cands:
        if n % c == 0:
            return c
    return n


# ----------------------------------------------------------------------------------------------
# K-tiled projection: outs[i] = init[i] + prologue(a...) @ ws[i], accumulated over K tiles.
# ----------------------------------------------------------------------------------------------
def ktiled(a_list, ws, layer, inits, tk, prologue=None):
    """ws are full [L, K, N] stacks; the layer is chosen in the index_map (no HBM slice copy)."""
    m, k_dim = a_list[0].shape
    nk = k_dim // tk
    na, nw = len(a_list), len(ws)
    has_init = [i is not None for i in inits]
    init_arrays = [i for i in inits if i is not None]

    def kernel(*refs):
        a_refs = refs[:na]
        w_refs = refs[na:na + nw]
        i_refs = refs[na + nw:na + nw + len(init_arrays)]
        o_refs = refs[na + nw + len(init_arrays):]
        kk = pl.program_id(0)

        @pl.when(kk == 0)
        def _():
            it = iter(i_refs)
            for o, hi in zip(o_refs, has_init):
                o[...] = next(it)[...] if hi else jnp.zeros(o.shape, F32)

        av = [r[...] for r in a_refs]
        a = prologue(*av) if prologue is not None else av[0]
        s = _split3(a)
        for w, o in zip(w_refs, o_refs):
            o[...] += _mm3(s, w[...], m)

    in_specs = ([pl.BlockSpec((m, tk), lambda k: (0, k)) for _ in a_list]
                + [_wspec((None, tk, w.shape[2]), lambda k: (layer, k, 0), nk) for w in ws]
                + [pl.BlockSpec(i.shape, lambda k: (0, 0)) for i in init_arrays])
    out_specs = [pl.BlockSpec((m, w.shape[2]), lambda k: (0, 0)) for w in ws]
    out_shape = [jax.ShapeDtypeStruct((m, w.shape[2]), F32) for w in ws]
    return pl.pallas_call(
        kernel, grid=(nk,), in_specs=in_specs, out_specs=out_specs, out_shape=out_shape,
        compiler_params=_params(("arbitrary",)), **_interp(),
    )(*a_list, *ws, *init_arrays)


# ----------------------------------------------------------------------------------------------
# N-tiled fused SwiGLU: silu(f @ wg) * (f @ wu)
# ----------------------------------------------------------------------------------------------
def swiglu(f, wg, wu, layer, tn):
    m, k_dim = f.shape
    n = wg.shape[2]

    def kernel(f_ref, g_ref, u_ref, o_ref):
        s = _split3(f_ref[...])
        g = _mm3(s, g_ref[...], m)
        u = _mm3(s, u_ref[...], m)
        o_ref[...] = g * jax.nn.sigmoid(g) * u

    return pl.pallas_call(
        kernel, grid=(n // tn,),
        in_specs=[pl.BlockSpec((m, k_dim), lambda j: (0, 0)),
                  _wspec((None, k_dim, tn), lambda j: (layer, 0, j), n // tn),
                  _wspec((None, k_dim, tn), lambda j: (layer, 0, j), n // tn)],
        out_specs=pl.BlockSpec((m, tn), lambda j: (0, j)),
        out_shape=jax.ShapeDtypeStruct((m, n), F32),
        compiler_params=_params(("parallel",)), **_interp(),
    )(f, wg, wu)


# ----------------------------------------------------------------------------------------------
# LM head with fused greedy argmax (lowest id on ties).
# ----------------------------------------------------------------------------------------------
def lm_argmax(hdn, lm_head, tn):
    m, k_dim = hdn.shape
    vocab = lm_head.shape[1]
    nt = pl.cdiv(vocab, tn)

    def kernel(h_ref, w_ref, o_ref, bm_ref, bi_ref):
        j = pl.program_id(0)

        @pl.when(j == 0)
        def _():
            bm_ref[...] = jnp.full(bm_ref.shape, -jnp.inf, F32)
            bi_ref[...] = jnp.zeros(bi_ref.shape, jnp.int32)

        s = _split3(h_ref[...])
        logits = _mm3(s, w_ref[...], m)
        col = j * tn + jax.lax.broadcasted_iota(jnp.int32, logits.shape, 1)
        logits = jnp.where(col < vocab, logits, -jnp.inf)
        mx = jnp.max(logits, axis=1, keepdims=True)
        idx = jnp.min(jnp.where(logits == mx, col, jnp.int32(2 ** 30)), axis=1, keepdims=True)
        better = mx > bm_ref[...]
        bi_ref[...] = jnp.where(better, jnp.broadcast_to(idx, bi_ref.shape), bi_ref[...])
        bm_ref[...] = jnp.where(better, jnp.broadcast_to(mx, bm_ref.shape), bm_ref[...])

        @pl.when(j == nt - 1)
        def _():
            o_ref[...] = bi_ref[...]

    out = pl.pallas_call(
        kernel, grid=(nt,),
        in_specs=[pl.BlockSpec((m, k_dim), lambda j: (0, 0)),
                  _wspec((k_dim, tn), lambda j: (0, j), nt)],
        out_specs=pl.BlockSpec((m, 128), lambda j: (0, 0)),
        out_shape=jax.ShapeDtypeStruct((m, 128), jnp.int32),
        scratch_shapes=[pltpu.VMEM((m, 128), F32), pltpu.VMEM((m, 128), jnp.int32)],
        compiler_params=_params(("arbitrary",)), **_interp(),
    )(hdn, lm_head)
    return out[:, 0]


# ----------------------------------------------------------------------------------------------
def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1])
    angle = positions[..., None, None].astype(F32) * inv_freq
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def es(spec, a, b):
    return jnp.einsum(spec, a, b, precision=HIGHEST, preferred_element_type=F32)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    rows, hidden = x.shape[1], x.shape[2]
    q_dim, kv_dim = wq.shape[2], wk.shape[2]
    inter = w_gate.shape[2]
    q_heads = q_dim // head_dim
    group = q_heads // kv_heads
    m = batch * rows
    mp = max(16, -(-m // 16) * 16)

    positions = seq_lens[:, None] + jnp.arange(rows)[None, :]                    # [B, Q]
    cached = jnp.arange(capacity)[None, :] < seq_lens[:, None]                    # [B, C]
    cmask = cached[:, None, None, None, :]                                        # [B,1,1,1,C]
    causal = jnp.tril(jnp.ones((rows, rows), bool))[None, None, None]             # [1,1,1,Q,Q]
    scale = head_dim ** -0.5

    tk_qkv = _pick(hidden, (512, 256, 128))
    tk_o = _pick(q_dim, (512, 256, 128))
    tk_d = _pick(inter, (1024, 512, 256, 128))
    tn_ffn = _pick(inter, (512, 256, 128))
    vocab = lm_head.shape[1]
    tn_lm = vocab if vocab <= 2048 else 2048

    h = jnp.zeros((mp, hidden), F32).at[:m].set(x.reshape(m, hidden).astype(F32))
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q, k, v = ktiled([a], [wq, wk, wv], l, [None, None, None], tk_qkv)
        q = rope(q[:m].reshape(batch, rows, q_heads, head_dim), positions)
        k = rope(k[:m].reshape(batch, rows, kv_heads, head_dim), positions).astype(BF16)
        v = v[:m].reshape(batch, rows, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        qg = (q * scale).reshape(batch, rows, kv_heads, group, head_dim)
        s_c = es("btkgd,bckd->bkgtc", qg, k_cache[l])
        s_n = es("btkgd,bckd->bkgtc", qg, k)
        s_c = jnp.where(cmask, s_c, -jnp.inf)
        s_n = jnp.where(causal, s_n, -jnp.inf)
        mx = jnp.maximum(jnp.max(s_c, axis=-1, keepdims=True), jnp.max(s_n, axis=-1, keepdims=True))
        p_c = jnp.exp(s_c - mx)
        p_n = jnp.exp(s_n - mx)
        denom = jnp.sum(p_c, axis=-1, keepdims=True) + jnp.sum(p_n, axis=-1, keepdims=True)
        attn = es("bkgtc,bckd->btkgd", p_c, v_cache[l]) + es("bkgtc,bckd->btkgd", p_n, v)
        attn = attn / jnp.moveaxis(denom, -2, 1)
        attn = jnp.zeros((mp, q_dim), F32).at[:m].set(attn.reshape(m, q_dim))
        (h,) = ktiled([attn], [wo], l, [h], tk_o)

        f = rms_norm(h, ffn_norm[l])
        act = swiglu(f, w_gate, w_up, l, tn_ffn)
        (h,) = ktiled([act], [w_down], l, [h], tk_d)

    hid = rms_norm(h, final_norm)
    tokens = lm_argmax(hid, lm_head, tn_lm)
    hidden_out = hid[:m].reshape(batch, rows, hidden)
    return hidden_out, tokens[:m].reshape(batch, rows), jnp.stack(new_k), jnp.stack(new_v)
