"""MoE decoder stack, one decode token.

Every float32-activation x bf16-weight matmul is done as three bf16 MXU passes stacked along rows:
the activation is split exactly into hi + mid + lo bf16 parts (24 mantissa bits), each multiplied by
the (exact) bf16 weight with float32 accumulation. That is float32 precision at the cost of one
weight read and one bf16 matmul with 3x the rows.

The MoE FFN is a Pallas kernel that streams only the experts some token picked (unique expert ids via
scalar prefetch drive the BlockSpec index maps), computing all tokens against each streamed expert with
a dense per-token combine weight (zero for tokens that did not pick it).
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
ROPE_THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1])
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def hi_bits(x):
    """Top 8 significand bits of float32 x, by truncation (exactly bf16-representable).

    Bit masking instead of an f32->bf16->f32 convert pair, which XLA may elide (excess precision).
    """
    i = jax.lax.bitcast_convert_type(x, jnp.int32) & jnp.int32(-65536)
    return jax.lax.bitcast_convert_type(i, F32)


def split3_f32(x):
    """x == a + b + c exactly, each part bf16-representable (8 + 8 + 8 significand bits)."""
    a = hi_bits(x)
    r = x - a
    b = hi_bits(r)
    return a, b, r - b


def split3(x):
    return tuple(t.astype(BF16) for t in split3_f32(x))


def mm3(x, w):
    """float32 x [M, K] @ bf16 w [K, N] at float32 precision."""
    m = x.shape[0]
    xs = jnp.concatenate(split3(x), axis=0)
    y = jnp.dot(xs, w, preferred_element_type=F32)
    return (y[:m] + y[m:2 * m]) + y[2 * m:]


# ----------------------------------------------------------------------------- MoE kernel

def _moe_kernel(ids_ref, n_ref, x_ref, cw_ref, g_ref, u_ref, d_ref, o_ref, *, bp, n_experts):
    s = pl.program_id(0)
    c = pl.program_id(1)

    @pl.when((s == 0) & (c == 0))
    def _():
        o_ref[...] = jnp.zeros_like(o_ref)

    @pl.when(s < n_ref[0])
    def _():
        xs = x_ref[...]                                   # (3bp, H) bf16
        g = jnp.dot(xs, g_ref[0, 0], preferred_element_type=F32)
        u = jnp.dot(xs, u_ref[0, 0], preferred_element_type=F32)
        g = (g[:bp] + g[bp:2 * bp]) + g[2 * bp:]
        u = (u[:bp] + u[bp:2 * bp]) + u[2 * bp:]
        e = ids_ref[s]
        cw = cw_ref[...]                                  # (bp, E) f32
        lane = jax.lax.broadcasted_iota(jnp.int32, cw.shape, 1)
        wcol = jnp.sum(jnp.where(lane == e, cw, 0.0), axis=1, keepdims=True)
        act = (g * jax.nn.sigmoid(g)) * u * wcol          # (bp, ti) f32
        acts = jnp.concatenate(split3_f32(act), axis=0).astype(BF16)
        y = jnp.dot(acts, d_ref[0, 0], preferred_element_type=F32)
        o_ref[...] += (y[:bp] + y[bp:2 * bp]) + y[2 * bp:]


def moe_ffn(layer, f, ids, weights, w_gate, w_up, w_down):
    """f: (B, H) f32; ids/weights: (B, k). Returns (B, H) f32."""
    batch, hidden = f.shape
    _, n_experts, _, inter = w_gate.shape
    k_top = ids.shape[1]
    bp = max(16, -(-batch // 16) * 16)
    emax = min(n_experts, batch * k_top)
    ti = 384 if inter % 384 == 0 and inter > 384 else inter
    nc = inter // ti

    onehot = jax.nn.one_hot(ids, n_experts, dtype=F32)           # (B, k, E)
    cw = jnp.sum(onehot * weights[..., None], axis=1)            # (B, E)
    present = jnp.sum(onehot, axis=(0, 1)) > 0
    n = jnp.sum(present.astype(jnp.int32))
    nz = jnp.nonzero(present, size=emax, fill_value=0)[0].astype(jnp.int32)
    last = nz[n - 1]
    sel = jnp.where(jnp.arange(emax) < n, nz, last).astype(jnp.int32)

    fp = jnp.zeros((bp, hidden), F32).at[:batch].set(f)
    cwp = jnp.zeros((bp, n_experts), F32).at[:batch].set(cw)
    xs = jnp.concatenate(split3(fp), axis=0)                     # (3bp, H) bf16

    def cidx(s, c, n_ref):
        return jnp.where(s < n_ref[0], c, nc - 1)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(emax, nc),
        in_specs=[
            pl.BlockSpec((3 * bp, hidden), lambda s, c, ids_r, n_r: (0, 0)),
            pl.BlockSpec((bp, n_experts), lambda s, c, ids_r, n_r: (0, 0)),
            pl.BlockSpec((1, 1, hidden, ti),
                         lambda s, c, ids_r, n_r: (layer, ids_r[s], 0, cidx(s, c, n_r))),
            pl.BlockSpec((1, 1, hidden, ti),
                         lambda s, c, ids_r, n_r: (layer, ids_r[s], 0, cidx(s, c, n_r))),
            pl.BlockSpec((1, 1, ti, hidden),
                         lambda s, c, ids_r, n_r: (layer, ids_r[s], cidx(s, c, n_r), 0)),
        ],
        out_specs=pl.BlockSpec((bp, hidden), lambda s, c, ids_r, n_r: (0, 0)),
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_moe_kernel, bp=bp, n_experts=n_experts),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((bp, hidden), F32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(sel, n.reshape(1), xs, cwp, w_gate, w_up, w_down)
    return out[:batch]


# ----------------------------------------------------------------------------- stack

def run(x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    k_top = topk_slots.shape[0]
    kvd = kv_heads * head_dim
    scale = head_dim ** -0.5

    kc_all = k_cache.reshape(layers, batch, capacity, kvd)
    vc_all = v_cache.reshape(layers, batch, capacity, kvd)
    kvmap = jnp.arange(q_heads) // group                                   # (QH,)
    head_sel = jax.nn.one_hot(kvmap, kv_heads, dtype=F32)                  # (QH, KV)
    visible = jnp.arange(capacity)[None, None, :] < seq_lens[:, None, None]  # (B, 1, C)

    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        xs = jnp.concatenate(split3(a), axis=0)

        def proj(w):
            y = jnp.dot(xs, w, preferred_element_type=F32)
            return (y[:batch] + y[batch:2 * batch]) + y[2 * batch:]

        q = rms_norm(proj(wq[l]).reshape(batch, q_heads, head_dim), q_norm[l])
        k = rms_norm(proj(wk[l]).reshape(batch, kv_heads, head_dim), k_norm[l])
        q = rope(q, seq_lens)
        k = rope(k, seq_lens).astype(BF16)
        v = proj(wv[l]).reshape(batch, kv_heads, head_dim).astype(BF16)
        k, v = jax.lax.optimization_barrier((k, v))   # attend to the bf16-rounded K/V
        new_k.append(k)
        new_v.append(v)
        kf = k.astype(F32)[:, kvmap]                                       # (B, QH, D)
        vf = v.astype(F32)[:, kvmap]

        # Block-diagonal queries against the (B, C, KV*D) cache view: no cache transpose or copy.
        qbd = (q[:, :, None, :] * head_sel[None, :, :, None]).reshape(batch, q_heads, kvd)
        qs = jnp.concatenate(split3(qbd), axis=1)                          # (B, 3QH, KVD)
        sc = jnp.einsum("bme,bce->bmc", qs, kc_all[l], preferred_element_type=F32)
        sc = ((sc[:, :q_heads] + sc[:, q_heads:2 * q_heads]) + sc[:, 2 * q_heads:]) * scale
        sc = jnp.where(visible, sc, -jnp.inf)
        s_new = jnp.sum(q * kf, axis=-1) * scale                           # (B, QH)
        m = jnp.maximum(jnp.max(sc, axis=-1), s_new)
        p = jnp.exp(sc - m[..., None])
        p_new = jnp.exp(s_new - m)
        denom = jnp.sum(p, axis=-1) + p_new
        ps = jnp.concatenate(split3(p), axis=1)                            # (B, 3QH, C)
        pv = jnp.einsum("bmc,bce->bme", ps, vc_all[l], preferred_element_type=F32)
        pv = (pv[:, :q_heads] + pv[:, q_heads:2 * q_heads]) + pv[:, 2 * q_heads:]
        pv = jnp.sum(pv.reshape(batch, q_heads, kv_heads, head_dim) * head_sel[None, :, :, None], axis=2)
        attn = (pv + p_new[..., None] * vf) / denom[..., None]
        h = h + mm3(attn.reshape(batch, q_heads * head_dim), wo[l])

        f = rms_norm(h, ffn_norm[l])
        probs = jax.nn.softmax(mm3(f, w_router[l]), axis=-1)
        weights, ids = jax.lax.top_k(probs, k_top)
        weights = weights / weights.sum(axis=-1, keepdims=True)
        h = h + moe_ffn(l, f, ids, weights, w_gate, w_up, w_down)

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
