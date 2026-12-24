"""MoE decoder stack, one decode token: bf16-native matmuls + a Pallas expert-streaming kernel.

Precision: every float32 activation is split exactly into three bf16 pieces (hi + mid + lo == a in
float32), so `a @ W` with a bf16 `W` is three exact bf16 x bf16 products accumulated in float32: full
float32 precision from single-pass bf16 MXU matmuls, with no float32 copy of any weight.

Experts: the router's picks are compacted to the list of distinct experts used by the batch; a Pallas
kernel walks that list and its BlockSpec index map (scalar prefetch) DMAs exactly those experts'
gate/up/down slabs HBM -> VMEM, double-buffered, straight from the stacked weight arrays (no gather
copy, each used expert read once for all tokens that picked it).
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
ROPE_THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def rms_norm(x, weight):
    return x * lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1])
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def split3(a):
    """float32 -> three bf16 pieces whose float32 sum is exactly `a`."""
    hi = a.astype(BF16)
    r = a - hi.astype(F32)
    mid = r.astype(BF16)
    r = r - mid.astype(F32)
    lo = r.astype(BF16)
    return hi, mid, lo


def stack3(a, axis):
    return jnp.concatenate(split3(a), axis=axis)


def merge3(y3, n, axis):
    hi = lax.slice_in_dim(y3, 0, n, axis=axis)
    mid = lax.slice_in_dim(y3, n, 2 * n, axis=axis)
    lo = lax.slice_in_dim(y3, 2 * n, 3 * n, axis=axis)
    return (lo + mid) + hi


def mm3(a, w):
    """a [B, H] float32 @ w [H, N] bf16 at full float32 precision, one pass over w."""
    y3 = jnp.dot(stack3(a, 0), w, preferred_element_type=F32)
    return merge3(y3, a.shape[0], 0)


def _expert_step(f3_ref, tw_ref, wg_ref, wu_ref, wd_ref, rows):
    f3 = f3_ref[...]                                              # [3*rows, H] bf16
    g3 = jnp.dot(f3, wg_ref[0, 0], preferred_element_type=F32)    # [3*rows, I]
    u3 = jnp.dot(f3, wu_ref[0, 0], preferred_element_type=F32)
    g = (g3[2 * rows:] + g3[rows:2 * rows]) + g3[:rows]
    u = (u3[2 * rows:] + u3[rows:2 * rows]) + u3[:rows]
    act = (g * u) * (tw_ref[0] / (1.0 + jnp.exp(-g)))             # silu(g) * u * routing weight
    hi = act.astype(BF16)
    r = act - hi.astype(F32)
    mid = r.astype(BF16)
    r = r - mid.astype(F32)
    lo = r.astype(BF16)
    a3 = jnp.concatenate([hi, mid, lo], axis=0)                   # [3*rows, I] bf16
    y3 = jnp.dot(a3, wd_ref[0, 0], preferred_element_type=F32)    # [3*rows, H]
    return (y3[2 * rows:] + y3[rows:2 * rows]) + y3[:rows]


def _expert_kernel(sched_ref, f3_ref, tw_ref, wg_ref, wu_ref, wd_ref, out_ref, *, rows, n):
    s = pl.program_id(0)

    @pl.when(s == 0)
    def _():
        out_ref[...] = jnp.zeros_like(out_ref)

    @pl.when(s < sched_ref[n])            # sched_ref[n] = number of distinct experts in use
    def _():
        out_ref[...] += _expert_step(f3_ref, tw_ref, wg_ref, wu_ref, wd_ref, rows)


def _experts(layer, sched, f3, tws, w_gate, w_up, w_down, rows):
    """sum over the scheduled experts of tws[s] * expert_{sched[s]}(f). Returns [rows, H] float32.

    sched: int32 [n + 1], n expert ids then the number of steps that carry weight."""
    n = sched.shape[0] - 1
    hidden, inter = w_gate.shape[2], w_gate.shape[3]
    interpret = jax.default_backend() != "tpu"
    kwargs = {"interpret": pltpu.InterpretParams()} if interpret else {}
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(n,),
        in_specs=[
            pl.BlockSpec((3 * rows, hidden), lambda s, e: (0, 0)),
            pl.BlockSpec((1, rows, 1), lambda s, e: (s, 0, 0)),
            pl.BlockSpec((1, 1, hidden, inter), lambda s, e: (layer, e[s], 0, 0)),
            pl.BlockSpec((1, 1, hidden, inter), lambda s, e: (layer, e[s], 0, 0)),
            pl.BlockSpec((1, 1, inter, hidden), lambda s, e: (layer, e[s], 0, 0)),
        ],
        out_specs=pl.BlockSpec((rows, hidden), lambda s, e: (0, 0)),
    )
    return pl.pallas_call(
        functools.partial(_expert_kernel, rows=rows, n=n),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((rows, hidden), F32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(sched, f3, tws, w_gate, w_up, w_down)


def run(x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    hidden = x.shape[1]
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    kv_dim = kv_heads * head_dim
    experts = w_router.shape[2]
    k_top = topk_slots.shape[0]
    n_steps = min(batch * k_top, experts)       # most distinct experts a layer can touch
    rows = -(-batch // 8) * 8                   # token rows per bf16 piece inside the kernel
    scale = head_dim ** -0.5

    visible = (jnp.arange(capacity)[None, :] < seq_lens[:, None])[:, None, :]          # [B, 1, C]
    # query head hq reads KV head hq // group: block-diagonal selector [q_heads, kv_heads]
    sel = (jnp.arange(q_heads)[:, None] // group) == jnp.arange(kv_heads)[None, :]
    sel4 = sel[None, :, :, None]
    expert_ids = jnp.arange(experts, dtype=jnp.int32)
    steps = jnp.arange(n_steps, dtype=jnp.int32)

    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        a3 = stack3(a, 0)                                                              # [3B, H] bf16
        q = merge3(jnp.dot(a3, wq[l], preferred_element_type=F32), batch, 0)
        k = merge3(jnp.dot(a3, wk[l], preferred_element_type=F32), batch, 0)
        v = merge3(jnp.dot(a3, wv[l], preferred_element_type=F32), batch, 0)
        q = rope(rms_norm(q.reshape(batch, q_heads, head_dim), q_norm[l]), seq_lens)
        k = rope(rms_norm(k.reshape(batch, kv_heads, head_dim), k_norm[l]), seq_lens).astype(BF16)
        v = v.reshape(batch, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        # Attention over the cache as plain batched matmuls on [B, C, kv_heads*head_dim] (no transposes
        # or copies of the cache): each query head is embedded in its KV head's block, zeros elsewhere.
        kc = k_cache[l].reshape(batch, capacity, kv_dim)
        vc = v_cache[l].reshape(batch, capacity, kv_dim)
        qb = jnp.where(sel4, q[:, :, None, :], 0.0).reshape(batch, q_heads, kv_dim)
        s3 = jnp.einsum("bqn,bcn->bqc", stack3(qb, 1), kc, preferred_element_type=F32)
        scores = merge3(s3, q_heads, 1) * scale                                        # [B, Hq, C]
        kq = jnp.repeat(k.astype(F32), group, axis=1)                                  # [B, Hq, D]
        vq = jnp.repeat(v.astype(F32), group, axis=1)
        s_new = jnp.sum(q * kq, axis=-1) * scale                                       # [B, Hq]
        scores = jnp.where(visible, scores, -jnp.inf)
        m = jnp.maximum(jnp.max(scores, axis=-1), s_new)
        e = jnp.exp(scores - m[..., None])
        e_new = jnp.exp(s_new - m)
        inv = 1.0 / (jnp.sum(e, axis=-1) + e_new)
        p = e * inv[..., None]
        o3 = jnp.einsum("bqc,bcn->bqn", stack3(p, 1), vc, preferred_element_type=F32)
        o = merge3(o3, q_heads, 1).reshape(batch, q_heads, kv_heads, head_dim)
        attn = jnp.sum(jnp.where(sel4, o, 0.0), axis=2) + (e_new * inv)[..., None] * vq
        h = h + mm3(attn.reshape(batch, q_heads * head_dim), wo[l])

        f = rms_norm(h, ffn_norm[l])
        logits = mm3(f, w_router[l])                                                   # [B, E]
        _, ids = lax.top_k(logits, k_top)                 # equal values: lower index first
        picked = jnp.any(ids[:, :, None] == expert_ids[None, None, :], axis=1)         # [B, E]
        pe = jnp.where(picked, jnp.exp(logits - jnp.max(logits, axis=-1, keepdims=True)), 0.0)
        wt = pe / jnp.sum(pe, axis=-1, keepdims=True)                                  # [B, E]

        # Schedule: the distinct experts used by any token, ascending; unused steps repeat the last
        # one with zero weight (same block index: nothing new is fetched).
        used = jnp.any(picked, axis=0)
        rank = jnp.cumsum(used.astype(jnp.int32)) - 1
        count = jnp.sum(used.astype(jnp.int32))
        onehot = used[None, :] & (rank[None, :] == steps[:, None])                     # [n, E]
        eid = jnp.sum(jnp.where(onehot, expert_ids[None, :], 0), axis=1)
        last = jnp.max(jnp.where(used, expert_ids, 0))
        eids = jnp.where(steps < count, eid, last)
        sched = jnp.concatenate([eids, count[None]]).astype(jnp.int32)
        tws = jnp.sum(jnp.where(onehot[:, None, :], wt[None, :, :], 0.0), axis=-1)     # [n, B]
        tws = jnp.pad(tws, ((0, 0), (0, rows - batch)))[:, :, None]                    # [n, rows, 1]

        fp = jnp.pad(f, ((0, rows - batch), (0, 0)))
        y = _experts(l, sched, stack3(fp, 0), tws, w_gate, w_up, w_down, rows)
        h = h + y[:batch]

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
