"""gpt-oss full-attention decode layer: XLA attention + Pallas routed-expert weight streaming kernel."""
import functools
import math
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
F32 = jnp.float32
BF16 = jnp.bfloat16
NE = 32          # experts
TN = 1152        # gate_up columns per chunk (576 intermediates)
TI = TN // 2


def _interpret():
    return pltpu.InterpretParams() if jax.default_backend() != "tpu" else None


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (weight * y).astype(BF16)


def rope(x, positions):
    j = jnp.arange(32, dtype=F32)
    correction = lambda rotations: 64 * math.log(4096 / (rotations * 2 * math.pi)) / (2 * math.log(150000))
    low, high = max(correction(32), 0.0), min(correction(1), 63.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    pos_freqs = 150000.0 ** (2 * j / 64)
    inv = (1.0 - ramp) / pos_freqs + ramp / (32.0 * pos_freqs)
    angle = positions.astype(F32)[:, None] * inv[None, :]
    factor = 1.0 + 0.1 * math.log(32.0)
    cos = (factor * jnp.cos(angle)).astype(BF16)[:, None, :]
    sin = (factor * jnp.sin(angle)).astype(BF16)[:, None, :]
    first, second = x[..., :32], x[..., 32:]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


def _rb(x):
    return x.astype(BF16).astype(F32)


# ----------------------------------------------------------------------------------------------
# MoE kernel: grid (expert slot, chunk). Only active experts' weights are streamed.
# ----------------------------------------------------------------------------------------------
def _moe_kernel(eids_ref, nact_ref, z_ref, sel_ref, wgu_ref, bgu_ref, wd_ref, bd_ref, rw_ref,
                o_ref, acc_ref, moe_ref):
    i = pl.program_id(0)
    c = pl.program_id(1)
    nc = pl.num_programs(1)

    @pl.when((i == 0) & (c == 0))
    def _():
        moe_ref[...] = jnp.zeros_like(moe_ref)

    @pl.when(i < nact_ref[0])
    def _():
        gu = jnp.dot(z_ref[...], wgu_ref[...], preferred_element_type=F32)
        gu = _rb(_rb(gu) + bgu_ref[...].astype(F32))           # [B, TN] bf16-valued
        # pair each gate (even lane) with its up (odd lane), whichever way roll rotates
        lane = jax.lax.broadcasted_iota(jnp.int32, gu.shape, 1)
        r_a = pltpu.roll(gu, TN - 1, 1)
        r_b = pltpu.roll(gu, 1, 1)
        l_a = pltpu.roll(lane, TN - 1, 1)
        up = jnp.where(l_a == lane + 1, r_a, r_b)
        gate = jnp.minimum(gu, 7.0)
        up = jnp.clip(up, -7.0, 7.0)
        sig = _rb(jax.nn.sigmoid(_rb(gate * 1.702)))
        glu = _rb(gate * sig)
        h = _rb(_rb(up + 1.0) * glu).astype(BF16)               # valid on even lanes
        gated = jnp.dot(h, sel_ref[...], preferred_element_type=F32).astype(BF16)  # [B, TI] exact
        part = jnp.dot(gated, wd_ref[...], preferred_element_type=F32)

        @pl.when(c == 0)
        def _():
            acc_ref[...] = part

        @pl.when(c > 0)
        def _():
            acc_ref[...] += part

        @pl.when(c == nc - 1)
        def _():
            out = _rb(_rb(acc_ref[...]) + bd_ref[...].astype(F32))
            weighted = _rb(out * rw_ref[...])
            moe_ref[...] = _rb(moe_ref[...] + weighted)

    @pl.when((i == pl.num_programs(0) - 1) & (c == nc - 1))
    def _():
        o_ref[...] = moe_ref[...].astype(o_ref.dtype)


def moe(z, indices, weights, w_gate_up, b_gate_up, w_down, b_down):
    batch, hidden = z.shape
    ne, _, n_gu = w_gate_up.shape
    inter = w_down.shape[1]
    nc = n_gu // TN
    onehot = indices[:, :, None] == jnp.arange(ne)[None, None, :]          # [B,4,E]
    route = jnp.sum(jnp.where(onehot, weights[:, :, None].astype(F32), 0.0), axis=1)  # [B,E]
    route = route.astype(BF16).astype(F32).T[:, :, None]                    # [E,B,1]
    active = jnp.any(onehot, axis=(0, 1))                                   # [E]
    nact = jnp.sum(active.astype(jnp.int32))
    order = jnp.argsort(jnp.where(active, jnp.arange(ne), ne + jnp.arange(ne))).astype(jnp.int32)
    last = order[jnp.maximum(nact - 1, 0)]
    eids = jnp.where(jnp.arange(ne) < nact, order, last).astype(jnp.int32)
    nact = nact.reshape(1).astype(jnp.int32)

    r = jnp.arange(TN)[:, None]
    q = jnp.arange(TI)[None, :]
    sel = (r == 2 * q).astype(BF16)                                          # [TN, TI]

    def cidx(i, c, nact_ref):
        return jnp.where(i < nact_ref[0], c, nc - 1)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(ne, nc),
        in_specs=[
            pl.BlockSpec((batch, hidden), lambda i, c, e, n: (0, 0)),
            pl.BlockSpec((TN, TI), lambda i, c, e, n: (0, 0)),
            pl.BlockSpec((None, hidden, TN), lambda i, c, e, n: (e[i], 0, cidx(i, c, n))),
            pl.BlockSpec((None, 1, TN), lambda i, c, e, n: (e[i], 0, cidx(i, c, n))),
            pl.BlockSpec((None, TI, hidden), lambda i, c, e, n: (e[i], cidx(i, c, n), 0)),
            pl.BlockSpec((None, 1, hidden), lambda i, c, e, n: (e[i], 0, 0)),
            pl.BlockSpec((None, batch, 1), lambda i, c, e, n: (e[i], 0, 0)),
        ],
        out_specs=pl.BlockSpec((batch, hidden), lambda i, c, e, n: (0, 0)),
        scratch_shapes=[pltpu.VMEM((batch, hidden), F32), pltpu.VMEM((batch, hidden), F32)],
    )
    return pl.pallas_call(
        _moe_kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((batch, hidden), BF16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary"),
                                             vmem_limit_bytes=56 * 1024 * 1024),
        interpret=_interpret(),
    )(eids, nact, z, sel, w_gate_up, b_gate_up.reshape(ne, 1, n_gu), w_down,
      b_down.reshape(ne, 1, hidden), route)


def run(x, seq_lens, k_cache, v_cache, input_norm, post_attention_norm,
        wq, bq, wk, bk, wv, bv, sinks, wo, bo, router_weight, router_bias,
        w_gate_up, b_gate_up, w_down, b_down):
    batch, hidden = x.shape
    kv_heads, head_dim = k_cache.shape[-2:]
    q_heads = wq.shape[1] // head_dim
    group = q_heads // kv_heads
    a = rms(x, input_norm)
    q = (mm(a, wq) + bq).reshape(batch, q_heads, head_dim)
    k = (mm(a, wk) + bk).reshape(batch, kv_heads, head_dim)
    v = (mm(a, wv) + bv).reshape(batch, kv_heads, head_dim)
    q, k = rope(q, seq_lens), rope(k, seq_lens)

    qg = q.reshape(batch, kv_heads, group, head_dim)
    s_c = jnp.einsum("bkgd,bckd->bkgc", qg, k_cache, preferred_element_type=F32).astype(BF16)
    s_n = jnp.einsum("bkgd,bkd->bkg", qg, k, preferred_element_type=F32).astype(BF16)[..., None]
    scale = jnp.asarray(0.125, BF16)
    s_c = s_c * scale
    s_n = s_n * scale
    visible = jnp.arange(k_cache.shape[1])[None, :] < seq_lens[:, None]
    s_c = jnp.where(visible[:, None, None, :], s_c, -jnp.inf)
    sink = sinks.reshape(1, kv_heads, group, 1).astype(BF16)
    mx = jnp.maximum(jnp.maximum(jnp.max(s_c, axis=-1, keepdims=True), s_n), sink)
    e_c = jnp.exp((s_c - mx).astype(F32))
    e_n = jnp.exp((s_n - mx).astype(F32))
    e_s = jnp.exp((sink - mx).astype(F32))
    den = jnp.sum(e_c, axis=-1, keepdims=True) + e_n + e_s
    p_c = (e_c / den).astype(BF16)
    p_n = (e_n / den).astype(BF16)
    attn = (jnp.einsum("bkgc,bckd->bkgd", p_c, v_cache, preferred_element_type=F32)
            + p_n.astype(F32) * v[:, :, None, :].astype(F32)).astype(BF16)
    projected = mm(attn.reshape(batch, q_heads * head_dim), wo) + bo
    residual = x + projected
    z = rms(residual, post_attention_norm)

    logits = mm(z, router_weight) + router_bias
    selected, indices = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(selected.astype(F32), axis=-1).astype(BF16)
    m = moe(z, indices, weights, w_gate_up, b_gate_up, w_down, b_down)
    return residual + m, k, v
