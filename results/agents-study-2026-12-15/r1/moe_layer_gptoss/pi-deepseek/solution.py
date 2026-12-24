"""gpt-oss routed MoE block (32 experts, interleaved gate/up, top-4 routing).

Two paths, chosen from the static shapes only:

* small batch (decode / correctness tokens): the dense per-expert loop.  With so
  few tokens this is bound by streaming the 1.6 GB of expert weights, which every
  implementation has to read once, so the plain loop is already at the roofline.
* large batch (prefill): 4*T routes are sorted by expert and two grouped GEMMs
  (megablox gmm) compute only the selected (token, expert) pairs, an ~8x FLOP
  reduction over the dense loop.  Routing/scatter stay elementwise in bf16/fp32.

GEMMs accumulate in fp32 and return fp32 so the expert bias is added before the
single bf16 rounding, matching the reference's `bf16(x @ w + b)`.
"""
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.megablox import gmm

ALPHA = 1.702
LIMIT = 7.0
E = 32
K = 2880
TOP = 4

# m-tile must divide 4*T (checked by the dispatcher); k/n tiles are free.
TM = 256
TILING_GU = (TM, 256, 512)   # n = 5760 -> 12 n-tiles
TILING_DN = (TM, 256, 512)   # n = 2880 -> 6 n-tiles


def _linear(x, w, b):
    return (jnp.dot(x, w, preferred_element_type=jnp.float32)
            + b.astype(jnp.float32)).astype(jnp.bfloat16)


def _route(x, w_router, b_router):
    logits = _linear(x, w_router, b_router)
    top, ids = jax.lax.top_k(logits, TOP)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    return ids, weights


def _dense(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    ids, weights = _route(x, w_router, b_router)
    out = jnp.zeros_like(x)
    for expert in range(E):
        gate_up = _linear(x, w_gate_up[expert], b_gate_up[expert])
        gate, up = gate_up[..., ::2], gate_up[..., 1::2]
        gate = jnp.minimum(gate, LIMIT)
        up = jnp.clip(up, -LIMIT, LIMIT)
        gated = ((up + 1) * gate * jax.nn.sigmoid(ALPHA * gate)).astype(jnp.bfloat16)
        expert_out = _linear(gated, w_down[expert], b_down[expert])
        selected = jnp.where(ids == expert, weights, jnp.zeros_like(weights))
        weight = jnp.sum(selected, axis=1)
        weighted = (expert_out * weight[:, None]).astype(jnp.bfloat16)
        out = (out + weighted).astype(jnp.bfloat16)
    return out


def _grouped(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down, tgu, tdn):
    T = x.shape[0]
    interpret = jax.default_backend() != "tpu"
    ids, weights = _route(x, w_router, b_router)                 # [T,4] each
    tok = jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32)[:, None], (T, TOP)).reshape(-1)
    ids_flat = ids.reshape(-1)
    order = jnp.argsort(ids_flat, stable=True)                   # group rows by expert
    ids_sorted = ids_flat[order]
    tok_sorted = tok[order]
    counts = jnp.sum((ids_sorted[:, None] == jnp.arange(E, dtype=jnp.int32)[None, :]),
                     axis=0).astype(jnp.int32)

    xg = x[tok_sorted]                                           # [4T, K] bf16
    gu = gmm(xg, w_gate_up, counts, preferred_element_type=jnp.float32,
             tiling=tgu, interpret=interpret)                    # [4T, 2K] fp32
    bg, bu = b_gate_up[:, 0::2], b_gate_up[:, 1::2]               # [E, K] interleaved split
    gate = jnp.minimum(gu[:, 0::2] + bg[ids_sorted], LIMIT)
    up = jnp.clip(gu[:, 1::2] + bu[ids_sorted], -LIMIT, LIMIT)
    gated = ((up + 1.0) * gate * jax.nn.sigmoid(ALPHA * gate)).astype(jnp.bfloat16)

    y = gmm(gated, w_down, counts, preferred_element_type=jnp.float32,
            tiling=tdn, interpret=interpret)                     # [4T, K] fp32
    y = (y + b_down[ids_sorted]).astype(jnp.bfloat16)
    w_sorted = weights.reshape(-1)[order]
    weighted = (y * w_sorted[:, None]).astype(jnp.bfloat16)

    inv = jnp.argsort(order)                                     # back to (token, slot)
    contrib = weighted[inv].reshape(T, TOP, K).astype(jnp.float32)
    return contrib.sum(axis=1).astype(jnp.bfloat16)


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    T = x.shape[0]
    if T % 64 == 0 and T >= 512:
        return _grouped(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down,
                        TILING_GU, TILING_DN)
    return _dense(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down)
