"""Qwen3-MoE selected experts on TPU v7x: sorted-token grouped matmuls (megablox gmm).

Routing pairs (token, slot) are stably sorted by expert id, the token rows are gathered in that
order and the two expert projections run as grouped matrix multiplications whose group sizes are the
(device computed) per-expert pair counts.  Results are scattered back to pair order and reduced over
the top-k slots.  All accumulation is float32 with a bfloat16 rounding of each expert projection,
matching the reference's HF roundings; only the final summation order differs (float32 instead of
bfloat16 after each add), which is far inside the 0.02 tolerance.
"""
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.megablox import gmm as _gmm

BF16 = jnp.bfloat16
F32 = jnp.float32


def _plan(tokens, top_k, experts, hidden, inter, gate_up):
    """Static tile plan (only shapes are consulted)."""
    if jax.default_backend() != "tpu":  # host interpret mode: keep the emulated work tiny
        return dict(tm=8, tk=128, tn_gu=gate_up, tn_dn=hidden, para=True)
    pairs = tokens * top_k
    per_expert = pairs // experts
    tm = (per_expert * 5 // 4 + 63) // 64 * 64
    tm = max(64, min(tm, 1024))
    return dict(tm=tm, tk=128, tn_gu=gate_up, tn_dn=hidden, para=False)


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    experts, _, gate_up = w_gate_up.shape
    inter = w_down.shape[1]
    plan = _plan(tokens, top_k, experts, hidden, inter, gate_up)
    tm, para = plan["tm"], plan["para"]

    pairs = tokens * top_k
    padded = (pairs + tm - 1) // tm * tm
    pad = padded - pairs

    flat_ids = topk_ids.reshape(pairs)
    flat_w = topk_weights.reshape(pairs)

    # Sort routing pairs by expert id; pad the tail with pair 0 and zero routing weight.
    order = jnp.argsort(flat_ids).astype(jnp.int32)
    order_p = jnp.concatenate([order, jnp.zeros((pad,), jnp.int32)])
    wts = jnp.concatenate([flat_w[order], jnp.zeros((pad,), F32)])

    counts = jnp.bincount(flat_ids, length=experts).astype(jnp.int32)
    group_sizes = counts.at[experts - 1].add(pad)

    rows = x[order_p // top_k]  # [padded, hidden], sorted by expert

    gu = _gmm(rows, w_gate_up, group_sizes, preferred_element_type=BF16,
              tiling=(tm, plan["tk"], plan["tn_gu"]), interpret=para)
    gate = gu[:, :inter].astype(F32)
    up = gu[:, inter:].astype(F32)
    act = jax.nn.silu(gate).astype(BF16).astype(F32)
    hidden_act = (act * up * wts[:, None]).astype(BF16)

    y = _gmm(hidden_act, w_down, group_sizes, preferred_element_type=BF16,
             tiling=(tm, plan["tk"], plan["tn_dn"]), interpret=para)

    inv = jnp.argsort(order).astype(jnp.int32)
    contrib = jnp.take(y, inv, axis=0)  # back to (token, slot) pair order
    out = contrib.astype(F32).reshape(tokens, top_k, hidden).sum(axis=1)
    return out.astype(BF16)
