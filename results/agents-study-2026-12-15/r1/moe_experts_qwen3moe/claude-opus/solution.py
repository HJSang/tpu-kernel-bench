"""Qwen3-MoE experts via sorted-by-expert grouped matmuls (megablox Pallas GMM)."""
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.megablox.gmm import gmm as _gmm

F32 = jnp.float32
BF16 = jnp.bfloat16


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    experts, _, gate_up = w_gate_up.shape
    inter = gate_up // 2
    interpret = jax.default_backend() != "tpu"

    m = tokens * top_k
    tm = 256 if m >= 32768 else 128
    m_pad = ((m + tm - 1) // tm) * tm

    # Order each token's slots by ascending expert id (HF accumulation order).
    ids_s, perm = jax.lax.sort_key_val(topk_ids, jnp.broadcast_to(
        jnp.arange(top_k, dtype=jnp.int32), topk_ids.shape), dimension=1)
    w_s = jnp.take_along_axis(topk_weights, perm, axis=1)

    flat_ids = ids_s.reshape(-1)
    order = jnp.argsort(flat_ids, stable=True).astype(jnp.int32)
    inv_order = jnp.argsort(order).astype(jnp.int32)
    group_sizes = jnp.bincount(flat_ids, length=experts).astype(jnp.int32)
    # Padding rows go to the last group; their outputs are discarded.
    group_sizes = group_sizes.at[experts - 1].add(m_pad - m)

    tok = order // top_k
    if m_pad > m:
        tok = jnp.concatenate([tok, jnp.zeros((m_pad - m,), jnp.int32)])
    xs = jnp.take(x, tok, axis=0)

    gu = _gmm(xs, w_gate_up, group_sizes, preferred_element_type=BF16,
                tiling=(tm, hidden, min(768, gate_up)), interpret=interpret)
    gate = gu[:, :inter].astype(F32)
    up = gu[:, inter:].astype(F32)
    h = (jax.nn.silu(gate).astype(BF16).astype(F32) * up).astype(BF16)
    y = _gmm(h, w_down, group_sizes, preferred_element_type=BF16,
               tiling=(tm, inter, min(2048, hidden)), interpret=interpret)

    y = jnp.take(y, inv_order, axis=0).reshape(tokens, top_k, hidden)
    contrib = (y.astype(F32) * w_s[:, :, None]).astype(BF16).astype(F32)
    acc = contrib[:, 0]
    for k in range(1, top_k):
        acc = (acc + contrib[:, k]).astype(BF16).astype(F32)
    return acc.astype(BF16)
