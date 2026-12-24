"""The same ragged paged attention in plain JAX, with float32 accumulation."""
import jax
import jax.numpy as jnp


MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    del num_seqs  # This task fixes every sequence active and fills q exactly.
    num_tokens, num_q_heads, head_dim = q.shape
    _, page_size, num_combined_kv_heads, _ = kv_pages.shape
    num_kv_heads = num_combined_kv_heads // 2
    group_size = num_q_heads // num_kv_heads
    max_kv_len = page_indices.shape[1] * page_size

    # Gather pages first, then split the interleaved K/V head axis. The logical
    # key layout is [sequence, key_position, kv_head, head_dim].
    paged = kv_pages[page_indices]
    k = paged[:, :, :, 0::2, :].reshape(
        page_indices.shape[0], max_kv_len, num_kv_heads, head_dim
    )
    v = paged[:, :, :, 1::2, :].reshape(
        page_indices.shape[0], max_kv_len, num_kv_heads, head_dim
    )

    # Map each packed query token to its sequence without dynamic slices.
    token_ids = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_for_q = jnp.sum(
        token_ids[:, None] >= cu_q_lens[:-1][None, :], axis=1, dtype=jnp.int32
    ) - 1
    q_start = cu_q_lens[seq_for_q]
    q_len = cu_q_lens[seq_for_q + 1] - q_start
    q_pos = token_ids - q_start
    absolute_q_pos = kv_lens[seq_for_q] - q_len + q_pos

    # Keep the grouped-query heads folded until after both contractions.
    q_grouped = q.reshape(num_tokens, num_kv_heads, group_size, head_dim)
    k_for_q = k[seq_for_q].transpose(0, 2, 1, 3)
    v_for_q = v[seq_for_q].transpose(0, 2, 1, 3)
    logits = jnp.einsum(
        "tkgd,tkld->tkgl", q_grouped, k_for_q, preferred_element_type=jnp.float32
    ) * (head_dim ** -0.5)
    kv_pos = jnp.arange(max_kv_len, dtype=jnp.int32)
    masked = kv_pos[None, None, None, :] > absolute_q_pos[:, None, None, None]
    logits += jnp.where(masked, jnp.asarray(MASK_VALUE, logits.dtype), 0.0)
    weights = jax.nn.softmax(logits, axis=-1).astype(v.dtype)
    out = jnp.einsum(
        "tkgl,tkld->tkgd", weights, v_for_q, preferred_element_type=jnp.float32
    )
    return out.reshape(num_tokens, num_q_heads, head_dim).astype(q.dtype)
