"""JAX's shipped Pallas ragged paged attention with automatic block sizes."""
from jax.experimental.pallas.ops.tpu.ragged_paged_attention import kernel


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    return kernel.ragged_paged_attention(
        q,
        kv_pages,
        kv_lens,
        page_indices,
        cu_q_lens,
        num_seqs,
        sm_scale=q.shape[-1] ** -0.5,
    )
