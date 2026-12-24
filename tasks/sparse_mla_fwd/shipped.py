"""Tokamax Pallas TPU SparseMLA with fixed unit softmax scale."""

import jax
from tokamax._src.ops.sparse_mla import pallas_mosaic_tpu


_OP = pallas_mosaic_tpu.PallasTpuSparseMla()


@jax.jit
def run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
        swa_m):
    return _OP(
        q=q,
        cache_kv_nope=cache_kv_nope,
        cache_kv_rope=cache_kv_rope,
        topk_indices=topk_indices,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        attention_sinks=attention_sinks,
        swa_accumution=swa_accumulation,
        swa_l=swa_l,
        swa_m=swa_m,
        sm_scale=1.0,
    )
