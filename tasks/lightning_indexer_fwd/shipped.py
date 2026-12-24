"""Tokamax Pallas TPU Lightning Indexer, with order-normalized outputs."""

import jax
import jax.numpy as jnp
from tokamax._src.ops.lightning_indexer import pallas_mosaic_tpu


_OP = pallas_mosaic_tpu.PallasTpuLightningIndexer()


@jax.jit
def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    indices = _OP(
        q=q,
        indexer_weights=indexer_weights,
        cache_kv=cache_kv,
        seq_lens=seq_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        k=16,
        compression_ratio=1,
    )
    return jnp.sort(indices, axis=-1)
