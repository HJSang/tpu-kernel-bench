"""Pinned Tokamax SparseCore Pallas kernel, bypassing its XLA fallback."""

from tokamax._src.ops.ragged_gather_reduce import pallas_mosaic_tpu_kernel


def run(x, indices, topk_weights, valid_rows_mask):
    num_tokens, reduce_group_size = indices.shape
    del num_tokens
    # The high-level "mosaic_tpu" implementation silently uses XLA below its
    # size threshold. This lower-level upstream entry point always invokes
    # the SparseCore kernel for supported inputs.
    return pallas_mosaic_tpu_kernel.ragged_gather_reduce(
        x=x,
        indices=indices.reshape(-1),
        topk_weights=topk_weights.reshape(-1),
        valid_rows_mask=valid_rows_mask.reshape(-1),
        reduce_group_size=reduce_group_size,
    )
