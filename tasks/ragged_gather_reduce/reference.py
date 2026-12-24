"""Independent float64 NumPy oracle for MoE ragged gather-reduce."""

import numpy as np

TOKEN_BLOCK = 32


def run(x, indices, topk_weights, valid_rows_mask):
    num_tokens, routes_per_token = indices.shape
    hidden_size = x.shape[1]
    output = np.zeros((num_tokens, hidden_size), dtype=np.float64)

    # Convert only each gathered block, rather than materializing all of x in
    # float64. Invalid routes still have valid in-bound indices by contract.
    for start in range(0, num_tokens, TOKEN_BLOCK):
        stop = min(start + TOKEN_BLOCK, num_tokens)
        gathered = np.asarray(
            x[indices[start:stop]], dtype=np.float64
        )
        weights = np.asarray(
            topk_weights[start:stop], dtype=np.float64
        )[..., None]
        valid = np.asarray(valid_rows_mask[start:stop], dtype=np.bool_)[..., None]
        terms = np.where(valid, gathered * weights, 0.0)
        output[start:stop] = np.sum(terms, axis=1, dtype=np.float64)

    return output
