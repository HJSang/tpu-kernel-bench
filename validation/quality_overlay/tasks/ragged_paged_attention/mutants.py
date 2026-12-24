"""Ignore the mapping from logical pages to the physical KV cache."""
import numpy as np


def contiguous_pages(ref, page_indices, **inputs):
    logical = np.arange(page_indices.size, dtype=page_indices.dtype).reshape(page_indices.shape)
    return ref.run(page_indices=logical, **inputs)


MUTANTS = [contiguous_pages]
