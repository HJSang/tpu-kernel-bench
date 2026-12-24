"""Float64 oracle for HF Gemma3TextScaledWordEmbedding with its bf16-rounded scale."""
import ml_dtypes
import numpy as np

SCALE = 73.5


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def run(embedding, ids):
    rows = np.asarray(embedding[ids], np.float64)  # gather first: do not upcast the full vocabulary
    return bf16(rows * SCALE)
