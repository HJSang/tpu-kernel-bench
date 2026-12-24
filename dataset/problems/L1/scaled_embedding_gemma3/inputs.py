"""Valid in-range ids and a unit-fan-in embedding table, generated in bounded-memory row blocks."""
import numpy as np


def make_inputs(axes, rng):
    tokens, vocab, hidden = axes["tokens"], axes["vocab"], axes["hidden"]
    embedding = np.empty((vocab, hidden), dtype="bfloat16")
    for start in range(0, vocab, 4096):
        stop = min(start + 4096, vocab)
        block = rng.standard_normal((stop - start, hidden), dtype=np.float32)
        embedding[start:stop] = (block * np.float32(hidden ** -0.5)).astype("bfloat16")
    ids = rng.integers(0, vocab - 1, size=tokens, dtype=np.int32)
    return {"embedding": embedding, "ids": ids}
