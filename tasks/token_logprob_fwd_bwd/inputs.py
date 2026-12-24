"""Float32 logits, in-range target ids, and per-row VJP cotangents."""

import numpy as np


def make_inputs(axes, rng):
    m, vocab = axes["m"], axes["vocab"]
    scale = axes.get("logit_scale", 3.0)
    logits = (
        scale * rng.standard_normal((m, vocab), dtype=np.float32)
    ).astype(np.float32, copy=False)
    target_range = min(vocab, 4) if axes.get("repeated_targets", False) else vocab
    token_ids = rng.integers(0, target_range, size=(m,), dtype=np.int32)
    dlogprob = rng.standard_normal((m,), dtype=np.float32)
    return {
        "logits": logits,
        "token_ids": token_ids,
        "dlogprob": dlogprob,
    }
