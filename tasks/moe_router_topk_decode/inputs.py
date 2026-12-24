"""Deterministic router inputs with exact ties or wide selection margins."""

import numpy as np


def make_inputs(axes, rng):
    tokens = axes["tokens"]
    experts = axes["experts"]
    k = axes["k"]
    assert (experts, k) in ((896, 16), (288, 8))
    assert 0 < tokens <= 64

    if axes["pattern"] == "tie":
        logits = np.zeros((tokens, experts), dtype=np.float32)
        logits[:, :k - 1] = 1.0
        bias = np.zeros(experts, dtype=np.float32)
    elif axes["pattern"] == "margin":
        levels = np.arange(-4, 5, dtype=np.float32)
        logits = rng.choice(levels, size=(tokens, experts))
        # Exact counts ensure that the +1 band alone has more than k experts.
        bands = np.resize(np.asarray([-1.0, 0.0, 1.0], np.float32), experts)
        rng.shuffle(bands)
        bias = bands.copy()
        # Guarantee nonuniform selected weights: eight distinct high scores
        # beat every other member of the winning band. Further winners for
        # k=16 are intentional exact ties at the lowest level.
        preferred = np.arange(4, -4, -1, dtype=np.float32)  # 4..-3: eight values, all above -4
        for token in range(tokens):
            winning_band = np.flatnonzero(bias == 1.0)
            logits[token, winning_band] = -4.0
            logits[token, winning_band[:8]] = preferred
    else:
        raise ValueError(f"unknown input pattern: {axes['pattern']}")

    return {
        "logits": logits.astype("bfloat16"),
        "bias": bias.astype(np.float32),
    }
