"""Vendored Tunix canonical token log-probabilities and their custom VJP."""

import importlib.util
import os
import pathlib

import jax


_VENDOR = pathlib.Path(__file__).parent / "vendor" / "canonical_logsoftmax.py"
_SPEC = importlib.util.spec_from_file_location("tkb_canonical_logsoftmax", _VENDOR)
_canonical = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_canonical)
os.environ[_canonical.ENV] = "1"


def run(logits, token_ids, dlogprob):
    strict_vocab = logits.shape[1] == _canonical.PRODUCTION_V

    def forward(x):
        return _canonical.token_logprobs(
            x, token_ids, interpret=False, strict_vocab=strict_vocab
        )

    logprob, pullback = jax.vjp(forward, logits)
    (dlogits,) = pullback(dlogprob)
    return logprob, dlogits.astype(logits.dtype)
