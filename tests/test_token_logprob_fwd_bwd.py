"""NumPy-only correctness and sensitivity checks for token log-prob VJPs."""

import pathlib

import numpy as np

from tkb import harness


TASK_DIR = pathlib.Path(__file__).parent.parent / "tasks" / "token_logprob_fwd_bwd"


def _small_case():
    task = harness.load_task(TASK_DIR)
    inputs = harness.make_inputs(
        task, task["workloads"][0]["axes"], np.random.default_rng(0)
    )
    reference = harness.load_impl(task["dir"] / "reference.py").run
    return task, inputs, reference


def _cast(task, outputs):
    return [
        output.astype(spec["dtype"])
        for output, spec in zip(outputs, task["outputs"].values())
    ]


def test_token_logprob_is_sensitive_to_target_identity():
    task, inputs, reference = _small_case()
    expected = harness.as_tuple(reference(**inputs))
    changed = dict(inputs)
    changed["token_ids"] = (
        inputs["token_ids"] + 1
    ) % task["workloads"][0]["axes"]["vocab"]
    actual = harness.as_tuple(reference(**changed))
    assert harness.check(_cast(task, actual), expected, task)


def test_token_logprob_is_sensitive_to_every_non_target_logit():
    task, inputs, reference = _small_case()
    expected = harness.as_tuple(reference(**inputs))
    changed = dict(inputs)
    changed["logits"] = inputs["logits"].copy()
    rows = np.arange(inputs["logits"].shape[0])
    non_targets = (inputs["token_ids"] + 1) % inputs["logits"].shape[1]
    changed["logits"][rows, non_targets] += 8.0
    actual = harness.as_tuple(reference(**changed))
    assert harness.check(_cast(task, actual), expected, task)


def test_token_logprob_vjp_is_sensitive_to_cotangent():
    task, inputs, reference = _small_case()
    expected = harness.as_tuple(reference(**inputs))
    changed = dict(inputs)
    changed["dlogprob"] = -inputs["dlogprob"]
    actual = harness.as_tuple(reference(**changed))
    assert harness.check(_cast(task, actual), expected, task)


def test_token_logprob_rejects_one_hot_only_gradient():
    task, inputs, reference = _small_case()
    expected = harness.as_tuple(reference(**inputs))
    one_hot_only = np.zeros_like(expected[1])
    rows = np.arange(inputs["logits"].shape[0])
    one_hot_only[rows, inputs["token_ids"]] = inputs["dlogprob"]
    actual = (expected[0], one_hot_only)
    assert harness.check(_cast(task, actual), expected, task)


def test_token_logprob_uniform_logits_have_analytic_value_and_gradient():
    _, inputs, reference = _small_case()
    inputs["logits"] = np.zeros_like(inputs["logits"])
    inputs["dlogprob"] = np.ones_like(inputs["dlogprob"])
    logprob, dlogits = reference(**inputs)
    m, vocab = inputs["logits"].shape
    np.testing.assert_allclose(logprob, -np.log(vocab), rtol=0.0, atol=1e-12)
    expected_gradient = np.full((m, vocab), -1.0 / vocab, dtype=np.float64)
    expected_gradient[np.arange(m), inputs["token_ids"]] += 1.0
    np.testing.assert_allclose(dlogits, expected_gradient, rtol=0.0, atol=1e-12)
