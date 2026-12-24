"""NumPy-only sensitivity checks for the speculative-verify task."""
import importlib.util
import pathlib

import numpy as np

from tkb import harness

TASK_DIR = pathlib.Path(__file__).parent.parent / "tasks" / "dense_decoder_stack_verify"


def case():
    task = harness.load_task(TASK_DIR)
    inputs = harness.make_inputs(task, task["workloads"][0]["axes"], np.random.default_rng(0))
    spec = importlib.util.spec_from_file_location("verify_reference", TASK_DIR / "reference.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    return task, inputs, reference


def fails(task, outs, expected):
    cast = [np.nan_to_num(np.asarray(o)).astype(s["dtype"]) for o, s in zip(outs, task["outputs"].values())]
    return harness.check(cast, expected, task) is not None


def test_rows_are_causal_within_the_block():
    task, inputs, reference = case()
    expected = reference.run(**inputs)
    later = dict(inputs, x=inputs["x"].copy())
    later["x"][:, -1] = (-later["x"][:, -1].astype(np.float32)).astype("bfloat16")  # change only the last row
    changed = reference.run(**later)
    np.testing.assert_array_equal(changed[0][:, :-1], expected[0][:, :-1])     # earlier rows unaffected
    assert not np.allclose(changed[0][:, -1], expected[0][:, -1])


def test_unused_cache_slots_and_wrong_lm_head_fail():
    task, inputs, reference = case()
    expected = reference.run(**inputs)
    longer = dict(inputs, seq_lens=inputs["seq_lens"] + np.array([0, 1], np.int32))
    assert fails(task, reference.run(**longer), expected)
    hidden, tokens, new_k, new_v = expected
    wrong_tokens = reference.greedy(hidden @ np.roll(reference.f64(inputs["lm_head"]), 1, axis=1))
    assert fails(task, (hidden, wrong_tokens, new_k, new_v), expected)


def test_near_tied_argmax_is_not_compared():
    _, _, reference = case()
    tokens = reference.greedy(np.array([[1.0, 1.0 + 1e-5, 0.0], [0.0, 2.0, 1.0]]))
    assert np.isnan(tokens[0]) and tokens[1] == 1
