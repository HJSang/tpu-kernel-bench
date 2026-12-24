"""NumPy-only boundary and sensitivity checks for ragged gather-reduce."""
import pathlib

import numpy as np

from tkb import harness

TASK_DIR = pathlib.Path(__file__).parent.parent / "tasks" / "ragged_gather_reduce"


def small_case():
    task = harness.load_task(TASK_DIR)
    inputs = harness.make_inputs(
        task, task["workloads"][0]["axes"], np.random.default_rng(0)
    )
    reference = harness.load_impl(TASK_DIR / "reference.py").run
    return task, inputs, reference


def fails(task, actual, expected):
    actual = np.asarray(actual).astype(task["outputs"]["output"]["dtype"])
    return harness.check([actual], [expected], task) is not None


def test_empty_token_duplicates_and_unreferenced_padding():
    _, inputs, reference = small_case()
    expected = reference(**inputs)
    np.testing.assert_array_equal(expected[0], np.zeros_like(expected[0]))
    np.testing.assert_array_equal(inputs["indices"][:, 0], inputs["indices"][:, 1])

    changed = dict(inputs)
    changed["x"] = inputs["x"].copy()
    changed["x"][257:] = 1000.0
    np.testing.assert_array_equal(reference(**changed), expected)


def test_mask_and_duplicate_route_are_live():
    task, inputs, reference = small_case()
    expected = reference(**inputs)

    changed = dict(inputs)
    changed["valid_rows_mask"] = np.ones_like(inputs["valid_rows_mask"])
    assert fails(task, reference(**changed), expected)  # Ignored invalid routes.

    changed = dict(inputs)
    changed["valid_rows_mask"] = inputs["valid_rows_mask"].copy()
    changed["valid_rows_mask"][1, 1] = False
    assert fails(task, reference(**changed), expected)  # Dropped duplicate contribution.


def test_valid_index_and_weight_are_live():
    task, inputs, reference = small_case()
    expected = reference(**inputs)

    changed = dict(inputs)
    changed["indices"] = inputs["indices"].copy()
    changed["indices"][1, 0] = (int(changed["indices"][1, 0]) + 1) % 257
    assert fails(task, reference(**changed), expected)

    changed = dict(inputs)
    changed["topk_weights"] = inputs["topk_weights"].copy()
    changed["topk_weights"][1, 0] = 1.5
    assert fails(task, reference(**changed), expected)


def test_mean_reduction_is_rejected():
    task, inputs, reference = small_case()
    expected = reference(**inputs)
    actual = expected / inputs["indices"].shape[1]
    assert fails(task, actual, expected)
