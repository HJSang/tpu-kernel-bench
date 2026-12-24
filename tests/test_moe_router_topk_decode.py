"""NumPy-only sensitivity checks for the MoE router reference."""

import pathlib

import numpy as np

from tkb import harness

TASK_DIR = pathlib.Path(__file__).parent.parent / "tasks" / "moe_router_topk_decode"


def case(workload_id):
    task = harness.load_task(TASK_DIR)
    workload = next(w for w in task["workloads"] if w["id"] == workload_id)
    inputs = harness.make_inputs(task, workload["axes"], np.random.default_rng(0))
    reference = harness.load_impl(task["dir"] / "reference.py").run
    expected = harness.as_tuple(reference(**inputs))
    return task, inputs, expected


def cast(task, outputs):
    return [o.astype(spec["dtype"]) for o, spec in zip(outputs, task["outputs"].values())]


def test_router_cutoff_ties_use_lowest_ids_and_selection_order():
    for workload_id in ("exact_cutoff_tie_t1", "exact_cutoff_tie_t8"):
        task, _, expected = case(workload_id)
        weights, ids = expected
        np.testing.assert_array_equal(ids, np.broadcast_to(np.arange(16), ids.shape))

        highest_tied = ids.copy()
        highest_tied[:, -1] = 895
        assert harness.check(cast(task, (weights, highest_tied)), expected, task)

        reversed_selection = (weights[:, ::-1], ids[:, ::-1])
        assert harness.check(cast(task, reversed_selection), expected, task)


def test_router_bias_changes_selection_but_must_not_be_gathered_as_weight():
    task, inputs, expected = case("glm288_t4")
    expected_weights, expected_ids = expected

    changed = dict(inputs)
    changed["bias"] = inputs["bias"].copy()
    unselected = next(e for e in range(inputs["logits"].shape[1])
                      if e not in expected_ids[0])
    changed["bias"][unselected] = 4.0
    reference = harness.load_impl(task["dir"] / "reference.py").run
    actual = harness.as_tuple(reference(**changed))
    assert actual[1][0, 0] == unselected
    assert harness.check(cast(task, actual), expected, task)

    # A biased-weight implementation keeps the right IDs but gathers choice.
    scores = 1.0 / (1.0 + np.exp(-inputs["logits"].astype(np.float64)))
    scores = scores.astype("bfloat16").astype(np.float64)
    choice = scores + inputs["bias"].astype(np.float64)[None, :]
    wrong_weights = np.take_along_axis(choice, expected_ids, axis=-1)
    wrong_weights = 2.5 * wrong_weights / (
        wrong_weights.sum(axis=-1, keepdims=True) + 1e-20
    )
    assert harness.check(cast(task, (wrong_weights, expected_ids)), expected, task)


def test_router_renormalization_and_routed_scale_are_live():
    task, _, expected = case("glm288_t4")
    weights, ids = expected
    missing_scale = weights / 2.5
    assert harness.check(cast(task, (missing_scale, ids)), expected, task)

    # This has the selected scores' scale but not their normalized total.
    wrong_total = weights * 1.01
    assert harness.check(cast(task, (wrong_total, ids)), expected, task)
