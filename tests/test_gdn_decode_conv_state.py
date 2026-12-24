"""NumPy-only sensitivity checks for the ragged GDN decode oracle."""

import pathlib

import numpy as np

from tkb import harness


TASK_DIR = pathlib.Path(__file__).parent.parent / "tasks" / "gdn_decode_conv_state"


def load_case(workload=0):
    task = harness.load_task(TASK_DIR)
    inputs = harness.make_inputs(
        task, task["workloads"][workload]["axes"], np.random.default_rng(0)
    )
    reference = harness.load_impl(task["dir"] / "reference.py").run
    return task, inputs, reference


def cast(task, outputs):
    return [o.astype(spec["dtype"]) for o, spec in zip(outputs, task["outputs"].values())]


def assert_fails_check(task, reference, inputs, changed, expected):
    actual = harness.as_tuple(reference(**changed))
    assert harness.check(cast(task, actual), expected, task)


def test_gdn_convolution_history_and_recurrent_state_are_live():
    task, inputs, reference = load_case()
    expected = harness.as_tuple(reference(**inputs))
    slot = inputs["state_indices"][0]

    changed = dict(inputs)
    changed["conv_state"] = inputs["conv_state"].copy()
    changed["conv_state"][slot] += 1.0
    assert_fails_check(task, reference, inputs, changed, expected)

    changed = dict(inputs)
    changed["recurrent_state"] = inputs["recurrent_state"].copy()
    changed["recurrent_state"][slot] += 0.5
    assert_fails_check(task, reference, inputs, changed, expected)


def test_gdn_slot_mapping_is_live_and_untouched_slots_are_preserved():
    task, inputs, reference = load_case()
    expected = harness.as_tuple(reference(**inputs))

    touched = np.zeros(inputs["conv_state"].shape[0], dtype=bool)
    touched[inputs["state_indices"]] = True
    np.testing.assert_array_equal(
        expected[1][~touched], inputs["conv_state"][~touched]
    )
    np.testing.assert_array_equal(
        expected[2][~touched], inputs["recurrent_state"][~touched]
    )

    changed = dict(inputs)
    changed["state_indices"] = inputs["state_indices"][::-1].copy()
    assert_fails_check(task, reference, inputs, changed, expected)


def test_gdn_packed_qk_layout_and_scalar_gate_inputs_are_live():
    task, inputs, reference = load_case()
    expected = harness.as_tuple(reference(**inputs))
    key_dim = task["workloads"][0]["axes"]["num_kq_heads"] * 128

    changed = dict(inputs)
    changed["qkv"] = np.concatenate(
        [inputs["qkv"][:, key_dim:2 * key_dim],
         inputs["qkv"][:, :key_dim], inputs["qkv"][:, 2 * key_dim:]],
        axis=1,
    )
    assert_fails_check(task, reference, inputs, changed, expected)

    for name in ("b", "a"):
        changed = dict(inputs)
        changed[name] = inputs[name] + np.float32(1.0).astype("bfloat16")
        assert_fails_check(task, reference, inputs, changed, expected)


def test_gdn_fresh_requests_ignore_stale_active_slots():
    task, inputs, reference = load_case(workload=1)
    expected = harness.as_tuple(reference(**inputs))
    active = inputs["state_indices"]
    changed = dict(inputs)
    changed["conv_state"] = inputs["conv_state"].copy()
    changed["recurrent_state"] = inputs["recurrent_state"].copy()
    changed["conv_state"][active] += 0.75
    changed["recurrent_state"][active] += 0.25
    actual = harness.as_tuple(reference(**changed))
    for actual_array, expected_array in zip(actual, expected):
        np.testing.assert_array_equal(actual_array, expected_array)
