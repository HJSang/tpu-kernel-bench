"""NumPy-only sensitivity checks for the MoE decoder stack task, and the harness's NaN rule."""
import importlib.util
import pathlib

import numpy as np

from tkb import harness

TASK_DIR = pathlib.Path(__file__).parent.parent / "tasks" / "moe_decoder_stack_decode"


def case(workload=0):
    task = harness.load_task(TASK_DIR)
    inputs = harness.make_inputs(task, task["workloads"][workload]["axes"], np.random.default_rng(0))
    spec = importlib.util.spec_from_file_location("moe_decoder_reference", TASK_DIR / "reference.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    return task, inputs, reference


def as_outputs(task, outs):
    return [np.asarray(o).astype(spec["dtype"]) for o, spec in zip(outs, task["outputs"].values())]


def fails(task, outs, expected):
    return harness.check(as_outputs(task, outs), expected, task) is not None


def test_unused_cache_slots_are_ignored_and_reading_them_fails():
    task, inputs, reference = case()
    expected = reference.run(**inputs)
    changed = dict(inputs, k_cache=inputs["k_cache"].copy(), v_cache=inputs["v_cache"].copy())
    unused = np.arange(changed["k_cache"].shape[2])[None, :] >= inputs["seq_lens"][:, None]
    changed["k_cache"][:, unused] = -7.0
    changed["v_cache"][:, unused] = -7.0
    for a, b in zip(reference.run(**changed), expected):
        np.testing.assert_array_equal(a, b)
    longer = dict(inputs, seq_lens=inputs["seq_lens"] + np.array([0, 1], np.int32))
    assert fails(task, reference.run(**longer), expected)


def test_skipping_an_expert_or_using_the_wrong_one_fails():
    task, inputs, reference = case(1)  # 16 experts, top-4
    expected = reference.run(**inputs)
    fewer = dict(inputs, topk_slots=inputs["topk_slots"][:-1])
    assert fails(task, reference.run(**fewer), expected)
    shifted = dict(inputs, **{n: np.roll(inputs[n], 1, axis=1) for n in ("w_gate", "w_up", "w_down")})
    assert fails(task, reference.run(**shifted), expected)
    no_router = dict(inputs, w_router=np.zeros_like(inputs["w_router"]))
    assert fails(task, reference.run(**no_router), expected)


def test_routing_ties_are_marked_and_not_compared():
    _, _, reference = case()
    ids, weights, tied = reference.route(np.array([[1.0, 0.0]]), np.array([[1.0, 1.0, 0.5], [0.0, 0.0, 0.0]]), 1)
    assert tied.tolist() == [True] and ids.tolist() == [[0]]
    task = {"outputs": {"o": {"dtype": "float32"}}, "tolerance": {"rtol": 0.0, "atol": 0.01}}
    ref = np.array([1.0, np.nan, 3.0])
    assert harness.check([np.array([1.0, 99.0, 3.0], np.float32)], [ref], task) is None
    assert harness.check([np.array([1.0, 99.0, 3.5], np.float32)], [ref], task)
    assert harness.check([np.array([np.inf, 0.0, 3.0], np.float32)], [ref], task)
