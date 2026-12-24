"""NumPy-only sensitivity checks for the hybrid GDN + attention stack task."""
import importlib.util
import pathlib

import numpy as np

from tkb import harness

TASK_DIR = pathlib.Path(__file__).parent.parent / "tasks" / "hybrid_gdn_stack_decode"


def case():
    task = harness.load_task(TASK_DIR)
    inputs = harness.make_inputs(task, task["workloads"][0]["axes"], np.random.default_rng(0))
    spec = importlib.util.spec_from_file_location("hybrid_gdn_reference", TASK_DIR / "reference.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    return task, inputs, reference


def fails(task, outs, expected):
    cast = [np.asarray(o).astype(s["dtype"]) for o, s in zip(outs, task["outputs"].values())]
    return harness.check(cast, expected, task) is not None


def test_reference_passes_itself_and_shifts_the_conv_window():
    task, inputs, reference = case()
    expected = reference.run(**inputs)
    assert not fails(task, expected, expected)
    np.testing.assert_array_equal(expected[3][:, :, :2], inputs["conv_state"][:, :, 1:])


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


def test_gdn_mistakes_fail():
    task, inputs, reference = case()
    expected = reference.run(**inputs)
    no_decay = dict(inputs, a_log=np.full_like(inputs["a_log"], -30.0))  # exp(a_log) ~ 0 -> g = 1
    assert fails(task, reference.run(**no_decay), expected)
    w = inputs["w_qkv"].copy()
    kq = task["workloads"][0]["axes"]["gdn_kq_heads"] * task["workloads"][0]["axes"]["gdn_k_dim"]
    w[..., :kq], w[..., kq:2 * kq] = inputs["w_qkv"][..., kq:2 * kq], inputs["w_qkv"][..., :kq]
    assert fails(task, reference.run(**dict(inputs, w_qkv=w)), expected)
    stale_conv = list(expected)
    stale_conv[3] = inputs["conv_state"]
    assert fails(task, stale_conv, expected)
