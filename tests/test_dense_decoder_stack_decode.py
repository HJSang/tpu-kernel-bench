"""NumPy-only sensitivity checks for the dense decoder stack task."""
import importlib.util
import pathlib

import numpy as np

from tkb import harness

TASK_DIR = pathlib.Path(__file__).parent.parent / "tasks" / "dense_decoder_stack_decode"


def case():
    task = harness.load_task(TASK_DIR)
    inputs = harness.make_inputs(task, task["workloads"][0]["axes"], np.random.default_rng(0))
    spec = importlib.util.spec_from_file_location("dense_decoder_reference", TASK_DIR / "reference.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    return task, inputs, reference


def as_outputs(task, outs):
    return [np.asarray(o).astype(spec["dtype"]) for o, spec in zip(outs, task["outputs"].values())]


def test_unused_cache_slots_are_ignored_and_reading_them_fails():
    task, inputs, reference = case()
    expected = reference.run(**inputs)
    changed = dict(inputs, k_cache=inputs["k_cache"].copy(), v_cache=inputs["v_cache"].copy())
    unused = np.arange(changed["k_cache"].shape[2])[None, :] >= inputs["seq_lens"][:, None]
    changed["k_cache"][:, unused] = -7.0
    changed["v_cache"][:, unused] = -7.0
    for a, b in zip(reference.run(**changed), expected):
        np.testing.assert_array_equal(a, b)
    # A solution that reads a poisoned slot: pretend the second sequence is one token longer.
    longer = dict(inputs, seq_lens=inputs["seq_lens"] + np.array([0, 1], np.int32))
    hidden, new_k, new_v = reference.run(**longer)
    assert harness.check(as_outputs(task, (hidden, expected[1], expected[2])), expected, task)


def test_cached_keys_and_values_are_read():
    task, inputs, reference = case()
    expected = reference.run(**inputs)
    for name in ("k_cache", "v_cache"):
        changed = dict(inputs, **{name: inputs[name].copy()})
        changed[name][:, 1, :100] = (-changed[name][:, 1, :100].astype(np.float32)).astype("bfloat16")
        assert harness.check(as_outputs(task, reference.run(**changed)), expected, task)


def test_rope_position_off_by_one_fails():
    task, inputs, reference = case()
    expected = reference.run(**inputs)
    a = reference.bf16(reference.rms_norm(reference.f64(inputs["x"]), reference.f64(inputs["attn_norm"][0])))
    raw = (a @ reference.f64(inputs["wk"][0])).reshape(expected[1].shape[1:])
    right = reference.bf16(reference.rope(raw, inputs["seq_lens"]))
    np.testing.assert_array_equal(right, expected[1][0])
    wrong_k = expected[1].copy()
    wrong_k[0] = reference.bf16(reference.rope(raw, inputs["seq_lens"] + 1))
    assert harness.check(as_outputs(task, (expected[0], wrong_k, expected[2])), expected, task)


def test_final_norm_and_residual_are_live():
    task, inputs, reference = case()
    expected = reference.run(**inputs)
    scaled = dict(inputs, final_norm=inputs["final_norm"] * np.float32(1.05))
    assert harness.check(as_outputs(task, reference.run(**scaled)), expected, task)
    no_mlp = dict(inputs, w_down=np.zeros_like(inputs["w_down"]))
    assert harness.check(as_outputs(task, reference.run(**no_mlp)), expected, task)
