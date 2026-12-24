"""CPU-only self-check: numpy only, no JAX, no TPU. Run with pytest on any Linux box."""
import json
import pathlib

import numpy as np
import pytest

from tkb import harness, score

TASKS = pathlib.Path(__file__).parent.parent / "tasks"


def small_case(name):
    task = harness.load_task(TASKS / name)
    inputs = harness.make_inputs(task, task["workloads"][0]["axes"], np.random.default_rng(0))
    reference = harness.load_impl(task["dir"] / "reference.py").run
    return task, inputs, reference


def cast(task, outputs):
    # a solution writes ordinary values where the reference marks "not compared" (NaN)
    return [np.nan_to_num(np.asarray(o), nan=0.0).astype(spec["dtype"]) for o, spec in zip(outputs, task["outputs"].values())]


@pytest.mark.parametrize("name", sorted(p.name for p in TASKS.iterdir() if (p / "task.json").exists()))
def test_reference_passes_its_own_check_and_zeros_fail(name):
    task, inputs, reference = small_case(name)
    refs = harness.as_tuple(reference(**inputs))
    assert harness.check(cast(task, refs), refs, task) is None
    assert harness.check(cast(task, [np.zeros_like(r) for r in refs]), refs, task)


def test_flash_attention_known_wrong_outputs_fail():
    task, inputs, reference = small_case("flash_attention_fwd")
    refs = harness.as_tuple(reference(**inputs))
    no_mask = harness.as_tuple(reference(**inputs, causal=False))
    assert harness.check(cast(task, no_mask), refs, task)                       # forgot the causal mask
    assert harness.check(cast(task, [np.zeros_like(r) for r in refs]), refs, task)  # all zeros
    assert harness.check([r.astype(np.float32) for r in refs], refs, task)      # wrong dtype
    assert harness.check(cast(task, [r[:, :1] for r in refs]), refs, task)      # wrong shape


def test_fraction_tolerates_rare_near_misses_only():
    task = {"outputs": {"o": {"dtype": "float32"}}, "tolerance": {"rtol": 0.0, "atol": 0.01, "fraction": 0.999}}
    ref = np.zeros(10_000)

    def out(n_bad, miss):
        o = np.zeros(10_000, np.float32)
        o[:n_bad] = miss
        return [o]

    assert harness.check(out(5, 0.05), [ref], task) is None   # 0.05% of elements, 5x outside
    assert harness.check(out(50, 0.05), [ref], task)          # 0.5% of elements: too many
    assert harness.check(out(1, 0.5), [ref], task)            # one element, 50x outside: too far
    task["tolerance"].pop("fraction")
    assert harness.check(out(1, 0.05), [ref], task)           # without a fraction every element counts


def test_uncompared_elements_must_still_be_finite():
    task = {"outputs": {"o": {"dtype": "float32"}}, "tolerance": {"rtol": 0.0, "atol": 0.01}}
    ref = np.array([1.0, np.nan])
    assert harness.check([np.array([1.0, 7.0], np.float32)], [ref], task) is None  # any finite value where not compared
    assert harness.check([np.array([1.0, np.nan], np.float32)], [ref], task)


def test_output_specific_tolerance_overrides_global_tolerance():
    task = {
        "outputs": {
            "loss": {"dtype": "float32", "tolerance": {"rtol": 0.0, "atol": 0.001}},
            "dx": {"dtype": "float32"},
        },
        "tolerance": {"rtol": 0.0, "atol": 0.1},
    }
    refs = [np.ones(1), np.zeros(2)]
    assert harness.check([np.array([1.005], np.float32), np.zeros(2, np.float32)], refs, task)
    assert harness.check([np.ones(1, np.float32), np.array([0.05, 0.0], np.float32)], refs, task) is None


def test_fused_loss_zero_logits_have_uniform_loss_and_zero_gradients():
    task, inputs, reference = small_case("linear_softmax_cross_entropy_fwd_bwd")
    inputs["x"] = np.zeros_like(inputs["x"])
    inputs["w"] = np.zeros_like(inputs["w"])
    loss, dx, dw = reference(**inputs)
    np.testing.assert_allclose(loss, inputs["x"].shape[0] * np.log(task["workloads"][0]["axes"]["vocab"]))
    np.testing.assert_array_equal(dx, np.zeros_like(dx))
    np.testing.assert_array_equal(dw, np.zeros_like(dw))


def test_fused_loss_is_sensitive_to_labels_and_reduction():
    task, inputs, reference = small_case("linear_softmax_cross_entropy_fwd_bwd")
    expected = harness.as_tuple(reference(**inputs))
    changed = dict(inputs)
    changed["labels"] = (inputs["labels"] + 1) % task["workloads"][0]["axes"]["vocab"]
    actual = harness.as_tuple(reference(**changed))
    assert harness.check(cast(task, actual), expected, task)
    mean_reduced = (expected[0] / inputs["x"].shape[0], *expected[1:])
    assert harness.check(cast(task, mean_reduced), expected, task)


def test_lightning_indexer_is_sensitive_to_sequence_mask():
    _, inputs, reference = small_case("lightning_indexer_fwd")
    expected = reference(**inputs)
    expanded = dict(inputs)
    expanded["seq_lens"] = np.full_like(inputs["seq_lens"], 4096)
    actual = reference(**expanded)
    assert not np.array_equal(actual, expected)


def test_sparse_mla_is_sensitive_to_selected_tokens_and_sinks():
    task, inputs, reference = small_case("sparse_mla_fwd")
    expected = reference(**inputs)
    changed = dict(inputs)
    changed["topk_indices"] = inputs["topk_indices"].copy()
    start = 0
    for seq, kv_len in enumerate(task["workloads"][0]["axes"]["kv_lens"]):
        end = int(inputs["cu_q_lens"][seq + 1])
        selected = changed["topk_indices"][start:end]
        valid = selected != -1
        selected[valid] = (selected[valid] + 1) % kv_len
        start = end
    actual = reference(**changed)
    assert np.max(np.abs(actual - expected)) > 1e-3

    changed = dict(inputs)
    changed["attention_sinks"] = inputs["attention_sinks"] + 30.0
    actual = reference(**changed)
    assert np.max(np.abs(actual - expected)) > 1e-3


def test_sparse_mla_page_table_and_swa_weight_are_live():
    _, inputs, reference = small_case("sparse_mla_fwd")
    expected = reference(**inputs)

    changed = dict(inputs)
    changed["page_indices"] = inputs["page_indices"].copy()
    changed["page_indices"][[0, 1]] = changed["page_indices"][[1, 0]]
    actual = reference(**changed)
    assert np.max(np.abs(actual - expected)) > 1e-3

    changed = dict(inputs)
    changed["swa_l"] = inputs["swa_l"] * 4096.0
    actual = reference(**changed)
    assert np.max(np.abs(actual - expected)) > 1e-3


def test_fused_ep_moe_is_sensitive_to_routing_and_expert_identity():
    task, inputs, reference = small_case("fused_expert_parallel_moe_fwd")
    expected = reference(**inputs)

    changed = dict(inputs)
    changed["gating"] = inputs["gating"][:, ::-1]
    actual = reference(**changed)
    assert harness.check(cast(task, [actual]), [expected], task)

    changed = dict(inputs)
    changed["w1"] = np.roll(inputs["w1"], 1, axis=0)
    changed["w2"] = np.roll(inputs["w2"], 1, axis=0)
    actual = reference(**changed)
    assert harness.check(cast(task, [actual]), [expected], task)


def test_kda_padding_gate_and_state_are_live():
    task, inputs, reference = small_case("kda_fwd_bwd")
    expected = harness.as_tuple(reference(**inputs))

    changed = dict(inputs)
    changed["segment_ids"] = inputs["segment_ids"].copy()
    b, t = np.argwhere(changed["segment_ids"] > 0)[-1]
    changed["segment_ids"][b, t] = 0
    actual = harness.as_tuple(reference(**changed))
    assert harness.check(cast(task, actual), expected, task)
    np.testing.assert_array_equal(actual[0][:, b, t], np.zeros_like(actual[0][:, b, t]))

    changed = dict(inputs)
    changed["gate"] = inputs["gate"] + np.float32(0.5).astype("bfloat16")
    actual = harness.as_tuple(reference(**changed))
    assert harness.check(cast(task, actual), expected, task)

    changed = dict(inputs)
    changed["initial_state"] = inputs["initial_state"] + 0.1
    actual = harness.as_tuple(reference(**changed))
    assert harness.check(cast(task, actual), expected, task)


def test_kda_analytic_vjp_matches_a_float64_directional_finite_difference():
    _, inputs, reference = small_case("kda_fwd_bwd")
    names = (
        "query", "key", "value", "gate", "beta", "initial_state",
        "a_log", "delta_time_bias",
    )
    inputs = {
        key: (value if key == "segment_ids" else value.astype(np.float64))
        for key, value in inputs.items()
    }
    rng = np.random.default_rng(123)
    directions = {name: rng.standard_normal(inputs[name].shape) for name in names}

    def objective(args):
        result = harness.as_tuple(reference(**args))
        return np.sum(result[0] * args["dout"]) + np.sum(result[1] * args["dfinal_state"])

    result = harness.as_tuple(reference(**inputs))
    predicted = sum(np.sum(result[i + 2] * directions[name]) for i, name in enumerate(names))
    epsilon = 1e-5
    plus = dict(inputs)
    minus = dict(inputs)
    for name in names:
        plus[name] = inputs[name] + epsilon * directions[name]
        minus[name] = inputs[name] - epsilon * directions[name]
    measured = (objective(plus) - objective(minus)) / (2 * epsilon)
    np.testing.assert_allclose(measured, predicted, rtol=2e-5, atol=2e-5)


def write(tmp_path, name, ms, error=None):
    entry = {"error": error} if error else {"error": None, "samples_ms": [ms] * 3}
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"workloads": {"w": entry}}))
    return str(path)


def test_rungs(tmp_path):
    base = [write(tmp_path, "b1", 10.0), write(tmp_path, "b2", 10.5)]
    shipped = [write(tmp_path, "s1", 8.0), write(tmp_path, "s2", 8.0)]  # fastest, no spread: threshold 1.02
    rung = lambda ms, **kw: score.score(base, [write(tmp_path, "x", ms, **kw)], shipped)["rung"]
    assert rung(8.0, error="shape") == 0
    assert rung(12.0) == 1   # correct but slower than the shipped kernel
    assert rung(8.1) == 2    # within noise of the shipped kernel
    assert rung(4.0) == 3    # twice as fast as the shipped kernel


def test_extra_baseline_is_an_independent_performance_floor(tmp_path):
    base = [write(tmp_path, "base1", 10.0), write(tmp_path, "base2", 10.0)]
    shipped = [write(tmp_path, "ship1", 8.0), write(tmp_path, "ship2", 8.0)]
    chunked = [write(tmp_path, "chunk1", 6.0), write(tmp_path, "chunk2", 6.0)]
    solution = [write(tmp_path, "sol1", 7.0), write(tmp_path, "sol2", 7.0)]
    result = score.score(base, solution, shipped, [("chunked_xla", chunked)])
    assert result["fastest_baseline"]["w"] == "chunked_xla"
    assert result["fastest_baseline_ms"]["w"] == 6.0
    assert result["rung"] == 1


def test_noise_threshold_covers_every_baseline_family(tmp_path):
    base = [write(tmp_path, "base1", 10.0), write(tmp_path, "base2", 10.0)]
    shipped = [write(tmp_path, "ship1", 8.0), write(tmp_path, "ship2", 9.0)]
    solution = [write(tmp_path, "sol1", 7.9), write(tmp_path, "sol2", 7.9)]
    result = score.score(base, solution, shipped)
    assert result["noise_threshold"] == {"w": 1.125}  # the shipped kernel is fastest; its spread counts
    assert result["rung"] == 2


def test_threshold_floor_and_solution_spread(tmp_path):
    base = [write(tmp_path, "b1", 10.0), write(tmp_path, "b2", 10.0)]
    rung = lambda *ms: score.score(base, [write(tmp_path, f"x{i}", m) for i, m in enumerate(ms)])["rung"]
    assert rung(9.9, 9.9) == 2    # 1.01x is inside the 1.02 floor
    assert rung(9.7, 9.7) == 3
    assert rung(9.0, 9.7) == 2    # median 9.35 (1.07x), but the solution's own spread is 1.078
    assert rung(10.0, 30.0) == 1  # median 20: twice as slow; its own spread of 3 does not excuse that


def test_threshold_ties(tmp_path):
    sol = [write(tmp_path, "x1", 4.0), write(tmp_path, "x2", 5.0)]  # median 4.5, spread 1.25
    base = [write(tmp_path, "b1", 5.625), write(tmp_path, "b2", 5.625)]
    assert score.score(base, sol)["rung"] == 2  # speedup exactly 1.25 = threshold: not faster
    base = [write(tmp_path, "c1", 8.0), write(tmp_path, "c2", 8.0), write(tmp_path, "c3", 10.0)]
    sol = [write(tmp_path, "y1", 10.0), write(tmp_path, "y2", 10.0)]
    assert score.score(base, sol)["rung"] == 2  # speedup exactly 1/1.25: still no slower


def test_threshold_is_per_workload(tmp_path):
    def run(name, a, b):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"workloads": {"a": {"error": None, "samples_ms": [a]},
                                                  "b": {"error": None, "samples_ms": [b]}}}))
        return str(path)
    base = [run("b1", 1.0, 10.0), run("b2", 1.5, 10.0)]  # a is noisy (1.5), b is not
    result = score.score(base, [run("x1", 1.0, 11.0), run("x2", 1.0, 11.0)])
    assert result["noise_threshold"] == {"a": 1.5, "b": 1.02}
    assert result["rung"] == 1  # 10% slower on b is beyond b's own threshold


def test_device_clock_only_when_every_file_has_it(tmp_path):
    def run(name, host, device=None):
        entry = {"error": None, "samples_ms": [host]} | ({"device_samples_ms": [device]} if device else {})
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"workloads": {"a": entry}}))
        return str(path)
    base = [run("b1", 1.0, 0.5), run("b2", 1.0, 0.5)]
    result = score.score(base, [run("x1", 1.0, 0.25), run("x2", 1.0, 0.25)])
    assert (result["clock"], result["rung"]) == ("device", 3)  # host says equal, the device 2x faster
    result = score.score(base, [run("y1", 1.0, 0.25), run("y2", 1.0)])
    assert (result["clock"], result["rung"]) == ("host", 2)  # one process without device times: host for all
