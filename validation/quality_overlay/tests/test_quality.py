"""CPU-only checks for model dimensions, precision witnesses and independent seeds."""
import sys

import numpy as np
import pytest

from tkb import harness
from validation import quality


def task(name):
    return harness.load_task(quality.task_dir(name))


def timed(name):
    return [w["axes"] for w in task(name)["workloads"] if w["timed"]]


def test_shapes():
    forward = timed("flash_attention_fwd")
    assert len(forward) == 4 and timed("flash_attention_bwd") == forward[:3]
    for shape in forward:
        assert shape["heads"] in (16, 32) and shape["head_dim"] == 4096 // 32
        assert shape["seq"] % 128 == 0 and shape["batch"] * shape["seq"] == 4096
    groups = timed("grouped_matmul_fwd")
    assert len(groups) == 4 and all(w["num_groups"] == 128 // 8 for w in groups)
    assert {(w["m"], w["k"], w["n"]) for w in groups} == {
        (m, k, n) for m in (128, 1024) for k, n in ((2048, 768), (768, 2048))
    }
    pages = timed("ragged_paged_attention")
    assert len(pages) == 3
    for w in pages:
        assert w["num_q_heads"] == 32 // 4 and w["num_combined_kv_heads"] == 2 * (8 // 4)
        assert w["head_dim"] == 128 and w["total_num_pages"] == w["pages_per_seq"] * w["max_num_seqs"]
        assert w["pages_per_seq"] * w["page_size"] in (4096, 8192)


def test_product_rounding():
    rope = task("rope_llama3")
    ref = harness.load_impl(rope["dir"] / "reference.py")
    mutant = harness.load_impl(rope["dir"] / "mutants.py").round_only_after_sum
    for s in range(harness.INPUT_SETS):
        inputs = harness.make_inputs(rope, {"tokens": 37}, np.random.default_rng(s))
        right = ref.run(**inputs)
        wrong = mutant(ref, **inputs)
        for want, got in zip(right, wrong, strict=True):
            assert np.all(want[4, :, 0] == 0)
            assert np.all(np.abs(got[4, :, 0]) == 0.0869140625)
        assert harness.check([x.astype("bfloat16") for x in wrong], right, rope)


def test_position_one_precision_gap():
    """Keep this arithmetic stress case separate from the scored workloads."""
    rope = task("rope_llama3")
    ref = harness.load_impl(rope["dir"] / "reference.py")
    mutant = harness.load_impl(rope["dir"] / "mutants.py").round_only_after_sum
    x = np.zeros((1, 1, 128), dtype="bfloat16")
    x[0, 0, [0, 64]] = [27.75, 17.75]
    positions = np.array([1], dtype=np.int32)
    reference = ref.run(x, x, positions)[0][0, 0, 0]
    late = mutant(ref, x, x, positions)[0][0, 0, 0]
    exact = 27.75 * np.cos(1.) - 17.75 * np.sin(1.)
    assert reference == 0 and abs(late) == 0.0517578125
    assert abs(exact - reference) > rope["tolerance"]["atol"]
    assert abs(exact - late) < rope["tolerance"]["atol"]


def test_mxfp4_coverage():
    linear = task("mxfp4_linear_gptoss")
    case = next(w for w in linear["workloads"] if w["id"] == "packed_codebook")
    data = harness.make_inputs(linear, case["axes"], np.random.default_rng(4))
    x = data["x"].astype(np.float32)
    assert np.all(np.count_nonzero(x, axis=1) == 1)
    assert set(x.argmax(axis=1)) == set(np.r_[0:32, 2848:2880])
    assert np.all(data["w_scales"][:, 0] != data["w_scales"][:, -1])
    for block in data["w_blocks"][0, [0, -1]]:
        assert set(block & 15) == set(block >> 4) == set(range(16))


def test_equal_seed_rejected(tmp_path, monkeypatch):
    seed = tmp_path / "control"
    score = tmp_path / "score"
    seed.write_text("17")
    score.write_text("0017\n")
    out = tmp_path / "reports"
    monkeypatch.setattr(sys, "argv", ["check", "--cpu", "--seed-file", str(seed),
                                      "--score-seed-file", str(score), "--out", str(out)])
    with pytest.raises(SystemExit) as raised:
        quality.main()
    assert raised.value.code == 2 and not out.exists()
