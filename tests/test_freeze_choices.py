"""Test the boundary cases of selection separately from TPU timing."""
import pytest

from validation.freeze_choices import values


def options(ratios, grade=3):
    base = [[s, s] for s in ratios]
    row = dict(clock="device", ratio=ratios, source=["baseline"] * len(base), grade=grade)
    return values(row, {"baseline": [base] * 2, "solution": [[[1, 1]] * len(base)] * 2})


def test_mean_does_not_protect_individual_shapes():
    unsafe = options([2, .94], grade=1)
    assert unsafe["gm5"] > 1.05
    assert not any(unsafe[k] for k in ("simple", "fixed", "r3", "agg"))


def test_floor_is_inclusive_but_gain_is_strict():
    assert options([1.4, .95], grade=1)["simple"] > 1
    assert options([1.02, 1], grade=2)["fixed"] == 0
    assert options([1.5, 1 / 1.02])["fixed"] > 1
    assert options([1.05])["agg"] == 0


def test_total_time_can_favor_another_candidate():
    row = dict(clock="device", ratio=[2, 1], source=["shipped", "baseline"], grade=3)
    data = {"shipped": [[[1, 2], [1, 101]]], "baseline": [[[1, 3], [1, 100]]],
            "solution": [[[1, 1], [1, 100]]]}
    assert values(row, data)["best"] > 1.4
    assert values(row, data)["agg"] == 0
    data["solution"][0][0][1] = 2
    with pytest.raises(ValueError, match="archive"):
        values(row, data)
