"""The ladder: one axis of variation at a time, stepped, in order, then the measured distribution."""

import pytest
import torch

from training.old_protocols.curriculum import (
    DEFAULT_STAGES,
    case_at,
    lerp,
    probe_block,
    validate_stages,
)

STAGES = (
    {
        "name": "first",
        "fraction": 0.5,
        "sealed": True,
        "walk": {"co2": (0.0, 1.0)},
        "rest": 0.0,
        "steps": 4,
    },
    {"name": "second", "fraction": 0.25, "sealed": False, "walk": {}, "rest": 0.0},
    {
        "name": "full",
        "fraction": 0.25,
        "sealed": False,
        "walk": {},
        "rest": 0.0,
        "uniform": True,
    },
)


def test_the_first_iteration_is_the_first_stage():
    assert case_at(0, 400, STAGES).name == "first"


def test_the_last_iteration_is_the_last_stage():
    assert case_at(399, 400, STAGES).name == "full"


def test_a_stage_walks_its_knob_and_holds_the_others_at_rest():
    start = case_at(0, 400, STAGES)
    end = case_at(190, 400, STAGES)
    assert start.levels["co2"] == pytest.approx(0.0)
    assert end.levels["co2"] > 0.9
    assert start.levels["temperature"] == 0.0
    assert end.levels["temperature"] == 0.0


def test_a_walk_is_stepped_not_linear():
    """Four steps means four distinct levels: 0, 1/3, 2/3, 1."""
    levels = [case_at(i, 400, STAGES).levels["co2"] for i in range(0, 200)]
    distinct = sorted(set(round(value, 6) for value in levels))
    assert len(distinct) == 4
    assert distinct[0] == pytest.approx(0.0)
    assert distinct[1] == pytest.approx(1 / 3, abs=1e-6)
    assert distinct[2] == pytest.approx(2 / 3, abs=1e-6)
    assert distinct[3] == pytest.approx(1.0)


def test_a_walk_never_goes_backwards():
    values = [case_at(i, 400, STAGES).levels["co2"] for i in range(0, 200, 7)]
    assert values == sorted(values)


def test_the_case_reports_its_step():
    case = case_at(120, 400, STAGES)  # inside the third quarter of the first stage
    assert (case.step, case.steps) == (2, 4)


def test_the_uniform_stage_says_so():
    assert case_at(350, 400, STAGES).uniform is True
    assert case_at(10, 400, STAGES).uniform is False


def test_fractions_may_not_exceed_one():
    too_much = (
        {"name": "a", "fraction": 0.7, "sealed": True, "walk": {}, "rest": 0.0},
        {"name": "b", "fraction": 0.7, "sealed": True, "walk": {}, "rest": 0.0},
    )
    with pytest.raises(ValueError, match="greater than 1"):
        validate_stages(too_much)


def test_an_unknown_knob_is_a_typo_not_a_silent_default():
    bad = (
        {
            "name": "x",
            "fraction": 1.0,
            "sealed": True,
            "walk": {"co": (0.0, 1.0)},
            "rest": 0.0,
        },
    )
    with pytest.raises(ValueError, match="co"):
        validate_stages(bad)


def test_the_default_ladder_is_valid_and_ends_mixed():
    validate_stages(DEFAULT_STAGES)
    assert DEFAULT_STAGES[0]["name"] == "sealed_still"
    assert DEFAULT_STAGES[0]["fraction"] == pytest.approx(0.02)
    assert DEFAULT_STAGES[-1].get("uniform") is True
    assert DEFAULT_STAGES[-1]["fraction"] == pytest.approx(1 / 3, abs=0.01)


def test_lerp_lands_on_the_bounds():
    assert lerp(0.0, 420.0, 3759.0) == pytest.approx(420.0)
    assert lerp(1.0, 420.0, 3759.0) == pytest.approx(3759.0)
    assert lerp(0.5, 0.0, 2.0) == pytest.approx(1.0)


def test_a_probe_block_shares_one_level_and_jitters_per_probe():
    values = probe_block(
        0.5, 400.0, 1400.0, spread=25.0, n_rows=256, device=torch.device("cpu")
    )
    assert values.shape == (256, 9)
    assert (
        float(values.mean(dim=1).std()) < 25.0
    )  # one shared level, not nine independent draws
    assert 850.0 < float(values.mean()) < 950.0
    assert float(values.min()) >= 400.0 and float(values.max()) <= 1400.0
