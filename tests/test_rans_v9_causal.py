"""v10 causal time weighting: floor, recalibrated reference, continuity unweighted, per-term min."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from training.train_rans_temperature import (
    CAUSAL_BINS,
    CAUSAL_EPSILON_BY_STAGE,
    CAUSAL_LOSS_REF,
    CAUSAL_TERM_KEYS,
    CAUSAL_WEIGHT_FLOOR,
    Residuals,
    causal_bin_weights,
    causal_min_weight,
    causal_term_min_weights,
    causal_time_weights,
    scalar_losses,
)


def test_bin_weights_start_at_one_decay_and_are_detached():
    losses = torch.full((4,), CAUSAL_LOSS_REF)
    weights = causal_bin_weights(losses, 0.5)
    assert float(weights[0]) == 1.0
    assert bool((weights[1:] <= weights[:-1]).all())
    # bin m has m earlier bins each at the reference loss: w_m = exp(-eps * m / M_pop)
    assert float(weights[-1]) == pytest.approx(
        float(np.exp(-0.5 * 3.0 / 4.0)), rel=1e-6
    )
    assert weights.requires_grad is False
    assert losses.requires_grad is False


def test_converged_bins_unlock_the_late_weights_toward_one():
    # the bug this pins: a mean-normalised exponent is scale-free (equal residuals of any size
    # give exp(-eps*m)); the fixed CAUSAL_LOSS_REF = 5e-3 releases converged early bins
    losses = torch.full((16,), 1e-4)
    w_late = float(causal_bin_weights(losses, 1.5)[-1])
    assert w_late == pytest.approx(
        float(np.exp(-1.5 * 15.0 * 1e-4 / (16.0 * CAUSAL_LOSS_REF))), rel=1e-6
    )
    assert w_late > 0.5
    # the weights grow as the early bins converge, monotone in the residual level
    w_worse = float(causal_bin_weights(torch.full((16,), 1e-3), 1.5)[-1])
    assert w_worse < w_late


def test_unsolved_early_bins_sit_on_the_floor_and_never_vanish():
    # the rans_dynamic_1 scale (MSE losses): momentum_y 2e-2, continuity 1.2e-1. At epsilon >= 1
    # the late bins are pinned on the floor; at every epsilon no bin drops below it.
    for epsilon in CAUSAL_EPSILON_BY_STAGE:
        for level in (2e-2, 1.2e-1):
            weights = causal_bin_weights(torch.full((16,), level), epsilon)
            assert float(weights.min()) >= CAUSAL_WEIGHT_FLOOR - 1e-12
            assert float(weights[-1]) <= 1.0
    for epsilon in (1.0, 1.5):
        for level in (2e-2, 1.2e-1):
            weights = causal_bin_weights(torch.full((16,), level), epsilon)
            # rel 1e-6, not 1e-9: the weights are float32, and float(torch.tensor(0.15)) is
            # 0.15000000596046448 (relative error 4e-8)
            assert float(weights[-1]) == pytest.approx(CAUSAL_WEIGHT_FLOOR, rel=1e-6)
    # and a mid-training level unlocks above the floor at the largest epsilon
    mid = float(causal_bin_weights(torch.full((16,), 2e-3), 1.5)[-1])
    assert mid > CAUSAL_WEIGHT_FLOOR and mid < 1.0


def test_bin_weights_are_one_for_zero_losses_and_for_epsilon_zero():
    zeros = torch.zeros(6)
    assert torch.allclose(causal_bin_weights(zeros, 5.0), torch.ones(6))
    losses = torch.tensor([0.1, 0.4, 0.9])
    assert torch.allclose(causal_bin_weights(losses, 0.0), torch.ones(3))


def test_the_weights_ignore_unpopulated_bins():
    populated = torch.tensor([True, True, False, False])
    filled = torch.tensor([1e-4, 2e-4, 9.0, 9.0])
    short = torch.tensor([1e-4, 2e-4])
    weights_filled = causal_bin_weights(filled, 1.0, populated)
    weights_short = causal_bin_weights(short, 1.0)
    assert torch.allclose(weights_filled[:2], weights_short, atol=1e-12)
    assert float(weights_filled[1]) == pytest.approx(
        float(np.exp(-1.0 * 1e-4 / (2.0 * CAUSAL_LOSS_REF))), rel=1e-6
    )


def test_unpopulated_bin_values_do_not_leak_into_the_cumulative_sum():
    # an empty bin between populated ones must contribute nothing to the shifted sum of any later
    # populated bin, whatever dummy value a caller put there
    populated = torch.tensor([True, True, False, True])
    clean = torch.tensor([1e-4, 2e-4, 0.0, 3e-4])
    dirty = torch.tensor([1e-4, 2e-4, 9.0, 3e-4])
    assert torch.equal(
        causal_bin_weights(clean, 1.0, populated),
        causal_bin_weights(dirty, 1.0, populated),
    )


def test_the_row_weights_bin_by_s_and_the_smallest_weight_is_the_last_populated_bin():
    s = torch.tensor([[0.01], [0.02], [0.30], [0.31], [0.90]])
    squared = torch.full((5,), 1e-4)
    weights, smallest = causal_time_weights(squared, s, 1.0)
    assert weights.shape == (5,)
    assert (
        float(weights[0]) == 1.0
    )  # the earliest populated bin (bin 0) carries weight 1
    assert float(weights[1]) == 1.0
    assert smallest == pytest.approx(float(weights[4]), abs=1e-12)  # last populated bin
    assert 0.0 < smallest < 1.0


def test_epsilon_zero_reproduces_the_unweighted_means_exactly():
    torch.manual_seed(0)
    momentum = torch.randn(32, 3, requires_grad=True)
    continuity = torch.randn(32, 1, requires_grad=True)
    energy = torch.randn(32, 1, requires_grad=True)
    residuals: Residuals = {
        "momentum": momentum,
        "continuity": continuity,
        "energy": energy,
    }
    s = torch.rand(32, 1)
    plain = scalar_losses(residuals)
    with_zero = scalar_losses(residuals, time_s=s, causal_epsilon=0.0)
    with_time_only = scalar_losses(residuals, time_s=s)
    for key in ("momentum_x", "momentum_y", "momentum_z", "continuity", "energy"):
        assert torch.equal(plain[key], with_zero[key])
        assert torch.equal(plain[key], with_time_only[key])


def test_down_weights_late_bins_of_the_four_time_derivative_terms():
    n = 64
    s = torch.cat([torch.full((n // 2, 1), 0.01), torch.full((n // 2, 1), 0.95)])
    # residual components 3e-2 and 1.5e-1 -> mean squares 9e-4 and 2.25e-2: the late bin is
    # above the early one and the pair straddles the 5e-3 reference, so a constant field would
    # prove nothing
    values = torch.cat([torch.full((n // 2, 1), 3e-2), torch.full((n // 2, 1), 1.5e-1)])
    residuals: Residuals = {
        "continuity": values,
        "energy": values,
        "momentum": torch.cat([values, values, values], dim=1),
    }
    plain = scalar_losses(residuals)
    weighted = scalar_losses(residuals, time_s=s, causal_epsilon=1.5)
    for key in ("momentum_x", "momentum_y", "momentum_z", "energy"):
        assert float(weighted[key]) < float(plain[key])
        assert float(weighted[key]) > 0.0
    minimum = causal_min_weight(residuals, s, 1.5)
    expected = float(np.exp(-1.5 * (3e-2) ** 2 / (2.0 * CAUSAL_LOSS_REF)))
    assert minimum == pytest.approx(expected, rel=1e-5)
    assert CAUSAL_WEIGHT_FLOOR <= minimum < 1.0


def test_continuity_is_never_causally_weighted():
    n = 64
    s = torch.cat([torch.full((n // 2, 1), 0.01), torch.full((n // 2, 1), 0.95)])
    early = torch.full((n // 2, 1), 3e-2)
    late = torch.full((n // 2, 1), 1.5e-1)
    continuity = torch.cat([early, late])
    momentum = torch.cat([continuity, continuity, continuity], dim=1)
    residuals: Residuals = {"continuity": continuity, "momentum": momentum}
    plain = scalar_losses(residuals)["continuity"]
    weighted = scalar_losses(residuals, time_s=s, causal_epsilon=1.5)["continuity"]
    assert torch.equal(plain, weighted)
    # presence control: the momentum rows of the same batch ARE down-weighted
    assert float(
        scalar_losses(residuals, time_s=s, causal_epsilon=1.5)["momentum_y"]
    ) < float(plain)


def test_per_term_min_weights_name_the_four_weighted_terms_and_ignore_continuity():
    # 16 populated bins so the floor can bind: a momentum_y MSE of 2e-2 over 15 earlier bins is
    # exp(-1.5 * 15/16 * 2e-2 / 5e-3) ~ 4e-4 before the floor
    n_bins = 16
    s = torch.tensor([[(index + 0.5) / n_bins] for index in range(n_bins)])
    momentum = torch.zeros(n_bins, 3)
    momentum[:, 0] = 1e-5**0.5  # MSE 1e-5: nearly unlocked
    momentum[:, 1] = 2e-2**0.5  # MSE 2e-2: on the floor
    momentum[:, 2] = 1e-5**0.5
    residuals: Residuals = {
        "momentum": momentum,
        "continuity": torch.full((n_bins, 1), 0.5),  # huge, must not bind the minimum
        "energy": torch.full((n_bins, 1), 1e-5**0.5),
    }
    per_term = causal_term_min_weights(residuals, s, 1.5)
    assert (
        tuple(per_term)
        == CAUSAL_TERM_KEYS
        == (
            "momentum_x",
            "momentum_y",
            "momentum_z",
            "energy",
        )
    )
    assert "continuity" not in per_term
    # rel 1e-6: float32 tensor clamped at 0.15 reads 0.15000000596046448
    assert per_term["momentum_y"] == pytest.approx(CAUSAL_WEIGHT_FLOOR, rel=1e-6)
    assert per_term["momentum_x"] > 0.9
    assert causal_min_weight(residuals, s, 1.5) == pytest.approx(
        per_term["momentum_y"], rel=1e-12
    )


def test_the_stage_schedule_is_recorded():
    assert len(CAUSAL_EPSILON_BY_STAGE) == 4
    assert CAUSAL_EPSILON_BY_STAGE == (0.5, 1.0, 1.5, 1.0)
    assert CAUSAL_BINS == 16
    assert CAUSAL_LOSS_REF == 5e-3
    assert CAUSAL_WEIGHT_FLOOR == 0.15
