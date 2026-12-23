"""Scale-free causal time weighting: bin weights, weighted mean, and no-op at epsilon 0."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from training.train_rans_temperature import (
    CAUSAL_BINS,
    CAUSAL_EPSILON_BY_STAGE,
    Residuals,
    causal_bin_weights,
    causal_min_weight,
    causal_time_weights,
    scalar_losses,
)


def test_bin_weights_start_at_one_decay_and_are_detached():
    losses = torch.tensor([1.0, 1.0, 1.0, 1.0])
    weights = causal_bin_weights(losses, 0.5)
    assert float(weights[0]) == 1.0
    assert bool((weights[1:] <= weights[:-1]).all())
    assert float(weights[-1]) == pytest.approx(float(np.exp(-0.5 * 3.0)), rel=1e-6)
    assert weights.requires_grad is False
    assert losses.requires_grad is False


def test_bin_weights_are_scale_free():
    losses = torch.tensor([2.0, 3.0, 5.0])
    assert torch.allclose(
        causal_bin_weights(losses, 2.0), causal_bin_weights(10.0 * losses, 2.0)
    )


def test_bin_weights_are_one_for_zero_losses_and_for_epsilon_zero():
    zeros = torch.zeros(6)
    assert torch.allclose(causal_bin_weights(zeros, 5.0), torch.ones(6))
    losses = torch.tensor([0.1, 0.4, 0.9])
    assert torch.allclose(causal_bin_weights(losses, 0.0), torch.ones(3))


def test_the_scale_ignores_unpopulated_bins():
    losses = torch.tensor([2.0, 2.0, 0.0, 0.0])
    populated = torch.tensor([True, True, False, False])
    expected = torch.tensor(
        [1.0, float(np.exp(-1.0)), float(np.exp(-2.0)), float(np.exp(-2.0))]
    )
    assert torch.allclose(
        causal_bin_weights(losses, 1.0, populated), expected, atol=1e-6
    )


def test_the_row_weights_bin_by_s_and_the_smallest_weight_is_the_last_populated_bin():
    s = torch.tensor([[0.01], [0.02], [0.30], [0.31], [0.90]])
    squared = torch.tensor([1.0, 1.0, 2.0, 2.0, 3.0])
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


def test_epsilon_above_zero_down_weights_late_bins_and_keeps_the_scale():
    n = 64
    s = torch.cat([torch.full((n // 2, 1), 0.01), torch.full((n // 2, 1), 0.95)])
    # the two populated bins carry different residuals (1 vs 10): a constant field would give an
    # identical weighted and unweighted mean and the assertion below would prove nothing
    values = torch.cat([torch.full((n // 2, 1), 1.0), torch.full((n // 2, 1), 10.0)])
    residuals: Residuals = {
        "continuity": values,
        "energy": values,
        "momentum": torch.cat([values, values, values], dim=1),
    }
    plain = scalar_losses(residuals)["continuity"]
    weighted = scalar_losses(residuals, time_s=s, causal_epsilon=2.0)["continuity"]
    assert float(weighted) < float(plain)  # the late-bin residual contributes less
    assert float(weighted) > 0.0
    minimum = causal_min_weight(residuals, s, 2.0)
    assert 0.0 < minimum < 1.0


def test_the_stage_schedule_is_recorded():
    assert len(CAUSAL_EPSILON_BY_STAGE) == 4
    assert CAUSAL_EPSILON_BY_STAGE[0] <= CAUSAL_EPSILON_BY_STAGE[-1]
    assert CAUSAL_BINS == 16
