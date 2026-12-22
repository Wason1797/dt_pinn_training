"""Regression tests for the coupled scalar PINN fixes."""

from __future__ import annotations

import math

import numpy as np
import torch

from training.train_scalars_pinn import (
    GAMMA_WALL,
    HORIZON_S,
    SCALAR_LOSS_KEYS,
    SOURCE_HEAT,
    ConditionedScalarsRFFMLP,
    ScalarConfig,
    balancer_floors,
    build_conditioning_vectors,
    cdr_residual,
    closed_room_expected_delta_robin,
    window_scalar_residual,
)


def test_conditioning_blinds_outdoor_air_when_windows_are_shut():
    anchors = torch.zeros((2, 25, 3))
    anchors[..., 0] = 420.0
    anchors[..., 1] = 0.0115
    anchors[..., 2] = 20.0
    areas = torch.ones(6)
    mus_shut = torch.zeros((2, 6))
    cond = build_conditioning_vectors(
        n_people=torch.tensor([30.0, 30.0]),
        window_mus=mus_shut,
        c_amb_ppm=torch.tensor([420.0, 1200.0]),
        t_in_c=torch.tensor([16.0, 32.0]),
        x_in=torch.tensor([0.004, 0.020]),
        phi0_anchors_phys=anchors,
        window_areas_m2=areas,
    )
    assert torch.allclose(cond[0], cond[1], atol=1e-6)


def test_flow_adapted_time_gate_is_exact_at_t0_and_faster_when_open():
    torch.manual_seed(0)
    net = ConditionedScalarsRFFMLP()
    x = torch.zeros((2, 3))
    phi0 = torch.tensor([[800.0, 0.010, 22.0], [800.0, 0.010, 22.0]])
    cond = torch.zeros((2, net.cond_dim))
    cond[0, 7] = 0.0  # closed
    cond[1, 7] = 0.5  # half open
    # Hard t=0 exactness (S6)
    pred0 = net(x, torch.zeros((2, 1)), cond, phi0)
    assert torch.allclose(pred0, phi0, atol=1e-6)
    # Faster response at tau=0.05 when open vs closed
    head = net.head_co2[-1]
    assert isinstance(head, torch.nn.Linear)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(1.0)
        pred_early = net(x, torch.full((2, 1), 0.05), cond, phi0)
    assert float(pred_early[1, 0] - phi0[1, 0]) > 4.0 * float(
        pred_early[0, 0] - phi0[0, 0]
    )


def test_window_and_cdr_advection_normalization_bounds_high_speed_residuals():
    u_fast = torch.tensor([[0.0, -5.0, 0.0]])
    grad = torch.tensor([[0.0, 100.0, 0.0]])
    zeros1 = torch.zeros((1, 1))
    zeros3 = torch.zeros((1, 3))
    r_cdr = cdr_residual(
        zeros1,
        grad,
        zeros3,
        u_fast,
        torch.tensor([[1e-3]]),
        torch.tensor([[1e-3]]),
        zeros1,
        1000.0,
        l_ref=7.7355,
    )
    assert abs(float(r_cdr)) < 1.0  # O(0.1), not O(20)
    r_win_t0 = window_scalar_residual(
        torch.tensor([[1400.0]]),
        torch.tensor([[420.0]]),
        zeros1,
        torch.tensor([[5.0]]),
        torch.tensor([[1e-3]]),
        1000.0,
        l_ref=7.7355,
        tau_tilde=torch.tensor([[0.0]]),
    )
    assert float(r_win_t0) == 0.0


def test_rebalanced_scalar_floors_sum_below_term_count():
    floors = balancer_floors(ScalarConfig())
    assert sum(floors.values()) < len(SCALAR_LOSS_KEYS)
    assert floors["mass_h2o"] == 1.75
    assert floors["win_co2"] == 0.75


def test_robin_closed_room_temperature_matches_analytic_solution():
    vol, area = 413.4378, 486.8
    exp = closed_room_expected_delta_robin(30, HORIZON_S, vol, area)
    k = area * GAMMA_WALL / vol
    analytic = (30 * SOURCE_HEAT / (area * GAMMA_WALL)) * (
        1.0 - math.exp(-k * HORIZON_S)
    )
    assert math.isclose(exp["temp_c"], analytic, rel_tol=1e-6)
    assert 0.70 < exp["temp_c"] < 0.78


def test_progress_panels_use_a_fixed_width_window_centred_on_the_mean():
    from training.train_scalars_pinn import (
        PROGRESS_CO2_HALF_RANGE,
        PROGRESS_RH_HALF_RANGE,
        PROGRESS_TEMP_HALF_RANGE,
        progress_panel_specs,
    )

    assert (
        PROGRESS_CO2_HALF_RANGE,
        PROGRESS_RH_HALF_RANGE,
        PROGRESS_TEMP_HALF_RANGE,
    ) == (
        150.0,
        10.0,
        2.5,
    )
    pred = np.zeros((400, 3))
    pred[:, 0] = np.linspace(389.2, 537.7, 400)  # the measured step-1000 dry CO2 span
    pred[:, 1] = 0.005
    pred[:, 2] = np.linspace(14.8, 18.0, 400)
    panels = progress_panel_specs(pred)
    assert len(panels) == 4
    label, title, values, cmap, low, high = panels[0]
    assert label == "dry CO2 [ppm]" and cmap == "viridis"
    assert abs((low + high) / 2 - float(pred[:, 0].mean())) < 1e-9
    assert abs((high - low) - 2 * PROGRESS_CO2_HALF_RANGE) < 1e-9
    assert np.array_equal(values, pred[:, 0])
    # the measured span fills ~50 % of the window, not the 13.3 % of the old 380-1500 ppm range
    assert (values.max() - values.min()) / (high - low) >= 0.4
    assert "mean" in title and "389.2" in title and "537.7" in title
    for panel, half in (
        (panels[2], PROGRESS_RH_HALF_RANGE),
        (panels[3], PROGRESS_TEMP_HALF_RANGE),
    ):
        assert abs((panel[5] - panel[4]) - 2 * half) < 1e-9
