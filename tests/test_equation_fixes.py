"""Regression tests for the low-complexity RANS/scalar fixes."""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from training import rans_train, train_rans_temperature, train_scalars_pinn


@lru_cache(maxsize=1)
def _thermal_scene():
    geometry = train_rans_temperature.load_geometry(train_rans_temperature.GEOMETRY_DIR)
    scales = train_rans_temperature.reference_scales(
        geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0)
    )
    grids = train_rans_temperature.build_grids(geometry, dims=(96, 64, 32))
    fluid = train_rans_temperature.fluid_voxels(
        grids.domain, seeds=train_rans_temperature.fluid_seeds(geometry)
    )
    return geometry, scales, grids, fluid


@lru_cache(maxsize=1)
def _rans_scene():
    geometry = rans_train.load_geometry(rans_train.GEOMETRY_DIR)
    scales = rans_train.reference_scales(
        geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0)
    )
    grids = rans_train.build_grids(geometry, dims=(96, 64, 32))
    fluid = rans_train.fluid_voxels(
        grids.domain, seeds=rans_train.fluid_seeds(geometry)
    )
    return geometry, scales, grids, fluid


def _two_strata(count: int) -> np.ndarray:
    points = np.zeros((count, 3))
    points[count // 2 :, 0] = 1.0
    return points


def test_thermal_make_batch_shuffles_points_across_parameter_rows(monkeypatch):
    module = train_rans_temperature
    geometry, scales, grids, fluid = _thermal_scene()
    model = module.FourierMLP(n_f=8, width=16, layers=2)
    mask = module.FluidMask(grids.mask, 0.12)
    n_points = 60
    stage = module.Stage(
        label="coarse spin-up",
        iterations=1,
        lr=8e-4,
        parameterised=True,
        points=module.SampleConfig(n_points, 0, 0),
    )
    points = _two_strata(n_points)
    params = np.array(
        [
            [0.1, 0, 0, 0, 0, 0, 0.5, 0.5],
            [0.9, 0, 0, 0, 0, 0, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    monkeypatch.setattr(
        module,
        "sample_interior",
        lambda *args, **kwargs: SimpleNamespace(
            points=points.copy(),
            stratum=np.full(n_points, "bulk"),
            mix={"bulk": 1.0},
        ),
    )
    monkeypatch.setattr(module, "sample_parameters", lambda n, rng: params[:n].copy())
    batch = module.make_batch(
        model,
        mask,
        geometry,
        grids,
        fluid,
        scales,
        stage,
        np.random.default_rng(0),
        batch_mu=2,
    )
    for tensor in (batch.interior,):
        assert tensor is not None
        features = tensor.detach().numpy()
        xs = features[:, 0]
        assert len(np.unique(np.round(xs, 6))) == 2
        left, right = float(xs.min()), float(xs.max())
        rows = np.unique(np.round(features[:, 3:], 6), axis=0)
        assert len(rows) == 2
        for row in rows:
            selected = np.all(np.isclose(features[:, 3:], row), axis=1)
            assert np.isclose(xs[selected], left).any()
            assert np.isclose(xs[selected], right).any()


def test_rans_make_batch_shuffles_points_across_parameter_rows(monkeypatch):
    module = rans_train
    geometry, scales, grids, fluid = _rans_scene()
    model = module.FourierMLP(n_f=8, width=16, layers=2)
    mask = module.FluidMask(grids.mask, 0.12)
    n_points = 60
    stage = module.Stage(
        label="window 1",
        window=1,
        iterations=1,
        lr=5e-4,
        transient=True,
        parameterised=True,
        points=module.SampleConfig(n_points, 0, 0, n_points),
    )
    points = _two_strata(n_points)
    params = np.array([[0.1, 0, 0, 0, 0, 0], [0.9, 0, 0, 0, 0, 0]], dtype=np.float64)
    monkeypatch.setattr(
        module,
        "sample_interior",
        lambda *args, **kwargs: SimpleNamespace(
            points=points.copy(),
            stratum=np.full(n_points, "bulk"),
            mix={"bulk": 1.0},
        ),
    )
    monkeypatch.setattr(module, "sample_parameters", lambda n, rng: params[:n].copy())
    batch = module.make_batch(
        model,
        mask,
        geometry,
        grids,
        fluid,
        scales,
        stage,
        np.random.default_rng(0),
        None,
        batch_mu=2,
    )
    for tensor in (batch.interior, batch.initial):
        assert tensor is not None
        features = tensor.detach().numpy()
        xs = features[:, 0]
        assert len(np.unique(np.round(xs, 6))) == 2
        left, right = float(xs.min()), float(xs.max())
        rows = np.unique(np.round(features[:, 4:], 6), axis=0)
        assert len(rows) == 2
        for row in rows:
            selected = np.all(np.isclose(features[:, 4:], row), axis=1)
            assert np.isclose(xs[selected], left).any()
            assert np.isclose(xs[selected], right).any()


def _dummy_scales() -> train_rans_temperature.Scales:
    return train_rans_temperature.Scales(
        centre=np.zeros(3),
        l_ref=7.7355,
        u_ref=12.510,
        re_0=6.4e6,
        u_max=5.0,
        window_edges=(0.0, 15.0, 75.0, 300.0),
        ri_0=0.0488,
    )


def test_momentum_force_scale_amplifies_low_speed_buoyancy():
    module = train_rans_temperature
    scales = _dummy_scales()
    features = torch.zeros((4, 11), dtype=torch.float64)
    features[0, 3:9] = 0.9  # high speed
    features[1, 3:9] = 0.5  # reference speed -> scale == 1.0
    features[2, 3] = 0.08  # low-speed buoyant (A13 regime)
    features[2, 9] = 1.0
    features[2, 10] = 0.5
    # row 3: closed room (mu == 0) -> scale == 1.0 (no amplification)
    scale = module.momentum_force_scale(features, scales)
    assert torch.isclose(scale[1], torch.tensor(1.0, dtype=torch.float64))
    assert torch.isclose(scale[3], torch.tensor(1.0, dtype=torch.float64))
    assert float(scale[0]) > float(scale[1]) > float(scale[2])
    assert not scale.requires_grad


def test_balanced_window_weights_split_a_mixed_row_fifty_fifty_open_and_shut():
    """Squared weights: a mixed row gives half its windows_t weight to the open panes and half to
    the shut panes, and every row keeps the same total (mean squared weight 1.0)."""
    module = train_rans_temperature
    drive = torch.zeros((3, 6, 4, 1), dtype=torch.float64)
    drive[0] = 0.3  # all six open
    drive[1, 2] = 0.5  # window 3 alone open
    drive[2] = 0.0  # all shut
    weights = module.balanced_window_weights(drive)
    assert weights.shape == drive.shape
    assert not weights.requires_grad
    squared = weights**2
    for row in range(3):
        assert abs(float(squared[row].mean()) - 1.0) < 1e-12
    total = float(squared[1].sum())
    assert abs(float(squared[1, 2].sum()) / total - 0.5) < 1e-12
    assert abs(float(squared[1, 2].mean()) - 3.0) < 1e-12
    assert abs(float(squared[1, 0].mean()) - 0.6) < 1e-12
    assert not hasattr(module, "window_thermal_scale")
    with pytest.raises(ValueError):
        module.balanced_window_weights(torch.zeros(6, 4))


def test_window_velocity_scale_uses_the_widest_opening_and_the_open_fraction():
    module = train_rans_temperature
    features = torch.zeros((6, 11), dtype=torch.float64)
    features[0, 3] = 0.3  # one pane at 0.3 -> mu_max 0.3, one of six open
    features[1, 3] = 1.0  # one pane at 1.0 -> mu_max 1.0, capped at 0.50
    features[2, 3:9] = 0.0  # the all-shut anchor -> 1.0
    features[3, 3], features[3, 4] = 0.3, 0.1  # two open -> mu_max 0.3, two of six
    features[4, 3] = 0.06  # mu_max 0.06 -> floored to 0.10
    features[5, 3:9] = 1.0  # all six at 1.0 -> capped at 0.50, sqrt(1) = 1
    scale = module.window_velocity_scale(features)

    def expected(mu_max: float, open_count: int) -> float:
        capped = min(max(mu_max, 0.10), 0.50) / 0.5
        return capped * (open_count / 6.0) ** 0.5

    want = torch.tensor(
        [
            expected(0.3, 1),
            expected(1.0, 1),
            1.0,
            expected(0.3, 2),
            expected(0.06, 1),
            expected(1.0, 6),
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(scale.reshape(-1), want, atol=1e-12)
    assert module.WINDOW_SPEED_FLOOR == 0.10
    assert not hasattr(
        module, "LOW_SPEED_SHUT_FLOOR"
    )  # shut = wall, no fallback divisor
    assert not hasattr(module, "SHUT_PANE_BOOST")
    assert not scale.requires_grad


def test_the_open_pane_divisor_holds_a_constant_relative_error_weight():
    """A fixed relative error on the imposed speed carries the same loss on every open count
    and every opening up to 0.5: (N_open/6) * mu^2 / scale^2 == 1/4.

    scalar_losses["windows"] averages over all six panes, so a single-window row would carry
    1/6 of its pane residual without the sqrt(open fraction) factor; the mu_max cap then makes
    the weight follow the pane's own target speed squared instead of the row's mean opening.
    """
    module = train_rans_temperature
    for count in (1, 2, 3, 6):
        for mu in (0.10, 0.30, 0.50):
            features = torch.zeros((1, 11), dtype=torch.float64)
            features[0, 3 : 3 + count] = mu
            scale = float(module.window_velocity_scale(features))
            assert abs((count / 6.0) * mu**2 / scale**2 - 0.25) < 1e-9
    # above 0.5 the divisor is pinned at 1.0, so the raw speed carries the weight
    all_open = torch.zeros((1, 11), dtype=torch.float64)
    all_open[0, 3:9] = 1.0
    assert torch.allclose(
        module.window_velocity_scale(all_open),
        torch.ones((1, 1), dtype=torch.float64),
        atol=1e-12,
    )


def test_mass_balance_scale_is_the_relative_inflow_with_floors_and_cap():
    module = train_rans_temperature
    q_ratio = torch.tensor([0.5, 0.1, 0.05, 0.87, 0.0], dtype=torch.float64)
    active = torch.tensor([True, True, True, True, False])
    flux = module.mass_balance_scale(q_ratio, active, module.Q_RATIO_FLOOR)
    slab = module.mass_balance_scale(q_ratio, active, module.Q_RATIO_FLOOR_SLAB)
    assert torch.allclose(
        flux, torch.tensor([1.0, 0.2, 0.16, 1.0, 1.0], dtype=torch.float64), atol=1e-12
    )
    assert torch.allclose(
        slab, torch.tensor([1.0, 0.3, 0.3, 1.0, 1.0], dtype=torch.float64), atol=1e-12
    )


def test_v6_removes_soft_thermal_penalties_and_their_config_fields():
    module = train_rans_temperature
    assert "thermal_bounds" not in module.LOSS_KEYS
    assert "isothermal" not in module.LOSS_KEYS
    assert not hasattr(module, "thermal_bounds_residual")
    assert not hasattr(module, "isothermal_residual")
    assert not hasattr(module, "FLOOR_THERMAL_BOUNDS")
    assert not hasattr(module, "FLOOR_ISOTHERMAL")
    cfg = module.RunConfig()
    assert not hasattr(cfg, "floor_thermal_bounds")
    assert not hasattr(cfg, "floor_isothermal")


def test_thermal_quiescent_gate_keeps_low_speed_transport():
    module = train_rans_temperature
    zero = module.quiescent_gate(torch.zeros(1, 6))
    assert float(zero) == 0.0
    low = torch.zeros(1, 6)
    low[0, 0] = module.LOW_SPEED_MU_RANGE[0]
    gate = float(module.quiescent_gate(low))
    assert gate > 0.98


def test_sample_parameters_includes_a_low_speed_buoyant_row():
    module = train_rans_temperature
    for seed in range(5):
        params = module.sample_parameters(8, np.random.default_rng(seed))
        active = params[:, :6] > 0.0
        counts = active.sum(axis=1)
        mu_min, mu_max = module.LOW_SPEED_BUOYANT_MU_RANGE
        in_range = np.all(
            (~active) | ((params[:, :6] >= mu_min) & (params[:, :6] <= mu_max)),
            axis=1,
        )
        low_count = (counts >= 1) & (
            counts < module.LOW_SPEED_BUOYANT_WINDOW_COUNT_BOUNDS[1]
        )
        delta = np.abs(params[:, 6] - params[:, 7])
        buoyant = delta >= module.LOW_SPEED_BUOYANT_DELTA_RANGE[0]
        assert (low_count & in_range & buoyant).any()
    # at the eight-vector budget the two Sobol rows must both be non-isothermal (n_sobol = 2 <
    # OPEN_ISOTHERMAL_MIN_SOBOL_ROWS = 4), so the open isothermal anchor is asserted at the large
    # budget where it exists -- A12 is structural, the anchor is coverage, not a gate
    params = module.sample_parameters(2_000, np.random.default_rng(0))
    open_rows = params[:, :6].sum(axis=1) > 0.0
    isothermal = params[:, 6] == params[:, 7]
    assert (open_rows & isothermal).any()


def test_scalar_initial_sampling_covers_2000_ppm_wet():
    module = train_scalars_pinn
    coeffs = module.sample_scenario_coefficients(np.random.default_rng(0), 2000)
    c_dry = coeffs[:, 0, 0]
    x_h2o = coeffs[:, 1, 0]
    c_wet = c_dry * (1.0 - x_h2o)
    lo_c, hi_c = module.SCENARIO_CO2_WET_PPM_RANGE
    lo_t, hi_t = module.SCENARIO_TEMP_C_RANGE
    lo_rh, hi_rh = module.SCENARIO_RH_PCT_RANGE
    assert c_wet.min() < lo_c + 0.05 * (hi_c - lo_c)
    assert c_wet.max() > hi_c - 0.05 * (hi_c - lo_c)
    assert float(coeffs[:, 2, 0].min()) < lo_t + 0.5
    assert float(coeffs[:, 2, 0].max()) > hi_t - 0.5
    assert (
        float(x_h2o.min())
        < float(module.rh_to_xh2o_np(np.array(lo_t), np.array(lo_rh))) * 1.5
    )
    assert (
        float(x_h2o.max())
        > float(module.rh_to_xh2o_np(np.array(hi_t), np.array(hi_rh))) * 0.5
    )


def test_scalar_closed_room_analytic_conservation():
    module = train_scalars_pinn
    volume = 415.0
    n_people = 30.0
    expected = module.closed_room_expected_delta(
        int(n_people), module.HORIZON_S, volume
    )
    sources = (module.SOURCE_CO2, module.SOURCE_H2O, module.SOURCE_HEAT)
    deltas = (module.DELTA_C_PPM, module.DELTA_X, module.DELTA_T_C)
    exp_vals = (expected["co2_ppm"], expected["x_h2o"], expected["temp_c"])
    for src, delta, dphi in zip(sources, deltas, exp_vals):
        dphi_dtau = torch.tensor([[dphi]], dtype=torch.float64)
        zeros3 = torch.zeros((1, 3), dtype=torch.float64)
        d_eff = torch.tensor([[1e-3]], dtype=torch.float64)
        src_density = torch.tensor([[n_people * src / volume]], dtype=torch.float64)
        l_ref = _dummy_scales().l_ref
        r_cdr = module.cdr_residual(
            dphi_dtau,
            zeros3,
            zeros3,
            zeros3,
            d_eff,
            d_eff,
            src_density,
            delta,
            l_ref,
        )
        assert float(r_cdr.abs()) < 1e-9
        r_glob = module.global_conservation_residual(
            mean_dphi_dt=torch.tensor([dphi / module.HORIZON_S], dtype=torch.float64),
            n_people=torch.tensor([n_people], dtype=torch.float64),
            source_rate=src,
            window_exchange=torch.tensor([0.0], dtype=torch.float64),
            wall_loss=torch.tensor([0.0], dtype=torch.float64),
            volume_m3=volume,
            delta_phi=delta,
            q_in_m3_s=torch.tensor([0.0], dtype=torch.float64),
        )
        assert abs(float(r_glob)) < 1e-9


def test_global_conservation_normalization_balances_open_and_closed():
    module = train_scalars_pinn
    volume = 415.0
    closed = module.global_conservation_residual(
        mean_dphi_dt=torch.tensor([0.0]),
        n_people=torch.tensor([30.0]),
        source_rate=module.SOURCE_CO2,
        window_exchange=torch.tensor([0.0]),
        wall_loss=torch.tensor([0.0]),
        volume_m3=volume,
        delta_phi=module.DELTA_C_PPM,
        q_in_m3_s=torch.tensor([0.0]),
    )
    open_residual = module.global_conservation_residual(
        mean_dphi_dt=torch.tensor([0.0]),
        n_people=torch.tensor([0.0]),
        source_rate=module.SOURCE_CO2,
        window_exchange=torch.tensor([-10_000.0]),
        wall_loss=torch.tensor([0.0]),
        volume_m3=volume,
        delta_phi=module.DELTA_C_PPM,
        q_in_m3_s=torch.tensor([10.0]),
    )
    assert abs(float(open_residual)) / abs(float(closed)) < 10.0


def test_interior_continuity_scale_uses_mu_mean_with_floor_and_cap():
    module = train_rans_temperature
    features = torch.zeros((8, 11), dtype=torch.float64)
    features[0, 3:9] = 0.5  # all-open mu 0.5 -> mu_mean 0.5 -> 1.0
    features[1, 3:9] = 0.0  # shut anchor -> guarded to 1.0
    features[2, 3:9] = torch.tensor(
        [0.6, 0.0, 0.6, 0.0, 0.6, 0.0], dtype=torch.float64
    )  # half-open -> mu_mean 0.3 -> 0.6
    features[3, 3] = 0.3  # single-window 0.3 -> mean 0.05 -> floored 0.25 -> 0.5
    features[4, 3:9] = 1.0  # all-open 1.0 -> capped at 0.50 -> 1.0
    features[5, 3:9] = 0.7  # all-open 0.7 (the audit probe) -> capped -> 1.0
    features[6, 3:9] = 0.6  # all-open 0.6 -> capped -> 1.0
    features[7, 3] = 0.12  # single-window 0.12 -> mean 0.02 -> floored 0.25 -> 0.5
    scale = module.interior_continuity_scale(features)
    expected = torch.tensor(
        [1.0, 1.0, 0.6, 0.5, 1.0, 1.0, 1.0, 0.5], dtype=torch.float64
    ).reshape(-1, 1)
    assert module.CONTINUITY_MU_MEAN_FLOOR == 0.25
    assert torch.allclose(scale, expected, atol=1e-12)
    assert not scale.requires_grad


def test_fluid_mask_seals_shut_inlets_and_leaves_open_ones_untouched():
    """mu_k = 0 is a wall, not a weighted residual: 0 on the pane, no cap at mu_k >= 0.01."""
    module = train_rans_temperature
    geometry, scales, grids, _ = _thermal_scene()
    mask = module.FluidMask(
        grids.mask,
        0.12,
        closed_windows=geometry.closed_windows,
        active_inlets=geometry.inlets,
    )
    assert mask.inlet_low.shape == (6, 3) and mask.inlet_high.shape == (6, 3)
    rng = np.random.default_rng(7)
    on_window2 = torch.as_tensor(
        module.sample_patch(geometry.inlets[1], 24, rng), dtype=torch.float64
    )
    on_window1 = torch.as_tensor(
        module.sample_patch(geometry.inlets[0], 24, rng), dtype=torch.float64
    )
    mu = torch.tensor([0.5, 0.0, 0.5, 0.5, 0.5, 0.5], dtype=torch.float64)
    assert float(mask.wall_distance(on_window2, mu=mu).max()) == 0.0
    rows = mu.unsqueeze(0).repeat(len(on_window2), 1)
    assert float(mask.wall_distance(on_window2, mu=rows).max()) == 0.0
    assert float(mask(on_window2, mu=mu).max()) == 0.0
    # an open pane keeps the base distance exactly: the gate is 1.0 by mu = 0.01
    base = mask.wall_distance(on_window1)
    assert torch.equal(mask.wall_distance(on_window1, mu=mu), base)
    low = torch.tensor([0.0, 0.01, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    assert torch.allclose(
        mask.wall_distance(on_window2, mu=low),
        mask.wall_distance(on_window2),
        atol=1e-7,
    )
    # presence control: without mu the inlets are not capped (the pre-ft4 behaviour)
    assert float(mask.wall_distance(on_window2).mean()) > 0.05
    # a wrong mu width is a caller bug, not a silent broadcast
    with pytest.raises(ValueError):
        mask.wall_distance(on_window2, mu=torch.zeros((len(on_window2), 5)))
    # the thermal twin is gone: the mask carries the velocity seal only
    assert not hasattr(mask, "shut_inlet_mask")
    assert not hasattr(mask, "wall_distance_and_thermal_gate")
    assert not hasattr(module, "INLET_THERMAL_DELTA_M")


def test_evaluate_zeroes_velocity_on_a_shut_window_with_finite_derivatives():
    """The whole point of the seal: uvw = 0 on the shut pane, not 'small and weighted'."""
    module = train_rans_temperature
    geometry, scales, grids, _ = _thermal_scene()
    mask = module.FluidMask(
        grids.mask,
        0.12,
        closed_windows=geometry.closed_windows,
        active_inlets=geometry.inlets,
    )
    torch.manual_seed(0)
    model = module.FourierMLP(n_f=8, width=16, layers=2).to(torch.float64)
    rng = np.random.default_rng(3)
    points = module.sample_patch(geometry.inlets[1], 12, rng)
    params = np.tile([0.5, 0.0, 0.5, 0.5, 0.5, 0.5, 0.3, 0.7], (len(points), 1))
    features = module.to_features(points, params, scales)
    field = module.evaluate(
        model, mask, features, scales, need_jacobian=True, need_laplacian=True
    )
    assert float(field.uvw.abs().max()) < 1e-8
    assert torch.isfinite(field.jacobian).all()
    assert torch.isfinite(field.laplacian).all()


def test_evaluate_leaves_a_shut_window_pane_free_and_finite():
    """No hard shut-inlet gate: theta on a shut pane is the head's own bounded value with finite
    derivatives, and it is no longer pinned to theta_room by construction."""
    module = train_rans_temperature
    geometry, scales, grids, _ = _thermal_scene()
    mask = module.FluidMask(
        grids.mask,
        0.12,
        closed_windows=geometry.closed_windows,
        active_inlets=geometry.inlets,
    )
    torch.manual_seed(0)
    model = module.FourierMLP(n_f=8, width=16, layers=2).to(torch.float64)
    rng = np.random.default_rng(5)
    on_window2 = module.sample_patch(geometry.inlets[1], 16, rng)
    theta_in, theta_room = 0.2, 0.7
    shut = np.tile(
        [0.5, 0.0, 0.5, 0.5, 0.5, 0.5, theta_in, theta_room], (len(on_window2), 1)
    )
    field = module.evaluate(
        model,
        mask,
        module.to_features(on_window2, shut, scales),
        scales,
        need_jacobian=True,
        need_laplacian=True,
    )
    assert torch.isfinite(field.theta).all()
    assert field.grad_theta is not None and torch.isfinite(field.grad_theta).all()
    assert field.lap_theta is not None and torch.isfinite(field.lap_theta).all()
    assert torch.all(field.theta >= theta_in - 1e-9)
    assert torch.all(field.theta <= theta_room + 1e-9)
    # presence control: with the hard gate gone the pane is free to carry a mixing fraction
    assert float((field.theta - field.theta_room).abs().max()) > 1e-6


def _energy_residual_fixture(perturbed: bool):
    """(module, model, mask, features, scales, stage) for the energy-residual tests.

    Two rows: the room centre and a point on the shut window 0 pane, with mu = (0, 0.5, 0, 0, 0, 0).
    ``perturbed=False`` zeroes both velocity heads so the stagnant branch is the only one left;
    ``perturbed=True`` wakes the temperature and buoyancy heads so the derivatives are non-zero.
    """
    module = train_rans_temperature
    geometry, scales, grids, _ = _thermal_scene()
    mask = module.FluidMask(
        grids.mask,
        0.12,
        closed_windows=geometry.closed_windows,
        active_inlets=geometry.inlets,
    )
    rng = np.random.default_rng(3)
    points = np.concatenate(
        [
            np.asarray(scales.centre, dtype=np.float64).reshape(1, 3),
            module.sample_patch(geometry.inlets[0], 1, rng),
        ],
        axis=0,
    )
    params = np.tile([0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.2, 0.7], (2, 1))
    features = module.to_features(points, params, scales)
    stage = module.Stage(
        label="test",
        iterations=1,
        lr=1e-4,
        parameterised=True,
        points=module.SampleConfig(2, 4, 4),
        rar=False,
    )
    torch.manual_seed(0)
    model = module.FourierMLP(n_f=8, width=16, layers=2).to(torch.float64)
    with torch.no_grad():
        if perturbed:
            torch.nn.init.normal_(model.temperature[-1].weight, std=0.2)
            torch.nn.init.normal_(model.buoyancy_vel[-1].weight, std=0.1)
        else:
            model.velocity.weight.zero_()
            model.velocity.bias.zero_()
            model.buoyancy_vel[-1].weight.zero_()
            model.buoyancy_vel[-1].bias.zero_()
    return module, model, mask, features, scales, stage


def test_the_energy_diffusivity_takes_its_own_background_speed_floor():
    """_effective_diffusivity forwards eps_u to the Chen & Xu closure; the momentum default stays
    on EDDY_EPS_U = 1e-3, and a stagnant core point gets alpha 3.55e-5 against 2.2e-7 at the pane."""
    module, model, mask, features, scales, _ = _energy_residual_fixture(perturbed=False)
    assert module.EDDY_EPS_U == 1e-3
    assert module.ENERGY_EPS_U == 0.02
    assert module.ENERGY_EPS_U_STAGES == (0.05, 0.025, 0.015)
    assert module.FINE_ONLY_ENERGY_EPS_U == 0.015
    assert module.ENERGY_TRANSPORT_RATIO == 5.0
    assert not hasattr(module, "ENERGY_TRANSPORT_REF_U")
    field = module.evaluate(model, mask, features, scales)
    alpha = module._effective_diffusivity(field, scales, 0.0, eps_u=module.ENERGY_EPS_U)
    nu_t = module.eddy_viscosity(
        field.uvw,
        field.wall_distance,
        scales.h_room,
        scales.l_ref,
        eps_u=module.ENERGY_EPS_U,
    )
    expected = (1.0 / scales.re_0) / scales.pr_laminar + nu_t / scales.pr_turbulent
    assert torch.allclose(alpha, expected, rtol=1e-12, atol=1e-15)
    assert float(alpha[0].detach()) > 3.0e-5
    assert (
        abs(float(alpha[1].detach()) - 1.0 / (scales.re_0 * scales.pr_laminar)) < 1e-12
    )
    # the default (momentum) closure is unchanged: eps_u 1e-3
    default = module._effective_diffusivity(field, scales, 0.0)
    base = module.eddy_viscosity(
        field.uvw, field.wall_distance, scales.h_room, scales.l_ref
    )
    assert torch.allclose(
        default,
        (1.0 / scales.re_0) / scales.pr_laminar + base / scales.pr_turbulent,
        rtol=1e-12,
        atol=1e-15,
    )


def test_the_interior_energy_residual_uses_the_wall_damped_diffusivity():
    """interior_residuals()["energy"] is energy_residual with the eps_u = ENERGY_EPS_U alpha and
    its detached gradient -- and not the eps = 1e-3 closure it used before."""
    module, model, mask, features, scales, stage = _energy_residual_fixture(
        perturbed=True
    )
    stage = module.Stage(
        label=stage.label,
        iterations=stage.iterations,
        lr=stage.lr,
        parameterised=stage.parameterised,
        points=stage.points,
        rar=stage.rar,
        energy_eps_u=module.ENERGY_EPS_U_STAGES[0],
    )
    res = module.interior_residuals(model, mask, features, scales, stage)
    field = module.evaluate(model, mask, features, scales)

    def energy_with(eps_u: float) -> torch.Tensor:
        alpha = module._effective_diffusivity(field, scales, 0.0, eps_u=eps_u)
        alpha_grad = torch.autograd.grad(
            alpha.sum(), field.coords, create_graph=False, retain_graph=True
        )[0].detach()
        return module.energy_residual(
            field.uvw.detach(),
            field.theta,
            field.theta_room,
            field.coords,
            alpha.detach(),
            jac=field.jacobian.detach(),
            grad_theta=field.grad_theta,
            lap_theta=field.lap_theta,
            alpha_grad=alpha_grad,
        )

    damped = energy_with(stage.energy_eps_u)
    scale = module.energy_transport_scale(
        features, field.uvw.detach(), eps_u=stage.energy_eps_u
    )
    assert torch.allclose(res["energy"], damped / scale, atol=1e-12)
    # the shut pane is sealed (|u| = 0, so scale is exactly ENERGY_EPS_U/REF_U = 0.2);
    # the room-centre row carries velocity and is not on the stagnant floor
    assert abs(float(scale[1]) - 0.2) < 1e-9
    assert float(scale[0]) > 0.2
    # control: the pre-change closure is a different residual on this fixture
    assert not torch.allclose(damped, energy_with(module.EDDY_EPS_U), atol=1e-12)


def test_energy_transport_scale_boosts_stagnant_points_and_leaves_jets_and_the_shut_row():
    """energy_transport_scale: 0.2 at zero speed, the formula in the ramp, 1.0 in a jet and on the
    all-shut row (every mu_k = 0)."""
    module = train_rans_temperature
    features = torch.zeros((4, module.FEATURE_DIM), dtype=torch.float64)
    features[0, 3] = 0.5  # window 1 open at 0.5
    features[1, 3] = 0.5
    features[2, 3:9] = 0.3  # all six open
    # row 3 is the all-shut row: every mu = 0
    uvw = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    scale = module.energy_transport_scale(features, uvw)
    stagnant = 1.0 / module.ENERGY_TRANSPORT_RATIO
    assert abs(float(scale[0]) - stagnant) < 1e-12
    ramp = float(np.sqrt(0.05**2 + module.ENERGY_EPS_U**2)) / (
        module.ENERGY_TRANSPORT_RATIO * module.ENERGY_EPS_U
    )
    assert abs(float(scale[1]) - ramp) < 1e-12
    assert float(scale[2]) == 1.0
    assert float(scale[3]) == 1.0


def test_the_energy_stage_schedule_is_the_annealed_curriculum():
    module = train_rans_temperature
    stages = module.plan_stages(module.RunConfig())
    assert [stage.energy_eps_u for stage in stages] == [0.05, 0.025, 0.015]
    fine = module.plan_stages(module.RunConfig(fine_only=True))
    assert [stage.energy_eps_u for stage in fine] == [0.015]
    smoke = module.plan_stages(module.RunConfig(max_iters=10))
    assert [stage.energy_eps_u for stage in smoke] == [0.05, 0.025, 0.015]
    # the Stage default stays the reference floor
    default = module.Stage("steady", 1, 3e-4, True, module.SampleConfig(1, 1, 1))
    assert default.energy_eps_u == module.ENERGY_EPS_U


def test_the_energy_background_floor_scales_the_stagnant_diffusivity():
    """nu_t ~ sqrt(|u|^2 + eps^2): at zero speed alpha_eff is linear in eps, so the curriculum
    gives stage 1 2.5x the reference floor's diffusivity and stage 3 0.75x."""
    module = train_rans_temperature
    uvw = torch.zeros(4, 3, dtype=torch.float64)
    wall = torch.ones(4, 1, dtype=torch.float64)
    reference = module.eddy_viscosity(uvw, wall, 3.136, 7.74, eps_u=module.ENERGY_EPS_U)
    for eps in module.ENERGY_EPS_U_STAGES:
        value = module.eddy_viscosity(uvw, wall, 3.136, 7.74, eps_u=eps)
        assert torch.allclose(
            value, reference * (eps / module.ENERGY_EPS_U), rtol=1e-12
        )
    assert module.ENERGY_EPS_U_STAGES[0] > module.ENERGY_EPS_U
    assert module.ENERGY_EPS_U_STAGES[-1] < module.ENERGY_EPS_U


def test_the_energy_residual_does_not_backpropagate_into_the_velocity_heads():
    """L_energy's gradient reaches the temperature head and nothing that writes uvw."""
    module, model, mask, features, scales, stage = _energy_residual_fixture(
        perturbed=True
    )
    res = module.interior_residuals(model, mask, features, scales, stage)
    model.zero_grad(set_to_none=True)
    res["energy"].pow(2).mean().backward()
    for head in (model.velocity.weight, model.buoyancy_vel[-1].weight):
        assert head.grad is None or float(head.grad.abs().max()) == 0.0
    # presence control: the temperature head is still trained by this term
    assert model.temperature[-1].weight.grad is not None
    assert float(model.temperature[-1].weight.grad.abs().max()) > 0.0


def test_the_balancer_groups_partition_the_balanced_keys():
    module = train_rans_temperature
    assert set(module.AIRFLOW_BALANCED_KEYS) | set(module.THERMAL_BALANCED_KEYS) == set(
        module.BALANCED_KEYS
    )
    assert not set(module.AIRFLOW_BALANCED_KEYS) & set(module.THERMAL_BALANCED_KEYS)
    assert len(module.AIRFLOW_BALANCED_KEYS) == 9
    assert module.THERMAL_BALANCED_KEYS == ("energy", "windows_t", "walls_t")


def test_split_balancer_keeps_the_airflow_weights_identical_when_a_thermal_term_spikes():
    """A 100x jump in a thermal term moves only the thermal group; the single balancer moved all.

    Two split balancers built with the same seed see the same airflow terms and the same random
    lookback draws; only one of them sees the spike, so their airflow weights must stay
    bit-identical (comparing before/after on ONE balancer would be wrong: the rho draw advances
    the weights of an unchanged group too).
    """
    module = train_rans_temperature

    def build():
        return module.SplitLossBalancer(
            warmup_steps=0, base_weight=0.25, generator=torch.Generator().manual_seed(0)
        )

    base = {key: torch.tensor(0.01) for key in module.BALANCED_KEYS}
    spiked = dict(base)
    spiked["energy"] = torch.tensor(1.0)
    quiet, noisy = build(), build()
    for _ in range(3):
        quiet.update(base)
        noisy.update(base)
    for _ in range(2):
        quiet.update(base)
        noisy.update(spiked)
    quiet_weights, noisy_weights = quiet.initial_weights(), noisy.initial_weights()
    for key in module.AIRFLOW_BALANCED_KEYS:
        assert noisy_weights[key] == quiet_weights[key], key
    assert noisy_weights["energy"] != quiet_weights["energy"]
    # presence control: one balancer over all 12 keys moves the airflow weights on the same spike
    single_quiet = module.LossBalancer(
        module.BALANCED_KEYS,
        warmup_steps=0,
        base_weight=0.25,
        generator=torch.Generator().manual_seed(0),
    )
    single_noisy = module.LossBalancer(
        module.BALANCED_KEYS,
        warmup_steps=0,
        base_weight=0.25,
        generator=torch.Generator().manual_seed(0),
    )
    for _ in range(3):
        single_quiet.update(base)
        single_noisy.update(base)
    for _ in range(2):
        single_quiet.update(base)
        single_noisy.update(spiked)
    control_quiet = single_quiet.initial_weights()
    control_noisy = single_noisy.initial_weights()
    assert any(
        control_noisy[key] != control_quiet[key] for key in module.AIRFLOW_BALANCED_KEYS
    )


def test_split_balancer_restores_weights_through_both_groups():
    module = train_rans_temperature
    floors = {"energy": 1.5, "windows_t": 2.0, "walls_t": 0.25, "continuity": 2.0}
    balancer = module.SplitLossBalancer(
        floors=floors, base_weight=0.25, generator=torch.Generator().manual_seed(1)
    )
    balancer.restore_weights(
        {"energy": 0.1, "windows_t": 3.0, "velocity_flux": 9.0}, floors
    )
    weights = balancer.initial_weights()
    assert weights["energy"] == 1.5
    assert weights["windows_t"] == 3.0
    assert weights["continuity"] == 2.0
    assert "velocity_flux" not in weights
