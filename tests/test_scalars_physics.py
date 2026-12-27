"""Unit checks for the coupled-scalar PINN: constants, thermo, basis, residuals."""

import math
from functools import lru_cache

import numpy as np
import torch

from training.train_rans_temperature import (
    GEOMETRY_DIR,
    DistanceGrid,
    build_grids,
    fluid_seeds,
    fluid_voxels,
    load_geometry,
)
from training.train_scalars_pinn import (
    ALPHA_M,
    ANCHOR_COORDS_M,
    D_CO2_M2_S,
    D_H2O_M2_S,
    GAMMA_WALL,
    SENSOR_COORDS_M,
    SENSOR_NAMES,
    SOURCE_CO2,
    SOURCE_H2O,
    SOURCE_HEAT,
    InitialFieldBasis,
    ModuleAReconstructor,
    basis_matrix_np,
    buoyancy_velocity,
    co2_dry_from_wet,
    co2_wet_from_dry,
    d_occ,
    damping_factor,
    effective_diffusivity_parallel,
    evaluate_initial_field,
    magnus_psat_hpa,
    rh_to_xh2o,
    richardson_number,
    sample_scenario_coefficients,
    virtual_temp_kelvin,
    xh2o_to_rh,
    xh2o_to_rh_np,
)


@lru_cache(maxsize=1)
def _smoke_room():
    geometry = load_geometry(GEOMETRY_DIR)
    grids = build_grids(geometry, dims=(96, 64, 32))
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    return geometry, grids, fluid


def test_magnus_and_rh_conversions_round_trip():
    t = torch.tensor([[20.0]], dtype=torch.float64)
    assert abs(float(magnus_psat_hpa(t)) - 23.33440623) < 1e-5
    x = rh_to_xh2o(
        torch.tensor([[22.0]], dtype=torch.float64),
        torch.tensor([[55.0]], dtype=torch.float64),
    )
    assert abs(float(x) - 0.0143222647) < 1e-9
    assert (
        abs(float(xh2o_to_rh(torch.tensor([[22.0]], dtype=torch.float64), x)) - 55.0)
        < 1e-4
    )
    assert (
        float(
            xh2o_to_rh(
                torch.tensor([[22.0]], dtype=torch.float64),
                torch.tensor([[5.0]], dtype=torch.float64),
            )
        )
        == 100.0
    )


def test_source_rates_and_wall_coefficient_match_the_hand_calculation():
    assert SOURCE_CO2 == 5.5
    assert math.isclose(SOURCE_HEAT, 70.0 / (1.204 * 1005.0), rel_tol=1e-12)
    assert math.isclose(SOURCE_H2O, 1.8861908e-5, rel_tol=1e-6)
    assert math.isclose(GAMMA_WALL, 0.0033057305, rel_tol=1e-6)
    assert math.isclose(ALPHA_M, 2.1267606e-5, rel_tol=1e-6)


def test_dry_wet_co2_and_virtual_temperature_are_consistent():
    x = torch.tensor([[0.012]], dtype=torch.float64)
    wet = torch.tensor([[700.0]], dtype=torch.float64)
    dry = co2_dry_from_wet(wet, x)
    assert abs(float(dry) - 700.0 / 0.988) < 1e-3
    assert torch.allclose(co2_wet_from_dry(dry, x), wet)
    dry_air = virtual_temp_kelvin(
        torch.tensor([[20.0]], dtype=torch.float64), torch.zeros_like(x)
    )
    assert abs(float(dry_air) - 293.15) < 1e-6


def _synthetic_grid() -> DistanceGrid:
    return DistanceGrid(
        values=np.zeros((60, 36, 14), dtype=np.float32),
        origin=(0.0, 0.0, 0.0),
        spacing=(0.25, 0.25, 0.25),
    )


def test_occupancy_kernel_normalises_each_spot_to_unit_volume():
    from training.train_scalars_pinn import OccupancySpotField, spot_coords_m

    grid = _synthetic_grid()
    fluid = np.ones(grid.values.shape, dtype=bool)
    field = OccupancySpotField(spot_coords_m(), grid, fluid).double()
    nodes = np.argwhere(fluid)
    coords = torch.as_tensor(
        np.asarray(grid.origin) + nodes * np.asarray(grid.spacing), dtype=torch.float64
    )
    cell = float(np.prod(grid.spacing))
    for k in (0, 7, 39):
        mask = torch.zeros((len(coords), 40), dtype=torch.float64)
        mask[:, k] = 1.0
        total = float(field.density(coords, mask).sum()) * cell
        assert abs(total - 1.0) < 1e-5


def test_occupancy_density_integrates_to_active_headcount():
    from training.train_scalars_pinn import OccupancySpotField, spot_coords_m

    grid = _synthetic_grid()
    fluid = np.ones(grid.values.shape, dtype=bool)
    field = OccupancySpotField(spot_coords_m(), grid, fluid).double()
    nodes = np.argwhere(fluid)
    coords = torch.as_tensor(
        np.asarray(grid.origin) + nodes * np.asarray(grid.spacing), dtype=torch.float64
    )
    cell = float(np.prod(grid.spacing))
    mask = torch.zeros((len(coords), 40), dtype=torch.float64)
    mask[:, [0, 7, 39]] = 1.0
    total = float(field.density(coords, mask).sum()) * cell
    assert abs(total - 3.0) < 1e-5


def test_spot_coords_are_inside_the_room_and_away_from_walls():
    from training.train_scalars_pinn import spot_coords_m

    _, grids, fluid = _smoke_room()
    spots = spot_coords_m()
    assert spots.shape == (40, 3)
    assert len(np.unique(spots, axis=0)) == 40
    index = np.round(
        (spots - np.asarray(grids.domain.origin)) / np.asarray(grids.domain.spacing)
    ).astype(int)
    assert bool(fluid[tuple(index.T)].all())
    distance = grids.mask.values[tuple(index.T)]
    assert float(distance.min()) >= 0.45


def test_initial_basis_numpy_and_torch_agree_at_ten_points():
    geometry, _, _ = _smoke_room()
    from training.train_rans_temperature import reference_scales

    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    points = np.array([[3.0, 2.0, 1.0], [8.0, 5.0, 2.0], [12.0, 7.0, 0.5]] * 3)
    x_tilde = (points - scales.centre) / scales.l_ref
    coeffs = sample_scenario_coefficients(np.random.default_rng(0), 1)[0]
    np_values = basis_matrix_np(points, basis) @ coeffs.T
    torch_values = evaluate_initial_field(
        torch.as_tensor(x_tilde, dtype=torch.float64),
        torch.as_tensor(coeffs, dtype=torch.float64),
        basis,
    ).numpy()
    assert np.allclose(np_values, torch_values, rtol=1e-6, atol=1e-6)


def test_initial_field_gradient_matches_finite_difference():
    geometry, _, _ = _smoke_room()
    from training.train_rans_temperature import reference_scales

    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    coeffs = torch.as_tensor(
        sample_scenario_coefficients(np.random.default_rng(1), 1)[0],
        dtype=torch.float64,
    )
    x0 = torch.tensor([[0.1, -0.2, 0.05]], dtype=torch.float64, requires_grad=True)
    values = evaluate_initial_field(x0, coeffs, basis)
    grads = []
    for field in range(3):
        grads.append(
            torch.autograd.grad(values[:, field].sum(), x0, retain_graph=True)[0]
        )
    analytic = torch.stack(grads, dim=1)
    step = 1e-5
    numeric = torch.zeros_like(analytic)
    for axis in range(3):
        delta = torch.zeros_like(x0)
        delta[0, axis] = step
        plus = evaluate_initial_field(x0.detach() + delta, coeffs, basis)
        minus = evaluate_initial_field(x0.detach() - delta, coeffs, basis)
        numeric[:, :, axis] = (plus - minus) / (2.0 * step)
    assert torch.allclose(analytic, numeric, rtol=1e-4, atol=1e-6)


def test_module_a_matches_the_nine_sensor_readings(tmp_path):
    geometry, _, _ = _smoke_room()
    from training.train_rans_temperature import reference_scales

    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    coeffs = sample_scenario_coefficients(np.random.default_rng(2), 1)[0]
    truth = basis_matrix_np(SENSOR_COORDS_M, basis) @ coeffs.T
    readings = {
        name: {
            "co2_ppm": float(truth[i, 0] * (1.0 - truth[i, 1])),
            "temp_c": float(truth[i, 2]),
            "rh_pct": float(xh2o_to_rh_np(truth[i, 2], truth[i, 1])),
        }
        for i, name in enumerate(SENSOR_NAMES)
    }
    module = ModuleAReconstructor(basis)
    fitted = module.fit(readings)
    assert fitted.shape == (3, 12)
    reconstructed = module.evaluate(fitted, SENSOR_COORDS_M)
    assert abs(reconstructed[:, 0] - truth[:, 0]).max() < 0.5
    assert abs(reconstructed[:, 1] - truth[:, 1]).max() < 1e-5
    assert abs(reconstructed[:, 2] - truth[:, 2]).max() < 0.05
    at_anchors = module.reconstruct(readings, ANCHOR_COORDS_M)
    assert at_anchors.shape == (25, 3)


def test_anchor_and_sensor_layouts_are_inside_the_room():
    _, grids, fluid = _smoke_room()
    assert ANCHOR_COORDS_M.shape == (25, 3)
    assert SENSOR_COORDS_M.shape == (9, 3)
    assert (ANCHOR_COORDS_M[:, 2] > 2.5).sum() == 10
    assert (ANCHOR_COORDS_M[:, 2] < 0.5).sum() == 10
    for points in (ANCHOR_COORDS_M, SENSOR_COORDS_M):
        index = np.round(
            (points - np.asarray(grids.domain.origin))
            / np.asarray(grids.domain.spacing)
        ).astype(int)
        assert bool(fluid[tuple(index.T)].all())


def test_conditioned_network_has_186_inputs_and_exact_t0_constraint():
    from training.train_scalars_pinn import ConditionedScalarsRFFMLP

    torch.manual_seed(0)
    net = ConditionedScalarsRFFMLP()
    assert net.cond_dim == 89
    assert net.in_dim == 186
    assert net.first.in_features == 186
    # trainable parameters unchanged; the frozen v12 ventilation prior rides alongside
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 390_531
    assert sum(p.numel() for p in net.vent_prior.parameters()) == 51_974
    assert not any(p.requires_grad for p in net.vent_prior.parameters())
    assert bool(net.vent_prior.has_prior.item()) is False
    n = 7
    x = torch.randn(n, 3, dtype=torch.float64)
    tau0 = torch.zeros(n, 1, dtype=torch.float64)
    tau1 = torch.ones(n, 1, dtype=torch.float64)
    cond = torch.randn(n, 89, dtype=torch.float64)
    phi0 = torch.randn(n, 3, dtype=torch.float64)
    net64 = net.double()
    assert torch.allclose(net64(x, tau0, cond, phi0), phi0)
    out = net64(x, tau1, cond, phi0)
    assert out.shape == (n, 3)
    assert torch.isfinite(out).all()


def test_conditioning_vector_has_the_documented_89_columns():
    from training.train_scalars_pinn import build_conditioning_vectors

    anchors = torch.zeros((2, 25, 3), dtype=torch.float64)
    anchors[:, :, 0] = 920.0
    anchors[:, :, 1] = 0.010
    anchors[:, :, 2] = 20.0
    areas = torch.tensor(
        [1.7587, 1.7587, 1.7587, 1.7587, 1.7587, 1.7587], dtype=torch.float64
    )
    cond = build_conditioning_vectors(
        n_people=torch.tensor([0.0, 20.0], dtype=torch.float64),
        window_mus=torch.tensor([[0.0] * 6, [1.0] * 6], dtype=torch.float64),
        c_amb_ppm=torch.tensor([420.0, 440.0], dtype=torch.float64),
        t_in_c=torch.tensor([10.0, 16.0], dtype=torch.float64),
        x_in=torch.tensor([0.010, 0.009], dtype=torch.float64),
        phi0_anchors_phys=anchors,
        window_areas_m2=areas,
    )
    assert cond.shape == (2, 89)
    assert float(cond[0, 0]) == 0.0 and float(cond[1, 0]) == 0.5
    assert torch.allclose(cond[0, 7], torch.tensor(0.0, dtype=torch.float64))
    assert torch.allclose(cond[1, 7], torch.tensor(1.0, dtype=torch.float64))
    assert float(cond[1, 8]) == 1.0
    assert float(cond[1, 9]) == (440.0 - 420.0) / 1000.0
    assert abs(float(cond[1, 10]) - (0.009 - 0.010) / 0.015) < 1e-12
    assert float(cond[1, 11]) == (16.0 - 10.0) / 30.0
    assert float(cond[0, 12]) == 0.0  # uniform field: no stratification
    tv = (20.0 + 273.15) * (1.0 + 0.378 * 0.010)
    assert abs(float(cond[0, 13]) - (tv - 293.15) / 15.0) < 1e-10
    assert torch.allclose(cond[0, 14:39], torch.full((25,), 0.5, dtype=torch.float64))
    assert torch.allclose(cond[0, 39:64], torch.zeros(25, dtype=torch.float64))
    assert torch.allclose(
        cond[0, 64:89], torch.full((25,), 1.0 / 3.0, dtype=torch.float64), atol=1e-6
    )


def test_effective_diffusivity_sums_molecular_turbulent_and_occupancy():
    nu_t = torch.zeros((1, 1), dtype=torch.float64)
    zero_people = torch.zeros((1, 1), dtype=torch.float64)
    d = effective_diffusivity_parallel(nu_t, zero_people)
    assert torch.allclose(
        d, torch.tensor([[D_CO2_M2_S, D_H2O_M2_S, ALPHA_M]], dtype=torch.float64)
    )
    nu = torch.full((1, 1), 1e-3, dtype=torch.float64)
    full = torch.full((1, 1), 40.0, dtype=torch.float64)
    d2 = effective_diffusivity_parallel(nu, full)
    expected = torch.tensor(
        [
            [
                D_CO2_M2_S + 1e-3 / 0.70 + 0.008,
                D_H2O_M2_S + 1e-3 / 0.70 + 0.008,
                ALPHA_M + 1e-3 / 0.85 + 0.008,
            ]
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(d2, expected, rtol=1e-12)
    assert (
        abs(float(d_occ(torch.tensor([[40.0]], dtype=torch.float64))) - 0.008) < 1e-12
    )
    assert float(d_occ(torch.tensor([[-5.0]], dtype=torch.float64))) == 0.0


def test_buoyancy_is_upward_for_warm_air_and_zero_for_uniform():
    temp = torch.tensor([[20.0], [22.0]], dtype=torch.float64)
    x = torch.full((2, 1), 0.01, dtype=torch.float64)
    tv_mean = torch.tensor(
        [[(21.0 + 273.15) * (1.0 + 0.378 * 0.01)]], dtype=torch.float64
    )
    w = buoyancy_velocity(temp, x, tv_mean)
    assert float(w[0]) < 0.0 and float(w[1]) > 0.0
    uniform = buoyancy_velocity(
        torch.full((2, 1), 21.0, dtype=torch.float64), x, tv_mean
    )
    assert torch.allclose(uniform, torch.zeros_like(uniform), atol=1e-9)


def test_richardson_damping_reduces_the_vertical_factor_only():
    dtv_dz = torch.tensor([[0.05]], dtype=torch.float64)
    tv_bar = torch.tensor([[293.0]], dtype=torch.float64)
    shear = torch.tensor([[0.02]], dtype=torch.float64)
    ri = richardson_number(dtv_dz, tv_bar, shear)
    expected = (9.81 / 293.0) * 0.05 / (0.02 + 1e-4)
    assert abs(float(ri) - expected) < 1e-12
    assert abs(float(damping_factor(ri)) - 1.0 / (1.0 + 5.0 * expected)) < 1e-12
    stable = torch.tensor([[-1.0]], dtype=torch.float64)
    assert float(damping_factor(stable)) == 1.0


def test_cdr_residual_balances_transient_advection_and_source():
    from training.train_scalars_pinn import cdr_residual

    l_ref = 7.735878
    t_ref, delta = 300.0, 1000.0
    u0, slope, source_value = 2.0, 10.0, 5.5
    d_tau = torch.tensor(
        [[-(t_ref / l_ref) * u0 * slope + t_ref * source_value]], dtype=torch.float64
    )
    grad = torch.tensor([[slope, 0.0, 0.0]], dtype=torch.float64)
    hess = torch.zeros((1, 3), dtype=torch.float64)
    u = torch.tensor([[u0, 0.0, 0.0]], dtype=torch.float64)
    d = torch.tensor([[1e-4]], dtype=torch.float64)
    source = torch.tensor([[source_value]], dtype=torch.float64)
    balanced = cdr_residual(
        d_tau, grad, hess, u, d, d, source, delta, l_ref, t_ref=t_ref
    )
    assert abs(float(balanced)) < 1e-9
    pure_diffusion = cdr_residual(
        torch.zeros((1, 1), dtype=torch.float64),
        torch.zeros((1, 3), dtype=torch.float64),
        torch.tensor([[2.0, 4.0, 8.0]], dtype=torch.float64),
        torch.zeros((1, 3), dtype=torch.float64),
        torch.tensor([[0.1]], dtype=torch.float64),
        torch.tensor([[0.2]], dtype=torch.float64),
        torch.zeros((1, 1), dtype=torch.float64),
        delta,
        l_ref,
        t_ref=t_ref,
    )
    expected = -(t_ref / l_ref**2) * (0.1 * (2.0 + 4.0) + 0.2 * 8.0) / delta
    assert abs(float(pure_diffusion) - expected) < 1e-12


def test_window_residual_collapses_to_zero_flux_when_shut():
    from training.train_scalars_pinn import window_scalar_residual

    l_ref = 7.735878
    phi = torch.tensor([[500.0]], dtype=torch.float64)
    phi_in = torch.tensor([[420.0]], dtype=torch.float64)
    normal_grad = torch.tensor([[0.3]], dtype=torch.float64)
    d_parallel = torch.tensor([[1e-4]], dtype=torch.float64)
    closed = window_scalar_residual(
        phi,
        phi_in,
        normal_grad,
        torch.zeros((1, 1), dtype=torch.float64),
        d_parallel,
        1000.0,
        l_ref,
    )
    expected = -(300.0 / l_ref**2) * 1e-4 * 0.3 / 1000.0
    assert abs(float(closed) - expected) < 1e-12
    open_zero = window_scalar_residual(
        phi_in,
        phi_in,
        torch.zeros((1, 1), dtype=torch.float64),
        torch.tensor([[0.5]], dtype=torch.float64),
        d_parallel,
        1000.0,
        l_ref,
    )
    assert float(open_zero) == 0.0


def test_wall_robin_and_neumann_residuals_have_the_right_signs():
    from training.train_scalars_pinn import neumann_residual, robin_temp_residual

    gradient = torch.tensor([[0.4]], dtype=torch.float64)
    assert abs(float(neumann_residual(gradient, 1000.0)) - 0.0004) < 1e-12
    l_ref = 7.735878
    alpha = torch.tensor([[1e-4]], dtype=torch.float64)
    zero_grad = torch.zeros((1, 1), dtype=torch.float64)
    uniform = robin_temp_residual(
        torch.tensor([[20.0]], dtype=torch.float64),
        torch.tensor([[20.0]], dtype=torch.float64),
        zero_grad,
        alpha,
        l_ref=l_ref,
    )
    assert float(uniform) == 0.0
    hot = robin_temp_residual(
        torch.tensor([[25.0]], dtype=torch.float64),
        torch.tensor([[20.0]], dtype=torch.float64),
        zero_grad,
        alpha,
        l_ref=l_ref,
    )
    assert float(hot) > 0.0
    conductive = robin_temp_residual(
        torch.tensor([[20.0]], dtype=torch.float64),
        torch.tensor([[20.0]], dtype=torch.float64),
        torch.tensor([[1.0]], dtype=torch.float64),
        alpha,
        l_ref=l_ref,
    )
    assert float(conductive) > 0.0


def test_global_conservation_balances_sources_inflow_and_wall_loss():
    from training.train_scalars_pinn import global_conservation_residual

    volume = 413.4378
    thirty = torch.tensor([30.0], dtype=torch.float64)
    zero = torch.zeros(1, dtype=torch.float64)
    accumulating = global_conservation_residual(
        torch.tensor([30.0 * 5.5 / volume], dtype=torch.float64),
        thirty,
        5.5,
        zero,
        zero,
        volume,
        1000.0,
    )
    assert abs(float(accumulating)) < 1e-12
    exchange = torch.tensor([-50.0], dtype=torch.float64)
    flushing = global_conservation_residual(
        torch.tensor([-50.0 / volume], dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        5.5,
        exchange,
        zero,
        volume,
        1000.0,
    )
    assert abs(float(flushing)) < 1e-12


def test_closed_room_expected_delta_matches_measured_accumulation():
    from training.train_scalars_pinn import closed_room_expected_delta

    expected = closed_room_expected_delta(30, 300.0, 413.4378)
    assert abs(expected["co2_ppm"] - 119.7278) < 1e-3
    assert abs(expected["x_h2o"] - 4.10599e-4) < 1e-8
    assert abs(expected["temp_c"] - 1.25933) < 1e-4


def test_cdr_residual_includes_grad_d_conservative_drift():
    from training.train_scalars_pinn import cdr_residual

    l_ref = 7.735878
    t_ref, delta = 300.0, 1000.0
    # phi = x, D_par = D_z = 0.1 + 0.2 x  =>  dD/dx = 0.2, hess = 0
    grad = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    hess = torch.zeros((1, 3), dtype=torch.float64)
    u = torch.zeros((1, 3), dtype=torch.float64)
    d = torch.tensor([[0.1]], dtype=torch.float64)
    grad_d = torch.tensor([[0.2, 0.0, 0.3]], dtype=torch.float64)
    flat = cdr_residual(
        torch.zeros((1, 1), dtype=torch.float64),
        grad,
        hess,
        u,
        d,
        d,
        torch.zeros((1, 1), dtype=torch.float64),
        delta,
        l_ref,
        t_ref=t_ref,
        grad_d_parallel=grad_d,
    )
    expected = -(t_ref / l_ref**2) * (l_ref * 0.2 * 1.0) / delta
    assert abs(float(flat) - expected) < 1e-12
    # grad_d_z overrides the z component: 0.3 -> 0.9 changes the residual
    gz = torch.tensor([[0.2, 0.0, 0.9]], dtype=torch.float64)
    steep = cdr_residual(
        torch.zeros((1, 1), dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64),
        hess,
        u,
        d,
        d,
        torch.zeros((1, 1), dtype=torch.float64),
        delta,
        l_ref,
        t_ref=t_ref,
        grad_d_parallel=grad_d,
        grad_d_z=gz[:, 2:3],
    )
    expected_z = -(t_ref / l_ref**2) * (l_ref * 0.9 * 1.0) / delta
    assert abs(float(steep) - expected_z) < 1e-12


def _tiny_prior_pair(tmp_path):
    """(model with an attached tiny v12 prior, flow backbone) in float64."""
    from tests.scalars_support import tiny_flow_checkpoint
    from training.train_scalars_pinn import ConditionedScalarsRFFMLP, FrozenFlowBackbone

    path, _ = tiny_flow_checkpoint(tmp_path)
    flow = FrozenFlowBackbone(path, device="cpu")
    flow.model = flow.model.double()
    model = ConditionedScalarsRFFMLP(n_rff=8, width=16, layers=2).double()
    assert model.attach_flow_prior(flow.model, "fourier_mlp_v12_steady_msrff")
    return model, flow


def test_frozen_vent_prior_reproduces_the_flow_mixing_fraction(tmp_path):
    model, flow = _tiny_prior_pair(tmp_path)
    n = 5
    torch.manual_seed(0)
    x = torch.rand((n, 3), dtype=torch.float64)
    mu = torch.full((n, 6), 0.35, dtype=torch.float64)
    mu[:, 4] = 0.7
    theta_in = torch.full((n, 1), 0.25, dtype=torch.float64)
    theta_room = torch.full((n, 1), 0.45, dtype=torch.float64)
    m, grad_m, hess_m = model.vent_prior.query(x, mu, theta_in, theta_room, order=2)
    # the flow's own temperature head: theta = theta_room + (theta_in - theta_room) * mix
    with torch.no_grad():
        features = torch.cat([x, mu, theta_in, theta_room], dim=-1)
        _, _, theta = flow.model.forward_fields(features)
        mix = (theta - theta_room) / (theta_in - theta_room)
    assert torch.allclose(m, mix, rtol=1e-10, atol=1e-12)
    assert float(m.min()) >= 0.0 and float(m.max()) <= 1.0
    assert grad_m.shape == (n, 3) and hess_m.shape == (n, 3)
    shut = torch.zeros((n, 6), dtype=torch.float64)
    m_shut, _, _ = model.vent_prior.query(x, shut, theta_in, theta_room, order=0)
    assert float(m_shut.abs().max()) == 0.0


def test_vent_prior_query_spatial_derivatives_match_live_autograd(tmp_path):
    from training.train_scalars_pinn import QUIESCENT_DELTA

    model, _ = _tiny_prior_pair(tmp_path)
    n = 4
    torch.manual_seed(3)
    x = torch.rand((n, 3), dtype=torch.float64)
    mu = torch.full((n, 6), 0.3, dtype=torch.float64)
    theta_in = torch.full((n, 1), 0.3, dtype=torch.float64)
    theta_room = torch.full((n, 1), 0.5, dtype=torch.float64)
    _, grad_m, hess_m = model.vent_prior.query(x, mu, theta_in, theta_room, order=2)
    x_leaf = x.clone().requires_grad_(True)
    mu_gate = torch.tanh(mu / float(QUIESCENT_DELTA))
    q_gate = torch.tanh(mu.sum(dim=1, keepdim=True) / float(QUIESCENT_DELTA))
    live = model.vent_prior._mixing_fraction(
        x_leaf, mu, mu_gate, q_gate, theta_in, theta_room
    )
    grad_live = torch.autograd.grad(live.sum(), x_leaf, create_graph=True)[0]
    hess_live = torch.cat(
        [
            torch.autograd.grad(grad_live[:, axis].sum(), x_leaf, retain_graph=True)[0][
                :, axis : axis + 1
            ]
            for axis in range(3)
        ],
        dim=1,
    )
    assert torch.allclose(grad_m, grad_live.detach(), rtol=1e-9, atol=1e-10)
    assert torch.allclose(hess_m, hess_live.detach(), rtol=1e-9, atol=1e-10)


def test_vent_prior_clamps_out_of_range_thermal_inputs(tmp_path):
    model, _ = _tiny_prior_pair(tmp_path)
    n = 3
    torch.manual_seed(4)
    x = torch.rand((n, 3), dtype=torch.float64)
    mu = torch.full((n, 6), 0.5, dtype=torch.float64)
    hot, _, _ = model.vent_prior.query(
        x, mu, torch.full((n, 1), 2.0), torch.full((n, 1), 1.5), order=0
    )
    clamped, _, _ = model.vent_prior.query(
        x, mu, torch.ones((n, 1)), torch.ones((n, 1)), order=0
    )
    assert torch.allclose(hot, clamped, rtol=1e-12, atol=1e-14)


def test_scalar_field_with_prior_derivatives_match_live_autograd(tmp_path):
    from training.train_rans_temperature import reference_scales
    from training.train_scalars_pinn import (
        QUIESCENT_DELTA,
        evaluate_initial_field,
        field_derivatives,
        prior_time_gate,
        scalar_field_with_prior,
    )

    geometry, _, _ = _smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    model, _ = _tiny_prior_pair(tmp_path)
    n = 4
    torch.manual_seed(5)
    x = torch.rand((n, 3), dtype=torch.float64) * 0.4
    tau = torch.rand((n, 1), dtype=torch.float64) * 0.5
    cond = torch.zeros((n, 89), dtype=torch.float64)
    cond[:, 7] = 0.3  # Q*
    mu = torch.full((n, 6), 0.4, dtype=torch.float64)
    theta_in = torch.full((n, 1), 0.25, dtype=torch.float64)
    theta_room = torch.full((n, 1), 0.45, dtype=torch.float64)
    coeffs = torch.zeros((3, 12), dtype=torch.float64)
    coeffs[:, 0] = torch.tensor([900.0, 0.012, 23.0], dtype=torch.float64)
    # Build phi0 from the requires_grad=False x FIRST, then flag x and tau as leaves.
    # Attaching phi0 to x instead would put dphi0/dx into the analytic path only (the live
    # reference below differentiates its own clone), and the two paths could never agree.
    phi0 = evaluate_initial_field(x, coeffs, basis)
    x = x.detach().requires_grad_(True)
    tau = tau.detach().requires_grad_(True)
    delta_vent = torch.tensor(
        [[420.0 - 900.0, 0.007 - 0.012, 16.0 - 23.0]], dtype=torch.float64
    )

    # analytic path under test
    pred, d_tau, grad, hess = scalar_field_with_prior(
        model, x, tau, cond, phi0, delta_vent, mu, theta_in, theta_room, deriv_order=2
    )

    # live reference: the prior term stays in the graph, all derivatives by autograd
    x_l = x.detach().clone().requires_grad_(True)
    tau_l = tau.detach().clone().requires_grad_(True)
    g = prior_time_gate(tau_l, cond[:, 7:8])
    mu_gate = torch.tanh(mu / float(QUIESCENT_DELTA))
    q_gate = torch.tanh(mu.sum(dim=1, keepdim=True) / float(QUIESCENT_DELTA))
    m_live = model.vent_prior._mixing_fraction(
        x_l, mu, mu_gate, q_gate, theta_in, theta_room
    )
    pred_ref = model(x_l, tau_l, cond, phi0) + g * m_live * delta_vent
    d_tau_ref, grad_ref, hess_ref = field_derivatives(pred_ref, x_l, tau_l)

    assert torch.allclose(pred, pred_ref.detach(), rtol=1e-10, atol=1e-12)
    assert torch.allclose(d_tau, d_tau_ref.detach(), rtol=1e-8, atol=1e-9)
    assert torch.allclose(grad, grad_ref.detach(), rtol=1e-8, atol=1e-9)
    assert torch.allclose(hess, hess_ref.detach(), rtol=1e-8, atol=1e-9)

    pred0, d0, g0, h0 = scalar_field_with_prior(
        model, x, tau, cond, phi0, delta_vent, mu, theta_in, theta_room, deriv_order=0
    )
    assert d0 is None and g0 is None and h0 is None
    assert torch.allclose(pred0, pred_ref.detach(), rtol=1e-10, atol=1e-12)
    _, d1, g1, h1 = scalar_field_with_prior(
        model,
        x,
        tau,
        cond,
        phi0,
        delta_vent,
        mu,
        theta_in,
        theta_room,
        deriv_order="tau",
    )
    assert torch.allclose(d1, d_tau_ref.detach(), rtol=1e-8, atol=1e-9)
    assert g1 is None and h1 is None
    _, d2, g2, h2 = scalar_field_with_prior(
        model, x, tau, cond, phi0, delta_vent, mu, theta_in, theta_room, deriv_order=1
    )
    assert d2 is None and h2 is None
    assert torch.allclose(g2, grad_ref.detach(), rtol=1e-8, atol=1e-9)


def test_anonymous_model_has_no_prior_and_equals_the_four_arg_forward():
    from training.train_scalars_pinn import (
        ConditionedScalarsRFFMLP,
        scalar_field_with_prior,
    )

    model = ConditionedScalarsRFFMLP(n_rff=4, width=16, layers=2).double()
    assert bool(model.vent_prior.has_prior.item()) is False
    n = 3
    torch.manual_seed(6)
    x = torch.rand((n, 3), dtype=torch.float64)
    tau = torch.rand((n, 1), dtype=torch.float64)
    cond = torch.zeros((n, 89), dtype=torch.float64)
    phi0 = torch.tensor([[900.0, 0.012, 23.0]]).repeat(n, 1).double()
    mu = torch.full((n, 6), 0.4, dtype=torch.float64)
    theta_in = torch.full((n, 1), 0.25, dtype=torch.float64)
    theta_room = torch.full((n, 1), 0.45, dtype=torch.float64)
    delta = torch.tensor([[-480.0, -0.005, -7.0]], dtype=torch.float64)
    pred, _, _, _ = scalar_field_with_prior(
        model, x, tau, cond, phi0, delta, mu, theta_in, theta_room, deriv_order=0
    )
    assert torch.allclose(pred, model(x, tau, cond, phi0), atol=1e-12)


def test_psychrometric_guard_penalises_supersaturated_moisture():
    from training.train_scalars_pinn import psychrometric_penalty

    pred = torch.tensor(
        [[500.0, 0.010, 24.0], [500.0, 0.045, 24.0]], dtype=torch.float64
    )
    pred.requires_grad_(True)
    penalty = psychrometric_penalty(pred)
    assert penalty.shape == (2, 1)
    assert float(penalty[0]) == 0.0
    assert float(penalty[1]) > 0.0
    # the temperature column is detached: no gradient can push T to hide moisture
    grad = torch.autograd.grad(penalty.sum(), pred)[0]
    assert float(grad[:, 2].abs().max()) == 0.0
    # the penalty is (x - x_sat) / DELTA_X, so its slope in x is +1/DELTA_X: gradient
    # descent subtracts it and pushes x_H2O down. The in-bounds row has no slope at all.
    assert float(grad[1, 1]) > 0.0
    assert float(grad[0, 1]) == 0.0
    # squared like every other term: violation = (x - x_sat(T)) / DELTA_X = 1.0405815
    x_sat = float(magnus_psat_hpa(torch.tensor([24.0], dtype=torch.float64)) / 1013.25)
    expected = ((0.045 - x_sat) / 0.015) ** 2
    assert abs(float(penalty[1]) - expected) < 1e-12
    assert abs(float(penalty[1]) - 1.0828098980474286) < 1e-12


def test_reconstructor_supports_extended_vertical_sensors_and_weights():
    from training.train_rans_temperature import reference_scales
    from training.train_scalars_pinn import filter_sensor_outliers

    geometry, _, _ = _smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    extra = np.array(
        [[5.0, 4.5, 0.4], [9.0, 5.5, 0.4], [12.0, 3.5, 1.2]], dtype=np.float64
    )
    coords = np.vstack([SENSOR_COORDS_M, extra])
    names = tuple(SENSOR_NAMES) + ("probe_low_1", "probe_low_2", "probe_low_3")
    coeffs = sample_scenario_coefficients(np.random.default_rng(11), 1)[0]
    truth = basis_matrix_np(coords, basis) @ coeffs.T
    readings = {
        name: {
            "co2_ppm": float(truth[i, 0] * (1.0 - truth[i, 1])),
            "temp_c": float(truth[i, 2]),
            "rh_pct": float(xh2o_to_rh_np(truth[i, 2], truth[i, 1])),
        }
        for i, name in enumerate(names)
    }
    module = ModuleAReconstructor(basis, coords, names)
    assert module.sensor_names == names
    fitted = module.fit(readings)
    assert fitted.shape == (3, 12)
    # the vertical stratification coefficient (last basis column) is now identifiable
    assert float(np.abs(fitted[:, 11]).max()) > 1e-6
    at_anchors = module.reconstruct(readings, ANCHOR_COORDS_M)
    assert at_anchors.shape == (25, 3)
    assert abs(module.evaluate(fitted, coords)[:, 2] - truth[:, 2]).max() < 0.05
    # scale-invariant weights: a uniform sigma per field reproduces the unweighted fit
    uniform = np.tile(np.array([4.0, 1e-8, 0.25])[None, :], (len(names), 1))
    weighted = module.fit(readings, weights=uniform)
    assert np.allclose(weighted, fitted, atol=1e-12)
    mask = filter_sensor_outliers(
        np.array([[400.0, 22.0, 50.0], [410.0, 22.1, 51.0], [3000.0, 22.0, 50.0]])
    )
    assert mask.shape == (3, 3)
    assert not bool(mask[2, 0])


def test_reconstructor_default_layout_is_unchanged():
    from training.train_rans_temperature import reference_scales
    from training.train_scalars_pinn import ModuleAReconstructor

    geometry, _, _ = _smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    module = ModuleAReconstructor(basis)
    assert module.sensor_names == SENSOR_NAMES
    assert module.sensor_coords_m.shape == (9, 3)


def test_prior_time_gate_is_zero_at_t0_and_matches_the_hand_curve():
    from training.train_scalars_pinn import (
        PRIOR_HANDOFF_GAIN,
        TIME_GATE_BASE_RATE,
        TIME_GATE_FLOW_GAIN,
        prior_time_gate,
    )

    assert PRIOR_HANDOFF_GAIN == 3.0
    for q_val in (0.0, 0.133, 0.5):
        q_star = torch.tensor([[q_val]], dtype=torch.float64)
        rate = TIME_GATE_BASE_RATE + TIME_GATE_FLOW_GAIN * q_val
        decay = PRIOR_HANDOFF_GAIN * q_val
        for tau_val in (0.0, 10.0 / 300.0, 0.5, 1.0):
            tau = torch.tensor([[tau_val]], dtype=torch.float64)
            expected = math.exp(-decay * tau_val) - math.exp(-(rate + decay) * tau_val)
            assert abs(float(prior_time_gate(tau, q_star)) - expected) < 1e-12
        # exactly zero at tau = 0, so the hard t = 0 constraint (S6) stays exact at any Q*
        assert (
            float(prior_time_gate(torch.zeros((1, 1), dtype=torch.float64), q_star))
            == 0.0
        )
        # the slope the assembled field's d/dtau will carry is this gate's own autograd slope
        tau = torch.tensor([[0.5]], dtype=torch.float64, requires_grad=True)
        slope = torch.autograd.grad(prior_time_gate(tau, q_star).sum(), tau)[0]
        h = 1e-6
        fd = (
            prior_time_gate(tau.detach() + h, q_star)
            - prior_time_gate(tau.detach() - h, q_star)
        ) / (2.0 * h)
        assert torch.allclose(slope, fd, atol=1e-6, rtol=1e-5)


def test_prior_delta_vent_is_temperature_only():
    from training.train_scalars_pinn import audit_setup, scenario_prior_inputs

    setup = audit_setup(15, [0.5] * 6, 420.0, 16.0, 45.0, 22.0, 900.0, 50.0, 22.0)
    delta, mu, theta_in, theta_room = scenario_prior_inputs(setup, 0, 7)
    assert delta.shape == (1, 3)
    assert float(delta[0, 0]) == 0.0
    assert float(delta[0, 1]) == 0.0
    assert abs(float(delta[0, 2]) - (16.0 - 22.0)) < 1e-6
    assert mu.shape == (7, 6)
    assert theta_in.shape == (7, 1) and theta_room.shape == (7, 1)


def test_door_outflow_net_vent_flux_is_zero_on_uniform_field_and_safe_at_zero_flow():
    from training.train_scalars_pinn import door_outflow_net_vent_flux

    areas_win = torch.full((6,), 1.75, dtype=torch.float64)
    areas_door = torch.full((2,), 2.10, dtype=torch.float64)
    phi_in = torch.tensor([420.0, 0.008, 16.0], dtype=torch.float64)
    pred_doors = phi_in.view(1, 1, 3).expand(2, 24, 3).clone().requires_grad_(True)
    u_in = torch.full((6,), 1.5, dtype=torch.float64)
    u_out = torch.full(
        (2, 24), 3.6, dtype=torch.float64
    )  # (2, Gp): one speed per door point

    # exact zero on any uniform field, whatever the Monte-Carlo q_in / q_out are
    flux = door_outflow_net_vent_flux(
        u_in, areas_win, u_out, areas_door, pred_doors, phi_in
    )
    assert torch.allclose(flux, torch.zeros(3, dtype=torch.float64), atol=1e-12)

    # zero outflow (early t, or mu = 0) takes the area-weighted fallback: still exact zero,
    # with a finite gradient (q_in = 6 * 1.75 * 1.5 = 15.75 m3/s over 48 door points)
    u_out_zero = torch.zeros((2, 24), dtype=torch.float64)
    flux_zero = door_outflow_net_vent_flux(
        u_in, areas_win, u_out_zero, areas_door, pred_doors, phi_in
    )
    assert torch.allclose(flux_zero, torch.zeros(3, dtype=torch.float64), atol=1e-12)
    flux_zero.sum().backward()
    assert bool(torch.isfinite(pred_doors.grad).all())
    assert abs(float(pred_doors.grad[0, 0, 0]) + 15.75 / 48.0) < 1e-9

    # a door field 10 ppm below outdoor drains the budget at q_in * 10 ppm
    lower = pred_doors.detach().clone()
    lower[:, :, 0] = 410.0
    drained = door_outflow_net_vent_flux(
        u_in, areas_win, u_out, areas_door, lower, phi_in
    )
    assert abs(float(drained[0]) - 15.75 * 10.0) < 1e-9
    assert abs(float(drained[2])) == 0.0

    # the door mean is flux-weighted POINTWISE: door 0 carries a speed and a scalar rising
    # together (u 1..3 m/s, CO2 400..440 ppm), door 1 is uniform at 2 m/s and 420 ppm. The
    # product of the two means (the mean-of-u bug) reads exactly 0.0 on this fixture.
    mixed_u = torch.stack(
        [torch.linspace(1.0, 3.0, 24), torch.full((24,), 2.0)], dim=0
    ).to(torch.float64)
    mixed_phi = torch.empty((2, 24, 3), dtype=torch.float64)
    mixed_phi[0, :, 0] = torch.linspace(400.0, 440.0, 24)
    mixed_phi[0, :, 1] = 0.008
    mixed_phi[0, :, 2] = 16.0
    mixed_phi[1, :, 0] = 420.0
    mixed_phi[1, :, 1] = 0.008
    mixed_phi[1, :, 2] = 16.0
    pointwise = door_outflow_net_vent_flux(
        u_in, areas_win, mixed_u, areas_door, mixed_phi, phi_in
    )
    a = float(areas_door[0])
    door0_flux = float((mixed_u[0] * mixed_phi[0, :, 0]).mean())
    door0_q = float(mixed_u[0].mean())
    door_mean = (a * door0_flux + a * 2.0 * 420.0) / (a * door0_q + a * 2.0)
    q_in = float((areas_win * u_in).sum())
    assert abs(float(pointwise[0]) - q_in * (420.0 - door_mean)) < 1e-9


def test_mean_square_is_the_shared_reduction():
    from training.train_scalars_pinn import mean_square

    values = torch.tensor([[1.0], [-2.0], [0.0], [3.0]], dtype=torch.float64)
    # (1 + 4 + 0 + 9) / 4 = 3.5, and doubling every residual quadruples the term
    assert abs(float(mean_square(values)) - 3.5) < 1e-12
    assert (
        abs(float(mean_square(2.0 * values)) - 4.0 * float(mean_square(values))) < 1e-12
    )
    # the L1 and L2 reductions of the same residuals differ: 1.5 against 3.5
    assert abs(float(values.abs().mean()) - 1.5) < 1e-12


def test_extremum_principle_penalty_is_zero_at_tau0_and_flags_a_trough():
    from training.train_scalars_pinn import (
        EXTREMUM_PENALTY_WEIGHT,
        extremum_principle_penalty,
    )

    assert EXTREMUM_PENALTY_WEIGHT == 1.0
    phi0 = torch.tensor(
        [[850.0, 0.008, 21.0], [950.0, 0.012, 23.0]], dtype=torch.float64
    )
    phi_in = torch.tensor([420.0, 0.007, 16.0], dtype=torch.float64)
    t_room = torch.tensor(22.0, dtype=torch.float64)

    at_t0 = extremum_principle_penalty(phi0.clone(), phi0, phi_in, t_room, 15)
    assert at_t0.shape == (3,)
    assert float(at_t0.abs().max()) == 0.0

    trough = phi0.clone()
    trough[1, 0] = 419.0  # 1 ppm below the 420 floor on one of the two points
    penalty = extremum_principle_penalty(trough, phi0, phi_in, t_room, 15)
    assert abs(float(penalty[0]) - (1.0 / 1000.0) ** 2 / 2.0) < 1e-15
    assert float(penalty[1]) == 0.0 and float(penalty[2]) == 0.0

    cold = phi0.clone()
    cold[0, 2] = 15.0  # 1 C below the 16 C floor
    cold_penalty = extremum_principle_penalty(cold, phi0, phi_in, t_room, 15)
    assert abs(float(cold_penalty[2]) - (1.0 / 30.0) ** 2 / 2.0) < 1e-15


def test_extremum_principle_penalty_bounds_the_upper_end_only_for_an_empty_room():
    from training.train_scalars_pinn import extremum_principle_penalty

    phi0 = torch.tensor(
        [[850.0, 0.008, 21.0], [950.0, 0.012, 23.0]], dtype=torch.float64
    )
    phi_in = torch.tensor([420.0, 0.007, 16.0], dtype=torch.float64)
    t_room = torch.tensor(22.0, dtype=torch.float64)
    warm = phi0.clone()
    warm[0, 2] = 24.0  # above max(phi0, T_in, T_room) = 23 C

    empty = extremum_principle_penalty(warm, phi0, phi_in, t_room, 0)
    assert abs(float(empty[2]) - (1.0 / 30.0) ** 2 / 2.0) < 1e-15
    occupied = extremum_principle_penalty(warm, phi0, phi_in, t_room, 5)
    assert float(occupied.abs().max()) == 0.0  # sources may raise the ceiling
