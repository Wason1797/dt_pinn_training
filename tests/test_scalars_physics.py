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
    # every parameter is trainable; there is no frozen prior riding alongside
    assert sum(p.numel() for p in net.parameters()) == 390_531
    assert not hasattr(net, "vent_prior")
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


def test_conditioned_network_starts_at_phi0_with_zero_initialised_heads():
    from training.train_scalars_pinn import ConditionedScalarsRFFMLP

    net = ConditionedScalarsRFFMLP()
    x = torch.zeros((4, 3))
    tau = torch.ones((4, 1))
    cond = torch.zeros((4, 89))
    phi0 = torch.tensor([[420.0, 0.010, 20.0]] * 4)
    assert torch.equal(net(x, tau, cond, phi0), phi0)


def test_rff_frequencies_are_isotropic_in_the_three_axes():
    from training.train_scalars_pinn import ConditionedScalarsRFFMLP

    net = ConditionedScalarsRFFMLP()
    std = net.frequencies.std(dim=1)
    assert float(std.min() / std.max()) > 0.6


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


def test_evaluate_scalar_model_derivatives_match_live_autograd():
    from tests.scalars_support import randomise_scalar_heads
    from training.train_rans_temperature import reference_scales
    from training.train_scalars_pinn import (
        ConditionedScalarsRFFMLP,
        evaluate_scalar_model,
        field_derivatives,
    )

    geometry, _, _ = _smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    torch.manual_seed(4)
    model = ConditionedScalarsRFFMLP(n_rff=4, width=16, layers=2).double()
    randomise_scalar_heads(model, seed=4)
    n = 4
    x = torch.rand((n, 3), dtype=torch.float64) * 0.4
    tau = torch.rand((n, 1), dtype=torch.float64) * 0.5
    cond = torch.zeros((n, 89), dtype=torch.float64)
    cond[:, 7] = 0.3
    coeffs = torch.zeros((3, 12), dtype=torch.float64)
    coeffs[:, 0] = torch.tensor([900.0, 0.012, 23.0], dtype=torch.float64)
    blobs_c = torch.zeros((2, 3), dtype=torch.float64)
    blobs_a = torch.zeros((3, 2), dtype=torch.float64)
    phi0 = evaluate_initial_field(x, coeffs, basis, blobs_c, blobs_a)
    x = x.detach().requires_grad_(True)
    tau = tau.detach().requires_grad_(True)
    pred, d_tau, grad, hess = evaluate_scalar_model(
        model, basis, x, tau, cond[0], coeffs, blobs_c, blobs_a, deriv_order=2
    )
    x_l = x.detach().clone().requires_grad_(True)
    tau_l = tau.detach().clone().requires_grad_(True)
    pred_ref = model(x_l, tau_l, cond, phi0)
    d_tau_ref, grad_ref, hess_ref = field_derivatives(pred_ref, x_l, tau_l)
    assert not torch.allclose(pred, phi0)
    assert torch.allclose(pred, pred_ref.detach(), rtol=1e-10, atol=1e-12)
    assert torch.allclose(d_tau, d_tau_ref.detach(), rtol=1e-8, atol=1e-9)
    assert torch.allclose(grad, grad_ref.detach(), rtol=1e-8, atol=1e-9)
    assert torch.allclose(hess, hess_ref.detach(), rtol=1e-8, atol=1e-9)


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


def test_door_outflow_helper_is_deleted():
    import training.train_scalars_pinn as train_mod

    assert not hasattr(train_mod, "door_outflow_net_vent_flux")
    assert not hasattr(train_mod, "DOOR_OUTFLOW_MIN_M3_S")


def test_shut_accumulation_scale_equalises_h2o_and_temp_with_co2():
    from training.train_scalars_pinn import (
        DELTA_C_PPM,
        DELTA_T_C,
        DELTA_X,
        HORIZON_S,
        SHUT_ACCUMULATION_FLOOR,
        SHUT_ACCUMULATION_REF,
        SOURCE_CO2,
        SOURCE_H2O,
        SOURCE_HEAT,
        shut_accumulation_scale,
    )

    volume = 413.4378
    n30 = torch.tensor([30.0])
    shut = torch.tensor([0.0])

    def expected_norm(source: float, delta_phi: float) -> float:
        return (HORIZON_S / volume) * 30.0 * source / delta_phi

    for source, delta_phi in (
        (SOURCE_CO2, DELTA_C_PPM),
        (SOURCE_H2O, DELTA_X),
        (SOURCE_HEAT, DELTA_T_C),
    ):
        divisor = float(shut_accumulation_scale(n30, shut, source, volume, delta_phi))
        expected = expected_norm(source, delta_phi) / SHUT_ACCUMULATION_REF
        assert abs(divisor - expected) < 1e-6 * expected
        # dividing by the divisor puts every field on the same SHUT_ACCUMULATION_REF level
        assert abs(
            expected_norm(source, delta_phi) / divisor - SHUT_ACCUMULATION_REF
        ) < (1e-6 * SHUT_ACCUMULATION_REF)
    # a floor for small occupancy and for the empty shut anchor; no scaling in an open room
    assert (
        abs(
            float(
                shut_accumulation_scale(
                    torch.tensor([1.0]), shut, SOURCE_H2O, volume, DELTA_X
                )
            )
            - SHUT_ACCUMULATION_FLOOR
        )
        < 1e-6
    )
    assert (
        float(
            shut_accumulation_scale(
                n30, torch.tensor([1.0]), SOURCE_H2O, volume, DELTA_X
            )
        )
        == 1.0
    )
    assert (
        abs(
            float(
                shut_accumulation_scale(
                    torch.tensor([0.0]), shut, SOURCE_H2O, volume, DELTA_X
                )
            )
            - SHUT_ACCUMULATION_FLOOR
        )
        < 1e-6
    )
    # a Python scalar occupancy is accepted (setup.n_people[index] callers)
    assert (
        abs(
            float(shut_accumulation_scale(0, shut, SOURCE_H2O, volume, DELTA_X))
            - SHUT_ACCUMULATION_FLOOR
        )
        < 1e-6
    )
    # the shut threshold is q_in <= 1e-6 m3/s: 1e-9 fires, 1e-3 does not
    fired = float(
        shut_accumulation_scale(n30, torch.tensor([1e-9]), SOURCE_H2O, volume, DELTA_X)
    )
    expected_h2o = expected_norm(SOURCE_H2O, DELTA_X) / SHUT_ACCUMULATION_REF
    assert abs(fired - expected_h2o) < 1e-6 * expected_h2o
    assert (
        float(
            shut_accumulation_scale(
                n30, torch.tensor([1e-3]), SOURCE_H2O, volume, DELTA_X
            )
        )
        == 1.0
    )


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

    assert EXTREMUM_PENALTY_WEIGHT == 5.0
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
    u = (
        1.0 / 1000.0
    )  # the hinge is the mean of u + u^2 over the points, 1 violation of 2
    assert abs(float(penalty[0]) - (u + u**2) / 2.0) < 1e-15
    assert float(penalty[1]) == 0.0 and float(penalty[2]) == 0.0

    cold = phi0.clone()
    cold[0, 2] = 15.0  # 1 C below the 16 C floor
    cold_penalty = extremum_principle_penalty(cold, phi0, phi_in, t_room, 15)
    u = 1.0 / 30.0
    assert abs(float(cold_penalty[2]) - (u + u**2) / 2.0) < 1e-15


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
    u = 1.0 / 30.0
    assert abs(float(empty[2]) - (u + u**2) / 2.0) < 1e-15
    occupied = extremum_principle_penalty(warm, phi0, phi_in, t_room, 5)
    assert float(occupied.abs().max()) == 0.0  # sources may raise the ceiling


def test_extremum_principle_penalty_flattens_3d_input_and_gates_windows_open():
    from training.train_scalars_pinn import audit_setup, extremum_principle_penalty

    setup = audit_setup(15, [0.0] * 6, 420.0, 16.0, 45.0, 22.0, 900.0, 50.0, 22.0)
    phi_in = torch.tensor([420.0, 0.008, 16.0], dtype=torch.float64)
    phi0 = torch.tensor([[900.0, 0.010, 22.0]], dtype=torch.float64)
    pred = torch.tensor(
        [[[409.0, 0.010, 22.0], [900.0, 0.010, 22.0]]], dtype=torch.float64
    )
    shut = extremum_principle_penalty(
        pred, phi0, phi_in, setup.t_room_c[0], 15.0, windows_open=False
    )
    opened = extremum_principle_penalty(
        pred, phi0, phi_in, setup.t_room_c[0], 15.0, windows_open=True
    )
    assert shut.shape == (3,)
    # shut room: the floor is phi0_min = 900 ppm, so 409 is a 491 ppm violation on 1 of 2 points
    u = (900.0 - 409.0) / 1000.0
    assert abs(float(shut[0]) - (u + u**2) / 2.0) < 1e-9
    # open room: the floor is min(900, 420) = 420 ppm, an 11 ppm violation on 1 of 2 points
    u = (420.0 - 409.0) / 1000.0
    assert abs(float(opened[0]) - (u + u**2) / 2.0) < 1e-9
    assert float(opened[1]) == 0.0 and float(opened[2]) == 0.0
    assert float(shut[1]) == 0.0 and float(shut[2]) == 0.0


def test_extremum_principle_penalty_is_linear_at_small_violations():
    from training.train_scalars_pinn import extremum_principle_penalty

    phi0 = torch.tensor(
        [[900.0, 0.010, 22.0], [900.0, 0.010, 22.0]], dtype=torch.float64
    )
    phi_in = torch.tensor([420.0, 0.008, 16.0], dtype=torch.float64)
    t_room = torch.tensor(22.0, dtype=torch.float64)
    shallow = phi0.clone()
    shallow[0, 0] = 419.9  # 0.1 ppm under the 420 floor on 1 of 2 points: u = 1e-4
    penalty = extremum_principle_penalty(shallow, phi0, phi_in, t_room, 15)
    linear = 1e-4 / 2.0
    quadratic = 1e-8 / 2.0
    assert abs(float(penalty[0]) - (linear + quadratic)) < 1e-15
    assert float(penalty[0]) > 0.99 * linear  # the hinge carries it, not the square
    deep = phi0.clone()
    deep[0, 0] = 419.8  # twice the violation -> ~2x the hinge, not 4x the square
    twice = extremum_principle_penalty(deep, phi0, phi_in, t_room, 15)
    assert 1.95 < float(twice[0]) / float(penalty[0]) < 2.05
