"""Equivalence tests for the v10 autograd reductions (no residual may change)."""

from __future__ import annotations

import numpy as np
import torch

from tests.scalars_support import smoke_room
from training.train_rans_temperature import (
    FluidMask,
    FourierMLP,
    SampleConfig,
    Stage,
    _effective_diffusivity,
    _effective_viscosities,
    _effective_viscosity,
    continuity,
    continuity_velocity_scale,
    ds_dt_tilde,
    energy_residual,
    evaluate,
    global_time_s,
    interior_residuals,
    jacobian,
    laplacian_and_div_grad,
    momentum_force_scale,
    momentum_residual,
    quiescent_gate,
    reference_scales,
    to_features,
)

DTYPE = torch.float64


def _v10_scene():
    geometry, grids, fluid = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    with torch.no_grad():
        model.temperature[-1].weight.normal_(0.0, 1.0)
        model.velocity.weight.normal_(0.0, 1.0)
        model.velocity.bias.normal_(0.0, 1.0)
    basis = (
        np.random.default_rng(0)
        .normal(scale=0.2, size=(6, *grids.mask.dims, 3))
        .astype(np.float32)
    )
    mask = FluidMask(
        grids.mask, 0.12, closed_windows=geometry.closed_windows, potential_basis=basis
    )
    stage = Stage(
        label="w1",
        window=1,
        iterations=1,
        lr=5e-4,
        parameterised=True,
        points=SampleConfig(6, 4, 4),
    )
    points = np.array(
        [
            [3.0, 3.0, 1.5],
            [7.8, 5.0, 1.6],
            [2.1, 1.0, 1.1],
            [12.0, 6.0, 2.0],
            [5.0, 7.0, 0.8],
            [9.0, 2.0, 1.2],
        ]
    )
    params = np.concatenate(
        [np.full((len(points), 6), 0.4), np.tile([0.2, 0.6], (len(points), 1))], axis=1
    )
    s_value = float(global_time_s(np.asarray(10.0)))
    features = to_features(
        points, np.full((len(points), 1), s_value), params, scales
    ).to(DTYPE)
    return geometry, grids, fluid, scales, model, mask, stage, features


def _reference_interior_residuals(model, mask, features, scales, stage):
    """The v9 residual path: no shared gradients, everything recomputed inside the residuals."""
    interior = evaluate(model, mask, features, scales, True)
    dt_tau = 1.0
    mom = momentum_residual(
        interior.uvw,
        interior.pressure,
        interior.coords,
        _effective_viscosity(interior, scales, stage.nu_floor),
        dt_tau=dt_tau,
        du_dtau=interior.du_dtau,
        jac=interior.jacobian,
        lap=interior.laplacian,
        theta=interior.theta,
        theta_room=interior.theta_room,
        ri_0=scales.ri_0,
    )
    return {
        "momentum": mom / momentum_force_scale(features, scales),
        "continuity": continuity(interior) / continuity_velocity_scale(features),
        "energy": energy_residual(
            interior.uvw,
            interior.theta,
            interior.theta_room,
            interior.coords,
            _effective_diffusivity(interior, scales, stage.nu_floor),
            dt_tau=dt_tau,
            dtheta_dtau=interior.dtheta_dtau,
            jac=interior.jacobian,
            grad_theta=interior.grad_theta,
            lap_theta=interior.lap_theta,
        ),
    }


def _parameter_gradients(model, residuals):
    total = sum(value.pow(2).sum() for value in residuals.values())
    return torch.autograd.grad(
        total, [model.first.weight, model.temperature[-1].weight]
    )


def test_the_shared_viscosity_path_matches_the_unshared_residuals_and_their_gradients():
    _, _, _, scales, model, mask, stage, features = _v10_scene()
    fast = interior_residuals(model, mask, features, scales, stage, transient=True)
    slow = _reference_interior_residuals(model, mask, features, scales, stage)
    for key in ("momentum", "continuity", "energy"):
        assert fast[key].shape == slow[key].shape
        assert torch.allclose(fast[key], slow[key], atol=1e-12, rtol=1e-10), key
    for left, right in zip(
        _parameter_gradients(model, fast), _parameter_gradients(model, slow)
    ):
        assert torch.allclose(left, right, atol=1e-10, rtol=1e-8)


def test_the_effective_viscosities_are_one_call_with_two_outputs():
    _, _, _, scales, model, mask, stage, features = _v10_scene()
    interior = evaluate(
        model, mask, features, scales, True, need_jacobian=True, need_laplacian=False
    )
    nu, alpha = _effective_viscosities(interior, scales, 0.0)
    assert torch.allclose(nu, _effective_viscosity(interior, scales, 0.0), atol=1e-12)
    assert torch.allclose(
        alpha, _effective_diffusivity(interior, scales, 0.0), atol=1e-12
    )


def test_the_four_column_leaf_gives_the_same_jacobian_time_term_and_theta_gradients():
    _, _, _, scales, model, mask, stage, features = _v10_scene()
    field = evaluate(
        model, mask, features, scales, True, need_jacobian=True, need_laplacian=True
    )
    assert field.jacobian.shape == (len(features), 3, 3)
    assert field.du_dtau.shape == (len(features), 3)
    assert field.grad_theta.shape == (len(features), 3)
    assert field.dtheta_dtau.shape == (len(features), 1)
    # reference: separate leaves for x and s, the pre-v10 layout
    x = features[:, :3].detach().clone().requires_grad_(True)
    s = features[:, 3:4].detach().clone().requires_grad_(True)
    linked = torch.cat([x, s, features[:, 4:]], dim=-1)
    raw_uvw, _, theta = model.forward_fields(linked)
    centre = torch.as_tensor(scales.centre, dtype=x.dtype)
    coords_m = x * scales.l_ref + centre
    ell = torch.tanh(mask.wall_distance(coords_m) / mask.delta_wall)
    mu = linked[:, 4:10]
    uvw = ell * (mask.potential_velocity(coords_m, mu) + quiescent_gate(mu) * raw_uvw)
    jac = torch.stack(
        [
            torch.autograd.grad(
                uvw[:, i].sum(), x, create_graph=True, retain_graph=True
            )[0]
            for i in range(3)
        ],
        dim=1,
    )
    du_ds = torch.stack(
        [
            torch.autograd.grad(
                uvw[:, i].sum(), s, create_graph=True, retain_graph=True
            )[0][:, 0]
            for i in range(3)
        ],
        dim=1,
    )
    theta_grad = torch.autograd.grad(
        theta, x, torch.ones_like(theta), create_graph=True, retain_graph=True
    )[0]
    dtheta_ds = torch.autograd.grad(
        theta, s, torch.ones_like(theta), create_graph=True, retain_graph=True
    )[0]
    assert torch.allclose(field.jacobian, jac, atol=1e-12, rtol=1e-10)
    chain = ds_dt_tilde(s.detach(), scales)
    assert torch.allclose(field.du_dtau, du_ds * chain, atol=1e-12, rtol=1e-10)
    assert torch.allclose(field.grad_theta, theta_grad, atol=1e-12, rtol=1e-10)
    assert torch.allclose(field.dtheta_dtau, dtheta_ds * chain, atol=1e-12, rtol=1e-10)


def test_laplacian_and_div_grad_are_exact_on_a_quadratic_field():
    coords = torch.tensor(
        [[0.0, 0.0, 0.0], [0.3, -0.7, 1.1], [-2.0, 0.5, 0.25]],
        dtype=torch.float64,
        requires_grad=True,
    )
    x, y, z = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]
    uvw = torch.cat([x.pow(2) + 3.0 * y * z, y.pow(2), 2.0 * x * z + z.pow(2)], dim=1)
    jac = jacobian(uvw, coords)
    lap, div_grad = laplacian_and_div_grad(jac, coords)
    assert torch.allclose(lap, torch.full_like(lap, 2.0), atol=1e-12)
    # div = 2x + 2y + (2x + 2z) = 4x + 2y + 2z -> grad = (4, 2, 2)
    expected = torch.tensor([[4.0, 2.0, 2.0]] * 3, dtype=torch.float64)
    assert torch.allclose(div_grad, expected, atol=1e-12)


def test_momentum_residual_uses_a_supplied_div_grad_exactly():
    _, _, _, scales, model, mask, stage, features = _v10_scene()
    field = evaluate(
        model, mask, features, scales, True, need_jacobian=True, need_laplacian=True
    )
    nu_eff, _ = _effective_viscosities(field, scales, 0.0)
    kwargs = dict(
        dt_tau=1.0,
        du_dtau=field.du_dtau,
        jac=field.jacobian,
        lap=field.laplacian,
        theta=field.theta,
        theta_room=field.theta_room,
        ri_0=scales.ri_0,
    )
    supplied = momentum_residual(
        field.uvw,
        field.pressure,
        field.coords,
        nu_eff,
        div_grad=field.div_grad,
        **kwargs,
    )
    computed = momentum_residual(
        field.uvw, field.pressure, field.coords, nu_eff, **kwargs
    )
    assert torch.allclose(supplied, computed, atol=1e-12, rtol=1e-10)
    dropped = momentum_residual(
        field.uvw, field.pressure, field.coords, nu_eff, keep_divergence=False, **kwargs
    )
    assert not torch.allclose(supplied, dropped)
