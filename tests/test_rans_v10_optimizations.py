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
    energy_residual,
    evaluate,
    global_time_s,
    interior_residuals,
    momentum_force_scale,
    momentum_residual,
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
