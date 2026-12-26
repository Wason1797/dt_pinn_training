"""Equivalence tests for the v10/v11 autograd reductions (no residual may change)."""

from __future__ import annotations

import numpy as np
import torch

from tests.scalars_support import smoke_room
from training.train_rans_temperature import (
    FEATURE_DIM,
    FluidMask,
    FourierMLP,
    SampleConfig,
    Stage,
    ENERGY_EPS_U_STAGES,
    _effective_diffusivity,
    _effective_viscosities,
    _effective_viscosity,
    _fuse_rows,
    boundary_residuals,
    continuity,
    energy_residual,
    energy_transport_scale,
    evaluate,
    frame_weight_rows,
    interior_continuity_scale,
    interior_residuals,
    jacobian,
    laplacian_and_div_grad,
    make_batch,
    momentum_force_scale,
    momentum_residual,
    quiescent_gate,
    reference_scales,
    to_features,
    wall_surface_pool,
    window_residual,
    window_velocity_scale,
)

DTYPE = torch.float64


def _v11_scene():
    geometry, grids, fluid = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    with torch.no_grad():
        model.temperature[-1].weight.normal_(0.0, 1.0)
        model.velocity.weight.normal_(0.0, 1.0)
        model.velocity.bias.normal_(0.0, 1.0)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    stage = Stage(
        label="coarse spin-up",
        iterations=1,
        lr=8e-4,
        parameterised=True,
        points=SampleConfig(6, 4, 4),
        energy_eps_u=ENERGY_EPS_U_STAGES[1],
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
    features = to_features(points, params, scales).to(DTYPE)
    return geometry, grids, fluid, scales, model, mask, stage, features


def _reference_interior_residuals(model, mask, features, scales, stage):
    """The unshared residual path: no shared gradients, everything recomputed inside them."""
    interior = evaluate(model, mask, features, scales)
    mom = momentum_residual(
        interior.uvw,
        interior.pressure,
        interior.coords,
        _effective_viscosity(interior, scales, stage.nu_floor),
        jac=interior.jacobian,
        lap=interior.laplacian,
        theta=interior.theta.detach(),
        theta_room=interior.theta_room,
        ri_0=scales.ri_0,
    )
    alpha_eff = _effective_diffusivity(
        interior, scales, stage.nu_floor, eps_u=stage.energy_eps_u
    )
    alpha_grad = torch.autograd.grad(
        alpha_eff.sum(), interior.coords, create_graph=False, retain_graph=True
    )[0].detach()
    uvw_detached = interior.uvw.detach()
    jac_detached = interior.jacobian.detach() if interior.jacobian is not None else None
    return {
        "momentum": mom / momentum_force_scale(features, scales),
        "continuity": continuity(interior) / interior_continuity_scale(features),
        "energy": energy_residual(
            uvw_detached,
            interior.theta,
            interior.theta_room,
            interior.coords,
            alpha_eff.detach(),
            jac=jac_detached,
            grad_theta=interior.grad_theta,
            lap_theta=interior.lap_theta,
            alpha_grad=alpha_grad,
        )
        / energy_transport_scale(features, uvw_detached, eps_u=stage.energy_eps_u),
    }


def _parameter_gradients(model, residuals):
    total = sum(value.pow(2).sum() for value in residuals.values())
    return torch.autograd.grad(
        total, [model.first.weight, model.temperature[-1].weight]
    )


def test_the_shared_viscosity_path_matches_the_unshared_residuals_and_their_gradients():
    _, _, _, scales, model, mask, stage, features = _v11_scene()
    fast = interior_residuals(model, mask, features, scales, stage)
    slow = _reference_interior_residuals(model, mask, features, scales, stage)
    for key in ("momentum", "continuity", "energy"):
        assert fast[key].shape == slow[key].shape
        assert torch.allclose(fast[key], slow[key], atol=1e-12, rtol=1e-10), key
    for left, right in zip(
        _parameter_gradients(model, fast), _parameter_gradients(model, slow)
    ):
        assert torch.allclose(left, right, atol=1e-10, rtol=1e-8)


def test_the_effective_viscosities_are_one_call_with_two_outputs():
    _, _, _, scales, model, mask, stage, features = _v11_scene()
    interior = evaluate(
        model, mask, features, scales, need_jacobian=True, need_laplacian=False
    )
    nu, alpha = _effective_viscosities(interior, scales, 0.0)
    assert torch.allclose(nu, _effective_viscosity(interior, scales, 0.0), atol=1e-12)
    assert torch.allclose(
        alpha, _effective_diffusivity(interior, scales, 0.0), atol=1e-12
    )


def test_the_spatial_leaf_gives_the_jacobian_and_theta_gradient_exactly():
    _, _, _, scales, model, mask, stage, features = _v11_scene()
    field = evaluate(
        model, mask, features, scales, need_jacobian=True, need_laplacian=True
    )
    assert field.jacobian.shape == (len(features), 3, 3)
    assert field.grad_theta.shape == (len(features), 3)
    # reference: a separate spatial leaf built directly from the rows, quota-masked
    x = features[:, :3].detach().clone().requires_grad_(True)
    linked = torch.cat([x, features[:, 3:]], dim=-1)
    raw_uvw, _, theta = model.forward_fields(linked)
    centre = torch.as_tensor(scales.centre, dtype=x.dtype)
    coords_m = x * scales.l_ref + centre
    ell = torch.tanh(mask.wall_distance(coords_m) / mask.delta_wall)
    uvw = quiescent_gate(linked[:, 3:9]) * ell * raw_uvw
    jac = torch.stack(
        [
            torch.autograd.grad(
                uvw[:, i].sum(), x, create_graph=True, retain_graph=True
            )[0]
            for i in range(3)
        ],
        dim=1,
    )
    theta_grad = torch.autograd.grad(
        theta, x, torch.ones_like(theta), create_graph=True, retain_graph=True
    )[0]
    assert torch.allclose(field.jacobian, jac, atol=1e-12, rtol=1e-10)
    assert torch.allclose(field.grad_theta, theta_grad, atol=1e-12, rtol=1e-10)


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
    _, _, _, scales, model, mask, stage, features = _v11_scene()
    field = evaluate(
        model, mask, features, scales, need_jacobian=True, need_laplacian=True
    )
    nu_eff, _ = _effective_viscosities(field, scales, 0.0)
    kwargs = dict(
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


def test_a_fused_boundary_pass_reproduces_the_separate_window_and_wall_residuals():
    geometry, grids, fluid = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    torch.manual_seed(1)
    model = FourierMLP(n_f=8, width=16, layers=2)
    with torch.no_grad():
        model.temperature[-1].weight.normal_(0.0, 1.0)
        model.velocity.weight.normal_(0.0, 1.0)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    stage = Stage(
        label="coarse spin-up",
        iterations=1,
        lr=8e-4,
        parameterised=True,
        points=SampleConfig(12, 10, 6, n_per_slab=4, n_walls=5),
    )
    batch = make_batch(
        model,
        mask,
        geometry,
        grids,
        fluid,
        scales,
        stage,
        np.random.default_rng(2),
        batch_mu=2,
        wall_pool=wall_surface_pool(grids.mask, fluid, geometry, band=0.04),
    )
    residuals = boundary_residuals(model, mask, batch, scales, stage)
    # walls_t from its own evaluate
    wall_field = evaluate(
        model,
        mask,
        batch.walls,
        scales,
        need_jacobian=False,
        need_laplacian=False,
    )
    assert torch.allclose(
        residuals["walls_t"], wall_field.theta - wall_field.theta_room, atol=1e-6
    )
    # windows from its own evaluate and the same residual helpers production uses
    win_field = evaluate(
        model,
        mask,
        batch.windows.reshape(-1, FEATURE_DIM),
        scales,
        need_jacobian=False,
        need_laplacian=False,
    )
    batch_mu, n_windows, per_window = batch.windows.shape[:3]
    index = torch.arange(n_windows).repeat_interleave(per_window).repeat(batch_mu)
    mu_rows = batch.mu.repeat_interleave(n_windows * per_window, dim=0)
    centre = torch.as_tensor(scales.centre, dtype=batch.interior.dtype)
    points_m = batch.windows.reshape(-1, FEATURE_DIM)[:, :3] * scales.l_ref + centre
    frame = frame_weight_rows(
        points_m,
        batch.aperture_low[index],
        batch.aperture_high[index],
        batch.in_plane[index],
        scales.delta_frame,
    )
    expected = window_residual(
        win_field,
        index,
        mu_rows,
        frame,
        batch.inward[index],
        scales.u_max / scales.u_ref,
    ) / window_velocity_scale(batch.windows.reshape(-1, FEATURE_DIM))
    assert torch.allclose(residuals["windows"], expected, atol=1e-6)


def test_the_row_fuser_returns_the_spans_of_each_group():
    a = torch.arange(12, dtype=torch.float64).reshape(3, 4)
    b = torch.full((2, 4), -1.0, dtype=torch.float64)
    fused, spans = _fuse_rows([a, b])
    assert fused.shape == (5, 4)
    assert spans == [(0, 3), (3, 5)]
    assert torch.equal(fused[spans[0][0] : spans[0][1]], a)
    assert torch.equal(fused[spans[1][0] : spans[1][1]], b)


def test_the_window_residual_is_structurally_zero_on_shut_panes():
    """boundary_residuals on a real batch: a pane with mu_k = 0 has residual 0."""
    geometry, grids, fluid = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    torch.manual_seed(1)
    model = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    mask = FluidMask(
        grids.mask,
        0.12,
        closed_windows=geometry.closed_windows,
        active_inlets=geometry.inlets,
    )
    stage = Stage(
        label="coarse spin-up",
        iterations=1,
        lr=8e-4,
        parameterised=True,
        points=SampleConfig(12, 12, 8, n_per_slab=4, n_walls=4),
    )
    batch = make_batch(
        model,
        mask,
        geometry,
        grids,
        fluid,
        scales,
        stage,
        np.random.default_rng(2),
        batch_mu=8,
        wall_pool=wall_surface_pool(grids.mask, fluid, geometry, band=0.04),
    )
    residuals = boundary_residuals(model, mask, batch, scales, stage)
    batch_mu, n_windows, per_window = batch.windows.shape[:3]
    index = torch.arange(n_windows).repeat_interleave(per_window).repeat(batch_mu)
    mu_rows = batch.mu.repeat_interleave(n_windows * per_window, dim=0)
    drive = mu_rows.gather(1, index.reshape(-1, 1)).reshape(-1)
    shut = drive == 0.0
    # presence control: shut panes in rows that are NOT all-shut, or the assertion would only
    # restate the quiescent gate (tanh(0) = 0 already zeroes the all-shut anchor)
    mixed = shut & mu_rows.amax(dim=1).gt(0.0)
    assert mixed.any()
    window = residuals["windows"]
    assert float(window[shut].abs().max()) < 1e-6
    assert float(window[mixed].abs().max()) < 1e-6


def test_the_thermal_head_reads_no_trunk_weight():
    """v12: theta's gradient reaches the temperature head only, never the trunk or the flow heads."""
    _, _, _, scales, model, mask, _, features = _v11_scene()
    model.zero_grad(set_to_none=True)
    field = evaluate(
        model, mask, features, scales, need_jacobian=False, need_laplacian=False
    )
    field.theta.pow(2).mean().backward()
    for name, parameter in model.named_parameters():
        if name.startswith("temperature."):
            assert parameter.grad is not None, name
        elif name.startswith(("first.", "hidden.", "velocity.", "pressure.")):
            assert parameter.grad is None or float(parameter.grad.abs().max()) == 0.0, (
                name
            )
    assert float(model.temperature[-1].weight.grad.abs().max()) > 0.0


def test_the_momentum_residual_sends_no_gradient_to_the_thermal_head():
    """theta is detached inside the momentum residual, so L_momentum_z cannot erase a cold plume."""
    _, _, _, scales, model, mask, stage, features = _v11_scene()
    residuals = interior_residuals(model, mask, features, scales, stage)
    model.zero_grad(set_to_none=True)
    residuals["momentum"].pow(2).mean().backward()
    assert model.temperature[-1].weight.grad is None
    # presence control: the momentum residual still trains the velocity head
    assert model.velocity.weight.grad is not None
    assert float(model.velocity.weight.grad.abs().max()) > 0.0
