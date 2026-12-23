"""v9 forward pass: hard potential IC at t = 0+, quiescent at mu = 0, no velocity ramp on the BC."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.scalars_support import smoke_room
from training.train_rans_temperature import (
    Batch,
    FluidMask,
    FourierMLP,
    SampleConfig,
    Stage,
    boundary_residuals,
    correction_gate,
    evaluate,
    global_time_s,
    make_batch,
    reference_scales,
    to_features,
)


def _model_and_mask(geometry, grids, basis_seed: int = 0):
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2)
    rng = np.random.default_rng(basis_seed)
    basis = rng.normal(scale=0.2, size=(6, *grids.mask.dims, 3)).astype(np.float32)
    mask = FluidMask(
        grids.mask, 0.12, closed_windows=geometry.closed_windows, potential_basis=basis
    )
    return model, mask, basis


def _scene_like():
    geometry, grids, fluid = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    return geometry, scales, grids, fluid


def _with_zero_window_time(batch: Batch) -> Batch:
    windows = batch.windows.clone()
    windows[..., 3] = float(global_time_s(np.asarray(0.0)))
    return Batch(
        interior=batch.interior,
        windows=windows,
        doors=batch.doors,
        mu=batch.mu,
        point_counts=batch.point_counts,
        inward=batch.inward,
        outward=batch.outward,
        areas_m2=batch.areas_m2,
        aperture_low=batch.aperture_low,
        aperture_high=batch.aperture_high,
        in_plane=batch.in_plane,
        closed=batch.closed,
        slabs=batch.slabs,
        slab_areas=batch.slab_areas,
        walls=batch.walls,
    )


def test_the_velocity_head_starts_at_zero():
    net = FourierMLP(n_f=8, width=16, layers=2)
    assert torch.count_nonzero(net.velocity.weight) == 0
    assert torch.count_nonzero(net.velocity.bias) == 0


def test_correction_gate_is_zero_at_t0_one_by_the_horizon_and_monotone():
    s = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)[:, None]
    gate = correction_gate(s)
    assert float(gate[0]) == 0.0
    assert float(gate[-1]) == pytest.approx(1.0 - np.exp(-4.0), abs=1e-12)
    assert bool((gate[1:] >= gate[:-1]).all())


def test_u_at_t0_is_exactly_the_potential_field_and_theta_is_the_room_temperature():
    geometry, scales, grids, _ = _scene_like()
    net, mask, _ = _model_and_mask(geometry, grids)
    with torch.no_grad():
        net.temperature[-1].weight.normal_(0.0, 1.0)
    points = np.array([[4.0, 4.0, 1.5], [7.8, 4.6, 1.6], [2.1, 1.0, 1.1]])
    params = np.concatenate([np.full((3, 6), 0.4), np.tile([0.2, 0.4], (3, 1))], axis=1)
    features = to_features(points, np.zeros((3, 1)), params, scales).to(torch.float32)
    field = evaluate(
        net,
        mask,
        features,
        scales,
        transient=False,
        need_jacobian=False,
        need_laplacian=False,
    )
    coords_m = field.coords * float(scales.l_ref) + torch.as_tensor(
        scales.centre, dtype=features.dtype
    )
    u_pot = mask.potential_velocity(
        coords_m, torch.as_tensor(params[:, :6], dtype=features.dtype)
    )
    assert torch.allclose(field.uvw, field.mask * u_pot, atol=1e-6)
    assert torch.allclose(
        field.theta, torch.as_tensor(params[:, 7:8], dtype=features.dtype), atol=1e-7
    )


def test_the_model_is_exactly_quiescent_at_mu0_with_a_basis():
    geometry, scales, grids, _ = _scene_like()
    net, mask, _ = _model_and_mask(geometry, grids)
    with torch.no_grad():
        net.velocity.weight.normal_(0.0, 1.0)
        net.velocity.bias.normal_(0.0, 1.0)
    points = np.array([[4.0, 4.0, 1.5], [7.8, 4.6, 1.6]])
    params = np.zeros((2, 8))
    params[:, 6] = 0.5
    params[:, 7] = 0.5
    features = to_features(
        points, np.full((2, 1), float(global_time_s(np.asarray(30.0)))), params, scales
    ).to(torch.float32)
    field = evaluate(
        net,
        mask,
        features,
        scales,
        transient=False,
        need_jacobian=False,
        need_laplacian=False,
    )
    assert torch.count_nonzero(field.uvw) == 0


def test_the_window_velocity_residual_has_no_startup_ramp_at_t0():
    geometry, scales, grids, fluid = _scene_like()
    net, mask, _ = _model_and_mask(geometry, grids)
    stage = Stage(
        label="window 1",
        window=1,
        iterations=1,
        lr=5e-4,
        parameterised=True,
        points=SampleConfig(40, 24, 18, n_per_slab=8, n_walls=0),
    )
    batch = make_batch(
        net,
        mask,
        geometry,
        grids,
        fluid,
        scales,
        stage,
        np.random.default_rng(0),
        batch_mu=2,
        anchors=None,
    )
    batch = _with_zero_window_time(batch)  # every window row at s = 0 (t = 0)
    residuals = boundary_residuals(net, mask, batch, scales, stage)
    assert (
        float(residuals["windows"].abs().max()) > 0.0
    )  # the target is full-strength at s = 0
    assert float(residuals["windows_t"].abs().max()) == pytest.approx(0.0, abs=1e-6)
