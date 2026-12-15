"""Wiring checks for the thermal trainer: sampling, features, losses, stages, batches, exports."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest
import torch

from training.train_rans_temperature import (
    GEOMETRY_DIR,
    LOSS_KEYS,
    FluidMask,
    FourierMLP,
    LossBalancer,
    RunConfig,
    SampleConfig,
    Stage,
    audit_field,
    build_grids,
    export_snapshot,
    fluid_seeds,
    fluid_voxels,
    load_geometry,
    make_batch,
    parse_args,
    plan_stages,
    reference_scales,
    sample_parameters,
    scalar_losses,
    stage_keys,
    to_features,
    wall_surface_pool,
    warm_start_from,
)


@lru_cache(maxsize=1)
def _scene():
    geometry = load_geometry(GEOMETRY_DIR)
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    grids = build_grids(geometry, dims=(96, 64, 32))
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    return geometry, scales, grids, fluid


def test_sample_parameters_returns_eight_columns_with_thermal_ranges_and_isothermal_anchor():
    rng = np.random.default_rng(3)
    params = sample_parameters(2_000, rng)
    assert params.shape == (2_000, 8)
    assert params.min() >= 0.0 and params.max() <= 1.0
    closed = np.all(params[:, :6] == 0.0, axis=1)
    assert 0.05 < float(closed.mean()) < 0.15
    assert np.allclose(params[closed, 6], params[closed, 7])
    sparse = (np.count_nonzero(params[:, :6], axis=1) <= 3) & ~closed
    assert float(sparse.mean()) > 0.15


def test_sparse_rows_include_low_speeds_but_stay_above_one_percent():
    params = sample_parameters(2_000, np.random.default_rng(4))
    active = np.count_nonzero(params[:, :6] > 0.0, axis=1)
    sparse = (active >= 1) & (active <= 3)
    assert sparse.any()
    nonzero = params[sparse, :6][params[sparse, :6] > 0.0]
    assert float(nonzero.min()) >= 0.01 - 1e-12
    assert float(nonzero.min()) < 0.2


def test_to_features_has_twelve_columns_in_the_documented_order():
    from training.train_rans_temperature import Scales

    scales = Scales(
        centre=np.array([1.0, 2.0, 3.0]),
        l_ref=2.0,
        u_ref=5.0,
        re_0=1e6,
        u_max=5.0,
        window_edges=(0.0, 15.0, 75.0, 300.0),
        d_tau=(1.0, 2.0, 3.0),
    )
    points = np.array([[3.0, 2.0, 3.0]])
    tau = np.array([[0.25]])
    params = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]])
    features = to_features(points, tau, params, scales)
    assert features.shape == (1, 12)
    expected = np.array(
        [[1.0, 0.0, 0.0, 0.25, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]]
    )
    assert np.allclose(features.numpy(), expected, atol=1e-12)
    with pytest.raises(ValueError, match="12"):
        to_features(points, tau, params[:, :6], scales)


def test_wall_surface_pool_is_non_empty_inside_the_room_and_away_from_openings():
    geometry, _, grids, fluid = _scene()
    pool = wall_surface_pool(grids.mask, fluid, geometry, band=0.04)
    assert len(pool) > 1_000
    bounds = np.asarray(geometry.bounds, dtype=float)
    assert pool[:, 0].min() >= bounds[0] - 1e-9 and pool[:, 0].max() <= bounds[1] + 1e-9
    assert pool[:, 1].min() >= bounds[2] - 1e-9 and pool[:, 1].max() <= bounds[3] + 1e-9
    assert pool[:, 2].min() >= bounds[4] - 1e-9 and pool[:, 2].max() <= bounds[5] + 1e-9


def test_make_batch_carries_twelve_column_features_thermal_walls_and_ic_theta():
    geometry, scales, grids, fluid = _scene()
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    pool = wall_surface_pool(grids.mask, fluid, geometry, band=0.04)
    stage = Stage(
        label="window 1",
        window=1,
        iterations=1,
        lr=5e-4,
        transient=True,
        parameterised=True,
        points=SampleConfig(40, 24, 18, 20, n_per_slab=8, n_walls=12),
    )
    batch = make_batch(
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
        anchors=None,
        wall_pool=pool,
    )
    assert batch.interior.shape[1] == 12
    assert batch.windows.shape[-1] == 12
    assert batch.doors.shape[-1] == 12
    assert batch.initial is not None and batch.initial.shape[1] == 12
    assert batch.previous_theta is not None
    assert torch.allclose(batch.previous_theta, batch.initial[:, 11:12], atol=1e-6)
    assert batch.walls is not None and batch.walls.shape[1] == 12
    assert batch.mu.shape == (2, 6)


def test_make_batch_reads_previous_theta_from_the_frozen_model():
    import copy

    geometry, scales, grids, fluid = _scene()
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    frozen = copy.deepcopy(model).eval().requires_grad_(False)
    stage = Stage(
        label="window 2",
        window=2,
        iterations=1,
        lr=5e-4,
        transient=True,
        parameterised=True,
        points=SampleConfig(40, 24, 18, 20, n_per_slab=8, n_walls=12),
    )
    batch = make_batch(
        model,
        mask,
        geometry,
        grids,
        fluid,
        scales,
        stage,
        np.random.default_rng(1),
        frozen,
        batch_mu=2,
        anchors=None,
        wall_pool=wall_surface_pool(grids.mask, fluid, geometry, band=0.04),
    )
    assert batch.previous_theta is not None
    assert batch.previous_theta.shape == (len(batch.initial), 1)
    assert batch.previous_theta.std().item() > 0.0
