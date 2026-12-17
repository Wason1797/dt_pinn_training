"""Regression tests for the low-complexity RANS/scalar fixes."""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch

from training import rans_train, train_rans_temperature, train_scalars_pinn


@lru_cache(maxsize=1)
def _thermal_scene():
    geometry = train_rans_temperature.load_geometry(
        train_rans_temperature.GEOMETRY_DIR
    )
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
        label="window 1",
        window=1,
        iterations=1,
        lr=5e-4,
        transient=True,
        parameterised=True,
        points=module.SampleConfig(n_points, 0, 0, n_points),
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
        None,
        batch_mu=2,
    )
    for tensor in (batch.interior, batch.initial):
        assert tensor is not None
        features = tensor.detach().cpu().numpy()
        xs = features[:, 0]
        assert len(np.unique(np.round(xs, 6))) == 2
        left, right = float(xs.min()), float(xs.max())
        rows = np.unique(np.round(features[:, 4:], 6), axis=0)
        assert len(rows) == 2
        for row in rows:
            selected = np.all(np.isclose(features[:, 4:], row), axis=1)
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
    params = np.array(
        [[0.1, 0, 0, 0, 0, 0], [0.9, 0, 0, 0, 0, 0]], dtype=np.float64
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
        None,
        batch_mu=2,
    )
    for tensor in (batch.interior, batch.initial):
        assert tensor is not None
        features = tensor.detach().cpu().numpy()
        xs = features[:, 0]
        assert len(np.unique(np.round(xs, 6))) == 2
        left, right = float(xs.min()), float(xs.max())
        rows = np.unique(np.round(features[:, 4:], 6), axis=0)
        assert len(rows) == 2
        for row in rows:
            selected = np.all(np.isclose(features[:, 4:], row), axis=1)
            assert np.isclose(xs[selected], left).any()
            assert np.isclose(xs[selected], right).any()
