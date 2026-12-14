"""The hard wall mask: a distance field sampled smoothly enough to differentiate through."""

import math
from functools import lru_cache

import numpy as np
import pyvista as pv
import torch

from training.rans_train import (
    GEOMETRY_DIR,
    FluidMask,
    build_distance_grid,
    build_grids,
    load_geometry,
    reference_scales,
    sample_patch,
)


@lru_cache(maxsize=1)
def _scene():
    geometry = load_geometry(GEOMETRY_DIR)
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    grids = build_grids(geometry, dims=(96, 64, 32))
    return geometry, scales, grids


@lru_cache(maxsize=1)
def _production_scene():
    """The 192x128x64 lattice, because the pane leak only exists there.

    At 96x64x32 the two sealed panes fall inside one cell and the trilinear sample lands on d = 0,
    so A2 already read 0.0 and a test on that grid would pass before the fix. The 0.0449 in
    docs/RANS_EVAL_i25996.md is a production-grid number, so the test has to use the production grid
    (7 s of VTK, cached for the module).
    """
    geometry = load_geometry(GEOMETRY_DIR)
    grids = build_grids(geometry, dims=(192, 128, 64))
    return geometry, grids


def _box(bounds=(0.0, 10.0, 0.0, 10.0, 0.0, 4.0), dims=(48, 48, 24)):
    return build_distance_grid(
        pv.Box(bounds=bounds).triangulate(), dims=dims, pad=0.0, smooth_voxels=0.0
    )


def test_mask_measures_an_asymmetric_room():
    """A 15 x 9 x 3 m box: an axis swap cannot hide in a symmetric grid."""
    grid = build_distance_grid(
        pv.Box(bounds=(0.0, 15.0, 0.0, 9.0, 0.0, 3.0)).triangulate(),
        dims=(96, 64, 32),
        pad=0.0,
        smooth_voxels=0.0,
    )
    mask = FluidMask(grid, delta_wall=0.12)
    points = torch.tensor(
        [[12.0, 1.0, 0.2], [7.5, 4.5, 1.5], [0.5, 8.5, 2.8]], dtype=torch.float64
    )
    array = points.numpy()
    expected = np.min(
        np.stack(
            [
                array[:, 0],
                15.0 - array[:, 0],
                array[:, 1],
                9.0 - array[:, 1],
                array[:, 2],
                3.0 - array[:, 2],
            ],
            axis=1,
        ),
        axis=1,
    )
    measured = mask.wall_distance(points).flatten().numpy()
    # half a voxel of trilinear error (worst spacing 0.158 m); an axis swap is off by metres
    assert np.allclose(measured, expected, atol=0.1), (measured, expected)


def test_mask_is_zero_on_the_wall_and_one_far_from_it():
    mask = FluidMask(_box(), delta_wall=0.12)
    coords = torch.tensor(
        [[5.0, 5.0, 0.0], [5.0, 5.0, 0.12], [5.0, 5.0, 2.0]], dtype=torch.float64
    )
    values = mask(coords).detach().flatten().numpy()
    assert abs(float(values[0])) < 1e-3  # on the floor
    assert abs(float(values[1]) - math.tanh(1.0)) < 5e-2  # one delta up
    assert float(values[2]) > 0.999  # mid slab


def test_mask_is_differentiable_in_the_coordinates():
    mask = FluidMask(_box(), 0.12)
    coords = torch.tensor([[5.0, 5.0, 0.2]], dtype=torch.float64, requires_grad=True)
    value = mask(coords)
    grad = torch.autograd.grad(value.sum(), coords)[0]
    expected = (1.0 - math.tanh(0.2 / 0.12) ** 2) / 0.12
    assert abs(float(grad[0, 2]) - expected) < 1e-2
    assert abs(float(grad[0, 0])) < 1e-6


def test_the_sealed_panes_are_zeroed_without_touching_the_open_inlets():
    """A2's mask mean read 0.0449 at 192x128x64: a soft mask cannot hold a pane between two rows."""
    geometry, grids = _production_scene()
    plain = FluidMask(grids.mask, 0.12)
    sealed = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    rng = np.random.default_rng(0)

    leaks = []
    for patch in geometry.closed_windows:
        points = sample_patch(patch, 200, rng)
        coords = torch.as_tensor(points, dtype=torch.float64)
        leaks.append(float(plain(coords).abs().mean()))
        assert float(sealed(coords).abs().max()) < 1e-12, patch.name
        # and the derivative on the pane must be finite: a naive norm() of an exactly-zero
        # difference is 0/0 in backward, which poisons the whole step from the one point the term
        # exists to silence.
        probe = coords.clone().requires_grad_(True)
        grad = torch.autograd.grad(sealed(probe).sum(), probe)[0]
        assert torch.isfinite(grad).all(), patch.name
    # presence control: the fixture must actually exercise the leak, or the assertion above would
    # pass on a grid that never had the problem
    assert max(leaks) > 0.02, leaks

    for patch in geometry.inlets:
        points = sample_patch(patch, 200, rng)
        coords = torch.as_tensor(points, dtype=torch.float64)
        assert torch.allclose(sealed(coords), plain(coords), atol=1e-9), patch.name
