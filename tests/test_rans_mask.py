"""The hard wall mask: a distance field sampled smoothly enough to differentiate through."""

import math

import numpy as np
import pyvista as pv
import torch

from training.rans_train import FluidMask, build_distance_grid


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
