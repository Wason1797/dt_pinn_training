"""The v9 potential basis on FluidMask: layout, superposition, emptiness, checkpoint round trip."""

from __future__ import annotations

import numpy as np
import torch

from tests.scalars_support import smoke_room
from training.train_rans_temperature import (
    FluidMask,
    FourierMLP,
    RunConfig,
    load_checkpoint,
    reference_scales,
    save_checkpoint,
)


def _tiny_model() -> FourierMLP:
    """The checkpoint loader rebuilds a FourierMLP from model_shape: a Linear cannot round-trip."""
    torch.manual_seed(0)
    return FourierMLP(n_f=8, width=16, layers=2)


def _basis(dims, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(scale=0.1, size=(6, *dims, 3)).astype(np.float32)


def _node_coords(grid, fraction: float = 1.0) -> np.ndarray:
    origin = np.array(grid.origin)
    spacing = np.array(grid.spacing)
    axes = [origin[a] + np.arange(grid.dims[a]) * spacing[a] for a in range(3)]
    grids = np.meshgrid(*axes, indexing="ij")
    return np.stack([g.ravel() for g in grids], axis=1)[:: int(max(1, fraction))]


def test_sampling_the_basis_at_the_lattice_nodes_returns_the_stored_vectors():
    geometry, grids, _ = smoke_room()
    basis = _basis(grids.mask.dims)
    mask = FluidMask(
        grids.mask, 0.12, closed_windows=geometry.closed_windows, potential_basis=basis
    )
    coords = torch.as_tensor(_node_coords(grids.mask), dtype=torch.float32)
    mu = torch.zeros((len(coords), 6), dtype=torch.float32)
    mu[:, 2] = 0.7
    sampled = mask.potential_velocity(coords, mu)
    expected = (0.7 * basis[2]).reshape(-1, 3)
    assert np.allclose(sampled.numpy(), expected, atol=1e-5)


def test_the_superposition_is_linear_in_mu_and_zero_without_a_basis():
    geometry, grids, _ = smoke_room()
    basis = _basis(grids.mask.dims, seed=1)
    mask = FluidMask(grids.mask, 0.12, potential_basis=basis)
    coords = torch.as_tensor(_node_coords(grids.mask)[:200], dtype=torch.float32)
    mu = torch.zeros((len(coords), 6), dtype=torch.float32)
    mu[:, 0] = 0.2
    mu[:, 4] = 0.5
    sampled = mask.potential_velocity(coords, mu).numpy()
    expected = 0.2 * _interp(basis[0], grids.mask, coords) + 0.5 * _interp(
        basis[4], grids.mask, coords
    )
    assert np.allclose(sampled, expected, atol=1e-5)
    empty = FluidMask(grids.mask, 0.12)
    assert torch.count_nonzero(empty.potential_velocity(coords, mu)) == 0


def _interp(basis_one: np.ndarray, grid, coords: torch.Tensor) -> np.ndarray:
    """The node values of the sampled coordinates, i.e. the basis at the nearest lattice nodes."""
    points = coords.numpy().astype(np.float64)
    indices = np.rint(
        (points - np.asarray(grid.origin)) / np.asarray(grid.spacing)
    ).astype(int)
    return basis_one[indices[:, 0], indices[:, 1], indices[:, 2]]


def test_a_checkpoint_round_trips_the_basis_and_the_field_it_produces(tmp_path):
    geometry, grids, _ = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    basis = _basis(grids.mask.dims, seed=2)
    mask = FluidMask(
        grids.mask, 0.12, closed_windows=geometry.closed_windows, potential_basis=basis
    )
    model = _tiny_model()
    path = save_checkpoint(
        tmp_path / "v9.pth", model, mask, RunConfig(tag="fixture"), scales, 0, 0, []
    )
    _, loaded, _, payload = load_checkpoint(path, device="cpu")
    coords = torch.as_tensor(_node_coords(grids.mask)[:150], dtype=torch.float32)
    mu = torch.full((len(coords), 6), 0.3, dtype=torch.float32)
    reference = mask.potential_velocity(coords, mu).numpy()
    assert np.allclose(
        loaded.potential_velocity(coords, mu).numpy(), reference, atol=1e-6
    )
    assert payload["mask"]["potential_basis"].shape == basis.shape


def test_a_mask_without_a_basis_checkpoints_without_one(tmp_path):
    geometry, grids, _ = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    mask = FluidMask(grids.mask, 0.12)
    path = save_checkpoint(
        tmp_path / "plain.pth",
        _tiny_model(),
        mask,
        RunConfig(tag="f"),
        scales,
        0,
        0,
        [],
    )
    _, loaded, _, payload = load_checkpoint(path, device="cpu")
    assert payload["mask"]["potential_basis"].numel() == 0
    coords = torch.zeros((3, 3), dtype=torch.float32)
    assert (
        torch.count_nonzero(loaded.potential_velocity(coords, torch.ones((3, 6)))) == 0
    )
