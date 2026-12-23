"""The run wiring of v9: the basis cache round trip, its manifest record, the width default."""

from __future__ import annotations

import numpy as np
import pytest

from tests.scalars_support import smoke_room
from training.train_rans_temperature import (
    POTENTIAL_BASIS_VERSION,
    RunConfig,
    DistanceGrid,
    load_potential_basis,
    potential_basis_record,
    save_potential_basis,
)


def test_the_basis_cache_round_trips_and_refuses_a_foreign_lattice(tmp_path):
    _, grids, _ = smoke_room()
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(6, *grids.mask.dims, 3)).astype(np.float32)
    path = tmp_path / f"potential_basis_v{POTENTIAL_BASIS_VERSION}_96x64x32.npz"
    save_potential_basis(basis, grids.mask, path)
    loaded = load_potential_basis(path, grids.mask)
    assert np.array_equal(loaded, basis)
    other = DistanceGrid(
        values=grids.mask.values,
        origin=tuple(v + 0.01 for v in grids.mask.origin),
        spacing=grids.mask.spacing,
    )
    with pytest.raises(ValueError, match="lattice"):
        load_potential_basis(path, other)


def test_the_manifest_record_names_the_basis_and_its_sha():
    _, grids, _ = smoke_room()
    rng = np.random.default_rng(1)
    basis = rng.normal(size=(6, *grids.mask.dims, 3)).astype(np.float32)
    record = potential_basis_record(
        basis, grids.mask, faces_per_window=[1, 2, 3, 4, 5, 6]
    )
    assert record["version"] == POTENTIAL_BASIS_VERSION
    assert record["dims"] == list(grids.mask.dims)
    assert isinstance(record["sha256"], str)
    assert len(str(record["sha256"])) == 64
    assert record["faces_per_window"] == [1, 2, 3, 4, 5, 6]


def test_the_default_run_is_a_384_wide_v9():
    cfg = RunConfig()
    assert cfg.width == 384
    assert cfg.layers == 6
    assert cfg.grid_dims == (192, 128, 64)
