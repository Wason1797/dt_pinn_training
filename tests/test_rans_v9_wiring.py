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


def test_the_default_run_is_a_320_wide_v10():
    cfg = RunConfig()
    assert (cfg.width, cfg.layers, cfg.n_f) == (320, 5, 128)
    assert cfg.fourier_scales == (1.0, 4.0)
    assert cfg.interior_chunks == 1
    assert cfg.grid_dims == (192, 128, 64)


def test_load_checkpoint_falls_back_when_the_saved_geometry_dir_is_gone(tmp_path):
    from pathlib import Path

    from tests.scalars_support import smoke_room
    from training.train_rans_temperature import (
        GEOMETRY_DIR,
        FluidMask,
        FourierMLP,
        load_checkpoint,
        reference_scales,
        save_checkpoint,
    )

    geometry, grids, _ = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    mask = FluidMask(grids.mask, 0.12)
    cfg = RunConfig(
        tag="fixture", geometry_dir=Path("/nonexistent/other_machine/geometries")
    )
    path = save_checkpoint(
        tmp_path / "g.pth",
        FourierMLP(n_f=8, width=16, layers=2),
        mask,
        cfg,
        scales,
        0,
        0,
        [],
    )
    _, _, loaded, _ = load_checkpoint(path, device="cpu")
    assert loaded.geometry_dir == GEOMETRY_DIR
    # and an existing saved directory is kept as written
    local = tmp_path / "geometries"
    local.mkdir()
    cfg_local = RunConfig(tag="fixture", geometry_dir=local)
    path_local = save_checkpoint(
        tmp_path / "local.pth",
        FourierMLP(n_f=8, width=16, layers=2),
        mask,
        cfg_local,
        scales,
        0,
        0,
        [],
    )
    _, _, loaded_local, _ = load_checkpoint(path_local, device="cpu")
    assert loaded_local.geometry_dir == local
