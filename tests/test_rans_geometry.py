"""Geometry ingestion: eight windows, six inlets, two doors, and nothing assumed about the export."""

from functools import lru_cache

import numpy as np
import pyvista as pv

from training.rans_train import (
    GEOMETRY_DIR,
    DistanceGrid,
    Grids,
    build_distance_grid,
    build_grids,
    load_geometry,
    load_grids,
    reference_scales,
    save_grids,
    write_manifest,
)

WINDOW_EDGES = (0.0, 15.0, 75.0, 300.0)


@lru_cache(maxsize=1)
def _geometry():
    """The real export, parsed once: eight box clips and four STLs are not free."""
    return load_geometry(GEOMETRY_DIR)


def test_partition_is_two_closed_and_six_open():
    geo = _geometry()
    assert [p.name for p in geo.closed_windows] == ["window_0", "window_7"]
    assert [p.name for p in geo.inlets] == [f"window_{k}" for k in range(1, 7)]
    assert len(geo.doors) == 2
    # the names follow west -> east: window_0 is the westernmost body, window_7 the easternmost
    order = [p.name for p in sorted(geo.closed_windows + geo.inlets,
                                    key=lambda patch: patch.centre[0])]
    assert order == ["window_%d" % index for index in range(8)]
    centres = sorted(p.centre[0] for p in geo.closed_windows + geo.inlets)
    assert centres[0] < min(p.centre[0] for p in geo.inlets) < centres[-1]


def test_patch_geometry_matches_the_measured_export():
    geo = _geometry()
    for patch in geo.inlets:
        assert patch.axis == 1 and patch.side == 1.0            # +y wall
        assert abs(patch.area - 1.7587) < 5e-3                  # the APERTURE
        assert patch.kind == "inlet"
        assert abs(patch.plane - 8.836) < 1e-3                  # the glass, NOT 9.155
        assert np.allclose(patch.outward_normal, [0.0, 1.0, 0.0])
        assert np.allclose(patch.inward_normal, [0.0, -1.0, 0.0])
    for patch in geo.doors:
        assert patch.axis == 1 and patch.side == -1.0           # -y wall
        assert abs(patch.area - 2.1088) < 5e-3
        assert patch.kind == "outlet"
        assert abs(patch.plane - 0.095) < 1e-3                  # the inner threshold, NOT -0.003
        assert np.allclose(patch.outward_normal, [0.0, -1.0, 0.0])
        assert np.allclose(patch.inward_normal, [0.0, 1.0, 0.0])


def test_cut_removes_every_opening_and_leaves_the_room():
    geo = _geometry()
    cut = geo.mask_surface
    area_before = float(np.asarray(geo.room.compute_cell_sizes(area=True)["Area"]).sum())
    area_after = float(np.asarray(cut.compute_cell_sizes(area=True)["Area"]).sum())
    assert 900.0 < area_after < 935.0, area_after          # measured 922.66
    assert abs((area_before - area_after) - 30.4) < 1.0    # measured 30.44 m2 removed
    assert cut.n_cells > geo.room.n_cells                  # clipping subdivides

    survivors = np.asarray(cut.cell_centers().points)
    for patch in geo.inlets + geo.doors:
        box = patch.box()
        inside = np.ones(len(survivors), dtype=bool)
        for axis in range(3):
            inside &= (survivors[:, axis] > box[2 * axis]) & (survivors[:, axis] < box[2 * axis + 1])
        assert not inside.any(), patch.name


def test_distance_grid_matches_the_analytic_distance():
    """A 10 x 10 x 4 m box: the distance to the nearest of the six faces, at every node.

    Comparing the whole field, not two profiles. A profile at mid-height is limited by the *ceiling*
    (1.913 m at z = 2.087), not by the far wall, so `min(x, 10-x)` is the wrong expectation there and
    a profile test that assumes it fails on a correct grid.
    """
    box = pv.Box(bounds=(0.0, 10.0, 0.0, 10.0, 0.0, 4.0)).triangulate()
    grid = build_distance_grid(box, dims=(48, 48, 24), pad=0.0, smooth_voxels=0.0)
    axes = [grid.origin[a] + np.arange(grid.dims[a]) * grid.spacing[a] for a in range(3)]
    x, y, z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    analytic = np.minimum.reduce([x, 10.0 - x, y, 10.0 - y, z, 4.0 - z])
    assert np.abs(grid.values - analytic).max() < 1e-6


def test_distance_grid_round_trips(tmp_path):
    grid = DistanceGrid(np.arange(24, dtype=np.float32).reshape(2, 3, 4), (0.0, 0.0, 0.0),
                        (0.1, 0.2, 0.3))
    save_grids(Grids(domain=grid, mask=grid), tmp_path / "d.npz")
    back = load_grids(tmp_path / "d.npz")
    assert np.allclose(back.domain.values, grid.values)
    assert back.domain.spacing == grid.spacing
    assert back.mask.origin == grid.origin


def test_reference_scales_are_the_measured_numbers():
    geo = _geometry()
    s = reference_scales(geo, u_max=5.0, nu=1.51e-5, window_edges=WINDOW_EDGES)
    assert abs(s.l_ref - 7.7355) < 1e-3
    assert abs(s.u_ref - 12.510) < 2e-2
    assert abs(s.re_0 / 6.4085e6 - 1.0) < 2e-3
    assert s.window_edges == WINDOW_EDGES
    assert np.allclose(s.d_tau, (24.257, 97.028, 363.855), atol=5e-2)
    assert abs(s.tau(0, 7.5) - 0.5) < 1e-9          # halfway through the first window
    assert abs(s.tau(2, 300.0) - 1.0) < 1e-9


def test_manifest_records_every_patch(tmp_path):
    import json

    geo = _geometry()
    scales = reference_scales(geo, 5.0, 1.51e-5, WINDOW_EDGES)
    path = tmp_path / "manifest.json"
    write_manifest(geo, scales, path)
    data = json.loads(path.read_text())
    assert [p["name"] for p in data["inlets"]] == ["window_%d" % k for k in range(1, 7)]
    assert [p["kind"] for p in data["closed_windows"]] == ["closed_wall", "closed_wall"]
    assert [p["kind"] for p in data["doors"]] == ["outlet", "outlet"]
    assert abs(data["scales"]["l_ref"] - 7.7355) < 1e-3


def test_setup_plot_is_written(tmp_path):
    from training.rans_train import plot_training_setup

    geo = _geometry()
    scales = reference_scales(geo, u_max=5.0, nu=1.51e-5, window_edges=WINDOW_EDGES)
    interior = np.stack([np.linspace(geo.bounds[0], geo.bounds[1], 500),
                         np.full(500, 4.5), np.full(500, 1.5)], axis=1)
    grid = build_distance_grid(geo.mask_surface, dims=(96, 64, 32))
    out = tmp_path / "setup.png"
    plot_training_setup(geo, scales, interior, grid, out)
    assert out.exists() and out.stat().st_size > 60_000
