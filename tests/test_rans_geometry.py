"""Geometry ingestion: eight windows, six inlets, two doors, and nothing assumed about the export."""

from functools import lru_cache

import numpy as np
import pyvista as pv
import pytest

from training.rans_train import (
    GEOMETRY_DIR,
    DistanceGrid,
    Grids,
    build_distance_grid,
    build_grids,
    fluid_seeds,
    fluid_voxels,
    load_geometry,
    load_grids,
    plan_slice,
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
    order = [
        p.name
        for p in sorted(
            geo.closed_windows + geo.inlets, key=lambda patch: patch.centre[0]
        )
    ]
    assert order == ["window_%d" % index for index in range(8)]
    centres = sorted(p.centre[0] for p in geo.closed_windows + geo.inlets)
    assert centres[0] < min(p.centre[0] for p in geo.inlets) < centres[-1]


def test_patch_geometry_matches_the_measured_export():
    geo = _geometry()
    for patch in geo.inlets:
        assert patch.axis == 1 and patch.side == 1.0  # +y wall
        assert abs(patch.area - 1.7587) < 5e-3  # the APERTURE
        assert patch.kind == "inlet"
        assert abs(patch.plane - 8.836) < 1e-3  # the glass, NOT 9.155
        assert np.allclose(patch.outward_normal, [0.0, 1.0, 0.0])
        assert np.allclose(patch.inward_normal, [0.0, -1.0, 0.0])
    for patch in geo.doors:
        assert patch.axis == 1 and patch.side == -1.0  # -y wall
        assert abs(patch.area - 2.1088) < 5e-3
        assert patch.kind == "outlet"
        assert abs(patch.plane - 0.095) < 1e-3  # the inner threshold, NOT -0.003
        assert np.allclose(patch.outward_normal, [0.0, -1.0, 0.0])
        assert np.allclose(patch.inward_normal, [0.0, 1.0, 0.0])


def test_cut_removes_every_opening_and_leaves_the_room():
    geo = _geometry()
    cut = geo.mask_surface
    area_before = float(
        np.asarray(geo.room.compute_cell_sizes(area=True)["Area"]).sum()
    )
    area_after = float(np.asarray(cut.compute_cell_sizes(area=True)["Area"]).sum())
    # measured 926.18: the eight openings take 30.44 m2 out, and the two closed end panels put
    # 2 x 1.7587 = 3.52 m2 back as flat caps, because they are sealed panes
    assert 924.0 < area_after < 929.0, area_after
    assert abs((area_before - area_after) - 26.92) < 0.3, area_before - area_after
    assert cut.n_cells > geo.room.n_cells  # clipping subdivides

    survivors = np.asarray(cut.cell_centers().points)
    for patch in geo.inlets + geo.doors:
        box = patch.box()
        inside = np.ones(len(survivors), dtype=bool)
        for axis in range(3):
            inside &= (survivors[:, axis] > box[2 * axis]) & (
                survivors[:, axis] < box[2 * axis + 1]
            )
        assert not inside.any(), patch.name


def test_the_closed_end_panels_are_sealed_and_the_inlets_are_not():
    """A closed pane must be a wall in the mask; an inlet must be a hole. Measured 0.000 vs 0.09 m."""
    from training.rans_train import FluidMask, to_features

    geo = _geometry()
    grids = build_grids(geo, dims=(96, 64, 32))
    scales = reference_scales(geo, 5.0, 1.51e-5, WINDOW_EDGES)
    mask = FluidMask(grids.mask, delta_wall=0.12)

    def distance_at(patch):
        features = to_features(
            patch.centre[None, :], np.zeros((1, 1)), np.full((1, 6), 0.5), scales
        )
        metres = features[:, :3] * scales.l_ref + np.asarray(scales.centre)
        return float(mask.wall_distance(metres))

    for patch in geo.closed_windows:
        assert distance_at(patch) < 1e-6, (patch.name, distance_at(patch))
    for patch in geo.inlets:
        assert distance_at(patch) > 0.05, (patch.name, distance_at(patch))


def test_distance_grid_matches_the_analytic_distance():
    """A 10 x 10 x 4 m box: the distance to the nearest of the six faces, at every node.

    Comparing the whole field, not two profiles. A profile at mid-height is limited by the *ceiling*
    (1.913 m at z = 2.087), not by the far wall, so `min(x, 10-x)` is the wrong expectation there and
    a profile test that assumes it fails on a correct grid.
    """
    box = pv.Box(bounds=(0.0, 10.0, 0.0, 10.0, 0.0, 4.0)).triangulate()
    grid = build_distance_grid(box, dims=(48, 48, 24), pad=0.0, smooth_voxels=0.0)
    axes = [
        grid.origin[a] + np.arange(grid.dims[a]) * grid.spacing[a] for a in range(3)
    ]
    x, y, z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    analytic = np.minimum.reduce([x, 10.0 - x, y, 10.0 - y, z, 4.0 - z])
    assert np.abs(grid.values - analytic).max() < 1e-6


def test_fluid_volume_is_the_room_and_nothing_else():
    """The fill is the room, and the room is inside its own bounding box.

    Measured with the shipped grid build: the fill reached x = -0.627 m against a room whose west wall
    is at 0.058 m, i.e. 0.685 m outside the building, for 494.5 m3 of fluid against a 444.8 m3 bbox.
    The thresholds below are deliberately geometric -- an extent and a volume -- because a fraction of
    the grid can be calibrated to a leak, and this one was: the old band 0.78-0.84 encoded 0.811.
    """
    geo = _geometry()
    grids = build_grids(geo, dims=(96, 64, 32))
    inside = fluid_voxels(grids.domain, seeds=fluid_seeds(geo))
    bounds = np.asarray(geo.bounds, dtype=float).reshape(3, 2)
    spacing = np.asarray(grids.domain.spacing, dtype=float)
    coords = (
        np.asarray(grids.domain.origin, dtype=float) + np.argwhere(inside) * spacing
    )

    for axis in range(3):
        assert coords[:, axis].min() >= bounds[axis, 0] - 1e-6, (
            axis,
            coords[:, axis].min(),
        )
        assert coords[:, axis].max() <= bounds[axis, 1] + 1e-6, (
            axis,
            coords[:, axis].max(),
        )

    room_volume = float(np.prod(bounds[:, 1] - bounds[:, 0]))
    fluid_volume = float(inside.sum()) * float(spacing.prod())
    assert fluid_volume < room_volume, (fluid_volume, room_volume)
    assert fluid_volume > 0.75 * room_volume, (
        fluid_volume,
        room_volume,
    )  # the room is not vapour
    # the fill never reaches the bounding box (the pad is 5 % on every side)
    assert not (
        inside[0].any()
        or inside[-1].any()
        or inside[:, 0].any()
        or inside[:, -1].any()
        or inside[:, :, 0].any()
        or inside[:, :, -1].any()
    )
    # a point 2 m above the ceiling is not in the fluid
    above = np.array([7.7, 4.5, 5.0])
    index = np.round(
        (above - np.array(grids.domain.origin)) / np.array(grids.domain.spacing)
    ).astype(int)
    index = np.clip(index, 0, np.array(grids.domain.dims) - 1)
    assert not inside[tuple(index)]


def test_the_fill_never_joins_the_air_outside_the_room():
    """The property that makes the domain trustworthy, at both the smoke and the production grid.

    Seeded *outside* the envelope -- 0.45 m beyond either long wall -- the fill must raise: there is
    no free region there that is not the outside air, and the outside air reaches the bounding box.
    That is a resolution-independent statement, unlike probing the thin layer above the ceiling (at
    96x64x32 it is thinner than a voxel; at 192x128x64 the seed sits one node from the room).
    """
    geo = _geometry()
    bounds = np.asarray(geo.bounds, dtype=float).reshape(3, 2)
    room_volume = float(np.prod(bounds[:, 1] - bounds[:, 0]))
    for dims in ((96, 64, 32), (192, 128, 64)):
        grid = build_grids(geo, dims=dims).domain
        room = fluid_voxels(grid, seeds=fluid_seeds(geo))
        spacing = np.asarray(grid.spacing, dtype=float)
        coords = np.asarray(grid.origin, dtype=float) + np.argwhere(room) * spacing
        for axis in range(3):
            assert coords[:, axis].min() >= bounds[axis, 0] - 1e-6, (dims, axis)
            assert coords[:, axis].max() <= bounds[axis, 1] + 1e-6, (dims, axis)
        # the eroded rind is real, so the domain is a little smaller than the room and never larger
        volume = float(room.sum()) * float(spacing.prod())
        assert 0.75 * room_volume < volume < room_volume, (dims, volume, room_volume)
        assert not (
            room[0].any()
            or room[-1].any()
            or room[:, 0].any()
            or room[:, -1].any()
            or room[:, :, 0].any()
            or room[:, :, -1].any()
        ), dims
        outside = [[7.7, 9.6, 1.5], [7.7, -0.6, 1.5]]
        for seed in outside:
            with pytest.raises(RuntimeError):
                fluid_voxels(grid, seeds=[seed])


def test_fluid_volume_reaches_every_inlet():
    """Every opening has fluid within one voxel of its seed, and the seeds do not change the region.

    ``fluid_seeds`` steps each opening 0.3 m along ``inward_normal``, so the seed lands in fluid by
    construction -- which is what lets the search stay at one voxel and reject a point outside.
    """
    geo = _geometry()
    grid = build_grids(geo, dims=(96, 64, 32)).domain
    seeds = fluid_seeds(geo)
    assert len(seeds) == 1 + len(geo.inlets) + len(geo.doors)
    inside = fluid_voxels(grid, seeds=seeds)
    assert np.array_equal(inside, fluid_voxels(grid, seeds=seeds[:1]))
    for seed in seeds[1:]:
        index = np.round(
            (seed - np.array(grid.origin)) / np.array(grid.spacing)
        ).astype(int)
        index = np.clip(index, 0, np.array(grid.dims) - 1)
        assert inside[tuple(index)]


def test_distance_grid_round_trips(tmp_path):
    grid = DistanceGrid(
        np.arange(24, dtype=np.float32).reshape(2, 3, 4),
        (0.0, 0.0, 0.0),
        (0.1, 0.2, 0.3),
    )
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
    assert abs(s.tau(0, 7.5) - 0.5) < 1e-9  # halfway through the first window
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
    interior = np.stack(
        [
            np.linspace(geo.bounds[0], geo.bounds[1], 500),
            np.full(500, 4.5),
            np.full(500, 1.5),
        ],
        axis=1,
    )
    grid = build_distance_grid(geo.mask_surface, dims=(96, 64, 32))
    out = tmp_path / "setup.png"
    plot_training_setup(geo, scales, interior, grid, out, step=0)
    assert out.exists() and out.stat().st_size > 60_000


def test_startup_artifacts_exist_before_the_first_step(tmp_path):
    """A run's directory explains itself: config, geometry manifest, and the conditions picture."""
    import json
    from pathlib import Path

    from training.rans_train import parse_args, write_startup_artifacts

    geo = _geometry()
    scales = reference_scales(geo, u_max=5.0, nu=1.51e-5, window_edges=WINDOW_EDGES)
    grids = build_grids(geo, dims=(96, 64, 32))
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geo))
    interior = plan_slice(geo, grids.mask, fluid, step=0.3)
    paths = write_startup_artifacts(
        parse_args([]), geo, scales, grids, interior, tmp_path / "run"
    )
    assert all(Path(path).exists() for path in paths.values())
    config = json.loads(Path(paths["run_config"]).read_text())
    assert config["progress_every"] == 5_000
    assert config["window_edges"] == [0.0, 15.0, 75.0, 300.0]
    assert config["data_free"] is True
    manifest = json.loads(Path(paths["geometry_manifest"]).read_text())
    assert len(manifest["inlets"]) == 6 and len(manifest["doors"]) == 2


def test_progress_plot_carries_a_prediction_on_one_colour_scale(tmp_path):
    """The progress plot is the startup plot plus the field: same panels, same 0..1.2*u_max scale."""
    from training.rans_train import plan_slice, plot_training_setup

    geo = _geometry()
    scales = reference_scales(geo, u_max=5.0, nu=1.51e-5, window_edges=WINDOW_EDGES)
    grids = build_grids(geo, dims=(96, 64, 32))
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geo))
    coords = plan_slice(geo, grids.mask, fluid)
    assert coords.shape[1] == 3 and len(coords) > 500
    assert np.allclose(coords[:, 2], 0.5 * (geo.bounds[4] + geo.bounds[5]))
    # a synthetic field: 5 m/s towards -y, tapering to zero at the walls
    uvw = np.zeros_like(coords)
    uvw[:, 1] = -5.0 * np.clip(coords[:, 1] / geo.bounds[3], 0.0, 1.0)
    out = tmp_path / "progress.png"
    plot_training_setup(
        geo,
        scales,
        coords,
        grids.mask,
        out,
        coords=coords,
        uvw=uvw,
        step=5000,
        note="loss 1.0e-03",
    )
    assert out.exists() and out.stat().st_size > 100_000


def test_plan_slice_lies_inside_the_room():
    from training.rans_train import plan_slice

    geo = _geometry()
    grids = build_grids(geo, dims=(96, 64, 32))
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geo))
    coords = plan_slice(geo, grids.mask, fluid, step=0.4)
    assert coords.shape[1] == 3
    assert coords[:, 0].min() > geo.bounds[0] and coords[:, 0].max() < geo.bounds[1]
    assert coords[:, 1].min() > geo.bounds[2] and coords[:, 1].max() < geo.bounds[3]
    # Nothing in the slice sits *in* a wall: a wall node has mask exactly 0. Fluid inside the no-slip
    # layer legitimately has mask below 0.5 (ell = tanh(0.05/0.12) = 0.39 at 5 cm from a wall), so the
    # old "> 0.5 everywhere" assertion was really a statement about the rind the fill used to remove,
    # not about walls -- it failed the moment the domain reached closer to the envelope, as it should.
    from training.rans_train import FluidMask
    import torch

    mask = FluidMask(grids.mask, delta_wall=0.12)
    values = mask(torch.as_tensor(coords, dtype=torch.float64)).detach().numpy()
    assert float(values.min()) > 0.0
    assert float((values > 0.5).mean()) > 0.5, (
        "most of the slice is well away from the walls"
    )
