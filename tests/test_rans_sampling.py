"""Sampling: interior points inside the fluid, boundary points on the apertures, parameters on a mix."""

from functools import lru_cache

import numpy as np

from training.rans_train import (
    GEOMETRY_DIR,
    FluidMask,
    assert_patch_is_open,
    build_grids,
    fluid_seeds,
    fluid_voxels,
    frame_weight,
    load_geometry,
    refine_by_residual,
    sample_interior,
    sample_parameters,
    sample_patch,
    structured_batch,
)


@lru_cache(maxsize=1)
def _scene():
    geo = load_geometry(GEOMETRY_DIR)
    grids = build_grids(geo, dims=(96, 64, 32))
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geo))
    return geo, grids, fluid


def _inside(grid, fluid, points) -> np.ndarray:
    index = np.round((points - np.array(grid.origin)) / np.array(grid.spacing)).astype(
        int
    )
    index = np.clip(index, 0, np.array(grid.dims) - 1)
    return fluid[tuple(index.T)]


def test_interior_sample_lies_in_the_fluid_and_is_stratified():
    geo, grids, fluid = _scene()
    sample = sample_interior(4_000, grids.mask, fluid, geo, np.random.default_rng(0))
    assert sample.points.shape == (4_000, 3)
    assert _inside(grids.mask, fluid, sample.points).all()
    assert 0.35 < sample.mix["bulk"] < 0.55
    assert 0.20 < sample.mix["jet"] < 0.40
    assert 0.05 < sample.mix["door"] < 0.25
    assert 0.05 < sample.mix["edge"] < 0.20
    assert abs(sum(sample.mix.values()) - 1.0) < 1e-9


def test_jet_points_sit_on_the_room_side_of_the_windows():
    """The sign trap the plan records: a cone built with -inward_normal lands outside the room."""
    geo, grids, fluid = _scene()
    sample = sample_interior(3_000, grids.mask, fluid, geo, np.random.default_rng(1))
    jet = sample.points[sample.stratum == "jet"]
    window_plane = float(np.mean([patch.plane for patch in geo.inlets]))
    assert jet.size and jet[:, 1].max() <= window_plane + 1e-9
    assert jet[:, 1].mean() < window_plane - 1.0


def test_sample_patch_lies_on_the_aperture():
    geo, _, _ = _scene()
    for patch in list(geo.inlets) + list(geo.doors):
        points = sample_patch(patch, 500, np.random.default_rng(2))
        assert points.shape == (500, 3)
        assert np.allclose(points[:, patch.axis], patch.plane)
        low, high = patch.aperture_low, patch.aperture_high
        for axis in range(3):
            if axis == patch.axis:
                continue
            assert points[:, axis].min() >= low[axis] - 1e-12
            assert points[:, axis].max() <= high[axis] + 1e-12


def test_frame_weight_vanishes_on_the_perimeter():
    geo, _, _ = _scene()
    patch = geo.inlets[2]
    low, high = patch.aperture_low, patch.aperture_high
    centre = patch.centre.copy()
    edge = centre.copy()
    other = [axis for axis in range(3) if axis != patch.axis][0]
    edge[other] = low[other]  # exactly on the aperture perimeter
    weights = frame_weight(np.stack([centre, edge]), patch, delta_frame=0.05)
    assert weights.shape == (2, 1)
    assert float(weights[1, 0]) < 1e-9
    half = min(high[axis] - low[axis] for axis in range(3) if axis != patch.axis) / 2.0
    assert abs(float(weights[0, 0]) - np.tanh(half / 0.05)) < 1e-9


def test_every_patch_is_open_in_the_mask():
    """Two thresholds, never one: tanh(1.0) = 0.76, so a single min() check fails by construction.

    Only meaningful on a grid that resolves ``delta_wall`` -- the gate reads 0.897 / 0.918 / 0.951 at
    96x64x32 / 128x96x48 / 192x128x64, so the coarse grids measure their own interpolation. Here the
    production grid is asserted and the smoke grid is checked for coming back with numbers, not for
    passing.
    """
    geo, grids, _ = _scene()
    coarse = FluidMask(grids.mask, delta_wall=0.12)
    for patch in list(geo.inlets) + list(geo.doors):
        numbers = assert_patch_is_open(
            patch, coarse, delta_wall=0.12, spacing=max(grids.mask.spacing)
        )
        assert 0.80 < numbers["centre"] <= 1.0
        assert 0.60 < numbers["core"] <= 1.0

    production = build_grids(geo, dims=(192, 128, 64)).mask
    fine = FluidMask(production, delta_wall=0.12)
    for patch in list(geo.inlets) + list(geo.doors):
        numbers = assert_patch_is_open(
            patch, fine, delta_wall=0.12, spacing=max(production.spacing)
        )
        assert numbers["centre"] > 0.95
        assert numbers["core"] > 0.85


def test_sample_parameters_follows_the_mix_and_stays_in_the_box():
    sobol = np.random.default_rng(3)
    mu = sample_parameters(2_000, sobol)
    assert mu.shape == (2_000, 6)
    assert mu.min() >= 0.0 and mu.max() <= 1.0
    closed = np.all(mu == 0.0, axis=1)
    assert 0.05 < float(closed.mean()) < 0.15  # 10 % the all-closed anchor
    sparse = (np.count_nonzero(mu, axis=1) <= 3) & ~closed
    assert float(sparse.mean()) > 0.15  # the 20 % sparse stratum is in there


def test_structured_batch_groups_by_parameter_vector():
    mu = np.arange(12, dtype=np.float64).reshape(2, 6) / 12.0
    batch = structured_batch(mu, n_patches=8, per_patch=5)
    assert batch.shape == (2 * 8 * 5, 6)
    assert np.allclose(batch[:40], mu[0])
    assert np.allclose(batch[40:], mu[1])
    assert np.allclose(batch[9], mu[0])  # patch 1, point 4 -- a non-trivial offset


def test_rar_keeps_the_point_count_and_injects_hits():
    rng = np.random.default_rng(4)
    keep = rng.random((200, 3))
    pool = rng.random((500, 3))
    # a synthetic residual: everything with x > 0.9 is "hard"
    score = lambda points: (points[:, 0] > 0.9).astype(np.float64)  # noqa: E731
    refined = refine_by_residual(score, pool, keep, fraction=0.2, rng=rng)
    assert refined.shape == keep.shape  # spatial points only, (N, 3)
    chosen = refined[(refined[:, 0] > 0.9)]
    assert len(chosen) >= 30  # 20 % of 200 hits, at least
    assert not np.array_equal(refined, keep)


def test_the_slab_plane_is_one_grid_plane_inside_the_room():
    import numpy as np

    from training.rans_train import (
        RunConfig,
        build_grids,
        fluid_seeds,
        fluid_voxels,
        load_geometry,
        sample_slab_planes,
    )

    geometry = load_geometry(RunConfig().geometry_dir)
    grids = build_grids(geometry, dims=(96, 64, 32), pad=0.05, smooth_voxels=1.0)
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    from training.rans_train import SLAB_POSITIONS_Y

    positions = SLAB_POSITIONS_Y
    points, areas = sample_slab_planes(
        fluid, grids.domain, positions, 64, np.random.default_rng(0)
    )
    bounds = np.asarray(geometry.bounds, float).reshape(3, 2)
    # five planes: the fifth sits 0.35 m upstream of the doors, where the last 1.4 m of the room
    # would otherwise be enforced only by the unnormalised global flux term
    assert len(positions) == 5 and positions[-1] == 0.45
    assert points.shape == (5, 64, 3)
    assert len(np.unique(np.round(points[0, :, 1], 6))) == 1, "one plane shares one y"
    for axis in range(3):
        assert points[..., axis].min() >= bounds[axis, 0] - 1e-6
        assert points[..., axis].max() <= bounds[axis, 1] + 1e-6
    assert float(areas.max()) < 48.52, (
        "no x-z section of the room exceeds its bounding box"
    )
    assert float(areas.min()) > 0.70 * 48.52, (
        "the domain's sections are most of the room"
    )
    # The room narrows toward the door wall -- measured at 192x128x64: 47.0 m2 mid-room, 40.3 m2 at
    # y = 0.48 -- so the fifth plane sits in the throat where the flow converges. That is the tightest
    # place to state mass conservation, and each plane's area is measured separately for that reason.
    assert areas[-1] < areas[0], areas


def test_the_aperture_taper_factor_is_the_number_the_plan_measured():
    """c_k is what A7 divides by, so if it moves every A7 number moves with it.

    Measured over 2 000 points per aperture: 0.863 at delta_frame 0.05, 0.784 at 0.08, 0.687 at 0.12.
    The apertures are 0.571 m wide, so matching delta_wall (0.12) costs a fifth of the inlet drive
    while A7 still reads 1.00 -- it divides by a c_k recomputed from the field it measures. That is a
    decision, not a refactor, which is why the number is pinned here.
    """
    import numpy as np

    from training.rans_train import RunConfig, frame_weight, load_geometry, sample_patch

    geometry = load_geometry(RunConfig().geometry_dir)
    rng = np.random.default_rng(1)
    values = [
        float(frame_weight(sample_patch(p, 2000, rng), p, 0.05).mean())
        for p in geometry.inlets
    ]
    assert abs(float(np.mean(values)) - 0.863) < 0.01, np.mean(values)
    assert min(values) > 0.5, (
        "a 0.57 m wide aperture with a 0.12 m taper loses a fifth of its drive"
    )


def test_half_the_sparse_stratum_opens_exactly_one_window():
    """A6 measures the single-window response; a 2-to-3-window draw never shows it a basis vector."""
    import numpy as np

    from training.rans_train import sample_parameters

    # n = 40 splits into 28 Sobol, 8 sparse and 4 all-closed rows; half the sparse rows are single
    # window, so 4 of the 40 draws activate exactly one inlet (measured).
    drawn = sample_parameters(40, np.random.default_rng(0))
    active_counts = (drawn > 0).sum(axis=1)
    single = int((active_counts == 1).sum())
    assert single >= 3, (active_counts, single)
    assert single < len(drawn), "the multi-window case must still be represented"
    assert int((active_counts == 0).sum()) >= 1, (
        "the all-closed anchor survives the shuffle"
    )


def test_every_stage_samples_the_full_slab_resolution():
    """A slab mean over too few nodes is a Monte Carlo estimate with a Var/M floor.

    The slab pass is forward-only, so there is no reason to scale it: 256 points per (plane, mu) in
    every stage, which is 4 x 8 x 256 in the parametric one.
    """
    from training.rans_train import RunConfig, parse_args, stage_points

    config = RunConfig()
    for sample in stage_points(config):
        assert sample.n_per_slab == config.points_per_slab
    assert parse_args(["--smoke"]).points_per_slab == 64


def test_the_wall_band_used_by_A5_is_inside_the_room():
    """grids.mask covers the padded box with an unsigned |d|, so half its band is outside the building.

    A5's slope is fitted over interior nodes only; the padding is never trained on.
    """
    import numpy as np

    from training.rans_train import (
        RunConfig,
        build_grids,
        fluid_seeds,
        fluid_voxels,
        load_geometry,
        wall_band_indices,
    )

    geometry = load_geometry(RunConfig().geometry_dir)
    grids = build_grids(geometry, dims=(192, 128, 64), pad=0.05, smooth_voxels=1.0)
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    index = wall_band_indices(grids.mask, fluid, geometry)
    assert len(index) >= 25
    points = np.asarray(grids.mask.origin, float) + index * np.asarray(
        grids.mask.spacing, float
    )
    bounds = np.asarray(geometry.bounds, float).reshape(3, 2)
    for axis in range(3):
        assert points[:, axis].min() >= bounds[axis, 0] - 1e-6, axis
        assert points[:, axis].max() <= bounds[axis, 1] + 1e-6, axis
