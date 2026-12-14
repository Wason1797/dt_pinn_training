"""Sampling: interior points inside the fluid, boundary points on the apertures, parameters on a mix."""

from functools import lru_cache

import numpy as np

from training.rans_train import (
    GEOMETRY_DIR,
    INTERIOR_MIX,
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
    # 31.7/34.1/24.4/9.8 % against measured volume shares of 45.3/19.9/0.5/49.1 % -- the jet cone now
    # reaches the far wall, so it covers 45 % of the fluid and its point share cannot stay at 30 %
    assert 0.25 < sample.mix["bulk"] < 0.35
    assert 0.30 < sample.mix["jet"] < 0.40
    assert 0.20 < sample.mix["door"] < 0.30
    assert 0.05 < sample.mix["edge"] < 0.15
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
    from training.rans_train import DOOR_PLANE_Y, SLAB_POSITIONS_Y, THROAT_DEPTH

    positions = SLAB_POSITIONS_Y
    points, areas = sample_slab_planes(
        fluid, grids.domain, positions, 64, np.random.default_rng(0)
    )
    bounds = np.asarray(geometry.bounds, float).reshape(3, 2)
    # six planes: four across the room, one 0.35 m upstream of the doors, and a sixth inside the
    # doorway contraction at DOOR_PLANE_Y + THROAT_DEPTH -- the region where 20 % of the inflow was
    # measured to disappear, downstream of the fifth plane
    assert len(positions) == 6 and positions[4] == 0.45
    assert positions[-1] == DOOR_PLANE_Y + THROAT_DEPTH
    # the door plane is read from the geometry, not carried as a number that a re-export could move;
    # the constant keeps four decimals, so 1e-4 m is the precision it was recorded at
    assert abs(DOOR_PLANE_Y - max(float(p.centre[1]) for p in geometry.doors)) < 1e-4
    assert points.shape == (6, 64, 3)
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
    # y = 0.48 -- so the last two planes sit in the throat where the flow converges. That is the
    # tightest place to state mass conservation, and each plane's area is measured separately.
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


def test_the_jet_stratum_reaches_the_door_wall():
    """A 5 m cone stopped at y = 3.84 m and left the throat -- where 30 % of the mass vanishes -- bare.

    The reach is measured from the inlet plane to the fluid's far wall, so a jet-only draw has to span
    most of the room's own height. Measuring it from the fluid's span instead (`max_y - min_y`)
    overshoots the far wall by the gap between the window plane and the bounding box.
    """
    geo, grids, fluid = _scene()
    sample = sample_interior(
        3_000,
        grids.mask,
        fluid,
        geo,
        np.random.default_rng(7),
        mix=(0.0, 1.0, 0.0, 0.0),
    )
    assert set(np.unique(sample.stratum)) == {"jet"}
    ys = np.asarray(grids.domain.origin, float)[1] + np.arange(fluid.shape[1]) * float(
        grids.domain.spacing[1]
    )
    occupied = fluid.any(axis=(0, 2))
    extent = float(ys[occupied].max() - ys[occupied].min())
    span = float(sample.points[:, 1].max() - sample.points[:, 1].min())
    assert span > 0.80 * extent, (span, extent)


@lru_cache(maxsize=1)
def _production_scene():
    geo = load_geometry(GEOMETRY_DIR)
    grids = build_grids(geo, dims=(192, 128, 64))
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geo))
    return geo, grids, fluid


def _stratum_volumes(geo, grids, fluid) -> dict:
    """Each stratum's share of the fluid voxels, from the geometry -- not from the sampler.

    Independent of `sample_interior` on purpose: the point of the ratio is to catch a stratum whose
    reach or band was silently redefined, and a check that asks the sampler what it covers cannot.
    """
    import numpy as np

    from training.rans_train import DOOR_RADIUS, EDGE_BAND, EDGE_DEPTH, JET_HALF_ANGLE

    grid = grids.domain
    origin = np.asarray(grid.origin, float)
    spacing = np.asarray(grid.spacing, float)
    centres = origin + np.argwhere(fluid) * spacing
    ys = origin[1] + np.arange(fluid.shape[1]) * float(spacing[1])
    occupied = fluid.any(axis=(0, 2))
    inlet_y = max(float(patch.centre[1]) for patch in geo.inlets)
    reach = max(inlet_y - float(ys[occupied].min()), 1.0)

    jet = np.zeros(len(centres), bool)
    for patch in geo.inlets:
        relative = centres - patch.centre
        depth = relative @ patch.inward_normal
        radial = np.linalg.norm(relative - depth[:, None] * patch.inward_normal, axis=1)
        jet |= (
            (depth >= 0.0)
            & (depth <= reach)
            & (radial <= depth * np.tan(JET_HALF_ANGLE))
        )

    door = np.zeros(len(centres), bool)
    for patch in geo.doors:
        centre = patch.centre + 0.3 * patch.inward_normal
        door |= np.linalg.norm(centres - centre, axis=1) <= DOOR_RADIUS

    edge = np.zeros(len(centres), bool)
    for patch in geo.inlets + geo.doors:
        off_plane = np.abs(centres[:, patch.axis] - patch.plane)
        low, high = patch.aperture_low, patch.aperture_high
        inside = np.ones(len(centres), bool)
        margin = np.full(len(centres), np.inf)
        for axis in range(3):
            if axis == patch.axis:
                continue
            inside &= (centres[:, axis] >= low[axis]) & (centres[:, axis] <= high[axis])
            margin = np.minimum(
                margin,
                np.minimum(centres[:, axis] - low[axis], high[axis] - centres[:, axis]),
            )
        in_band = (off_plane >= EDGE_DEPTH[0]) & (off_plane <= EDGE_DEPTH[1])
        edge |= inside & in_band & (margin <= EDGE_BAND)

    total = float(len(centres))
    return {
        "jet": float(jet.sum()) / total,
        "door": float(door.sum()) / total,
        "edge": float(edge.sum()) / total,
        # the bulk absorbs what the other two cover: the strata overlap, so 1 - jet is not it
        "bulk": float((~(jet | door)).sum()) / total,
    }


def test_every_stratum_gets_a_share_of_the_points_near_its_share_of_the_volume():
    """A reach or a band redefines what a stratum *is*, and the mix then silently under-samples it.

    Measured on this export at 192x128x64 (1 067 194 fluid voxels): jet 45.3 %, door ball 19.9 %,
    edge band 0.5 %, bulk 49.1 % of the fluid. Against the 31.7/34.1/24.4/9.8 mix (3 250/3 500/2 500/
    1 000 of 10 250) that is 0.65x / 0.75x / 1.23x / 20x -- the door ball takes parity plus because the
    measured defect is inside it, the bulk pays because it is quiescent, and the edge band is
    deliberately over-sampled.
    """
    geo, grids, fluid = _production_scene()
    shares = _stratum_volumes(geo, grids, fluid)
    mix = dict(zip(("bulk", "jet", "door", "edge"), INTERIOR_MIX))
    ratio = {name: mix[name] / shares[name] for name in mix}
    for name, measured in (("jet", 0.75), ("door", 1.23), ("bulk", 0.65)):
        assert abs(ratio[name] - measured) < 0.20 * measured, (
            name,
            ratio[name],
            shares,
        )
    assert ratio["edge"] > 5.0, ("the band is a sliver of the volume", ratio["edge"])


def test_the_time_warp_puts_the_median_where_the_turnover_says():
    """Window 1 is 0.8 turnovers and stays uniform; window 3 is 12 and warps to p = 3."""
    import numpy as np

    from training.rans_train import TAU_WARP, tau_power, warped_tau

    for window, median in ((1, 0.5), (2, 0.25), (3, 0.125)):
        power = tau_power(window)
        assert power == TAU_WARP[window - 1]
        draws = warped_tau(np.random.default_rng(window), 40_000, power)
        assert draws.shape == (40_000, 1)
        assert draws.min() >= 0.0 and draws.max() <= 1.0
        assert abs(float(np.median(draws)) - median) < 0.02, (window, np.median(draws))
    for bad in (0, 4, -1):
        try:
            tau_power(bad)
        except ValueError:
            continue
        raise AssertionError("tau_power accepted window %r" % (bad,))


def test_the_jet_draw_does_not_recompute_the_inlet_basis_per_point(monkeypatch):
    """_in_plane_basis ran once per sampled POINT: 1 232 calls for a 400-point jet draw over 6 inlets."""
    import training.rans_train as train

    geo, grids, fluid = _scene()
    calls: list[int] = []
    original = train._in_plane_basis

    def counting(normal):
        calls.append(1)
        return original(normal)

    monkeypatch.setattr(train, "_in_plane_basis", counting)
    sample_interior(
        400, grids.mask, fluid, geo, np.random.default_rng(0), mix=(0.0, 1.0, 0.0, 0.0)
    )
    assert len(calls) <= 2 * len(geo.inlets), len(calls)


def test_the_jet_and_door_draws_are_unchanged_by_the_per_inlet_tables():
    """A speedup that moves a point is not a speedup: same rng, same coordinates, bit for bit."""
    geo, grids, fluid = _scene()
    jet = sample_interior(
        200, grids.mask, fluid, geo, np.random.default_rng(3), mix=(0.0, 1.0, 0.0, 0.0)
    )
    door = sample_interior(
        200, grids.mask, fluid, geo, np.random.default_rng(3), mix=(0.0, 0.0, 1.0, 0.0)
    )
    assert np.allclose(
        jet.points[:2],
        [
            [10.306241166468, 6.982307093157, 1.349618450471],
            [4.80983493098, 0.440867746264, 1.569355946499],
        ],
        atol=1e-9,
    )
    assert np.allclose(
        door.points[:2],
        [
            [1.984017556571, 0.391800423269, 1.150876925148],
            [12.759932673948, 2.88248720814, 1.847780334035],
        ],
        atol=1e-9,
    )
