"""Wiring checks for the thermal trainer: sampling, features, losses, stages, batches, exports."""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pytest
import pyvista as pv
import torch

from training.train_rans_temperature import (
    FEATURE_DIM,
    GEOMETRY_DIR,
    LOSS_KEYS,
    PROGRESS_SCENARIOS,
    SNAPSHOT_PARAMS,
    FluidMask,
    FourierMLP,
    LossBalancer,
    RunConfig,
    SampleConfig,
    Stage,
    a10_monotone,
    audit_field,
    build_grids,
    evaluate,
    export_snapshot,
    fluid_seeds,
    fluid_voxels,
    load_geometry,
    make_batch,
    parse_args,
    plan_stages,
    plot_progress_scenarios,
    plot_training_setup,
    reference_scales,
    sample_interior,
    sample_parameters,
    scalar_losses,
    stage_points,
    thermal_response,
    to_features,
    wall_surface_pool,
    warm_start_from,
    write_manifest,
)


@lru_cache(maxsize=1)
def _scene():
    geometry = load_geometry(GEOMETRY_DIR)
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    grids = build_grids(geometry, dims=(96, 64, 32))
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    return geometry, scales, grids, fluid


def test_sample_parameters_returns_eight_columns_with_thermal_ranges_and_isothermal_anchor():
    rng = np.random.default_rng(3)
    params = sample_parameters(2_000, rng)
    assert params.shape == (2_000, 8)
    assert params.min() >= 0.0 and params.max() <= 1.0
    closed = np.all(params[:, :6] == 0.0, axis=1)
    assert 0.05 < float(closed.mean()) < 0.15
    assert np.allclose(params[closed, 6], params[closed, 7])
    sparse = (np.count_nonzero(params[:, :6], axis=1) <= 3) & ~closed
    assert float(sparse.mean()) > 0.15


def test_sparse_rows_include_low_speeds_but_stay_above_one_percent():
    params = sample_parameters(2_000, np.random.default_rng(4))
    active = np.count_nonzero(params[:, :6] > 0.0, axis=1)
    sparse = (active >= 1) & (active <= 3)
    assert sparse.any()
    nonzero = params[sparse, :6][params[sparse, :6] > 0.0]
    assert float(nonzero.min()) >= 0.01 - 1e-12
    assert float(nonzero.min()) < 0.2


def test_to_features_has_eleven_columns_in_the_documented_order():
    from training.train_rans_temperature import Scales

    scales = Scales(
        centre=np.array([1.0, 2.0, 3.0]),
        l_ref=2.0,
        u_ref=5.0,
        re_0=1e6,
        u_max=5.0,
        window_edges=(0.0, 15.0, 75.0, 300.0),
    )
    points = np.array([[3.0, 2.0, 3.0]])
    params = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]])
    features = to_features(points, params, scales)
    assert features.shape == (1, 11)
    expected = np.array([[1.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]])
    assert np.allclose(features.numpy(), expected, atol=1e-12)
    with pytest.raises(ValueError, match="11"):
        to_features(points, params[:, :6], scales)


def test_wall_surface_pool_is_non_empty_inside_the_room_and_away_from_openings():
    geometry, _, grids, fluid = _scene()
    pool = wall_surface_pool(grids.mask, fluid, geometry, band=0.04)
    assert len(pool) > 1_000
    bounds = np.asarray(geometry.bounds, dtype=float)
    assert pool[:, 0].min() >= bounds[0] - 1e-9 and pool[:, 0].max() <= bounds[1] + 1e-9
    assert pool[:, 1].min() >= bounds[2] - 1e-9 and pool[:, 1].max() <= bounds[3] + 1e-9
    assert pool[:, 2].min() >= bounds[4] - 1e-9 and pool[:, 2].max() <= bounds[5] + 1e-9


def test_make_batch_carries_eleven_column_features_and_no_ic_rows():
    geometry, scales, grids, fluid = _scene()
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    pool = wall_surface_pool(grids.mask, fluid, geometry, band=0.04)
    stage = Stage(
        label="coarse spin-up",
        iterations=1,
        lr=8e-4,
        parameterised=True,
        points=SampleConfig(40, 24, 18, n_per_slab=8, n_walls=12),
    )
    batch = make_batch(
        model,
        mask,
        geometry,
        grids,
        fluid,
        scales,
        stage,
        np.random.default_rng(0),
        batch_mu=2,
        anchors=None,
        wall_pool=pool,
    )
    assert batch.interior.shape[1] == FEATURE_DIM
    assert batch.windows.shape[-1] == FEATURE_DIM
    assert batch.doors.shape[-1] == FEATURE_DIM
    assert not hasattr(batch, "initial")
    assert not hasattr(batch, "previous_theta")
    assert batch.walls is not None and batch.walls.shape[1] == FEATURE_DIM
    assert batch.mu.shape == (2, 6)
    # every mu column is the draw's, not a time: the steady field has no time coordinate
    assert float(batch.interior[:, 3:9].min()) >= 0.0
    assert float(batch.interior[:, 3:9].max()) <= 1.0


def test_loss_keys_are_the_thirteen_terms_without_ic():
    assert LOSS_KEYS == (
        "momentum_x",
        "momentum_y",
        "momentum_z",
        "continuity",
        "energy",
        "windows",
        "windows_t",
        "doors",
        "walls_t",
        "flux",
        "slab_flux",
        "door_flux",
        "sealed",
    )
    assert "ic" not in LOSS_KEYS and "ic_t" not in LOSS_KEYS
    assert len(LOSS_KEYS) == 13


def test_scalar_losses_include_thermal_terms_with_declared_norms():
    energy = torch.tensor([[2.0], [-2.0]], dtype=torch.float64)
    windows_t = torch.tensor([[3.0], [1.0]], dtype=torch.float64)
    walls_t = torch.tensor([[1.0], [0.5]], dtype=torch.float64)
    losses = scalar_losses(
        {"energy": energy, "windows_t": windows_t, "walls_t": walls_t}
    )
    assert abs(float(losses["energy"]) - 4.0) < 1e-12
    assert abs(float(losses["windows_t"]) - 5.0) < 1e-12
    assert abs(float(losses["walls_t"]) - 0.625) < 1e-12


def test_stage_plan_is_three_steady_stages_of_twelve_thousand_steps():
    stages = plan_stages(RunConfig())
    assert [stage.iterations for stage in stages] == [12_000, 12_000, 12_000]
    assert sum(stage.iterations for stage in stages) == 36_000
    assert [stage.lr for stage in stages] == [8e-4, 3e-4, 8e-5]
    assert [stage.label for stage in stages] == [
        "coarse spin-up",
        "fine resolution",
        "fine polish",
    ]
    assert not hasattr(stages[0], "window")


def test_balancer_floors_are_scaled_below_the_term_count():
    cfg = RunConfig()
    floors = {
        "windows": cfg.floor_windows,
        "windows_t": cfg.floor_windows_t,
        "continuity": cfg.floor_continuity,
        "momentum_x": cfg.floor_momentum,
        "momentum_y": cfg.floor_momentum,
        "momentum_z": cfg.floor_momentum_z,
        "energy": cfg.floor_energy,
        "walls_t": cfg.floor_walls_t,
        "flux": cfg.floor_flux,
        "slab_flux": cfg.floor_slab_flux,
        "door_flux": cfg.floor_door_flux,
    }
    steady = Stage("steady", 1, 3e-4, True, SampleConfig(1, 1, 1))
    airflow = sum(
        floors[key]
        for key in (
            "windows",
            "continuity",
            "momentum_x",
            "momentum_y",
            "momentum_z",
            "flux",
            "slab_flux",
            "door_flux",
        )
    )
    thermal = floors["windows_t"] + floors["energy"] + floors["walls_t"]
    assert sum(floors.values()) == 12.0
    assert airflow == 8.25 and airflow < 9
    # the thermal group's floors exceed its own K = 3: that group is floor-driven by design
    assert thermal == 3.75
    assert floors["energy"] == 1.5
    assert floors["momentum_z"] == 1.5
    assert floors["momentum_z"] > floors["momentum_x"]
    assert sum(floors.values()) < len(LOSS_KEYS)
    assert floors["continuity"] == 2.0
    assert floors["windows"] >= floors["continuity"] > floors["walls_t"]
    assert steady.iterations == 1


def test_export_snapshot_writes_temperature_arrays_in_celsius(tmp_path):
    geometry, scales, grids, fluid = _scene()
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    path = export_snapshot(
        model,
        mask,
        scales,
        grids.mask,
        fluid,
        (48, 32, 16),
        SNAPSHOT_PARAMS,
        tmp_path / "thermal.vtu",
    )
    cloud = pv.read(path)
    assert "temperature_dimless" in cloud.point_data
    assert "temperature_c" in cloud.point_data
    dimless = np.asarray(cloud["temperature_dimless"], dtype=np.float64)
    celsius = np.asarray(cloud["temperature_c"], dtype=np.float64)
    assert np.allclose(celsius, scales.t_min + scales.t_span * dimless, atol=1e-5)
    assert float(celsius.min()) >= 8.5 - 1e-4
    assert float(celsius.max()) <= 41.5 + 1e-4


def test_audit_reports_the_thermal_numbers():
    geometry, scales, grids, fluid = _scene()
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    numbers = audit_field(
        model, mask, scales, geometry, grids.mask, fluid, RunConfig(), samples=120
    )
    for key in (
        "A11_thermal_bounds_violation",
        "A12_isothermal_drift",
        "A12_isothermal_theta_dev",
        "A13_buoyancy_delta_w_ms",
        "A14_thermal_response",
    ):
        assert key in numbers, key
        assert numbers[key] == numbers[key]
    assert not any(key.startswith("A15") for key in numbers)


def test_thermal_run_config_defaults_and_cli_overrides():
    cfg = parse_args([])
    assert cfg.tag == "rans_temperature"
    assert cfg.interior_chunks == 1
    assert cfg.points_interior == 8_800
    assert round(cfg.points_interior * cfg.coarse_factor) == 5_280
    assert (cfg.lr_stage1, cfg.lr, cfg.lr_stage3) == (8e-4, 3e-4, 8e-5)
    assert cfg.wall_band == 0.04 and cfg.points_walls == 1600
    assert (cfg.floor_energy, cfg.floor_windows_t, cfg.floor_walls_t) == (
        1.5,
        2.0,
        0.25,
    )
    assert cfg.floor_continuity == 2.0
    assert (cfg.floor_momentum, cfg.floor_momentum_z) == (0.5, 1.5)
    assert (cfg.stage_coarse, cfg.stage_fine, cfg.stage_polish) == (
        12_000,
        12_000,
        12_000,
    )
    uniform = parse_args(["--lr", "7e-4"])
    assert uniform.lr == 7e-4 and uniform.lr_stage1 == 7e-4
    assert uniform.lr_stage3 == 7e-4
    assert parse_args(["--interior-chunks", "2"]).interior_chunks == 2
    assert parse_args(["--interior-chunks", "0"]).interior_chunks == 1
    smoke = parse_args(["--smoke"])
    assert smoke.max_iters == 10
    assert smoke.points_walls == 64
    assert smoke.grid_dims == (96, 64, 32)
    assert [stage.iterations for stage in plan_stages(smoke)] == [10, 10, 10]


def test_geometry_manifest_includes_thermal_scales(tmp_path):
    geometry, scales, _, _ = _scene()
    path = tmp_path / "geometry_manifest.json"
    write_manifest(geometry, scales, path)
    saved = json.loads(path.read_text())["scales"]
    for key in ("t_min", "t_span", "ri_0", "pr_laminar", "pr_turbulent"):
        assert key in saved, key
    assert saved["t_min"] == 10.0 and saved["t_span"] == 30.0
    assert "d_tau" not in saved


def test_progress_figure_draws_the_startup_conditions(tmp_path):
    geometry, scales, grids, fluid = _scene()
    coords = sample_interior(
        300, grids.mask, fluid, geometry, np.random.default_rng(0)
    ).points
    path = tmp_path / "conditions.png"
    plot_training_setup(geometry, scales, coords, grids.mask, path, step=0)
    assert path.exists() and path.stat().st_size > 60_000


def test_progress_figure_draws_three_scenarios_on_shared_scales(tmp_path):
    from training.train_rans_temperature import plan_slice

    geometry, scales, grids, fluid = _scene()
    coords = plan_slice(geometry, grids.mask, fluid)
    n = len(coords)
    snapshots = [
        (PROGRESS_SCENARIOS[0][0], np.zeros((n, 3)), np.full(n, 22.0)),
        (
            PROGRESS_SCENARIOS[1][0],
            np.tile([0.0, -0.4, 0.0], (n, 1)),
            np.linspace(16.0, 22.0, n),
        ),
        (
            PROGRESS_SCENARIOS[2][0],
            np.tile([0.0, -0.8, 0.0], (n, 1)),
            np.linspace(16.0, 21.0, n),
        ),
    ]
    assert len(PROGRESS_SCENARIOS) == 3
    path = tmp_path / "progress_scenarios.png"
    plot_progress_scenarios(
        path,
        geometry,
        scales,
        grids.mask,
        coords,
        snapshots,
        step=40,
        note="total 1.0e-02",
        theta_in_c=16.0,
        theta_room_c=22.0,
    )
    assert path.exists() and path.stat().st_size > 100_000
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_loss_balancer_does_not_starve_terms_after_a_near_zero_start():
    # The baseline temperature init makes walls_t ~ 1e-14 and energy ~ 1e-16 at step 0 while
    # windows_t is ~ 8e-2. Unpatched, the ratio against the near-zero reference is ~1e8, the
    # softmax puts the whole K = 3 budget on the term that rose and zeroes the other two.
    balancer = LossBalancer(["a", "b", "c"], warmup_steps=0, beta=0.0)
    balancer.update(
        {
            "a": torch.tensor(1.0),
            "b": torch.tensor(1e-14),
            "c": torch.tensor(1.0),
        }
    )
    weights = balancer.update(
        {
            "a": torch.tensor(1.0),
            "b": torch.tensor(1e-4),
            "c": torch.tensor(1.0),
        }
    )
    assert min(weights.values()) > 0.5, weights
    assert max(weights.values()) < 2.0, weights


def test_the_thermal_balancer_waits_for_warmup_before_recording_its_initial_reference():
    balancer = LossBalancer(["a", "b"], warmup_steps=2)
    first = balancer.update({"a": torch.tensor(1.0), "b": torch.tensor(1.0)})
    second = balancer.update({"a": torch.tensor(1.0), "b": torch.tensor(1e-9)})
    assert first == {"a": 1.0, "b": 1.0}
    assert second == {"a": 1.0, "b": 1.0}
    assert balancer.initial is None


def test_balancer_preserves_sub_unit_floors_and_base_weight():
    balancer = LossBalancer(
        ["windows", "walls_t", "sealed"],
        floors={"windows": 2.0, "walls_t": 0.25},
        base_weight=0.25,
    )
    assert balancer.initial_weights() == {
        "windows": 2.0,
        "walls_t": 0.25,
        "sealed": 0.25,
    }


class _StubThermalModel(torch.nn.Module):
    """Zero velocity/pressure; theta is constant, a room echo, or a 50 % inlet blend."""

    def __init__(self, value: float | None = None, blend: float | None = None) -> None:
        super().__init__()
        self.value = value
        self.blend = blend
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        n = features.shape[0]
        zeros3 = torch.zeros(n, 3, dtype=features.dtype, device=features.device)
        zeros1 = torch.zeros(n, 1, dtype=features.dtype, device=features.device)
        if self.blend is not None:
            theta_in = features[:, 9:10]
            theta_room = features[:, 10:11]
            theta = theta_room + self.blend * (theta_in - theta_room)
        elif self.value is not None:
            theta = torch.full_like(zeros1, self.value)
        else:
            theta = features[:, 10:11]
        return torch.cat([zeros3, zeros1, theta], dim=-1)


def test_thermal_response_separates_collapse_room_echo_and_inlet_response():
    geometry, scales, grids, fluid = _scene()
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    torch.manual_seed(0)
    untrained = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    flat = thermal_response(untrained, mask, scales, grids.mask, fluid, samples=64)
    assert flat["theta_deviation_noniso"] > 0.02
    assert flat["theta_std_noniso"] < 1e-6
    constant = thermal_response(
        _StubThermalModel(value=0.5), mask, scales, grids.mask, fluid, samples=64
    )
    assert constant["theta_deviation_noniso"] < 1e-9
    assert constant["theta_std_noniso"] < 1e-9
    baseline = thermal_response(
        _StubThermalModel(), mask, scales, grids.mask, fluid, samples=64
    )
    assert baseline["theta_deviation_noniso"] < 1e-9
    assert abs(baseline["theta_response_cold_hot"] - 0.6) < 1e-6
    blend = thermal_response(
        _StubThermalModel(blend=0.5), mask, scales, grids.mask, fluid, samples=64
    )
    assert abs(blend["theta_deviation_noniso"] - 0.25) < 1e-6


def test_sample_parameters_includes_a_single_open_window_above_mu_0_15():
    for seed in range(50):
        params = sample_parameters(8, np.random.default_rng(seed))
        mu = params[:, :6]
        active = mu > 0.0
        single = active.sum(axis=1) == 1
        assert (single & (mu.max(axis=1) > 0.15)).any(), seed


def _a10_one_window_ladder():
    ladder = np.linspace(0.0, 1.0, 5)
    rows = np.tile(np.full(6, 0.7), (6 * len(ladder), 1))
    for index in range(6):
        rows[index * len(ladder) : (index + 1) * len(ladder), index] = ladder
    return ladder, rows


def test_a10_monotone_passes_a_linear_one_window_ladder():
    ladder, rows = _a10_one_window_ladder()
    discharge = np.tile(3.5 + ladder, 6)
    span = float(discharge.max() - discharge.min())
    mean = float(discharge.mean())
    assert abs(span / mean - 0.25) < 1e-12
    result = a10_monotone(discharge, rows)
    assert result["passed"] is True
    assert result["reason"] == ""
    # the fit pools all 30 rows (five windows held at 0.7), so a per-ladder slope of 1 is
    # reported attenuated by 15/19
    assert abs(result["worst_slope"] - 15 / 19) < 1e-9


def test_a10_monotone_rejects_a_flat_one_window_ladder():
    _, rows = _a10_one_window_ladder()
    result = a10_monotone(np.full(len(rows), 4.0), rows)
    assert result["passed"] is False
    assert result["reason"] == "Q_win barely moves"


def test_warm_start_refuses_an_earlier_architecture_by_name(tmp_path):
    from training.train_rans_temperature import save_checkpoint

    geometry, scales, grids, _ = _scene()
    torch.manual_seed(0)
    old = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    path = save_checkpoint(
        tmp_path / "old.pth", old, mask, RunConfig(tag="f"), scales, 0, 0, []
    )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["model_arch"] = "fourier_mlp_v10_msrff_silu"
    old_path = tmp_path / "old_arch.pth"
    torch.save(payload, old_path)
    new = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    with pytest.raises(ValueError, match="fourier_mlp_v10_msrff_silu"):
        warm_start_from(old_path, new, mask, scales)


def test_export_snapshot_writes_the_steady_field_it_is_evaluated_on(tmp_path):
    geometry, scales, grids, fluid = _scene()
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    path = export_snapshot(
        model,
        mask,
        scales,
        grids.mask,
        fluid,
        (48, 32, 16),
        SNAPSHOT_PARAMS,
        tmp_path / "steady.vtu",
    )
    cloud = pv.read(path)
    assert "time_s" not in cloud.point_data
    points = np.asarray(cloud.points)
    params = np.repeat(SNAPSHOT_PARAMS, len(points), axis=0)
    features = to_features(points, params, scales).to(torch.float32)
    with torch.no_grad():
        expected = evaluate(
            model,
            mask,
            features,
            scales,
            need_jacobian=False,
            need_laplacian=False,
        ).uvw.numpy()
    written = np.stack(
        [cloud["velocity_u"], cloud["velocity_v"], cloud["velocity_w"]], axis=1
    )
    assert np.allclose(written, expected * scales.u_ref, atol=1e-5)


def test_the_structurally_zero_sealed_term_is_not_a_balancer_key():
    from training.train_rans_temperature import BALANCED_KEYS, LOSS_KEYS

    assert "sealed" not in BALANCED_KEYS
    assert set(BALANCED_KEYS) == set(LOSS_KEYS) - {"sealed"}
    assert len(BALANCED_KEYS) == 12


def test_max_iters_notice_names_the_silent_three_times_override():
    from training.train_rans_temperature import max_iters_notice

    assert max_iters_notice(RunConfig()) is None
    notice = max_iters_notice(RunConfig(max_iters=8_000))
    assert notice is not None
    assert "3 x 8000 = 24000" in notice
    assert "12000/12000/12000" in notice


def test_points_per_slab_flag_overrides_only_that_budget():
    default = parse_args([])
    assert default.points_per_slab == 1024
    assert parse_args(["--points-per-slab", "1024"]).points_per_slab == 1024
    assert parse_args(["--points-per-slab", "0"]).points_per_slab == 4
    coarse, fine = stage_points(parse_args(["--points-per-slab", "1024"]))
    assert fine.n_per_slab == 1024 and coarse.n_per_slab == 1024
    # --smoke keeps its own tiny budget whatever the flag says
    assert parse_args(["--smoke", "--points-per-slab", "1024"]).points_per_slab == 64


def test_slab_planes_are_sampled_independently_per_parameter_row():
    """One block of `per_plane` points per mu row: no duplicates inside a block, blocks overlap."""
    from tests.scalars_support import smoke_room
    from training.train_rans_temperature import SLAB_POSITIONS_Y, sample_slab_planes

    _, grids, fluid = smoke_room()
    rng = np.random.default_rng(0)
    points, areas = sample_slab_planes(
        fluid, grids.domain, SLAB_POSITIONS_Y, 64, rng, rows=4
    )
    assert points.shape == (6, 4 * 64, 3)
    assert areas.shape == (6,)
    plane0 = np.round(points[0], 6)
    blocks = [plane0[i * 64 : (i + 1) * 64] for i in range(4)]
    for block in blocks:
        assert len(np.unique(block, axis=0)) == 64, "a block sampled a node twice"
    assert len(np.unique(plane0, axis=0)) < 256, (
        "four independent blocks of 64 from ~2 184 nodes overlap; a partitioned single draw "
        "would give exactly 256 distinct nodes"
    )
    # the default keeps the one-block behaviour the existing sampling test pins
    one, _ = sample_slab_planes(fluid, grids.domain, SLAB_POSITIONS_Y, 64, rng)
    assert one.shape == (6, 64, 3)


def test_sample_parameters_covers_all_open_low_speed_and_partial_open_rows():
    """36 000 steps x 8: the run drew 0 all-open vectors with max mu <= 0.1 and 0 with 3-5 open."""
    for seed in range(50):
        params = sample_parameters(8, np.random.default_rng(seed))
        mu = params[:, :6]
        all_open = (mu > 0.0).all(axis=1)
        low_candidates = mu[all_open & (mu.max(axis=1) <= 0.35)]
        assert len(low_candidates) >= 1, seed
        # the low-speed row is correlated: all six windows sit within the 0.75-1.25 spread band.
        # any(...) -- a Sobol row can also sit under max mu 0.35 and need not be correlated
        assert any(
            row.max() / row.min() <= 1.25 / 0.75 + 1e-9 for row in low_candidates
        ), seed
        counts = (mu > 0.0).sum(axis=1)
        partial = (counts >= 2) & (counts <= 5)
        assert partial.any(), seed
        # any(...) -- the buoyant row draws 1-2 windows at 0.03-0.15, so it also lands in
        # `partial` with min mu < 0.15 and can shuffle ahead of the partial row
        assert any(row[row > 0].min() >= 0.15 for row in mu[partial]), seed


def test_the_default_plan_runs_every_stage_without_rar():
    stages = plan_stages(RunConfig())
    assert [stage.label for stage in stages] == [
        "coarse spin-up",
        "fine resolution",
        "fine polish",
    ]
    assert [stage.rar for stage in stages] == [False, False, False]
    assert all(stage.eta_min is None for stage in stages)


def test_plan_stages_fine_only_runs_one_rar_free_stage():
    cfg = parse_args(["--fine-only", "--lr", "3e-4", "--stage-fine", "8000"])
    stages = plan_stages(cfg)
    assert [stage.label for stage in stages] == ["fine warm-start"]
    assert [stage.iterations for stage in stages] == [8000]
    assert [stage.lr for stage in stages] == [3e-4]
    assert [stage.rar for stage in stages] == [False]
    assert [round(stage.eta_min, 12) for stage in stages] == [1.5e-5]
    assert stages[0].points.n_interior == 8800
    assert stages[0].points.n_per_slab == 1024
    # a tiny --lr clamps eta_min <= lr so the cosine never ramps the rate upward
    tiny = plan_stages(parse_args(["--fine-only", "--lr", "1e-5"]))
    assert all(stage.eta_min <= stage.lr for stage in tiny)
    assert [
        stage.iterations
        for stage in plan_stages(parse_args(["--fine-only", "--smoke"]))
    ] == [10]


def test_max_iters_notice_counts_one_stage_when_fine_only():
    from training.train_rans_temperature import max_iters_notice

    notice = max_iters_notice(RunConfig(max_iters=4000, fine_only=True))
    assert notice is not None
    assert "1 x 4000 = 4000" in notice
    assert "12000 = 12000" in notice


def test_audit_every_flag_overrides_the_cadence():
    assert parse_args([]).audit_every == 10_000
    assert parse_args(["--audit-every", "8000"]).audit_every == 8_000
    assert parse_args(["--smoke", "--audit-every", "8000"]).audit_every == 40


def test_validate_resume_schedule_rejects_fine_only_mismatch():
    from training.train_rans_temperature import validate_resume_schedule

    validate_resume_schedule(RunConfig(fine_only=True), {"fine_only": True})
    validate_resume_schedule(RunConfig(fine_only=False), {})  # gen-1 checkpoint: no key
    with pytest.raises(ValueError, match="--fine-only"):
        validate_resume_schedule(RunConfig(fine_only=False), {"fine_only": True})
    with pytest.raises(ValueError, match="--fine-only"):
        validate_resume_schedule(RunConfig(fine_only=True), {"fine_only": False})


def test_validate_resume_schedule_pins_the_schedule_the_checkpoint_was_launched_with():
    """main() rebuilds every stage from the CLI before loading the checkpoint, so a resume that
    drops a flag silently changes T_max, the rates, the slab budget or the output directory."""
    from dataclasses import replace as replace_cfg

    from training.train_rans_temperature import validate_resume_schedule

    saved = {
        "fine_only": True,
        "tag": "rans_v11_ft5",
        "stage_fine": 16_000,
        "max_iters": 0,
        "lr": 1e-4,
        "points_per_slab": 1024,
    }
    cfg = RunConfig(
        fine_only=True,
        tag="rans_v11_ft5",
        stage_fine=16_000,
        lr=1e-4,
        points_per_slab=1024,
    )
    validate_resume_schedule(cfg, saved)  # repeating the flags passes
    for field, value in (
        ("tag", "rans_temperature"),
        ("stage_fine", 12_000),
        ("max_iters", 2000),
        ("lr", 8e-5),
        ("points_per_slab", 256),
    ):
        with pytest.raises(ValueError, match=field):
            validate_resume_schedule(replace_cfg(cfg, **{field: value}), saved)
    # stage_polish and lr_stage3 exist only in the three-stage plan: a checkpoint from an
    # older two-stage --fine-only run still carries them and must not trip a one-stage resume
    old = dict(saved, stage_polish=8000, lr_stage3=1.2e-4)
    validate_resume_schedule(replace_cfg(cfg, stage_polish=12_000, lr_stage3=8e-5), old)
    # the coarse stage, the polish stage and their rates exist only in the three-stage plan
    saved3 = dict(
        saved,
        fine_only=False,
        stage_coarse=12_000,
        lr_stage1=8e-4,
        stage_polish=12_000,
        lr_stage3=8e-5,
    )
    cfg3 = replace_cfg(cfg, fine_only=False)
    validate_resume_schedule(cfg3, saved3)
    for field, value in (
        ("stage_coarse", 6_000),
        ("lr_stage1", 3e-4),
        ("stage_polish", 6_000),
        ("lr_stage3", 1e-4),
    ):
        with pytest.raises(ValueError, match=field):
            validate_resume_schedule(replace_cfg(cfg3, **{field: value}), saved3)
    # a checkpoint that predates the keys is not checked on them
    validate_resume_schedule(replace_cfg(cfg, tag="anything"), {"fine_only": True})


def test_rar_scoring_cases_rotate_through_the_inlets_without_favouring_one():
    """Over six refreshes every inlet is the single open window once and in the open triplet 3x."""
    from training.train_rans_temperature import rar_scoring_cases

    cases = [rar_scoring_cases(index) for index in range(6)]
    for quartet in cases:
        assert len(quartet) == 4
        for row in quartet:
            assert row.shape == (1, 8)
            assert float(row.min()) >= 0.0 and float(row.max()) <= 1.0
        # the two carried all-open rows are unchanged
        assert float(quartet[0][0, :6].min()) == 0.15
        assert float(quartet[1][0, :6].min()) == 0.90
    single_counts = [0] * 6
    half_counts = [0] * 6
    for quartet in cases:
        for inlet in range(6):
            single_counts[inlet] += int(quartet[3][0, inlet] > 0.0)
            half_counts[inlet] += int(quartet[2][0, inlet] > 0.0)
    assert single_counts == [1] * 6
    assert half_counts == [3] * 6


def test_the_bare_fine_only_run_gets_the_validated_warm_start_defaults():
    """--warm-start <ckpt> --fine-only and no numeric flag is the full warm-start regime."""
    cfg = parse_args(["--fine-only"])
    assert cfg.lr == 1e-4
    assert cfg.stage_fine == 16_000
    assert cfg.audit_every == 4_000
    assert cfg.progress_every == 4_000
    assert cfg.points_per_slab == 1024
    stages = plan_stages(cfg)
    assert [stage.iterations for stage in stages] == [16_000]
    assert [stage.lr for stage in stages] == [1e-4]
    assert [stage.rar for stage in stages] == [False]
    assert [round(stage.eta_min, 12) for stage in stages] == [1.5e-5]

    # the from-scratch three-stage plan is untouched
    scratch = parse_args([])
    assert (scratch.lr, scratch.lr_stage1, scratch.lr_stage3) == (3e-4, 8e-4, 8e-5)
    assert (scratch.stage_coarse, scratch.stage_fine, scratch.stage_polish) == (
        12_000,
        12_000,
        12_000,
    )
    assert scratch.audit_every == 10_000
    assert scratch.progress_every == 5_000
    assert [stage.iterations for stage in plan_stages(scratch)] == [
        12_000,
        12_000,
        12_000,
    ]

    # any explicit flag wins over the regime, per field
    given = parse_args(["--fine-only", "--lr", "3e-4", "--stage-fine", "4000"])
    assert given.lr == 3e-4
    assert given.stage_fine == 4000
    assert given.audit_every == 4_000
    # a rate flag the one fine stage does not use leaves the regime rate alone
    assert parse_args(["--fine-only", "--lr-stage1", "5e-4"]).lr == 1e-4
    # --stage-polish and --lr-stage3 belong to the three-stage plan and are parsed for it;
    # under --fine-only they change nothing
    ignored = parse_args(
        ["--fine-only", "--lr-stage3", "8e-5", "--stage-polish", "8000"]
    )
    assert (ignored.lr, ignored.stage_fine, ignored.stage_polish) == (
        1e-4,
        16_000,
        8000,
    )
    assert [stage.iterations for stage in plan_stages(ignored)] == [16_000]
    # a 4 000-step screen keeps its own audit cadence and the fine-only progress cadence
    screen = parse_args(["--fine-only", "--max-iters", "4000", "--audit-every", "2000"])
    assert (screen.max_iters, screen.audit_every, screen.progress_every) == (
        4000,
        2000,
        4000,
    )
    assert [stage.iterations for stage in plan_stages(screen)] == [4000]
    # --smoke still wins over everything
    smoke = parse_args(["--smoke", "--fine-only"])
    assert (
        smoke.audit_every,
        smoke.progress_every,
        smoke.points_per_slab,
        smoke.max_iters,
    ) == (40, 20, 64, 10)
