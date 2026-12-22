"""Wiring checks for the thermal trainer: sampling, features, losses, stages, batches, exports."""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pytest
import pyvista as pv
import torch

from training.train_rans_temperature import (
    GEOMETRY_DIR,
    LOG_TIME_T0_S,
    LOSS_KEYS,
    PROGRESS_TIMES_S,
    RAMP_TIME_S,
    SNAPSHOT_PARAMS,
    STAGE_SNAPSHOT_S,
    STAGE_TIME_MIX,
    TIME_HORIZON_S,
    FluidMask,
    FourierMLP,
    LossBalancer,
    RunConfig,
    SampleConfig,
    Stage,
    a10_monotone,
    audit_field,
    build_grids,
    ds_dt_tilde,
    evaluate,
    export_snapshot,
    fluid_seeds,
    fluid_voxels,
    global_time_s,
    load_checkpoint,
    load_geometry,
    make_batch,
    parse_args,
    physical_time_s,
    plan_stages,
    plot_progress_at_times,
    plot_training_setup,
    reference_scales,
    sample_interior,
    sample_parameters,
    sample_stage_time_s,
    scalar_losses,
    stage_vector_times_s,
    startup_ramp_from_s,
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


def test_to_features_has_twelve_columns_in_the_documented_order():
    from training.train_rans_temperature import Scales

    scales = Scales(
        centre=np.array([1.0, 2.0, 3.0]),
        l_ref=2.0,
        u_ref=5.0,
        re_0=1e6,
        u_max=5.0,
        window_edges=(0.0, 15.0, 75.0, 300.0),
        d_tau=(1.0, 2.0, 3.0),
    )
    points = np.array([[3.0, 2.0, 3.0]])
    tau = np.array([[0.25]])
    params = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]])
    features = to_features(points, tau, params, scales)
    assert features.shape == (1, 12)
    expected = np.array([[1.0, 0.0, 0.0, 0.25, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]])
    assert np.allclose(features.numpy(), expected, atol=1e-12)
    with pytest.raises(ValueError, match="12"):
        to_features(points, tau, params[:, :6], scales)


def test_wall_surface_pool_is_non_empty_inside_the_room_and_away_from_openings():
    geometry, _, grids, fluid = _scene()
    pool = wall_surface_pool(grids.mask, fluid, geometry, band=0.04)
    assert len(pool) > 1_000
    bounds = np.asarray(geometry.bounds, dtype=float)
    assert pool[:, 0].min() >= bounds[0] - 1e-9 and pool[:, 0].max() <= bounds[1] + 1e-9
    assert pool[:, 1].min() >= bounds[2] - 1e-9 and pool[:, 1].max() <= bounds[3] + 1e-9
    assert pool[:, 2].min() >= bounds[4] - 1e-9 and pool[:, 2].max() <= bounds[5] + 1e-9


def test_make_batch_carries_twelve_column_features_and_no_ic_rows():
    geometry, scales, grids, fluid = _scene()
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    pool = wall_surface_pool(grids.mask, fluid, geometry, band=0.04)
    stage = Stage(
        label="window 1",
        window=1,
        iterations=1,
        lr=5e-4,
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
    assert batch.interior.shape[1] == 12
    assert batch.windows.shape[-1] == 12
    assert batch.doors.shape[-1] == 12
    assert not hasattr(batch, "initial")
    assert not hasattr(batch, "previous_theta")
    assert batch.walls is not None and batch.walls.shape[1] == 12
    assert batch.mu.shape == (2, 6)
    # the initial condition is in the architecture now (g(t) = 0 at s = 0), not a loss batch
    assert float(batch.interior[:, 3].min()) > 0.0
    assert (
        float(batch.interior[:, 3].max())
        <= float(global_time_s(np.asarray(15.0))) + 1e-9
    )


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


def test_stage_plan_is_twenty_thousand_steps_with_stage_one_heavy():
    stages = plan_stages(RunConfig())
    assert [stage.iterations for stage in stages] == [8_000, 4_000, 4_000, 4_000]
    assert sum(stage.iterations for stage in stages) == 20_000
    assert [stage.lr for stage in stages] == [5e-4, 3e-4, 3e-4, 3e-4]
    assert [stage.window for stage in stages] == [1, 2, 3, 4]
    assert not hasattr(stages[0], "transient")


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
    steady = Stage("steady", 4, 1, 3e-4, True, SampleConfig(1, 1, 1))
    assert sum(floors.values()) == 11.0
    assert floors["momentum_z"] == 1.5
    assert floors["momentum_z"] > floors["momentum_x"]
    assert sum(floors.values()) < len(LOSS_KEYS)
    assert steady.window == 4
    assert floors["continuity"] == 2.0
    assert floors["windows"] >= floors["continuity"] > floors["walls_t"]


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
        300.0,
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
        "A15_t0_max_speed_ms",
        "A15_t10_to_t300_cooling_ratio",
    ):
        assert key in numbers, key
        assert numbers[key] == numbers[key]
    # the hard gate makes the t = 0 field exactly at rest, so the audit's A15 reads 0.0 exactly
    assert numbers["A15_t0_max_speed_ms"] == 0.0
    # an untrained model already moves between t = 0 and t = 10 s (g_t = 1 by then), so the ratio
    # is a real number, not the nan of a room whose mean never moves
    assert -10.0 <= numbers["A15_t10_to_t300_cooling_ratio"] <= 10.0


def test_thermal_run_config_defaults_and_cli_overrides():
    cfg = parse_args([])
    assert cfg.tag == "rans_temperature"
    assert cfg.interior_chunks == 1
    assert cfg.points_interior == 8_800
    assert round(cfg.points_interior * cfg.coarse_factor) == 5_280
    assert cfg.lr == 3e-4 and cfg.lr_window1 == 5e-4
    assert cfg.wall_band == 0.04 and cfg.points_walls == 1600
    assert (cfg.floor_energy, cfg.floor_windows_t, cfg.floor_walls_t) == (
        0.5,
        2.0,
        0.25,
    )
    assert cfg.floor_continuity == 2.0
    assert (cfg.floor_momentum, cfg.floor_momentum_z) == (0.5, 1.5)
    assert (cfg.stage1_w1, cfg.stage1_w2, cfg.stage2_w3, cfg.stage3) == (
        8_000,
        4_000,
        4_000,
        4_000,
    )
    uniform = parse_args(["--lr", "7e-4"])
    assert uniform.lr == 7e-4 and uniform.lr_window1 == 7e-4
    assert parse_args(["--interior-chunks", "2"]).interior_chunks == 2
    assert parse_args(["--interior-chunks", "0"]).interior_chunks == 1
    smoke = parse_args(["--smoke"])
    assert smoke.max_iters == 10
    assert smoke.points_walls == 64
    assert smoke.grid_dims == (96, 64, 32)
    assert [stage.iterations for stage in plan_stages(smoke)] == [10, 10, 10, 10]


def test_warm_start_from_accepts_a_v3_checkpoint_and_resume_refuses_it(tmp_path):
    from training.rans_train import FluidMask as OldFluidMask
    from training.rans_train import FourierMLP as OldFourierMLP
    from training.rans_train import RunConfig as OldRunConfig
    from training.rans_train import reference_scales as old_reference_scales
    from training.rans_train import save_checkpoint as old_save_checkpoint

    geometry, _, grids, _ = _scene()
    old_scales = old_reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    old_model = OldFourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    old_mask = OldFluidMask(
        grids.mask, 0.12, closed_windows=geometry.closed_windows
    ).to(torch.float32)
    checkpoint = old_save_checkpoint(
        tmp_path / "v3.pth",
        old_model,
        old_mask,
        OldRunConfig(tag="old"),
        old_scales,
        0,
        0,
        [],
    )
    new_model = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    old_state = old_model.state_dict()
    before_temperature = {
        key: value.clone()
        for key, value in new_model.state_dict().items()
        if key.startswith("temperature")
    }
    new_model, _ = warm_start_from(checkpoint, new_model, mask, scales)
    assert new_model.in_features == 12 and new_model.out_features == 5
    old_width = 2 * 8 + 7
    assert torch.allclose(
        new_model.state_dict()["first.weight"][:, :old_width], old_state["first.weight"]
    )
    assert torch.equal(
        new_model.state_dict()["first.weight"][:, old_width:],
        torch.zeros_like(new_model.state_dict()["first.weight"][:, old_width:]),
    )
    for key, value in before_temperature.items():
        assert torch.equal(new_model.state_dict()[key], value)
    features = torch.rand(16, 12, dtype=torch.float32)
    features[:, 3] = 1.0
    features[:, 10] = torch.rand(16)
    features[:, 11] = torch.rand(16)
    with torch.no_grad():
        old_out = old_model(features[:, :10])
        new_out = new_model(features)
    assert torch.allclose(new_out[:, :4], old_out, atol=1e-6)
    with pytest.raises(ValueError, match="fourier_mlp_v3"):
        load_checkpoint(checkpoint)


def test_geometry_manifest_includes_thermal_scales(tmp_path):
    geometry, scales, _, _ = _scene()
    path = tmp_path / "geometry_manifest.json"
    write_manifest(geometry, scales, path)
    saved = json.loads(path.read_text())["scales"]
    for key in ("t_min", "t_span", "ri_0", "pr_laminar", "pr_turbulent"):
        assert key in saved, key
    assert saved["t_min"] == 10.0 and saved["t_span"] == 30.0


def test_progress_figure_draws_the_startup_conditions(tmp_path):
    geometry, scales, grids, fluid = _scene()
    coords = sample_interior(
        300, grids.mask, fluid, geometry, np.random.default_rng(0)
    ).points
    path = tmp_path / "conditions.png"
    plot_training_setup(geometry, scales, coords, grids.mask, path, step=0)
    assert path.exists() and path.stat().st_size > 60_000


def test_progress_figure_draws_three_times_on_shared_scales(tmp_path):
    from training.train_rans_temperature import plan_slice

    geometry, scales, grids, fluid = _scene()
    coords = plan_slice(geometry, grids.mask, fluid)
    n = len(coords)
    snapshots = [
        (0.0, np.zeros((n, 3)), np.full(n, 22.0)),
        (10.0, np.tile([0.0, -0.4, 0.0], (n, 1)), np.linspace(16.0, 22.0, n)),
        (300.0, np.tile([0.0, -0.8, 0.0], (n, 1)), np.linspace(16.0, 21.0, n)),
    ]
    assert PROGRESS_TIMES_S == (0.0, 10.0, 300.0)
    path = tmp_path / "progress_3times.png"
    plot_progress_at_times(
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


@pytest.mark.parametrize(
    "arch", ["fourier_mlp_v4_thermal", "fourier_mlp_v5_thermal_branch"]
)
def test_warm_start_from_accepts_older_thermal_checkpoints_and_leaves_branches_fresh(
    tmp_path, arch
):
    geometry, scales, grids, _ = _scene()
    old_model = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    old_state = {key: value.clone() for key, value in old_model.state_dict().items()}
    # Old 12-column trunks carry two extra theta columns; the v6 trunk must drop them.
    old_state["first.weight"] = torch.cat(
        [
            old_state["first.weight"],
            torch.full((old_state["first.weight"].shape[0], 2), 0.25),
        ],
        dim=1,
    )
    # Sentinel values with the same shapes as the fresh v6 branches catch a missing skip.
    for key in list(old_state):
        if key.startswith(("temperature.", "buoyancy_vel.")):
            old_state[key] = torch.full_like(old_state[key], 0.75)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    checkpoint = tmp_path / f"{arch}.pth"
    torch.save(
        {
            "model_arch": arch,
            "model_shape": {
                "n_f": 8,
                "width": 16,
                "layers": 2,
                "in_features": 12,
                "out_features": 5,
            },
            "model": old_state,
            "mask": {
                "values": mask.values[0, 0].permute(2, 1, 0).detach().cpu(),
                "origin": mask.origin.detach().cpu(),
                "spacing": mask.spacing.detach().cpu(),
                "delta_wall": float(mask.delta_wall),
            },
            "scales": {
                "centre": np.asarray(scales.centre),
                "l_ref": scales.l_ref,
                "u_ref": scales.u_ref,
                "re_0": scales.re_0,
                "u_max": scales.u_max,
                "window_edges": list(scales.window_edges),
                "d_tau": list(scales.d_tau),
                "h_room": scales.h_room,
                "delta_wall": scales.delta_wall,
                "delta_frame": scales.delta_frame,
                "t_min": scales.t_min,
                "t_span": scales.t_span,
                "ri_0": scales.ri_0,
                "pr_laminar": scales.pr_laminar,
                "pr_turbulent": scales.pr_turbulent,
            },
        },
        checkpoint,
    )
    new_model = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    before_branches = {
        key: value.clone()
        for key, value in new_model.state_dict().items()
        if key.startswith(("temperature.", "buoyancy_vel."))
    }
    warmed, _ = warm_start_from(checkpoint, new_model, mask, scales)
    state = warmed.state_dict()
    airflow_width = 2 * 8 + 7
    assert tuple(state["first.weight"].shape) == (16, airflow_width)
    assert torch.allclose(
        state["first.weight"], old_state["first.weight"][:, :airflow_width]
    )
    assert torch.allclose(state["hidden.0.weight"], old_state["hidden.0.weight"])
    assert torch.allclose(state["velocity.weight"], old_state["velocity.weight"])
    for key, value in before_branches.items():
        assert torch.equal(state[key], value), f"{key} must stay at its fresh init"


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
            theta_in = features[:, 10:11]
            theta_room = features[:, 11:12]
            theta = theta_room + self.blend * (theta_in - theta_room)
        elif self.value is not None:
            theta = torch.full_like(zeros1, self.value)
        else:
            theta = features[:, 11:12]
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


def test_warm_start_from_accepts_a_v6_checkpoint_and_preserves_all_weights(tmp_path):
    geometry, scales, grids, _ = _scene()
    old_model = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    with torch.no_grad():
        old_model.buoyancy_vel[-1].weight.normal_(0.0, 1.0)
        old_model.buoyancy_vel[-1].bias.normal_(0.0, 1.0)
    state = {key: value.clone() for key, value in old_model.state_dict().items()}
    # a v6 checkpoint carries a 3-row buoyancy head (velocity only, no thermal pressure)
    state["buoyancy_vel.4.weight"] = state["buoyancy_vel.4.weight"][:3].clone()
    state["buoyancy_vel.4.bias"] = state["buoyancy_vel.4.bias"][:3].clone()
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    checkpoint = tmp_path / "fourier_mlp_v6_thermal_mixing.pth"
    torch.save(
        {
            "model_arch": "fourier_mlp_v6_thermal_mixing",
            "model_shape": {
                "n_f": 8,
                "width": 16,
                "layers": 2,
                "in_features": 12,
                "out_features": 5,
            },
            "model": state,
            "mask": {
                "values": mask.values[0, 0].permute(2, 1, 0).detach().cpu(),
                "origin": mask.origin.detach().cpu(),
                "spacing": mask.spacing.detach().cpu(),
                "delta_wall": float(mask.delta_wall),
            },
            "scales": {
                "centre": np.asarray(scales.centre),
                "l_ref": scales.l_ref,
                "u_ref": scales.u_ref,
                "re_0": scales.re_0,
                "u_max": scales.u_max,
                "window_edges": list(scales.window_edges),
                "d_tau": list(scales.d_tau),
                "h_room": scales.h_room,
                "delta_wall": scales.delta_wall,
                "delta_frame": scales.delta_frame,
                "t_min": scales.t_min,
                "t_span": scales.t_span,
                "ri_0": scales.ri_0,
                "pr_laminar": scales.pr_laminar,
                "pr_turbulent": scales.pr_turbulent,
            },
        },
        checkpoint,
    )
    fresh = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    warmed, _ = warm_start_from(checkpoint, fresh, mask, scales)
    out = warmed.state_dict()
    for key, tensor in state.items():
        if key in ("buoyancy_vel.4.weight", "buoyancy_vel.4.bias"):
            assert torch.allclose(out[key][:3], tensor), key
            assert torch.count_nonzero(out[key][3]) == 0, key
        else:
            assert torch.allclose(out[key], tensor), key
    with pytest.raises(ValueError, match="fourier_mlp_v6_thermal_mixing"):
        load_checkpoint(checkpoint)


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


def test_global_time_maps_the_horizon_and_the_window_joins():
    assert (TIME_HORIZON_S, LOG_TIME_T0_S, RAMP_TIME_S) == (300.0, 5.0, 1.0)
    assert PROGRESS_TIMES_S == (0.0, 10.0, 300.0)
    assert STAGE_SNAPSHOT_S == (15.0, 75.0, 300.0, 300.0)
    s = global_time_s(np.array([0.0, 10.0, 15.0, 75.0, 300.0]))
    assert s[0] == 0.0 and abs(s[-1] - 1.0) < 1e-12
    assert abs(s[1] - 0.2672) < 5e-4
    assert abs(s[2] - 0.3372) < 5e-4
    assert abs(s[3] - 0.6745) < 5e-4
    back = physical_time_s(torch.as_tensor(s, dtype=torch.float64))
    assert torch.allclose(
        back,
        torch.tensor([0.0, 10.0, 15.0, 75.0, 300.0], dtype=torch.float64),
        atol=1e-9,
    )
    ramp = startup_ramp_from_s(torch.as_tensor(s, dtype=torch.float64))
    assert float(ramp[0]) == 0.0
    assert (
        abs(float(ramp[1]) - 1.0) < 1e-8
    )  # tanh(10) = 1 - 4.1e-9; 1.0 exactly in float32
    one_second = torch.tensor(
        [[float(global_time_s(np.array(1.0)))]], dtype=torch.float64
    )
    assert abs(float(startup_ramp_from_s(one_second)) - 0.7616) < 1e-3
    for stage in STAGE_TIME_MIX:
        assert abs(sum(row[2] for row in stage) - 1.0) < 1e-12
        for low, high, _share, power in stage:
            assert 0.0 <= low <= high <= TIME_HORIZON_S
            assert power > 0.0
    assert RunConfig().window_edges[-1] == TIME_HORIZON_S


def test_ds_dt_tilde_matches_finite_difference():
    from training.train_rans_temperature import Scales

    scales = Scales(
        centre=np.zeros(3),
        l_ref=7.7355,
        u_ref=12.51,
        re_0=1.0e6,
        u_max=1.0,
        window_edges=(0.0, TIME_HORIZON_S),
        d_tau=(1.0,),
    )
    for t in (0.5, 7.5, 40.0, 200.0, 299.0):
        s = float(global_time_s(np.array(t)))
        t_tilde = t * scales.u_ref / scales.l_ref
        h = 1e-4
        plus = float(
            global_time_s(np.array((t_tilde + h) * scales.l_ref / scales.u_ref))
        )
        minus = float(
            global_time_s(np.array((t_tilde - h) * scales.l_ref / scales.u_ref))
        )
        numeric = (plus - minus) / (2.0 * h)
        analytic = float(ds_dt_tilde(torch.tensor([[s]], dtype=torch.float64), scales))
        assert abs(analytic - numeric) <= 1e-4 * max(abs(analytic), 1e-6) + 1e-7, (
            t,
            analytic,
            numeric,
        )


def test_hard_gate_makes_the_t0_initial_condition_exact():
    torch.manual_seed(0)
    net = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    with torch.no_grad():
        net.buoyancy_vel[-1].weight.normal_(0.0, 1.0)
        net.buoyancy_vel[-1].bias.normal_(0.0, 1.0)
        net.temperature[-1].weight.normal_(0.0, 1.0)
    features = torch.rand(64, 12, dtype=torch.float32)
    features[:, 3] = float(global_time_s(np.array(0.0)))
    features[:, 4:10] = 0.5
    features[:, 10] = 0.2
    features[:, 11] = 0.7
    with torch.no_grad():
        uvw, pressure, theta = net.forward_fields(features)
    assert torch.count_nonzero(uvw) == 0
    assert torch.allclose(theta, features[:, 11:12])
    assert torch.count_nonzero(pressure) > 0  # the base pressure head is not gated
    features[:, 3] = 1.0
    with torch.no_grad():
        assert torch.count_nonzero(net.forward_fields(features)[0]) > 0


class _V7Reference(FourierMLP):
    """The pre-v8 forward pass: no start-up gate, column 3 read as a window-local tau."""

    def forward_fields(self, features: torch.Tensor):
        from training.train_rans_temperature import QUIESCENT_DELTA, quiescent_gate

        encoded = self.encode(features)
        hidden_first = self.activations[0](self.first(encoded))
        hidden = hidden_first
        for index, linear in enumerate(self.hidden):
            hidden = self.activations[index + 1](linear(hidden))
        mu = features[:, 4:10]
        theta_in = features[:, 10:11]
        theta_room = features[:, 11:12]
        dtheta_in = theta_in - theta_room
        mu_gate = torch.tanh(mu / QUIESCENT_DELTA)
        thermal_input = torch.cat(
            [hidden_first, features[:, self.spatial_dims :], mu_gate], dim=-1
        )
        q_gate = quiescent_gate(mu)
        mix = q_gate * torch.sigmoid(self.temperature(thermal_input))
        theta = theta_room + dtheta_in * mix
        buoyancy_input = torch.cat([thermal_input, mix.detach()], dim=-1)
        buoy = self.buoyancy_vel(buoyancy_input)
        uvw = self.velocity(hidden) + dtheta_in * buoy[:, :3]
        pressure = self.pressure(hidden) + q_gate * dtheta_in * buoy[:, 3:4]
        return uvw, pressure, theta


def test_v7_warm_start_is_bit_identical_at_the_steady_instant(tmp_path):
    from training.train_rans_temperature import save_checkpoint

    geometry, scales, grids, _ = _scene()
    torch.manual_seed(0)
    old = _V7Reference(n_f=8, width=16, layers=2).to(torch.float32)
    with torch.no_grad():
        old.buoyancy_vel[-1].weight.normal_(0.0, 1.0)
        old.buoyancy_vel[-1].bias.normal_(0.0, 1.0)
        old.temperature[-1].weight.normal_(0.0, 1.0)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    path = save_checkpoint(
        tmp_path / "v7.pth", old, mask, RunConfig(tag="fixture"), scales, 0, 0, []
    )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["model_arch"] = "fourier_mlp_v7_buoyancy_pressure"
    v7_path = tmp_path / "v7_arch.pth"
    torch.save(payload, v7_path)
    new = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    warmed, _ = warm_start_from(v7_path, new, mask, scales)
    features = torch.rand(32, 12, dtype=torch.float32)
    features[:, 3] = 1.0  # s = 1 is t = 300 s, where g_t = 1 exactly
    features[:, 4:10] = 0.4
    features[:, 10] = 0.2
    features[:, 11] = 0.7
    with torch.no_grad():
        assert torch.allclose(warmed(features), old(features), atol=1e-6)
    with pytest.raises(ValueError, match="fourier_mlp_v8_global_time"):
        load_checkpoint(v7_path)


def test_warm_start_refuses_a_v8_checkpoint_with_a_different_time_coordinate(tmp_path):
    from training.train_rans_temperature import save_checkpoint

    geometry, scales, grids, _ = _scene()
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    path = save_checkpoint(
        tmp_path / "v8.pth", model, mask, RunConfig(tag="fixture"), scales, 0, 0, []
    )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["scales"]["log_time_t0_s"] == LOG_TIME_T0_S
    assert payload["scales"]["ramp_time_s"] == RAMP_TIME_S
    fresh = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    # a different ramp means column 3 is a different coordinate: the weights cannot be carried over
    edited = {
        **payload,
        "scales": {**payload["scales"], "ramp_time_s": 3.0},
    }
    changed = tmp_path / "v8_ramp3.pth"
    torch.save(edited, changed)
    with pytest.raises(ValueError, match="ramp_time_s"):
        warm_start_from(changed, fresh, mask, scales)
    edited_t0 = {
        **payload,
        "scales": {**payload["scales"], "log_time_t0_s": 10.0},
    }
    changed_t0 = tmp_path / "v8_t0.pth"
    torch.save(edited_t0, changed_t0)
    with pytest.raises(ValueError, match="log_time_t0_s"):
        warm_start_from(changed_t0, fresh, mask, scales)
    missing = {
        key: value for key, value in payload["scales"].items() if key != "ramp_time_s"
    }
    absent = tmp_path / "v8_no_ramp.pth"
    torch.save({**payload, "scales": missing}, absent)
    with pytest.raises(ValueError, match="no ramp_time_s"):
        warm_start_from(absent, fresh, mask, scales)


def test_stage_time_sampler_realises_the_mix_and_stays_in_its_intervals():
    rng = np.random.default_rng(0)
    for window in (1, 2, 3, 4):
        stage = Stage(
            label="s",
            window=window,
            iterations=1,
            lr=3e-4,
            parameterised=True,
            points=SampleConfig(4, 1, 1),
        )
        draws = sample_stage_time_s(stage, 4_000, rng)
        assert draws.shape == (4_000, 1)
        assert draws.min() >= 0.0 and draws.max() <= 1.0
        seconds = physical_time_s(torch.as_tensor(draws, dtype=torch.float64)).numpy()
        for low, high, share, _power in STAGE_TIME_MIX[window - 1]:
            if high <= low:
                inside = np.abs(seconds - low) < 1e-6
            else:
                inside = (seconds > low + 1e-6) & (seconds < high - 1e-6)
            assert abs(inside.mean() - share) < 0.025, (
                window,
                low,
                high,
                inside.mean(),
                share,
            )
    stage4 = Stage(
        label="s",
        window=4,
        iterations=1,
        lr=3e-4,
        parameterised=True,
        points=SampleConfig(4, 1, 1),
    )
    vectors = stage_vector_times_s(stage4, 8, rng)
    assert vectors.shape == (8, 1)
    t = (
        physical_time_s(torch.as_tensor(vectors, dtype=torch.float64))
        .numpy()
        .reshape(-1)
    )
    assert abs(float(t[0]) - 300.0) < 1e-3
    assert float(t[1]) <= 15.0 + 1e-3
    single = stage_vector_times_s(
        Stage(
            label="s",
            window=1,
            iterations=1,
            lr=3e-4,
            parameterised=True,
            points=SampleConfig(4, 1, 1),
        ),
        2,
        rng,
    )
    seconds = physical_time_s(torch.as_tensor(single, dtype=torch.float64)).numpy()
    assert seconds.max() <= 15.0 + 1e-3


def test_make_batch_draws_times_from_the_stage_mix():
    geometry, scales, grids, fluid = _scene()
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    stage = Stage(
        label="s4",
        window=4,
        iterations=1,
        lr=3e-4,
        parameterised=True,
        points=SampleConfig(60, 24, 18, n_per_slab=8, n_walls=12),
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
        wall_pool=wall_surface_pool(grids.mask, fluid, geometry, band=0.04),
    )
    # vector 0 is the steady instant (s = 1), vector 1 a replay instant (s <= s(15 s))
    assert float(batch.windows[0, 0, 0, 3]) == 1.0
    assert float(batch.windows[1, 0, 0, 3]) < 0.34
    assert 0.0 <= float(batch.interior[:, 3].min())
    assert float(batch.interior[:, 3].max()) <= 1.0


def test_export_snapshot_evaluates_at_the_time_it_labels(tmp_path):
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
        10.0,
        tmp_path / "t010.vtu",
    )
    cloud = pv.read(path)
    assert np.allclose(np.asarray(cloud["time_s"]), 10.0)
    points = np.asarray(cloud.points)
    params = np.repeat(SNAPSHOT_PARAMS, len(points), axis=0)
    features_10 = to_features(
        points,
        np.full((len(points), 1), float(global_time_s(np.array(10.0)))),
        params,
        scales,
    ).to(torch.float32)
    features_300 = to_features(
        points,
        np.ones((len(points), 1)),
        params,
        scales,
    ).to(torch.float32)
    with torch.no_grad():
        v10 = evaluate(
            model,
            mask,
            features_10,
            scales,
            transient=False,
            need_jacobian=False,
            need_laplacian=False,
        ).uvw.numpy()
        v300 = evaluate(
            model,
            mask,
            features_300,
            scales,
            transient=False,
            need_jacobian=False,
            need_laplacian=False,
        ).uvw.numpy()
    written = np.stack(
        [cloud["velocity_u"], cloud["velocity_v"], cloud["velocity_w"]], axis=1
    )
    assert not np.allclose(v10, v300)
    assert np.allclose(written, v10 * scales.u_ref, atol=1e-5)
