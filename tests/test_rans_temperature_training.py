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
    LOSS_KEYS,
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
    export_snapshot,
    fluid_seeds,
    fluid_voxels,
    load_checkpoint,
    load_geometry,
    make_batch,
    parse_args,
    plan_stages,
    plot_training_setup,
    reference_scales,
    sample_interior,
    sample_parameters,
    scalar_losses,
    stage_keys,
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


def test_make_batch_carries_twelve_column_features_thermal_walls_and_ic_theta():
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
        transient=True,
        parameterised=True,
        points=SampleConfig(40, 24, 18, 20, n_per_slab=8, n_walls=12),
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
        None,
        batch_mu=2,
        anchors=None,
        wall_pool=pool,
    )
    assert batch.interior.shape[1] == 12
    assert batch.windows.shape[-1] == 12
    assert batch.doors.shape[-1] == 12
    assert batch.initial is not None and batch.initial.shape[1] == 12
    assert batch.previous_theta is not None
    assert torch.allclose(batch.previous_theta, batch.initial[:, 11:12], atol=1e-6)
    assert batch.walls is not None and batch.walls.shape[1] == 12
    assert batch.mu.shape == (2, 6)


def test_make_batch_reads_previous_theta_from_the_frozen_model():
    import copy

    geometry, scales, grids, fluid = _scene()
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    frozen = copy.deepcopy(model).eval().requires_grad_(False)
    stage = Stage(
        label="window 2",
        window=2,
        iterations=1,
        lr=5e-4,
        transient=True,
        parameterised=True,
        points=SampleConfig(40, 24, 18, 20, n_per_slab=8, n_walls=12),
    )
    batch = make_batch(
        model,
        mask,
        geometry,
        grids,
        fluid,
        scales,
        stage,
        np.random.default_rng(1),
        frozen,
        batch_mu=2,
        anchors=None,
        wall_pool=wall_surface_pool(grids.mask, fluid, geometry, band=0.04),
    )
    assert batch.previous_theta is not None
    assert batch.previous_theta.shape == (len(batch.initial), 1)
    assert batch.previous_theta.std().item() > 0.0


def test_loss_keys_and_steady_stage_drop_both_ic_terms():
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
        "ic",
        "ic_t",
    )
    transient = Stage("w1", 1, 1, 5e-4, True, True, SampleConfig(1, 1, 1, 1))
    steady = Stage("steady", 0, 1, 3e-4, False, True, SampleConfig(1, 1, 1, 0))
    assert "ic" in stage_keys(transient) and "ic_t" in stage_keys(transient)
    assert "ic" not in stage_keys(steady) and "ic_t" not in stage_keys(steady)
    assert len(stage_keys(transient)) == 15
    assert len(stage_keys(steady)) == 13


def test_scalar_losses_include_thermal_terms_with_declared_norms():
    stage = Stage("w1", 1, 1, 5e-4, True, True, SampleConfig(1, 1, 1, 1))
    energy = torch.tensor([[2.0], [-2.0]], dtype=torch.float64)
    windows_t = torch.tensor([[3.0], [1.0]], dtype=torch.float64)
    walls_t = torch.tensor([[1.0], [0.5]], dtype=torch.float64)
    ic_t = torch.tensor([[0.4], [-0.2]], dtype=torch.float64)
    losses = scalar_losses(
        {"energy": energy, "windows_t": windows_t, "walls_t": walls_t, "ic_t": ic_t},
        stage,
    )
    assert abs(float(losses["energy"]) - 4.0) < 1e-12
    assert abs(float(losses["windows_t"]) - 5.0) < 1e-12
    assert abs(float(losses["walls_t"]) - 0.625) < 1e-12
    assert abs(float(losses["ic_t"]) - 0.1) < 1e-12


def test_stage_plan_is_twenty_thousand_steps_with_five_e_minus_four_then_three():
    stages = plan_stages(RunConfig())
    assert [stage.iterations for stage in stages] == [6_000, 4_000, 4_000, 6_000]
    assert sum(stage.iterations for stage in stages) == 20_000
    assert [stage.lr for stage in stages] == [5e-4, 3e-4, 3e-4, 3e-4]
    assert [stage.window for stage in stages] == [1, 2, 3, 0]
    assert [stage.transient for stage in stages] == [True, True, True, False]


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
    steady = Stage("steady", 0, 1, 3e-4, False, True, SampleConfig(1, 1, 1, 0))
    assert sum(floors.values()) == 11.0
    assert floors["momentum_z"] == 1.5
    assert floors["momentum_z"] > floors["momentum_x"]
    assert sum(floors.values()) < len(stage_keys(steady))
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
    ):
        assert key in numbers, key
        assert numbers[key] == numbers[key]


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
        6_000,
        4_000,
        4_000,
        6_000,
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


def test_progress_figure_adds_temperature_evaluation(tmp_path):
    geometry, scales, grids, fluid = _scene()
    coords = sample_interior(
        300, grids.mask, fluid, geometry, np.random.default_rng(0)
    ).points
    temperature_c = np.linspace(16.0, 22.0, len(coords))
    uvw = np.random.default_rng(1).normal(0.0, 0.2, size=(len(coords), 3))
    path = tmp_path / "progress_thermal.png"
    plot_training_setup(
        geometry,
        scales,
        coords,
        grids.mask,
        path,
        coords=coords,
        uvw=uvw,
        temperature_c=temperature_c,
        theta_room_c=22.0,
        theta_in_c=16.0,
        step=10,
        note="thermal evaluation",
    )
    assert path.exists() and path.stat().st_size > 60_000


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
        ["windows", "walls_t", "ic_t"],
        floors={"windows": 2.0, "walls_t": 0.25},
        base_weight=0.25,
    )
    assert balancer.initial_weights() == {
        "windows": 2.0,
        "walls_t": 0.25,
        "ic_t": 0.25,
    }


def test_ic_t_uses_squared_loss():
    stage = Stage("w1", 1, 1, 5e-4, True, True, SampleConfig(1, 1, 1, 1))
    ic_t = torch.tensor([[0.1], [-0.1]], dtype=torch.float64)
    losses = scalar_losses({"ic_t": ic_t}, stage)
    assert torch.isclose(losses["ic_t"], torch.tensor(0.01, dtype=torch.float64))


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
