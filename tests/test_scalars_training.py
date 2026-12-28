"""Wiring checks for the coupled-scalar trainer: backbone, batches, stages, checkpoints."""

import numpy as np
import torch

from tests.scalars_support import tiny_flow_checkpoint
from training.train_rans_temperature import Scales
from training.train_scalars_pinn import (
    FrozenFlowBackbone,
    file_sha256,
    scales_from_payload,
)


def test_frozen_flow_backbone_returns_detached_physical_fields(tmp_path):
    path, _ = tiny_flow_checkpoint(tmp_path)
    flow = FrozenFlowBackbone(path, device="cpu")
    n = 6
    x = torch.zeros((n, 3), dtype=torch.float32)
    mu = torch.full((n, 6), 0.5, dtype=torch.float32)
    theta_in = torch.full((n, 1), 0.3, dtype=torch.float32)
    theta_room = torch.full((n, 1), 0.4, dtype=torch.float32)
    u, nu, shear = flow.query(x, mu, theta_in, theta_room)
    assert u.shape == (n, 3) and nu.shape == (n, 1) and shear.shape == (n, 1)
    assert not u.requires_grad and not nu.requires_grad and not shear.requires_grad
    assert bool(torch.isfinite(u).all())
    assert bool((nu >= 0).all()) and bool((shear >= 0).all())
    assert flow.fingerprint == file_sha256(path)
    assert isinstance(flow.scales, Scales)


def test_scales_from_payload_round_trips(tmp_path):
    path, scales = tiny_flow_checkpoint(tmp_path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    restored = scales_from_payload(payload)
    assert np.allclose(restored.centre, scales.centre)
    assert restored.l_ref == scales.l_ref
    assert restored.window_edges == scales.window_edges
    assert restored.h_room == scales.h_room


def test_scalar_config_defaults_and_smoke_overrides():
    from training.train_scalars_pinn import parse_args

    cfg = parse_args(["--flow-checkpoint", "f.pth"])
    assert cfg.tag == "scalars_pinn"
    assert (cfg.stage1_steps, cfg.stage2_steps) == (5000, 20000)
    assert (cfg.stage1_interior, cfg.stage2_interior) == (4096, 8192)
    assert (cfg.stage1_lr_start, cfg.stage1_lr_end) == (1e-3, 5e-4)
    assert (cfg.stage2_lr_start, cfg.stage2_lr_end) == (5e-4, 2.5e-5)
    assert (cfg.rar_every, cfg.rar_pool, cfg.rar_fraction) == (1000, 12000, 0.15)
    assert (cfg.floor_pde, cfg.floor_window, cfg.floor_bc, cfg.floor_global) == (
        0.5,
        0.75,
        0.5,
        1.75,
    )
    assert cfg.audit_every == 5000 and cfg.data_free is True
    assert (
        parse_args(["--flow-checkpoint", "f.pth", "--audit-every", "7"]).audit_every
        == 7
    )
    assert (
        parse_args(["--flow-checkpoint", "f.pth", "--audit-every", "7"]).data_free
        is True
    )
    smoke = parse_args(["--flow-checkpoint", "f.pth", "--smoke"])
    assert smoke.max_iters == 2 and smoke.grid_dims == (96, 64, 32)
    assert smoke.points_interior == 256 and smoke.points_per_window == 16
    assert (smoke.stage1_interior, smoke.stage2_interior) == (256, 256)
    assert smoke.rar_pool == 64 and smoke.rar_every == 1
    assert smoke.audit_every == 0
    assert (
        parse_args(["--flow-checkpoint", "f.pth", "--static-weights"]).balance_enabled
        is False
    )


def test_wall_normals_point_out_of_the_room():
    from training.train_rans_temperature import DistanceGrid
    from training.train_scalars_pinn import wall_normals

    spacing = (0.25, 0.25, 0.25)
    z = np.arange(12) * spacing[2]
    values = np.broadcast_to(z[None, None, :], (10, 8, 12)).astype(np.float32).copy()
    grid = DistanceGrid(values=values, origin=(0.0, 0.0, 0.0), spacing=spacing)
    points = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    normals = wall_normals(points, grid)
    assert np.allclose(normals, np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]))


def test_occupancy_points_sit_near_active_spots():
    from tests.scalars_support import smoke_room
    from training.train_scalars_pinn import sample_occupancy_points, spot_coords_m

    _, grids, fluid = smoke_room()
    spots = spot_coords_m()
    active = np.array([3, 12, 39])
    points = sample_occupancy_points(
        200, spots, active, grids.domain, fluid, np.random.default_rng(1)
    )
    assert points.shape == (200, 3)
    distance = np.linalg.norm(points[:, None, :] - spots[None, active, :], axis=2)
    limit = 2.5 * np.sqrt(0.35**2 + 0.35**2 + 0.30**2)
    assert float(distance.min(axis=1).max()) <= limit + 1e-6


def test_sampled_initial_fields_stay_physical():
    from tests.scalars_support import smoke_room
    from training.train_rans_temperature import reference_scales
    from training.train_scalars_pinn import (
        ANCHOR_COORDS_M,
        InitialFieldBasis,
        evaluate_initial_field,
        parse_args,
        sample_scenario_setup,
    )

    geometry, grids, fluid = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    cfg = parse_args(["--flow-checkpoint", "f.pth", "--smoke"])
    setup = sample_scenario_setup(np.random.default_rng(2), cfg, grids, fluid)
    assert setup.coefficients.shape == (cfg.batch_scenarios, 3, 12)
    x_anchor = torch.as_tensor(
        (ANCHOR_COORDS_M - scales.centre) / scales.l_ref, dtype=torch.float64
    )
    values = []
    for b in range(cfg.batch_scenarios):
        values.append(
            evaluate_initial_field(
                x_anchor,
                setup.coefficients[b].double(),
                basis,
                setup.blob_centres_m[b].double(),
                setup.blob_amplitudes[b].double(),
            )
        )
    stacked = torch.cat(values, dim=0)
    assert float(stacked[:, 0].min()) > 220.0
    assert float(stacked[:, 0].max()) < 2600.0
    assert float(stacked[:, 1].min()) > 0.0015
    assert float(stacked[:, 1].max()) < 0.04
    assert float(stacked[:, 2].min()) > 8.0
    assert float(stacked[:, 2].max()) < 36.0


def test_sample_scenario_setup_anchors_empty_closed_and_flush_rows():
    from tests.scalars_support import smoke_room
    from training.train_scalars_pinn import (
        CROWDED_PEOPLE_MIN,
        FLUSH_WINDOW_MU_RANGE,
        parse_args,
        sample_scenario_setup,
    )

    _, grids, fluid = smoke_room()
    cfg = parse_args(["--flow-checkpoint", "f.pth", "--smoke"])
    setup = sample_scenario_setup(np.random.default_rng(7), cfg, grids, fluid)
    assert float(setup.n_people[0]) == 0.0
    assert bool((setup.window_mus[0] == 0.0).all())
    assert bool((setup.window_mus[1] == 0.0).all())
    assert float(setup.n_people[1]) >= CROWDED_PEOPLE_MIN
    assert float(setup.n_people[2]) == 0.0
    assert float(setup.window_mus[2].sum()) >= FLUSH_WINDOW_MU_RANGE[0]


def test_sample_scenario_setup_row0_is_a_flat_empty_anchor():
    from tests.scalars_support import smoke_room
    from training.train_scalars_pinn import parse_args, sample_scenario_setup

    _, grids, fluid = smoke_room()
    cfg = parse_args(["--flow-checkpoint", "f.pth", "--smoke"])
    setup = sample_scenario_setup(np.random.default_rng(11), cfg, grids, fluid)
    assert float(setup.n_people[0]) == 0.0
    assert float(setup.window_mus[0].abs().max()) == 0.0
    assert float(setup.coefficients[0, :, 1:].abs().max()) == 0.0
    assert float(setup.blob_amplitudes[0].abs().max()) == 0.0
    assert float(setup.coefficients[0, :, 0].min()) > 0.0
    assert float(setup.coefficients[1, :, 1:].abs().max()) > 0.0


def test_sample_bulk_tau_is_uniform():
    from training.train_scalars_pinn import sample_bulk_tau

    rng = np.random.default_rng(3)
    draws = np.array([sample_bulk_tau(rng) for _ in range(20000)])
    assert abs(float(draws.mean()) - 0.5) < 0.02
    # a U^1.3 warp would sit at 0.435 and put only 15.8 % of draws above 0.8
    assert float((draws > 0.8).mean()) > 0.17


def test_s1_3d_iso_provenance_is_pinned_to_the_production_grid():
    from training.train_scalars_pinn import (
        S1_3D_ISO_EXPECTED_TEMP_C,
        s1_3d_iso_expected_temp_c,
    )

    assert S1_3D_ISO_EXPECTED_TEMP_C == 0.9759
    assert s1_3d_iso_expected_temp_c((192, 128, 64)) == 0.9759
    assert s1_3d_iso_expected_temp_c((96, 64, 32)) is None


def test_make_scalar_batch_shapes_and_scenario_rows():
    from tests.scalars_support import smoke_room
    from training.train_scalars_pinn import (
        make_scalar_batch,
        parse_args,
        wall_normals,
        wall_surface_pool,
    )

    geometry, grids, fluid = smoke_room()
    cfg = parse_args(["--flow-checkpoint", "f.pth", "--smoke"])
    pool = wall_surface_pool(grids.mask, fluid, geometry, band=0.04)
    normals = wall_normals(pool, grids.mask)
    batch = make_scalar_batch(
        cfg, geometry, grids, fluid, pool, normals, np.random.default_rng(0)
    )
    b, p = cfg.batch_scenarios, cfg.points_interior // cfg.batch_scenarios
    assert batch.interior.shape == (b, p, 3)
    assert batch.interior_tau.shape == (b, p, 1)
    assert batch.window_points.shape == (b, 6, cfg.points_per_window, 3)
    assert batch.window_tau.shape == (b, 6, cfg.points_per_window, 1)
    assert batch.door_points.shape == (b, 2, cfg.points_per_door, 3)
    assert batch.wall_points.shape == (b, cfg.points_walls, 3)
    assert batch.wall_normals.shape == batch.wall_points.shape
    assert batch.bulk_points.shape == (b, cfg.global_bulk_points, 3)
    assert batch.window_global_points.shape == (b, 6, cfg.global_patch_points, 3)
    assert batch.wall_global_points.shape == (b, cfg.global_patch_points, 3)
    assert batch.door_global_points.shape == (b, 2, cfg.global_patch_points, 3)
    assert 460.0 < batch.wall_area < 500.0
    assert float(batch.setup.n_people[0]) == 0.0
    assert bool(torch.all(batch.setup.window_mus[1] == 0.0))
    from training.train_scalars_pinn import CROWDED_PEOPLE_MIN

    assert CROWDED_PEOPLE_MIN <= float(batch.setup.n_people[1]) <= 40.0
    assert bool(torch.equal(batch.setup.active_mask[0], torch.zeros(40)))
    assert torch.allclose(
        batch.setup.active_mask.sum(dim=1), batch.setup.n_people, atol=1e-6
    )
    assert float(batch.interior_tau.min()) >= 0.0
    assert float(batch.interior_tau.max()) <= 1.0


def test_twelve_loss_keys_are_finite_with_gradients(tmp_path):
    from tests.scalars_support import randomise_scalar_heads, smoke_room
    from training.train_rans_temperature import reference_scales
    from training.train_scalars_pinn import (
        SCALAR_LOSS_KEYS,
        ConditionedScalarsRFFMLP,
        FrozenFlowBackbone,
        InitialFieldBasis,
        OccupancySpotField,
        balancer_floors,
        compute_loss_terms,
        make_scalar_batch,
        parse_args,
        spot_coords_m,
        wall_normals,
        wall_surface_pool,
    )

    geometry, grids, fluid = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    flow = FrozenFlowBackbone(flow_path, device="cpu")
    occupancy = OccupancySpotField(spot_coords_m(), grids.domain, fluid)
    cfg = parse_args(["--flow-checkpoint", str(flow_path), "--smoke"])
    pool = wall_surface_pool(grids.mask, fluid, geometry, band=0.04)
    batch = make_scalar_batch(
        cfg,
        geometry,
        grids,
        fluid,
        pool,
        wall_normals(pool, grids.mask),
        np.random.default_rng(3),
    )
    torch.manual_seed(0)
    model = ConditionedScalarsRFFMLP(n_rff=4, width=16, layers=2)
    randomise_scalar_heads(model, seed=0)
    losses = compute_loss_terms(
        model, basis, occupancy, flow, batch, cfg, 1.0, batch.window_areas
    )
    assert set(losses) == set(SCALAR_LOSS_KEYS)
    for key, value in losses.items():
        assert value.ndim == 0, key
        assert bool(torch.isfinite(value)), key
    total = sum(losses[key] for key in SCALAR_LOSS_KEYS)
    total.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0.0 for g in grads)
    floors = balancer_floors(cfg)
    assert set(floors) == set(SCALAR_LOSS_KEYS)
    assert floors["pde_co2"] == 0.5 and floors["win_temp"] == 0.75
    assert floors["energy_glob"] == 1.75 and floors["bc_h2o"] == 0.5


def test_scalar_balancer_floors_sum_below_the_term_count():
    from training.train_scalars_pinn import (
        SCALAR_LOSS_KEYS,
        balancer_floors,
        parse_args,
    )

    cfg = parse_args(["--flow-checkpoint", "f.pth"])
    floors = balancer_floors(cfg)
    assert sum(floors.values()) < len(SCALAR_LOSS_KEYS)


def test_stage_plan_and_cosine_schedule():
    from training.train_scalars_pinn import cosine_lr, parse_args, scalar_stage_plan

    cfg = parse_args(["--flow-checkpoint", "f.pth"])
    stages = scalar_stage_plan(cfg)
    assert [stage.label for stage in stages] == ["warmup", "refine"]
    assert [stage.steps for stage in stages] == [5000, 20000]
    assert [stage.interior for stage in stages] == [4096, 8192]
    assert [stage.rar for stage in stages] == [False, True]
    assert cosine_lr(0, 100, 1e-3, 5e-4) == 1e-3
    assert abs(cosine_lr(99, 100, 1e-3, 5e-4) - 5e-4) < 1e-12
    assert abs(cosine_lr(50, 101, 1e-3, 5e-4) - 7.5e-4) < 1e-12
    smoke = parse_args(["--flow-checkpoint", "f.pth", "--smoke", "--max-iters", "1"])
    assert [stage.steps for stage in scalar_stage_plan(smoke)] == [1, 1]


def test_select_top_pool_picks_the_highest_residuals():
    from training.train_scalars_pinn import select_top_pool

    pool = np.arange(10 * 3, dtype=np.float64).reshape(10, 3)
    scores = np.array([0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.5, 0.0])
    chosen = select_top_pool(pool, scores, 3)
    assert chosen.shape == (3, 3)
    assert set(chosen[:, 0].tolist()) == {3.0, 9.0, 15.0}


def test_scalar_checkpoint_round_trip_and_arch_guard(tmp_path):
    import pytest

    from tests.scalars_support import smoke_room, tiny_flow_checkpoint
    from training.train_rans_temperature import reference_scales
    from training.train_scalars_pinn import (
        ConditionedScalarsRFFMLP,
        FrozenFlowBackbone,
        InitialFieldBasis,
        load_scalar_checkpoint,
        make_scalar_scales,
        parse_args,
        save_scalar_checkpoint,
    )

    geometry, _, _ = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    flow = FrozenFlowBackbone(flow_path, device="cpu")
    cfg = parse_args(["--flow-checkpoint", str(flow_path), "--smoke"])
    model = ConditionedScalarsRFFMLP(n_rff=4, width=16, layers=2)
    path = save_scalar_checkpoint(
        tmp_path / "scalars.pth",
        model,
        cfg,
        basis,
        flow,
        make_scalar_scales(geometry, cfg),
        [],
        3,
        2,
    )
    loaded, loaded_cfg, loaded_basis, payload = load_scalar_checkpoint(path)
    assert loaded.cond_dim == model.cond_dim
    assert loaded.first.in_features == model.first.in_features
    for key, value in model.state_dict().items():
        assert torch.allclose(loaded.state_dict()[key], value)
    assert loaded_basis.l_ref == basis.l_ref
    assert loaded_cfg.tag == cfg.tag
    assert payload["flow"]["sha256"] == flow.fingerprint
    broken = torch.load(path, map_location="cpu", weights_only=False)
    broken["model_arch"] = "other"
    bad_path = tmp_path / "bad.pth"
    torch.save(broken, bad_path)
    with pytest.raises(ValueError, match="scalars_rff_mlp_v5"):
        load_scalar_checkpoint(bad_path)


def test_smoke_run_writes_artifacts(tmp_path, caplog):
    import json
    import logging
    import re

    from tests.scalars_support import tiny_flow_checkpoint
    from training.train_scalars_pinn import SCALAR_LOSS_KEYS, main

    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    with caplog.at_level(logging.INFO, logger="scalars"):
        code = main(
            [
                "--flow-checkpoint",
                str(flow_path),
                "--device",
                "cpu",
                "--smoke",
                "--max-iters",
                "1",
                "--audit-every",
                "1",
                "--output-root",
                str(tmp_path),
            ]
        )
    assert code == 0
    runs = list(tmp_path.glob("*/scalars_pinn"))
    assert len(runs) == 1
    run_dir = runs[0]
    assert (run_dir / "model_final.pth").exists()
    assert (run_dir / "model_latest.pth").exists()
    assert (run_dir / "run_config.json").exists()
    lines = (run_dir / "loss_history.csv").read_text().strip().splitlines()
    assert len(lines) == 3  # header + one step per stage
    assert (run_dir / "launch.log").exists()
    messages = [
        record.getMessage() for record in caplog.records if record.name == "scalars"
    ]
    step_lines = [line for line in messages if " s/step | ETA " in line]
    assert len(step_lines) == 2, step_lines
    assert "Stage 1 warmup | 1/1 | total " in step_lines[0]
    for key in SCALAR_LOSS_KEYS:
        assert f"{key} " in step_lines[0]
    assert re.search(
        r"\| lr [0-9.]+e[+-]\d+ \| [0-9.]+ s/step \| ETA \d{2}h\d{2}$", step_lines[0]
    ), step_lines[0]
    progress = sorted((run_dir / "progress").glob("iter_*.png"))
    assert len(progress) == 2
    assert progress[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    for step in (1, 2):
        audit_path = run_dir / f"audit_{step:06d}.json"
        assert audit_path.exists()
        payload = json.loads(audit_path.read_text())
        assert isinstance(payload["S1_pass"], bool)
    assert (run_dir / "audit_scalars.json").exists()
    header = lines[0].split(",")
    assert header[:6] == ["step", "stage", "stage_step", "seconds", "lr", "total"]
    assert header[6:18] == list(SCALAR_LOSS_KEYS)
    assert header[18:] == [f"w_{key}" for key in SCALAR_LOSS_KEYS]
    for line in lines[1:]:
        assert len(line.split(",")) == len(header), line


def test_audit_reports_all_six_gates(tmp_path):
    from tests.scalars_support import smoke_room
    from training.train_rans_temperature import reference_scales
    from training.train_scalars_pinn import (
        ConditionedScalarsRFFMLP,
        FrozenFlowBackbone,
        InitialFieldBasis,
        audit_scalars_field,
        parse_args,
    )

    geometry, grids, fluid = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    flow = FrozenFlowBackbone(flow_path, device="cpu")
    cfg = parse_args(["--flow-checkpoint", str(flow_path), "--smoke"])
    model = ConditionedScalarsRFFMLP(n_rff=4, width=16, layers=2)
    areas = torch.tensor([p.area for p in geometry.inlets], dtype=torch.float32)
    result = audit_scalars_field(
        model, basis, flow, cfg, geometry, grids, fluid, areas, samples=24
    )
    for key in (
        "S1_pass",
        "S2_pass",
        "S3_pass",
        "S4_pass",
        "S5_pass",
        "S6_pass",
        "all_passed",
    ):
        assert key in result, key
    assert result["S2_taus"] == [0.0, 0.05, 0.2, 1.0]
    for key in ("S2_co2_means", "S2_x_means", "S2_temp_means"):
        values = result[key]
        assert isinstance(values, list) and len(values) == 4
    assert result["S6_pass"] is True
    assert isinstance(result["all_passed"], bool)
    for key in (
        "S1_expected_temp_c",
        "S1_expected_temp_0d_c",
        "S1_expected_temp_adiab_c",
    ):
        assert isinstance(result[key], float), key
    assert result["S1_expected_temp_c"] > result["S1_expected_temp_0d_c"]
    assert "S1_expected_temp_3d_iso_c" not in result  # smoke grid is 96x64x32


def test_install_stop_handlers_sets_the_stop_flag_for_sigint_and_sigterm():
    import os
    import signal

    from training.train_scalars_pinn import install_stop_handlers

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        state = install_stop_handlers()
        assert state == {"stop": False}
        os.kill(os.getpid(), signal.SIGINT)
        assert state["stop"] is True
        second = install_stop_handlers()
        os.kill(os.getpid(), signal.SIGTERM)
        assert second["stop"] is True
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def test_interrupted_run_saves_interrupted_and_latest_checkpoints(
    tmp_path, monkeypatch, caplog
):
    import logging

    import training.train_scalars_pinn as S
    from tests.scalars_support import tiny_flow_checkpoint

    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    state = {"stop": False}
    monkeypatch.setattr(S, "install_stop_handlers", lambda: state)
    original = S.compute_loss_terms

    def stop_after_first_step(*args, **kwargs):
        state["stop"] = True
        return original(*args, **kwargs)

    monkeypatch.setattr(S, "compute_loss_terms", stop_after_first_step)
    with caplog.at_level(logging.INFO, logger="scalars"):
        code = S.main(
            [
                "--flow-checkpoint",
                str(flow_path),
                "--device",
                "cpu",
                "--smoke",
                "--max-iters",
                "4",
                "--no-audit",
                "--output-root",
                str(tmp_path),
            ]
        )
    assert code == 0
    run_dir = next(tmp_path.glob("*/scalars_pinn"))
    assert (run_dir / "model_interrupted.pth").exists()
    assert (run_dir / "model_latest.pth").exists()
    assert not (run_dir / "model_final.pth").exists()
    assert not (run_dir / "model_stage1.pth").exists()
    payload = torch.load(
        run_dir / "model_interrupted.pth", map_location="cpu", weights_only=False
    )
    assert payload["iteration"] == 1
    assert payload["stage_index"] == 1
    assert any(
        "stopped at step 1" in record.getMessage() for record in caplog.records
    ), [record.getMessage() for record in caplog.records]


def test_backbone_query_returns_one_steady_field_detached(tmp_path):
    path, _ = tiny_flow_checkpoint(tmp_path)
    flow = FrozenFlowBackbone(path, device="cpu")
    n = 4
    x = torch.zeros((n, 3), dtype=torch.float32)
    mu = torch.full((n, 6), 0.5, dtype=torch.float32)
    theta_in = torch.full((n, 1), 0.2, dtype=torch.float32)
    theta_room = torch.full((n, 1), 0.4, dtype=torch.float32)
    first = flow.query(x, mu, theta_in, theta_room)
    again = flow.query(x, mu, theta_in, theta_room)
    assert all(tuple(t.shape)[0] == n for t in first)
    assert all(tuple(t.shape)[0] == n for t in again)
    assert torch.allclose(first[0], again[0], atol=1e-6)
    assert float(first[0].abs().max()) > 0.0
    # a scalar tau cannot change it: the flow model has no time coordinate
    import pytest

    with pytest.raises(TypeError):
        flow.query(x, mu, theta_in, theta_room, tau_tilde=torch.zeros(1))


def test_flow_query_without_shear_returns_zero_shear_and_skips_autograd(tmp_path):
    path, _ = tiny_flow_checkpoint(tmp_path)
    flow = FrozenFlowBackbone(path, device="cpu")
    n = 5
    torch.manual_seed(0)
    x = torch.rand((n, 3))
    mu = torch.full((n, 6), 0.4)
    theta_in = torch.full((n, 1), 0.2)
    theta_room = torch.full((n, 1), 0.4)
    u_full, nu_full, shear_full = flow.query(x, mu, theta_in, theta_room)
    u_bare, nu_bare, shear_bare = flow.query(
        x, mu, theta_in, theta_room, need_shear=False
    )
    assert torch.allclose(u_full, u_bare, atol=1e-5)
    assert torch.allclose(nu_full, nu_bare, atol=1e-6)
    assert float(shear_bare.abs().max()) == 0.0
    assert float(shear_full.abs().max()) > 0.0
    # clamping: an input outside the v12 box behaves exactly like the clamped one
    u_hi, _, _ = flow.query(
        x, mu, torch.full((n, 1), 4.0), torch.full((n, 1), -3.0), need_shear=False
    )
    u_cl, _, _ = flow.query(
        x, mu, torch.ones((n, 1)), torch.zeros((n, 1)), need_shear=False
    )
    assert torch.allclose(u_hi, u_cl, atol=1e-6)


def test_flow_query_interior_matches_the_jacobian_path(tmp_path):
    path, _ = tiny_flow_checkpoint(tmp_path)
    flow = FrozenFlowBackbone(path, device="cpu")
    n = 4
    torch.manual_seed(1)
    x = torch.rand((n, 3))
    mu = torch.full((n, 6), 0.35)
    mu[:, 2] = 0.6
    theta_in = torch.full((n, 1), 0.2)
    theta_room = torch.full((n, 1), 0.4)
    u, nu, shear, grad_nu = flow.query_interior(x, mu, theta_in, theta_room)
    u_ref, nu_ref, shear_ref = flow.query(x, mu, theta_in, theta_room)
    assert u.shape == (n, 3) and nu.shape == (n, 1)
    assert shear.shape == (n, 1) and grad_nu.shape == (n, 3)
    for tensor in (u, nu, shear, grad_nu):
        assert not tensor.requires_grad
        assert bool(torch.isfinite(tensor).all())
    assert torch.allclose(u, u_ref, atol=1e-5)
    assert torch.allclose(nu, nu_ref, atol=1e-6)
    assert torch.allclose(shear, shear_ref, atol=1e-5)
    assert float(grad_nu.abs().max()) > 0.0


def test_scalar_checkpoint_roundtrip_is_standalone(tmp_path):
    import os

    from tests.scalars_support import randomise_scalar_heads, smoke_room
    from training.train_rans_temperature import reference_scales
    from training.train_scalars_pinn import (
        SENSOR_COORDS_M,
        ConditionedScalarsRFFMLP,
        FrozenFlowBackbone,
        InitialFieldBasis,
        audit_setup,
        load_scalar_checkpoint,
        make_scalar_scales,
        parse_args,
        predict_at_points,
        save_scalar_checkpoint,
    )

    geometry, _, _ = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    flow = FrozenFlowBackbone(flow_path, device="cpu")
    cfg = parse_args(["--flow-checkpoint", str(flow_path), "--smoke"])
    model = ConditionedScalarsRFFMLP(n_rff=8, width=16, layers=2)
    randomise_scalar_heads(model, seed=0)
    path = save_scalar_checkpoint(
        tmp_path / "scalars_v5.pth",
        model,
        cfg,
        basis,
        flow,
        make_scalar_scales(geometry, cfg),
        [],
        0,
        1,
    )
    setup = audit_setup(15, [0.5] * 6, 420.0, 16.0, 40.0, 22.0, 900.0, 50.0, 22.0)
    areas = torch.tensor([p.area for p in geometry.inlets], dtype=torch.float32)
    before = predict_at_points(model, basis, setup, 0, SENSOR_COORDS_M, 1.0, areas)
    os.remove(flow_path)
    loaded, _, _, payload = load_scalar_checkpoint(path)
    assert sorted(payload["model_shape"]) == [
        "cond_dim",
        "layers",
        "n_rff",
        "seed",
        "width",
    ]
    after = predict_at_points(loaded, basis, setup, 0, SENSOR_COORDS_M, 1.0, areas)
    assert np.allclose(before, after, atol=1e-6)
    pred_direct = loaded(
        torch.zeros((2, 3)),
        torch.ones((2, 1)),
        torch.zeros((2, 89)),
        torch.zeros((2, 3)),
    )
    assert pred_direct.shape == (2, 3)


def test_row3_is_a_single_open_window_with_its_own_occupancy(tmp_path):
    from dataclasses import replace

    from tests.scalars_support import smoke_room
    from training.train_scalars_pinn import (
        FLUSH_SCENARIO_MIN_OPEN_SUM,
        SINGLE_WINDOW_MU_RANGE,
        parse_args,
        sample_scenario_setup,
    )

    geometry, grids, fluid = smoke_room()
    cfg_flow, _ = tiny_flow_checkpoint(tmp_path)
    cfg = parse_args(["--flow-checkpoint", str(cfg_flow), "--smoke"])
    cfg = replace(cfg, batch_scenarios=8)
    occupancies = set()
    for seed in range(12):
        setup = sample_scenario_setup(np.random.default_rng(seed), cfg, grids, fluid)
        row3 = setup.window_mus[3].numpy()
        open_windows = np.flatnonzero(row3 > 0.0)
        assert len(open_windows) == 1, row3
        assert (
            SINGLE_WINDOW_MU_RANGE[0] - 1e-6
            <= float(row3[open_windows[0]])
            <= SINGLE_WINDOW_MU_RANGE[1] + 1e-6
        )
        assert float(setup.window_mus[0].abs().max()) == 0.0
        assert float(setup.window_mus[1].abs().max()) == 0.0
        assert float(setup.window_mus[2].sum()) >= FLUSH_SCENARIO_MIN_OPEN_SUM - 1e-6
        assert int(setup.n_people[0]) == 0
        assert int(setup.n_people[2]) == 0
        occupancies.add(int(setup.n_people[3]))
    assert len(occupancies) > 1


def test_audit_s3_reports_all_three_scalars_and_the_shut_window_probes(tmp_path):
    from tests.scalars_support import smoke_room
    from training.train_rans_temperature import reference_scales
    from training.train_scalars_pinn import (
        ConditionedScalarsRFFMLP,
        FrozenFlowBackbone,
        InitialFieldBasis,
        audit_scalars_field,
        parse_args,
    )

    geometry, grids, fluid = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    flow = FrozenFlowBackbone(flow_path, device="cpu")
    cfg = parse_args(["--flow-checkpoint", str(flow_path), "--smoke"])
    model = ConditionedScalarsRFFMLP(n_rff=4, width=16, layers=2)
    areas = torch.tensor([p.area for p in geometry.inlets], dtype=torch.float32)
    result = audit_scalars_field(
        model, basis, flow, cfg, geometry, grids, fluid, areas, samples=24
    )
    for key in (
        "S3_near_drop_ppm",
        "S3_far_drop_ppm",
        "S3_near_drop_x",
        "S3_far_drop_x",
        "S3_near_drop_temp_c",
        "S3_far_drop_temp_c",
        "S3_window_1_co2_drop_ppm",
        "S3_window_2_co2_drop_ppm",
        "S3_window_5_co2_drop_ppm",
        "S3_window_6_co2_drop_ppm",
    ):
        assert key in result, key
        assert isinstance(result[key], float), key
    # S6: the time gate is identically 0 at tau = 0, so the field is phi0 exactly.
    assert result["S6_t0_max_error"] == 0.0


def test_all_twelve_loss_terms_use_mean_square(tmp_path, monkeypatch):
    from tests.scalars_support import smoke_room
    from training.train_rans_temperature import reference_scales
    from training.train_scalars_pinn import (
        SCALAR_LOSS_KEYS,
        ConditionedScalarsRFFMLP,
        FrozenFlowBackbone,
        InitialFieldBasis,
        OccupancySpotField,
        compute_loss_terms,
        make_scalar_batch,
        parse_args,
        spot_coords_m,
        wall_normals,
        wall_surface_pool,
    )
    from training import train_scalars_pinn as module

    geometry, grids, fluid = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    flow = FrozenFlowBackbone(flow_path, device="cpu")
    occupancy = OccupancySpotField(spot_coords_m(), grids.domain, fluid)
    cfg = parse_args(["--flow-checkpoint", str(flow_path), "--smoke"])
    pool = wall_surface_pool(grids.mask, fluid, geometry, band=0.04)
    batch = make_scalar_batch(
        cfg,
        geometry,
        grids,
        fluid,
        pool,
        wall_normals(pool, grids.mask),
        np.random.default_rng(5),
    )
    torch.manual_seed(0)
    model = ConditionedScalarsRFFMLP(n_rff=4, width=16, layers=2)
    calls: list[torch.Size] = []
    original = module.mean_square

    def spy(values):
        calls.append(values.shape)
        return original(values)

    monkeypatch.setattr(module, "mean_square", spy)
    losses = compute_loss_terms(
        model, basis, occupancy, flow, batch, cfg, 1.0, batch.window_areas
    )
    expected_calls = int(batch.setup.n_people.shape[0]) * len(SCALAR_LOSS_KEYS)
    assert len(calls) == expected_calls
    assert len(losses) == len(SCALAR_LOSS_KEYS)


def test_audit_reports_the_progress_scenario_bounds(tmp_path):
    from tests.scalars_support import smoke_room
    from training.train_rans_temperature import reference_scales
    from training.train_scalars_pinn import (
        ConditionedScalarsRFFMLP,
        FrozenFlowBackbone,
        InitialFieldBasis,
        audit_scalars_field,
        parse_args,
    )

    geometry, grids, fluid = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    flow = FrozenFlowBackbone(flow_path, device="cpu")
    cfg = parse_args(["--flow-checkpoint", str(flow_path), "--smoke"])
    model = ConditionedScalarsRFFMLP(n_rff=4, width=16, layers=2)
    areas = torch.tensor([p.area for p in geometry.inlets], dtype=torch.float32)
    result = audit_scalars_field(
        model, basis, flow, cfg, geometry, grids, fluid, areas, samples=24
    )
    for key in (
        "S7_co2_min_ppm",
        "S7_temp_min_c",
        "S7_rh_min_pct",
        "S7_rh_max_pct",
        "max_under_co2_ppm",
        "max_under_temp_c",
        "max_rh_violation_pct",
        "S7_pass",
    ):
        assert key in result, key
    assert isinstance(result["S7_pass"], bool)
    # the progress scenario's floors are its own outdoor values: 420 ppm and 16 C
    assert result["max_under_co2_ppm"] == max(0.0, 420.0 - result["S7_co2_min_ppm"])
    assert result["max_under_temp_c"] == max(0.0, 16.0 - result["S7_temp_min_c"])
    assert result["S7_pass"] is (
        result["max_under_co2_ppm"] == 0.0
        and result["max_under_temp_c"] == 0.0
        and result["max_rh_violation_pct"] == 0.0
    )
