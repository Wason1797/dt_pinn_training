"""Phase 8: the stage plan, the artefacts it writes, checkpoints and the audit."""

from __future__ import annotations

import csv
from functools import lru_cache

import numpy as np
import pyvista as pv
import pytest
import torch
from torch import nn

from training.rans_train import (
    GEOMETRY_DIR,
    LOSS_KEYS,
    MODEL_ARCH,
    FluidMask,
    FourierMLP,
    AuditNumbers,
    Residuals,
    RunConfig,
    Stage,
    SampleConfig,
    audit_field,
    build_grids,
    evaluate,
    export_snapshot,
    fluid_seeds,
    fluid_voxels,
    load_checkpoint,
    load_geometry,
    make_batch,
    parse_args,
    plan_stages,
    plot_losses,
    plot_training_setup,
    reference_scales,
    save_checkpoint,
    scalar_losses,
    stage_keys,
    stage_points,
    to_features,
    warm_start_from,
    write_pvd,
)

DTYPE = torch.float64


@lru_cache(maxsize=1)
def _scene():
    geometry = load_geometry(GEOMETRY_DIR)
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    grids = build_grids(geometry, dims=(96, 64, 32))
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    return geometry, scales, grids, fluid


def _stage(
    label: str = "window 1",
    window: int = 1,
    iterations: int = 10,
    lr: float = 1e-3,
    transient: bool = True,
    parameterised: bool = False,
    points: SampleConfig | None = None,
) -> Stage:
    return Stage(
        label=label,
        window=window,
        iterations=iterations,
        lr=lr,
        transient=transient,
        parameterised=parameterised,
        points=points if points is not None else stage_points(RunConfig())[0],
    )


def _network(
    n_f: int = 8, width: int = 16, layers: int = 2, dtype: torch.dtype = torch.float32
) -> FourierMLP:
    """float32 by default: that is what a run uses, so a checkpoint round trip is an exact one."""
    torch.manual_seed(0)
    return FourierMLP(n_f=n_f, width=width, layers=layers).to(dtype)


# --------------------------------------------------------------------------- the stage plan


def test_the_plan_is_three_windows_then_one_steady_stage():
    stages = plan_stages(RunConfig())
    assert len(stages) == 4
    assert [stage.window for stage in stages] == [1, 2, 3, 0]
    assert [stage.transient for stage in stages] == [True, True, True, False]
    assert all(stage.parameterised for stage in stages), (
        "every stage sees mu: 24 000 steps at mu = 0.5 memorised one point and stage 4 unlearned it"
    )
    assert [stage.iterations for stage in stages] == [12_000, 6_000, 6_000, 8_000]
    assert [stage.lr for stage in stages] == [1e-3, 5e-4, 5e-4, 5e-4]
    assert sum(stage.iterations for stage in stages) == 32_000
    # Weighted to the filling phases rather than to the plan's original 80/40/50/120 ratio: the
    # steady stage inherits the transients' spatial structure, and the transients run coarse at
    # 2.25 s/step against 4.2, so the added steps are the affordable ones. Window 1 carries the +2 000
    # over 10/6/6/8 because it is 0.8 turnovers of the only genuinely unsteady part of the run.
    assert [round(stage.iterations / 32_000, 2) for stage in stages] == [
        0.38,
        0.19,
        0.19,
        0.25,
    ]


def test_only_the_first_stage_runs_at_the_coarse_budget():
    config = RunConfig()
    coarse, fine, steady = stage_points(config)
    assert coarse.n_interior == round(config.points_interior * config.coarse_factor)
    assert coarse.n_per_window == round(config.points_per_window * config.coarse_factor)
    assert fine.n_interior == config.points_interior
    assert steady.n_interior == config.points_interior
    assert coarse.n_ic > 0 and steady.n_ic == 0


def test_every_stage_of_the_plan_carries_the_sealed_term():
    for stage in plan_stages(RunConfig()):
        assert "sealed" in stage_keys(stage)
    transient = stage_keys(plan_stages(RunConfig())[0])
    steady = stage_keys(plan_stages(RunConfig())[3])
    # ten terms in a transient stage: the nine physics terms, the interior slab flux and the door
    # throughflow. The count is pinned to LOSS_KEYS, so adding a term means editing both -- which is
    # the point: a key that never reaches the loss trains nothing.
    assert len(transient) == len(LOSS_KEYS) == 11
    assert "door_flux" in transient
    assert "slab_flux" in transient
    # the steady stage drops exactly the initial-condition term and nothing else
    assert len(steady) == len(transient) - 1 and "ic" not in steady


def test_smoke_overrides_every_length_and_keeps_a_grid_that_can_hold_the_wall():
    config = parse_args(["--smoke"])
    assert [stage.iterations for stage in plan_stages(config)] == [10, 10, 10, 10]
    # 48x32x16 gives a 0.39 m voxel, the eroded fill comes back empty and fluid_voxels raises
    assert config.grid_dims == (96, 64, 32)


def test_a_max_iters_override_applies_to_all_four_stages():
    config = parse_args(["--max-iters", "200"])
    assert [stage.iterations for stage in plan_stages(config)] == [200] * 4


# --------------------------------------------------------------------------- the sealed term


def _residuals(sealed: torch.Tensor | None = None) -> Residuals:
    """The full residual set, with the sealed term only when the test wants one."""
    residuals: Residuals = {
        "momentum": torch.zeros(4, 3, dtype=DTYPE),
        "continuity": torch.zeros(4, dtype=DTYPE),
        "windows": torch.zeros(4, 3, dtype=DTYPE),
        "doors": torch.zeros(4, 3, dtype=DTYPE),
        "flux": torch.zeros(4, dtype=DTYPE),
    }
    if sealed is not None:
        residuals["sealed"] = sealed
    return residuals


def test_the_sealed_term_is_the_mean_velocity_over_the_panes():
    sealed = torch.tensor(
        [[0.3, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=DTYPE,
    )
    assert (
        float(scalar_losses(_residuals(sealed=sealed), _stage())["sealed"])
        == (0.3 + 0.4) / 4
    )


def test_air_through_a_sealed_pane_costs_more_than_still_air():
    still = scalar_losses(_residuals(sealed=torch.zeros(4, 3, dtype=DTYPE)), _stage())
    moving = scalar_losses(
        _residuals(sealed=torch.full((4, 3), 0.1, dtype=DTYPE)), _stage()
    )
    assert float(sum(moving.values())) > float(sum(still.values()))


def test_a_batch_without_closed_points_has_no_sealed_term():
    assert "sealed" not in scalar_losses(_residuals(), _stage())


# --------------------------------------------------------------------------- artefacts


def test_the_loss_plot_is_written_and_a_missing_term_becomes_a_gap(tmp_path):
    history = tmp_path / "loss_history.csv"
    header = (
        ["iteration", "stage", "window", "seconds", "lr", "total", "stage_start"]
        + [f"L_{key}" for key in LOSS_KEYS]
        + [f"w_{key}" for key in LOSS_KEYS]
    )
    with history.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for iteration in (5, 10, 15):
            row = [
                iteration,
                1 if iteration < 15 else 4,
                1,
                1.0,
                5e-4,
                10.0 / iteration,
                int(iteration == 5),
            ]
            row += [1.0 / iteration] * len(LOSS_KEYS)
            if iteration == 15:
                row[6 + LOSS_KEYS.index("ic")] = 0.0  # the steady stage has no ic
            row += [1.0] * len(LOSS_KEYS)
            writer.writerow(row)

    target = tmp_path / "loss.png"
    plot_losses(history, target)
    assert target.exists() and target.stat().st_size > 5_000


def test_an_empty_history_draws_nothing_instead_of_crashing(tmp_path):
    history = tmp_path / "loss_history.csv"
    history.write_text("iteration,total\n")
    plot_losses(history, tmp_path / "loss.png")
    assert not (tmp_path / "loss.png").exists()


def test_a_snapshot_carries_the_seven_physical_arrays(tmp_path):
    geometry, scales, grids, fluid = _scene()
    mask = FluidMask(grids.mask, 0.12).to(torch.float32)
    target = export_snapshot(
        _network(),
        mask,
        scales,
        grids.mask,
        fluid,
        (48, 32, 16),
        np.full((1, 6), 0.5),
        300.0,
        tmp_path / "snap.vtu",
    )
    cloud = pv.read(target)
    assert isinstance(cloud, pv.UnstructuredGrid)
    assert cloud.n_points > 1_000
    for name in (
        "velocity_u",
        "velocity_v",
        "velocity_w",
        "velocity_magnitude",
        "pressure",
        "pressure_pa",
        "eddy_viscosity",
        "time_s",
    ):
        assert name in cloud.point_data, name
    speed: np.ndarray = np.asarray(cloud["velocity_magnitude"], dtype=np.float64)
    pressure_pa: np.ndarray = np.asarray(cloud["pressure_pa"], dtype=np.float64)
    assert float(speed.min()) >= 0.0
    assert float(np.abs(pressure_pa).max()) < 1_000.0, (
        "Pa, not the dimensionless pressure"
    )


def test_the_boundary_budget_is_per_step_not_per_parameter_vector():
    """A stage-4 step carries 8 mu vectors and must still send 6 400 + 3 200 boundary points."""
    geometry, scales, grids, fluid = _scene()
    mask = FluidMask(grids.mask, 0.12).to(torch.float32)
    network = _network()
    config = RunConfig(batch_mu=8)
    stage = plan_stages(config)[3]  # the steady, parameterised stage
    batch = make_batch(
        network,
        mask,
        geometry,
        grids,
        fluid,
        scales,
        stage,
        np.random.default_rng(0),
        None,
    )
    assert batch.windows.shape[0] == 8
    assert batch.windows.shape[1] == 6
    assert batch.windows.shape[0] * batch.windows.shape[1] * batch.windows.shape[
        2
    ] == pytest.approx(6400, rel=0.02)
    assert batch.doors.shape[0] * batch.doors.shape[1] * batch.doors.shape[
        2
    ] == pytest.approx(3200, rel=0.02)


def test_every_tau_draw_in_a_step_carries_the_window_warp():
    """Window 3 spans 12 turnovers, so a uniform tau draw mostly supervises a settled field.

    Every draw of a transient step is warped with the same ``p``: the interior rows, the boundary rows
    and the sealed panes, which are a fourth draw of their own. Leaving the panes uniform while the
    rest are warped supervises them at instants the rest of the batch never visits.
    """
    geometry, scales, grids, fluid = _scene()
    mask = FluidMask(grids.mask, 0.12).to(DTYPE)
    network = _network()

    def batch_for(window: int):
        stage = Stage(
            label="window %d" % window,
            window=window,
            iterations=1,
            lr=5e-4,
            transient=True,
            parameterised=False,
            points=SampleConfig(400, 8, 6, 8),
        )
        return make_batch(
            network,
            mask,
            geometry,
            grids,
            fluid,
            scales,
            stage,
            np.random.default_rng(3),
            None,
        )

    # window 1 is 0.8 turnovers: uniform, so the median draw is 0.5
    assert 0.45 < float(batch_for(1).interior[:, 3].median()) < 0.55
    batch = batch_for(3)
    interior = float(batch.interior[:, 3].median())
    assert interior < 0.30, interior  # p = 3 puts the median at 0.125
    closed = batch.closed
    assert closed is not None
    assert abs(float(closed[:, 3].median()) - interior) < 0.15, (
        float(closed[:, 3].median()),
        interior,
    )


def test_a_float32_network_gets_an_all_float32_batch():
    """The MPS path: one float64 tensor here fails at the first frame_weight_rows subtraction."""
    geometry, scales, grids, fluid = _scene()
    mask = FluidMask(grids.mask, 0.12).to(torch.float32)
    torch.manual_seed(0)
    network = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    stage = plan_stages(RunConfig(batch_mu=2))[
        2
    ]  # window 3: transient, so it carries an IC
    batch = make_batch(
        network,
        mask,
        geometry,
        grids,
        fluid,
        scales,
        stage,
        np.random.default_rng(0),
        None,
    )
    for name in (
        "interior",
        "windows",
        "doors",
        "mu",
        "inward",
        "outward",
        "areas_m2",
        "aperture_low",
        "aperture_high",
        "closed",
    ):
        value = getattr(batch, name)
        assert value is not None and value.dtype == torch.float32, name
    assert batch.initial is not None and batch.initial.dtype == torch.float32


def test_every_run_is_float32_so_a_checkpoint_is_portable():
    from training.rans_train import dtype_for, resolve_device

    assert dtype_for("cpu") == torch.float32
    assert dtype_for("mps") == torch.float32
    assert dtype_for("cuda") == torch.float32
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in {"cpu", "mps", "cuda"}


def test_a_checkpoint_saved_in_float64_loads_as_the_runs_float32(tmp_path):
    """One dtype: the file's float64 tensors come back as float32 and nothing is left mixed."""
    geometry, scales, grids, _ = _scene()
    model, mask = (
        _network(),
        FluidMask(grids.mask, 0.12).to(DTYPE),
    )  # the test's float64 model
    target = save_checkpoint(
        tmp_path / "m.pth", model, mask, RunConfig(), scales, 0, 1, []
    )
    loaded, loaded_mask, _, _ = load_checkpoint(target)
    loaded_weights = dict(loaded.state_dict())
    for name, left in model.state_dict().items():
        assert loaded_weights[name].dtype == torch.float32, name
        assert torch.allclose(
            loaded_weights[name], left.to(torch.float32), atol=1e-6
        ), name
    loaded_values = loaded_mask.values
    assert isinstance(loaded_values, torch.Tensor)
    assert loaded_values.dtype == torch.float32


def test_the_setup_figure_is_drawn_in_a_terminal_and_never_into_a_log(
    tmp_path, monkeypatch
):
    """A run under nohup must not fill its log with escape codes, and a tty must show the picture."""
    from training.rans_train import show_image

    geometry, scales, grids, fluid = _scene()
    mask = FluidMask(grids.mask, 0.12).to(torch.float32)
    figure = export_snapshot(
        _network(),
        mask,
        scales,
        grids.mask,
        fluid,
        (48, 32, 16),
        np.full((1, 6), 0.5),
        300.0,
        tmp_path / "snap.vtu",
    )
    del figure

    class _Terminal:
        def __init__(self) -> None:
            self.written = ""
            self.picture = tmp_path / "progress.png"

        def isatty(self) -> bool:
            return True

        def write(self, text: str) -> int:
            self.written += text
            return len(text)

        def flush(self) -> None:
            return None

    # not a terminal: nothing drawn, no escape codes anywhere
    assert show_image(tmp_path / "missing.png") is False
    assert show_image(tmp_path / "missing.png", enabled=False) is False

    terminal = _Terminal()
    plot_training_setup(
        geometry, scales, np.zeros((1, 3)), grids.mask, terminal.picture
    )
    monkeypatch.setattr("sys.stdout", terminal)
    monkeypatch.setenv(
        "COLORTERM", "truecolor"
    )  # the mode is read from the environment
    # pin a terminal with no graphics protocol, or the assertion depends on where pytest runs
    monkeypatch.setenv("TERM", "xterm-256color")
    for name in (
        "TERM_PROGRAM",
        "KITTY_WINDOW_ID",
        "GHOSTTY_RESOURCES_DIR",
        "REX_CLIENT",
    ):
        monkeypatch.delenv(name, raising=False)
    assert show_image(terminal.picture, width=40) is True
    assert "\x1b[38;2;" in terminal.written, "the picture is ANSI half-blocks"
    assert "\u2580" in terminal.written


def test_the_pvd_lists_the_snapshots_in_time_order(tmp_path):
    target = tmp_path / "flow.pvd"
    write_pvd(
        target,
        [(20.0, "inference/iter_000020.vtu"), (40.0, "inference/iter_000040.vtu")],
    )
    text = target.read_text()
    assert text.index("iter_000020.vtu") < text.index("iter_000040.vtu")
    assert text.count("<DataSet") == 2


# --------------------------------------------------------------------------- checkpoints


def test_a_checkpoint_round_trips_the_weights_the_mask_and_the_config(tmp_path):
    geometry, scales, grids, _ = _scene()
    model, mask = _network(), FluidMask(grids.mask, 0.12).to(torch.float32)
    config = RunConfig(tag="roundtrip", max_iters=20)
    target = save_checkpoint(
        tmp_path / "model.pth", model, mask, config, scales, 1, 42, []
    )

    loaded_model, loaded_mask, loaded_config, payload = load_checkpoint(target)
    for name, left in model.state_dict().items():
        assert torch.equal(left, loaded_model.state_dict()[name]), name
    saved_values, loaded_values = mask.values, loaded_mask.values
    assert isinstance(saved_values, torch.Tensor) and isinstance(
        loaded_values, torch.Tensor
    )
    assert torch.allclose(saved_values, loaded_values)
    saved_origin, loaded_origin = mask.origin, loaded_mask.origin
    assert isinstance(saved_origin, torch.Tensor) and isinstance(
        loaded_origin, torch.Tensor
    )
    assert tuple(loaded_origin.tolist()) == tuple(saved_origin.tolist())
    assert loaded_config.tag == "roundtrip"
    assert loaded_config.grid_dims == config.grid_dims
    assert loaded_config.window_edges == config.window_edges
    assert payload["iteration"] == 42 and payload["stage_index"] == 1


def test_a_stage_checkpoint_starts_the_next_stage_at_step_zero(tmp_path):
    """Resuming from model_stage{k}.pth must begin k+1, not skip it.

    Written the wrong way round -- previous window's frozen model, stage_step equal to this stage's
    length -- resuming ran range(8000, 4000), did nothing, and overwrote the next stage's checkpoint.
    """
    from training.rans_train import finish_stage

    geometry, scales, grids, _ = _scene()
    model, mask = _network(), FluidMask(grids.mask, 0.12).to(torch.float32)
    frozen = finish_stage(
        tmp_path,
        model,
        mask,
        RunConfig(),
        scales,
        index=0,
        iteration=8_000,
        previous_model=None,
    )

    _, _, _, payload = load_checkpoint(tmp_path / "model_stage1.pth")
    assert payload["stage_index"] == 1, "the next stage"
    assert payload["stage_step"] == 0, "at its first step, not at this stage's length"
    assert payload["previous_state"] is not None, "the IC target for the next stage"
    for name, value in frozen.state_dict().items():
        assert torch.equal(payload["previous_state"][name], value), name


def test_a_resumed_model_reproduces_the_field_it_was_saved_with(tmp_path):
    geometry, scales, grids, _ = _scene()
    model, mask = _network(), FluidMask(grids.mask, 0.12).to(torch.float32)
    points = np.array([[7.7, 4.5, 1.5], [3.0, 6.0, 2.0]])
    features = to_features(
        points, np.full((2, 1), 1.0), np.full((2, 6), 0.5), scales
    ).to(torch.float32)

    with torch.no_grad():
        before = evaluate(
            model,
            mask,
            features,
            scales,
            transient=False,
            need_jacobian=False,
            need_laplacian=False,
        ).uvw
    target = save_checkpoint(
        tmp_path / "m.pth", model, mask, RunConfig(), scales, 0, 1, []
    )
    loaded, loaded_mask, _, _ = load_checkpoint(target)
    with torch.no_grad():
        after = evaluate(
            loaded,
            loaded_mask,
            features,
            scales,
            transient=False,
            need_jacobian=False,
            need_laplacian=False,
        ).uvw
    assert torch.allclose(before, after, atol=1e-6)


# --------------------------------------------------------------------------- the audit


class _Blind(nn.Module):
    """Ignores the window speeds: the failure A6 exists to catch."""

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = features[:, 0:1]
        return torch.cat(
            [
                torch.full_like(x, 2.0),
                torch.full_like(x, 0.5),
                torch.full_like(x, 0.1),
                torch.zeros_like(x),
            ],
            dim=1,
        )


class _Listen(nn.Module):
    """Velocity proportional to the mean window speed: a field that does listen."""

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        speed = features[:, 4:].mean(dim=1, keepdim=True) + 0.1
        return torch.cat(
            [speed, speed * 0.5, speed * 0.1, torch.zeros_like(speed)], dim=1
        )


def _audit(behaviour: nn.Module) -> AuditNumbers:
    geometry, scales, grids, fluid = _scene()
    model = _network()
    model.forward = behaviour.forward
    return audit_field(
        model,
        FluidMask(grids.mask, 0.12).to(DTYPE),
        scales,
        geometry,
        grids.mask,
        fluid,
        RunConfig(),
        samples=200,
    )


def test_the_audit_catches_a_parameter_blind_field():
    blind, listening = _audit(_Blind()), _audit(_Listen())
    assert blind["A6_sensitivity_mean"] < 1e-9
    assert listening["A6_sensitivity_mean"] > 0.05


def test_the_audit_reports_every_number_it_promises():
    numbers = _audit(_Listen())
    for key in (
        "A1_flux_ratio",
        "A2_sealed_mask_mean",
        "A2_sealed_mean_speed_ms",
        "A2_sealed_max_speed_ms",
        "A3_quiescent_max_speed",
        "A4_divergence_ratio",
        "A5_wall_slope",
        "A6_sensitivity_mean",
        "A6_sensitivity_min",
        "A7_jet_ratio_mean",
        "A7_jet_ratio_min",
        "A9_door_throughflow_ratio",
        "A8_door0_share",
        "A8_door1_share",
        "A8_door_share_spread",
    ):
        assert key in numbers, key


def test_the_audit_finds_a_wall_layer_to_fit():
    """A5 samples the distance grid, not the eroded fill: the band must contain points."""
    numbers = _audit(_Listen())
    assert numbers["A5_wall_slope"] == numbers["A5_wall_slope"], "A5 came back nan"


def test_the_voxels_and_the_sample_are_drawn_before_the_first_step(tmp_path):
    """The startup picture exists to be *looked at*: the domain, and the points drawn from it.

    Its return value is the check the picture is for -- every sampled point must land on a fluid voxel,
    because the sampler draws inside the domain by construction. A frame mismatch between the points
    and the voxels shows up here and nowhere in a loss curve.
    """
    from training.rans_train import (
        RunConfig,
        build_grids,
        fluid_seeds,
        fluid_voxels,
        load_geometry,
        plot_domain_and_samples,
        sample_interior,
    )

    geometry = load_geometry(RunConfig().geometry_dir)
    grids = build_grids(geometry, dims=(96, 64, 32), pad=0.05, smooth_voxels=1.0)
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    sampled = sample_interior(
        800, grids.domain, fluid, geometry, np.random.default_rng(0)
    )
    out = tmp_path / "domain_and_samples.png"
    on_fluid = plot_domain_and_samples(geometry, grids, fluid, sampled, out, step=0)
    assert out.exists() and out.stat().st_size > 60_000
    assert on_fluid == 1.0, "every sampled point must land on a fluid voxel"


# --------------------------------------------------------------------------- the architecture gate


def test_a_checkpoint_naming_another_architecture_is_refused_by_name(tmp_path):
    """A state dict from another network must fail with a sentence, not a torch size mismatch."""
    geometry, scales, grids, _ = _scene()
    target = save_checkpoint(
        tmp_path / "m.pth",
        _network(),
        FluidMask(grids.mask, 0.12),
        RunConfig(),
        scales,
        0,
        1,
        [],
    )
    payload = torch.load(target, map_location="cpu", weights_only=False)
    assert payload["model_arch"] == MODEL_ARCH, "today's forward pass, named"
    payload["model_arch"] = "some_older_arch"
    torch.save(payload, target)
    with pytest.raises(ValueError, match="some_older_arch"):
        load_checkpoint(target)


def test_a_checkpoint_carries_the_optimizer_and_the_balancer(tmp_path):
    """A resume that restarts from v_t = 0 spends its first steps undoing the last ones."""
    geometry, scales, grids, _ = _scene()
    model = _network()
    optimiser = torch.optim.Adam(model.parameters(), lr=5e-4)
    model.first.weight.grad = torch.ones_like(model.first.weight)
    optimiser.step()
    weights = {"windows": 8.0, "momentum_x": 2.0}
    target = save_checkpoint(
        tmp_path / "m.pth",
        model,
        FluidMask(grids.mask, 0.12),
        RunConfig(),
        scales,
        0,
        1,
        [],
        optimiser=optimiser,
        balancer_weights=weights,
    )
    payload = torch.load(target, map_location="cpu", weights_only=False)
    assert payload["balancer_weights"] == weights
    restored = torch.optim.Adam(model.parameters(), lr=1e-6)
    restored.load_state_dict(payload["optimiser"])
    for key, value in optimiser.state_dict()["state"].items():
        assert torch.equal(
            value["exp_avg"], restored.state_dict()["state"][key]["exp_avg"]
        )


def test_a_checkpoint_reloaded_on_a_device_keeps_the_sealed_panes_there(tmp_path):
    """The mask moved to the device, then sealed_low/high were overwritten with CPU tensors."""
    if not torch.backends.mps.is_available():
        pytest.skip("needs a second device to see the mismatch")
    geometry, scales, grids, _ = _scene()
    model = _network()
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows).to(
        torch.float32
    )
    target = save_checkpoint(
        tmp_path / "model.pth", model, mask, RunConfig(tag="sealed"), scales, 1, 7, []
    )
    _, loaded, _, _ = load_checkpoint(target, device="mps")
    assert loaded.sealed_low.device.type == "mps"
    assert loaded.sealed_high.device.type == "mps"
    # the crash site: a coordinate tensor on the device meeting the two sealed buffers
    coords = torch.zeros(3, 3, device="mps", dtype=torch.float32)
    assert loaded.wall_distance(coords).shape == (3, 1)


def test_a_warm_start_takes_the_weights_and_ignores_the_position(tmp_path):
    """A finished run's checkpoint seeds a new run: weights copied, stage/step/optimiser ignored."""
    geometry, scales, grids, _ = _scene()
    source = _network()
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows).to(
        torch.float32
    )
    optimiser = torch.optim.Adam(source.parameters(), lr=5e-4)
    source.first.weight.grad = torch.ones_like(source.first.weight)
    optimiser.step()
    target = save_checkpoint(
        tmp_path / "model_final.pth",
        source,
        mask,
        RunConfig(tag="source"),
        scales,
        4,
        32_000,
        [],
        optimiser=optimiser,
        balancer_weights={"windows": 8.0},
    )

    torch.manual_seed(3)
    fresh = FourierMLP(n_f=8, width=16, layers=2).to(torch.float32)
    assert any(
        not torch.equal(left, fresh.state_dict()[name])
        for name, left in source.state_dict().items()
    ), (
        "the fresh network must start from different weights for the test to mean anything"
    )
    fresh_mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows).to(
        torch.float32
    )
    model, mask_module = warm_start_from(target, fresh, fresh_mask, scales)
    assert model is fresh and mask_module is fresh_mask
    for name, value in source.state_dict().items():
        assert torch.equal(model.state_dict()[name], value), name
    # the mask already matched this run's grid: verified, not replaced
    fresh_values = fresh_mask.values
    kept_values = mask_module.values
    assert isinstance(fresh_values, torch.Tensor)
    assert isinstance(kept_values, torch.Tensor)
    assert torch.equal(kept_values, fresh_values)


def test_a_warm_start_refuses_another_room_or_network_shape(tmp_path):
    geometry, scales, grids, _ = _scene()
    target = save_checkpoint(
        tmp_path / "model_final.pth",
        _network(),
        FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows).to(
            torch.float32
        ),
        RunConfig(),
        scales,
        4,
        32_000,
        [],
    )

    other_scales = reference_scales(geometry, 4.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    with pytest.raises(ValueError, match="same room and scales"):
        warm_start_from(
            target,
            _network(),
            FluidMask(grids.mask, 0.12).to(torch.float32),
            other_scales,
        )

    wide = FourierMLP(n_f=8, width=32, layers=2).to(torch.float32)
    with pytest.raises(ValueError, match="width"):
        warm_start_from(
            target, wide, FluidMask(grids.mask, 0.12).to(torch.float32), scales
        )
