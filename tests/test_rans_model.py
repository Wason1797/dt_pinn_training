"""The run contract: what one run depends on, and what the command line may change."""

import time

import pytest

from training.rans_train import RunConfig, parse_args, resolve_run_date


def test_defaults_are_the_planned_run():
    cfg = parse_args([])
    assert isinstance(cfg, RunConfig)
    assert cfg.grid_dims == (192, 128, 64)
    assert (cfg.layers, cfg.width, cfg.n_f) == (6, 256, 64)
    assert cfg.window_edges == (0.0, 15.0, 75.0, 300.0)
    assert cfg.inference_every == 10_000
    # 10 000 points in ONE graph on a 32 GB machine: measured 19.9 GB peak and 3.98 s/step; 12 800
    # in one graph peaks at 25 GB of the 26.8 GB recommended and thrashes to 9.7 s. Four chunks of
    # 1 600 at 6 400 points was 3.2 GB and 3.6 s/step.
    assert cfg.points_interior == 10_000
    assert cfg.interior_chunks == 1
    assert cfg.points_interior // cfg.interior_chunks == 10_000
    assert cfg.coarse_factor == 0.6, (
        "6000/10000: the coarse stages take the memory headroom the 32 GB machine has"
    )
    assert round(cfg.points_interior * cfg.coarse_factor) == 6_000
    assert cfg.audit_every == 10_000, (
        "the audit runs on a cadence, not at every stage end"
    )
    assert (cfg.floor_windows, cfg.floor_door_flux) == (8.0, 1.0), (
        "the hierarchy is the fix for door/win = 5.97: windows first, doors second"
    )
    assert (cfg.floor_flux, cfg.floor_momentum) == (3.0, 2.0)


def test_smoke_shrinks_everything_but_keeps_the_contract():
    cfg = parse_args(["--smoke"])
    assert cfg.max_iters == 10
    # not 48x32x16: at 0.39 m per voxel the eroded fill is empty and fluid_voxels raises, so the
    # smoke grid is the coarsest one measured to still hold the room
    assert cfg.grid_dims == (96, 64, 32)
    assert cfg.points_interior == 600
    assert cfg.inference_every == 20
    assert (cfg.layers, cfg.width, cfg.n_f) == (6, 256, 64)


def test_the_run_date_is_a_flag_and_a_resume_inherits_it():
    """A resume after midnight wrote a second directory; the run is one run."""
    assert parse_args([]).run_date == "", (
        "the date is resolved in main, not in the parser"
    )
    assert parse_args(["--run-date", "2026-12-13"]).run_date == "2026-12-13"
    assert resolve_run_date("", "2026-12-13") == "2026-12-13"
    assert resolve_run_date("2026-12-14", "2026-12-13") == "2026-12-14"
    assert resolve_run_date("", "") == time.strftime("%Y-%m-%d")


def test_warm_start_is_a_flag_of_its_own_and_excludes_resume():
    """Warm start seeds a new run; resume continues a checkpoint's own stage -- never both."""
    cfg = parse_args(["--warm-start", "outputs/2026-12-14/rans_ns/model_final.pth"])
    assert cfg.warm_start == "outputs/2026-12-14/rans_ns/model_final.pth"
    assert cfg.resume == ""
    assert parse_args([]).warm_start == ""
    assert parse_args([]).resume == ""
    with pytest.raises(SystemExit):
        parse_args(["--resume", "a.pth", "--warm-start", "b.pth"])
