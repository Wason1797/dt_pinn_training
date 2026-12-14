"""The run contract: what one run depends on, and what the command line may change."""

import time

from training.rans_train import RunConfig, parse_args, resolve_run_date


def test_defaults_are_the_planned_run():
    cfg = parse_args([])
    assert isinstance(cfg, RunConfig)
    assert cfg.grid_dims == (192, 128, 64)
    assert (cfg.layers, cfg.width, cfg.n_f) == (6, 256, 64)
    assert cfg.window_edges == (0.0, 15.0, 75.0, 300.0)
    assert cfg.inference_every == 10_000
    # 4 800, not the planned 19 200: measured at the real grid, fifteen backward passes over 2 400
    # interior points peak at 14 GB and 4 800 at 21 GB, so the default batch is the largest that fits
    # a 20-25 GB machine, and interior_chunks splits the graph so even that stays bounded
    assert cfg.points_interior == 6_400
    assert cfg.interior_chunks == 4
    assert cfg.points_interior // cfg.interior_chunks == 1_600
    assert cfg.coarse_factor == 0.1875, "the coarse stages must stay at 1 200 points"
    assert round(cfg.points_interior * cfg.coarse_factor) == 1_200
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
