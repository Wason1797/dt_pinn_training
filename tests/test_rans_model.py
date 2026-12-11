"""The run contract: what one run depends on, and what the command line may change."""

from training.rans_train import RunConfig, parse_args


def test_defaults_are_the_planned_run():
    cfg = parse_args([])
    assert isinstance(cfg, RunConfig)
    assert cfg.grid_dims == (192, 128, 64)
    assert (cfg.layers, cfg.width, cfg.n_f) == (6, 256, 64)
    assert cfg.window_edges == (0.0, 15.0, 75.0, 300.0)
    assert cfg.inference_every == 10_000
    assert cfg.points_interior == 19_200


def test_smoke_shrinks_everything_but_keeps_the_contract():
    cfg = parse_args(["--smoke"])
    assert cfg.max_iters == 20
    assert cfg.grid_dims == (48, 32, 16)
    assert cfg.points_interior == 600
    assert cfg.inference_every == 20
    assert (cfg.layers, cfg.width, cfg.n_f) == (6, 256, 64)
