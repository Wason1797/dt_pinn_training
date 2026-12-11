"""One room, one model: a 3D RANS Navier-Stokes PINN conditioned on six window speeds.

Run:
    .venv/bin/python training/rans_train.py --tag baseline
    .venv/bin/python training/rans_train.py --smoke           # 20 steps per stage, tiny batch
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
GEOMETRY_DIR = REPO_ROOT / "geometries"
OUTPUT_ROOT = REPO_ROOT / "outputs"

log = logging.getLogger("rans")


@dataclass(frozen=True)
class RunConfig:
    """Everything one run depends on. Written to ``run_config.json`` and into every checkpoint."""

    # geometry and physics
    geometry_dir: Path = GEOMETRY_DIR
    u_max: float = 5.0              # m/s, the largest speed one window may carry
    nu: float = 1.51e-5             # m^2/s, air at 20 C
    delta_wall: float = 0.12        # m, hard no-slip layer thickness
    delta_frame: float = 0.05       # m, inlet taper at the window frame
    delta_backflow: float = 0.02    # -, backflow indicator width
    # time horizon: three GEOMETRIC windows (section 2.4), one source of truth for every consumer
    window_edges: Tuple[float, float, float, float] = (0.0, 15.0, 75.0, 300.0)
    # distance grid
    grid_dims: Tuple[int, int, int] = (192, 128, 64)
    grid_pad: float = 0.05
    grid_smooth_voxels: float = 1.0
    # network
    n_f: int = 64
    width: int = 256
    layers: int = 6
    fourier_spatial: float = 3.0
    fourier_parameter: float = 0.5
    # sampling (these are the STAGE 2-3 budgets; plan_stages builds stage 1 at the spec's coarse budget)
    batch_mu: int = 8               # parameter vectors per step
    points_interior: int = 19200
    points_per_window: int = 6400   # split over 6 active windows
    points_per_door: int = 3200     # split over 2 doors
    points_ic: int = 3200
    coarse_factor: float = 0.25     # stage 1 runs at this fraction (the spec's 8k budget)
    # optimisation
    lr: float = 5e-4
    lr_decay: float = 0.999947
    beta1: float = 0.9
    beta2: float = 0.999
    grad_clip: float = 10.0
    # loss balancing
    balance_alpha: float = 0.95
    balance_beta: float = 0.99
    balance_temperature: float = 1.0
    balance_enabled: bool = True
    # stage schedule (iterations)
    stage1_w1: int = 80_000
    stage1_w2: int = 40_000
    stage2_w3: int = 50_000
    stage3: int = 120_000
    rar_every: int = 20_000
    rar_pool: int = 100_000
    rar_fraction: float = 0.15
    # artefacts
    inference_every: int = 10_000
    inference_dims: Tuple[int, int, int] = (96, 64, 32)
    plot_every: int = 500
    snapshot_every: int = 20_000
    seed: int = 0
    device: str = "auto"            # auto | cpu | mps | cuda
    tag: str = "rans_ns"
    run_date: str = ""
    max_iters: int = 0              # >0 overrides every stage's length (smoke/ETA runs)
    resume: str = ""                # checkpoint to resume from
    dry_run: bool = False           # build geometry, plots and the mask, then exit
    # provenance
    data_free: bool = True          # no measurement, no CFD: nothing external to validate against


def parse_args(argv: Sequence[str]) -> RunConfig:
    """Command line -> RunConfig. ``--smoke`` is the documented cheap path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="rans_ns", help="output subdirectory name")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--max-iters", type=int, default=0, help="override every stage length")
    parser.add_argument("--resume", default="", help="checkpoint to resume from")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--static-weights", action="store_true", help="disable loss balancing")
    parser.add_argument("--smoke", action="store_true", help="20 iterations, tiny grid and batch")
    parser.add_argument("--dry-run", action="store_true", help="geometry, plots, mask, then exit")
    args = parser.parse_args(list(argv))

    cfg = RunConfig(tag=args.tag, device=args.device, max_iters=args.max_iters,
                    resume=args.resume, seed=args.seed, dry_run=args.dry_run,
                    balance_enabled=not args.static_weights)
    if args.lr is not None:
        cfg = replace(cfg, lr=args.lr)
    if args.smoke:
        cfg = replace(
            cfg, max_iters=cfg.max_iters or 20, grid_dims=(48, 32, 16),
            inference_dims=(32, 24, 12), points_interior=600, points_per_window=120,
            points_per_door=60, points_ic=60, batch_mu=2,
            inference_every=20, plot_every=5, snapshot_every=20, rar_every=10,
            rar_pool=400,
            stage1_w1=20, stage1_w2=20, stage2_w3=20, stage3=20,
        )
    return replace(cfg, run_date=cfg.run_date or time.strftime("%Y-%m-%d"))
