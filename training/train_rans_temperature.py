"""One room, one model: a 3D thermal RANS Navier-Stokes PINN conditioned on six window speeds.

Run:
    .venv/bin/python training/train_rans_temperature.py --tag thermal
    .venv/bin/python training/train_rans_temperature.py --smoke   # 10 steps per stage at 96x64x32
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import math
import signal
import sys
import time
import hashlib
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import (
    Any,
    Dict,
    Generic,
    List,
    Literal,
    Mapping,
    Sequence,
    Tuple,
    TypeVar,
    TypedDict,
    overload,
)

import numpy as np
import pyvista as pv
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
GEOMETRY_DIR = REPO_ROOT / "geometries"
OUTPUT_ROOT = REPO_ROOT / "outputs"

log = logging.getLogger("rans")

FLOOR_ENERGY = 0.5
FLOOR_WINDOWS_T = 2.0
FLOOR_WALLS_T = 0.25
FLOOR_CONTINUITY = 2.0
FLOOR_WINDOWS = 2.0
FLOOR_MOMENTUM = 0.5
# momentum_z alone pays for Ri_0 (theta - theta_room); ft4 held it at 0.9-0.95 unaided while
# the A13 probe residual equalled -buoyancy. Floors sum to 10.0 + 1.0 = 11.0 < 13 steady keys.
FLOOR_MOMENTUM_Z = 1.5
FLOOR_FLUX = 0.75
FLOOR_DOOR_FLUX = 0.25
FLOOR_SLAB_FLUX = 0.75


@dataclass(frozen=True)
class RunConfig:
    """Everything one run depends on. Written to ``run_config.json`` and into every checkpoint."""

    # geometry and physics
    geometry_dir: Path = GEOMETRY_DIR
    u_max: float = 5.0  # m/s, the largest speed one window may carry
    nu: float = 1.51e-5  # m^2/s, air at 20 C
    # thermal physics (10 C to 40 C)
    t_min: float = 10.0
    t_max: float = 40.0
    t_ref_kelvin: float = 298.15  # 25 C reference for beta = 1 / T_0
    gravity: float = 9.81
    pr_laminar: float = 0.71
    pr_turbulent: float = 0.85
    # thermal sampling / loss weights
    wall_band: float = 0.04  # m, near-wall lattice band for walls_t
    points_walls: int = 1600  # sampled near-wall thermal nodes per step
    floor_energy: float = FLOOR_ENERGY
    floor_windows_t: float = FLOOR_WINDOWS_T
    floor_walls_t: float = FLOOR_WALLS_T
    delta_wall: float = 0.12  # m, hard no-slip layer thickness
    delta_frame: float = 0.05  # m, inlet taper at the window frame
    # time horizon: three GEOMETRIC windows (section 2.4), one source of truth for every consumer
    window_edges: Tuple[float, float, float, float] = (0.0, 15.0, 75.0, 300.0)
    # distance grid
    grid_dims: Tuple[int, int, int] = (192, 128, 64)
    grid_pad: float = 0.05
    # 1.0, not 1.5. Raising it to 1.5 does soften the derivative jumps (smoke A5 0.9745 -> 1.6042)
    # but it drags the nearest wall into the inlet apertures at the production lattice: the worst
    # aperture-centre mask goes 0.9508 -> 0.9282 at 192x128x64, and assert_patch_is_open requires
    # > 0.95, so every production run aborts with "the opening was not cut". The 96x64x32 smoke grid
    # cannot see it, which is why the change looked safe there.
    grid_smooth_voxels: float = 1.0  # voxels of Gaussian smoothing on the wall distance
    # network
    n_f: int = 128
    width: int = (
        320  # 5 x 64-aligned for Metal GEMM tiles; 636 745 trainable parameters
    )
    layers: int = 5
    # Fixed two-band Gaussian random Fourier features: sigma 1.0 carries the bulk circulation,
    # sigma 4.0 the inlet jets, the door throat and the vertical shear across dz~ = 0.405.
    # A trainable uniform [-3, 3] lift was free to shrink every active frequency to zero.
    fourier_scales: Tuple[float, ...] = (1.0, 4.0)
    # sampling (these are the STAGE 2-3 budgets; plan_stages builds stage 1 at the spec's coarse budget)
    batch_mu: int = 8  # parameter vectors per step
    # 10 250 points in ONE graph: 10 000 measured at 19.9 GB peak and 3.98 s/step on a 32 GB machine
    # (recommended max 26.8 GB), so +2.5 % for the 250 extra bulk points is ~20.4 GB; 12 800 in one
    # graph peaks at 25 GB and thrashes to 9.7 s. The old 6 400 in 4 chunks of 1 600 was 3.2 GB and
    # 3.6 s/step at half the points.
    # 8,800 interior points (coarse 5,280): measured on the 32 GB M1 Pro (MPS) production grid at
    # width 256 with interior_chunks=1, 10,250 points peaked at 27.7 GB process footprint, above the
    # 26.8 GB recommended MPS limit; 8,800 peaked at 25.4 GB. At the v9 width 384 that single
    # graph no longer fit: measured 2026-12-23 on the 192x128x64 lattice, chunks 1 ran the
    # coarse stages at 3.7-4.0 s/step but the first fine stage (8,800 points) pushed the 32 GB
    # machine into swap (2.9 GB swapped, >35 s/step, no step completed in 4 min); chunks 2 peaked
    # at 19.1 GB (peak memory footprint, /usr/bin/time -l) with 4.2-4.6 s/step coarse and
    # ~6.2 s/step fine. v10 (320 wide, 5 layers) returns to 1 -- see the interior_chunks note below.
    points_interior: int = 8_800
    points_per_window: int = 6400  # split over 6 active windows
    points_per_door: int = 3200  # split over 2 doors
    points_per_slab: int = 256  # per plane, per mu vector -- see make_batch
    # 6 150 coarse points (10 250 x 0.6): 6 000 measured at 2.57 s/step and 12.6 GB peak, against
    # 1 875 / 3.9 GB at the old 0.1875 -- memory was the only thing that fraction was sparing
    coarse_factor: float = 0.6
    # v10: width 320 x 5 layers, single graph at the fine budget (8 800 points). Measured
    # 2026-12-23 on the 192x128x64 grid (32 GB M1 Pro, MPS, --max-iters 30, tag rans_v10_bench):
    # peak memory footprint 21.95 GB (/usr/bin/time -l), 0 swaps, stage 1-2 2.3-2.5 s/step,
    # stages 3-4 (fine budget + 1 320 RAR anchors) 4.5-6.1 s/step, 120 steps in 405 s. It fits
    # the 42 GB M5 and this 32 GB machine. chunks = 1 restores the exact full-batch causal
    # weights (accumulate_step's chunk-local note); 2 stays the fallback if a machine swaps.
    interior_chunks: int = 1
    # optimisation
    lr: float = 3e-4  # stages 2-4
    lr_window1: float = 5e-4  # stage 1
    lr_decay: float = 0.999947
    beta1: float = 0.9
    beta2: float = 0.999
    grad_clip: float = 10.0
    # loss balancing
    balance_alpha: float = 0.95
    balance_beta: float = 0.99
    balance_temperature: float = 1.0
    balance_enabled: bool = True
    floor_continuity: float = FLOOR_CONTINUITY  # minimum weight; 0 disables the floor
    floor_windows: float = FLOOR_WINDOWS  # ABOVE door_flux: the inlets must deliver before the doors may pass air
    floor_momentum: float = (
        FLOOR_MOMENTUM  # momentum held 4.6 % of the total with no floor at all
    )
    floor_momentum_z: float = FLOOR_MOMENTUM_Z  # z momentum only: the buoyancy residual had no weight behind it
    floor_flux: float = (
        FLOOR_FLUX  # on the q_ref-normalised statement; 0.0 was a floor on a dead term
    )
    floor_door_flux: float = FLOOR_DOOR_FLUX  # was 3.0 against an imposed inflow the windows could not deliver
    floor_slab_flux: float = FLOOR_SLAB_FLUX
    # warm-started thermal schedule: 8k + 4k + 4k + 4k = 20k steps (v8 global time; the first 15 s is
    # replayed in every later stage so no stage can overwrite the filling)
    stage1_w1: int = 8_000
    stage1_w2: int = 4_000
    stage2_w3: int = 4_000
    stage3: int = 4_000
    # Per-stage viscosity floors. All zero: the target equation is the one with 1/Re_0. Raise one only
    # on a measurement, and expect it to show up in run_config.json.
    nu_floor_w1: float = 0.0
    nu_floor_w2: float = 0.0
    nu_floor_w3: float = 0.0
    nu_floor_steady: float = 0.0
    # RAR: wired into stages 3 and 4 (see `score_points` in `main`). 1 000 on the stage-local step
    # gives 6 + 8 = 14 refreshes across those two stages -- `range(0, 6000)` runs 0..5999, so stage 3
    # fires at 0..5 000 and stage 4 at 0..7 000. The old 20 000 with a steady-stage guard fired zero
    # times in a 32 000-step run: every multiple of 20 000 lands inside a transient stage.
    rar_every: int = 1_000
    # 16 000, not 100 000: the interior residual engine holds fifteen backward passes, measured at
    # ~2.8 GB per 1 000 points in float32, so a 100 000-point pool in one graph is 280 GB. Scored in
    # chunks of n_interior // interior_chunks this peaks at ~4.5 GB, the graph a step already holds.
    rar_pool: int = 16_000
    rar_fraction: float = 0.15
    # artefacts
    inference_every: int = 10_000
    audit_every: int = (
        10_000  # A1-A8 cost seconds; at every 10k they are noise, at every stage
    )
    # end on a 30k schedule they are a fifth of the run's wall clock
    progress_every: int = (
        5_000  # conditions + prediction plot, so the field can be watched
    )
    inference_dims: Tuple[int, int, int] = (96, 64, 32)
    log_every: int = 10  # the console line: the only sign of life at 4 s/step
    plot_every: int = 500
    snapshot_every: int = 20_000
    seed: int = 0
    device: str = "auto"  # auto | cpu | mps | cuda
    terminal_images: bool = (
        True  # draw the conditions and progress figures in the terminal
    )
    terminal_panels: int = (
        1  # 1 = the whole figure (an overview); 3 = one panel at a time
    )
    terminal_protocol: str = (
        "auto"  # auto | kitty | iterm | blocks (see scripts/show_image.py)
    )
    tag: str = "rans_temperature"
    run_date: str = ""
    max_iters: int = 0  # >0 overrides every stage's length (smoke/ETA runs)
    resume: str = ""  # checkpoint to resume from
    # a fresh run whose weights start in another run's checkpoint: stage 1, iteration 0, new
    # optimiser/scheduler/balancer/history. --resume continues that checkpoint's stage instead.
    warm_start: str = ""
    dry_run: bool = False  # build geometry, plots and the mask, then exit
    # provenance
    data_free: bool = (
        True  # no measurement, no CFD: nothing external to validate against
    )


def resolve_run_date(given: str, saved: str = "") -> str:
    """``--run-date`` wins, then the checkpoint's own date, then today.

    Resuming past midnight used to write ``outputs/<tomorrow>/<tag>``: a second loss history, a
    second launch.log and a second set of stage checkpoints, with nothing on disk saying the two
    directories are one run. Resolved in ``main``, not in ``parse_args``, because the inheritance
    needs a checkpoint that has already been opened.
    """
    return given or saved or time.strftime("%Y-%m-%d")


def parse_args(argv: Sequence[str]) -> RunConfig:
    """Command line -> RunConfig. ``--smoke`` is the documented cheap path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tag", default="rans_temperature", help="output subdirectory name"
    )
    parser.add_argument(
        "--device", default="auto", choices=("auto", "cpu", "mps", "cuda")
    )
    parser.add_argument(
        "--max-iters", type=int, default=0, help="override every stage length"
    )
    parser.add_argument("--resume", default="", help="checkpoint to resume from")
    parser.add_argument(
        "--warm-start",
        default="",
        help="checkpoint whose weights seed a new run (stage 1, fresh optimiser; not a resume)",
    )
    parser.add_argument(
        "--run-date",
        default="",
        help="outputs/<run-date>/<tag>; a resume inherits the checkpoint's date unless given",
    )
    parser.add_argument(
        "--lr", type=float, default=None, help="uniform learning rate for all stages"
    )
    parser.add_argument(
        "--interior-chunks",
        type=int,
        default=1,
        help="split interior autograd graph into N chunks (default 1: the v10 5x320 graph fits the 42 GB M5; 2 is the fallback if a machine swaps)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--static-weights", action="store_true", help="disable loss balancing"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="10 iterations per stage, tiny grid and batch (the cheap contract check)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="geometry, plots, mask, then exit"
    )
    parser.add_argument(
        "--no-terminal-images",
        action="store_true",
        help="keep the figures on disk instead of drawing them in the terminal",
    )
    parser.add_argument(
        "--terminal-panels",
        type=int,
        default=1,
        choices=(1, 2, 3),
        help="draw the whole figure (1, default) or one panel at a time (3)",
    )
    parser.add_argument(
        "--image-protocol",
        default="auto",
        choices=("auto", "kitty", "iterm", "blocks"),
        help="how to draw: a graphics protocol, or ANSI blocks",
    )
    args = parser.parse_args(list(argv))
    if args.resume and args.warm_start:
        parser.error(
            "--resume continues the checkpoint's own stage; --warm-start seeds a new run. "
            "Pick one."
        )

    cfg = RunConfig(
        tag=args.tag,
        device=args.device,
        max_iters=args.max_iters,
        resume=args.resume,
        warm_start=args.warm_start,
        seed=args.seed,
        interior_chunks=max(1, int(args.interior_chunks)),
        dry_run=args.dry_run,
        run_date=args.run_date,
        balance_enabled=not args.static_weights,
        terminal_images=not args.no_terminal_images,
        terminal_panels=int(args.terminal_panels),
        terminal_protocol=str(args.image_protocol),
    )
    if args.lr is not None:
        cfg = replace(cfg, lr=args.lr, lr_window1=args.lr)
    if args.smoke:
        cfg = replace(
            # 96x64x32, not 48x32x16: a 0.39 m voxel cannot resolve the 0.12 m wall layer, and the
            # eroded fill comes back empty at that size (fluid_voxels raises rather than silently
            # returning nothing). 96x64x32 is the coarsest grid measured to hold the room.
            cfg,
            max_iters=cfg.max_iters or 10,
            grid_dims=(96, 64, 32),
            inference_dims=(48, 32, 16),
            points_interior=600,
            points_per_window=120,
            points_per_door=60,
            points_per_slab=64,
            points_walls=64,
            batch_mu=2,
            inference_every=20,
            progress_every=20,
            plot_every=5,
            log_every=5,
            snapshot_every=20,
            rar_every=10,
            audit_every=40,
            rar_pool=400,
            stage1_w1=10,
            stage1_w2=10,
            stage2_w3=10,
            stage3=10,
        )
    return cfg


# ---------------------------------------------------------------------------
# Geometry (spec 2.1-2.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Patch:
    """One opening: where it is, which way it faces, how big its **aperture** is, and its plane."""

    name: str  # "window_1", "door_2"
    kind: str  # "inlet" | "closed_wall" | "outlet"
    body: pv.PolyData  # the STL body it came from
    axis: int  # axis the opening is normal to (1 = y here)
    side: float  # +1 on the high-coordinate face of `axis`, -1 on the low one
    low: Tuple[float, float, float]  # the opening body's rectangle, in metres
    high: Tuple[float, float, float]
    plane: float  # the coordinate along `axis` where the fluid meets the opening
    inset: float  # in-plane margin shared by the cut, the sampling and the taper
    area: float  # m^2, the APERTURE (body rectangle minus 2*inset on each axis)

    @property
    def aperture_low(self) -> np.ndarray:
        """Body low, pushed in by ``inset`` on the in-plane axes: where the wall is actually cut."""
        low = np.array(self.low, dtype=np.float64)
        for axis in range(3):
            if axis != self.axis:
                low[axis] += self.inset
        return low

    @property
    def aperture_high(self) -> np.ndarray:
        """Body high, pulled in by ``inset`` on the in-plane axes."""
        high = np.array(self.high, dtype=np.float64)
        for axis in range(3):
            if axis != self.axis:
                high[axis] -= self.inset
        return high

    @property
    def centre(self) -> np.ndarray:
        """Centre of the aperture, on ``plane``."""
        centre = 0.5 * (self.aperture_low + self.aperture_high)
        centre[self.axis] = self.plane
        return centre

    @property
    def outward_normal(self) -> np.ndarray:
        """Unit normal pointing out of the room: ``e_axis * side``. Used by the doors and Test 6."""
        normal = np.zeros(3, dtype=np.float64)
        normal[self.axis] = self.side
        return normal

    @property
    def inward_normal(self) -> np.ndarray:
        """Unit normal pointing into the room: ``-e_axis * side``. Used by the inlets and the jets."""
        return -self.outward_normal

    def box(self, margin: float = 0.05) -> Tuple[float, ...]:
        """(x0, x1, y0, y1, z0, z1): the aperture in-plane, the body extent ± margin along the normal.

        The inset lives in the aperture, not here, so the cut, ``sample_patch``, ``frame_weight``
        and ``area`` are all the same rectangle by construction. Separate insets are how a 2 cm ring
        of uncut wall ends up inside the patch, where ``ell ~ 0`` and the inlet target is not zero.
        """
        low = self.aperture_low
        high = self.aperture_high
        bounds: List[float] = []
        for axis in range(3):
            if axis == self.axis:
                bounds += [self.low[axis] - margin, self.high[axis] + margin]
            else:
                bounds += [float(low[axis]), float(high[axis])]
        return tuple(bounds)


@dataclass(frozen=True)
class Geometry:
    room: pv.PolyData  # RoomVolume.stl, the fluid envelope (INTACT: the domain)
    mask_surface: (
        pv.PolyData
    )  # the envelope with the eight openings clipped out (the mask)
    walls: pv.PolyData  # RoomVolume_Walls.stl, all 10 bodies
    closed_windows: Tuple[Patch, Patch]
    inlets: Tuple[Patch, ...]  # exactly 6
    doors: Tuple[Patch, ...]  # exactly 2
    bounds: Tuple[float, ...]  # (x0,x1,y0,y1,z0,z1)


def split_windows(windows_stl: pv.PolyData) -> List[pv.PolyData]:
    """The 8 window bodies, sorted west -> east by centroid x."""
    return sorted(
        list(windows_stl.split_bodies()), key=lambda body: float(body.center[0])
    )


def patch_from_body(
    body: pv.PolyData,
    name: str,
    kind: str,
    room_bounds: Sequence[float],
    inset: float = 0.02,
) -> Patch:
    """The aperture of one opening, the plane the fluid crosses it on, and its normals.

    The thin axis of the body's bounding box is the opening's normal axis; the side comes from which
    side of the room the body sits on.

    ``plane`` is the **fluid-facing face**: the low face when the opening sits on the high-coordinate
    side of the room (``side > 0``) and the high face when it sits on the low side (``side < 0``).
    Measured, that is 8.836 m for the windows (the glass, 0.32 m inside the envelope's 9.155 plane)
    and +0.095 m for the doors (the inner threshold). The door case is the one that goes wrong if it
    is not spelled out: a door body spans y = [-0.003, +0.095], so its *low* face is the outer skin
    of the prism, and a patch there sits on the envelope boundary with the wall lip in the way
    (measured mask mean 0.63) instead of in the doorway mouth (0.78).

    ``area`` is the aperture, ``(high - low - 2*inset)`` over the in-plane axes, because that is the
    rectangle the clip cuts, the sampler fills and the flux integral weights.
    """
    b = body.bounds
    spans = np.array([b[1] - b[0], b[3] - b[2], b[5] - b[4]], dtype=np.float64)
    axis = int(np.argmin(spans))
    mid = 0.5 * (b[2 * axis] + b[2 * axis + 1])
    room_mid = 0.5 * (room_bounds[2 * axis] + room_bounds[2 * axis + 1])
    side = 1.0 if mid >= room_mid else -1.0
    in_plane = [a for a in range(3) if a != axis]
    low = np.array([b[2 * a] for a in range(3)], dtype=np.float64)
    high = np.array([b[2 * a + 1] for a in range(3)], dtype=np.float64)
    aperture = np.prod([high[a] - low[a] - 2.0 * inset for a in in_plane])
    if aperture <= 0.0:
        raise ValueError(f"{name}: degenerate aperture, area {aperture}")
    plane = float(low[axis] if side > 0 else high[axis])
    return Patch(
        name=name,
        kind=kind,
        body=body,
        axis=axis,
        side=side,
        low=tuple(low),
        high=tuple(high),
        plane=plane,
        inset=float(inset),
        area=float(aperture),
    )


def partition_openings(
    windows_stl: pv.PolyData,
    doors_stl: pv.PolyData,
    room: pv.PolyData,
    drop_from_ends: int = 1,
) -> Tuple[Tuple[Patch, Patch], Tuple[Patch, ...], Tuple[Patch, ...]]:
    """8 windows -> 2 closed end windows + 6 active inlets; 2 doors. All normals computed.

    The two outermost window bodies are kept as solid panels by name (``window_0``, ``window_7``),
    not by position, so the patch names survive a re-export that reorders the STL bodies.
    """
    bodies = split_windows(windows_stl)
    if len(bodies) - 2 * drop_from_ends < 1:
        raise ValueError(
            f"cannot drop {drop_from_ends} bodies from each end of {len(bodies)} windows"
        )
    bounds = room.bounds
    closed = tuple(
        patch_from_body(bodies[i], f"window_{i}", "closed_wall", bounds)
        for i in list(range(drop_from_ends))
        + list(range(len(bodies) - drop_from_ends, len(bodies)))
    )
    inlets = tuple(
        patch_from_body(bodies[i], f"window_{i}", "inlet", bounds)
        for i in range(drop_from_ends, len(bodies) - drop_from_ends)
    )
    door_bodies = sorted(
        list(doors_stl.split_bodies()), key=lambda body: float(body.center[0])
    )
    doors = tuple(
        patch_from_body(body, f"door_{j}", "outlet", bounds)
        for j, body in enumerate(door_bodies)
    )
    return closed, inlets, doors


def cut_openings(
    room: pv.PolyData, openings: Sequence[Patch], margin: float = 0.05
) -> pv.PolyData:
    """The envelope with each opening's aperture removed, by exact box clipping.

    ``clip_box(box, invert=True)`` keeps everything *outside* the box: VTK clips the crossing
    triangles, so the hole has exactly the box's edges and surviving cells are untouched. The box is
    ``Patch.box`` — the aperture, grown by ``margin`` along the normal to cover both envelope layers
    (pocket back at y~8.85 and wall at y~9.0, measured).
    """
    surface = room
    for patch in openings:
        surface = surface.clip_box(patch.box(margin), invert=True)
    return surface.extract_surface(algorithm="dataset_surface")


def sealed_quad(patch: Patch) -> pv.PolyData:
    """A one-face cap over an opening's aperture, on its plane. Used to seal a closed pane."""
    low = patch.aperture_low
    high = patch.aperture_high
    corners = []
    for first in (low, high):
        for second in (0.0, 1.0):
            corner = np.asarray(patch.centre, dtype=np.float64)
            in_plane = [axis for axis in range(3) if axis != patch.axis]
            corner[in_plane[0]] = first[in_plane[0]]
            corner[in_plane[1]] = low[in_plane[1]] + second * (
                high[in_plane[1]] - low[in_plane[1]]
            )
            corners.append(corner)
    # a quad over the four corners, in order around the rectangle
    points = np.array([corners[0], corners[1], corners[3], corners[2]])
    return pv.PolyData(points, faces=np.array([4, 0, 1, 2, 3]))


def load_geometry(geometry_dir: Path) -> Geometry:
    """Read the four STLs, partition, cut the mask surface, validate. Logs the manifest."""
    geometry_dir = Path(geometry_dir)
    room = pv.read(geometry_dir / "RoomVolume.stl")
    walls = pv.read(geometry_dir / "RoomVolume_Walls.stl")
    windows = pv.read(geometry_dir / "Windows.stl")
    doors = pv.read(geometry_dir / "Doors.stl")

    closed, inlets, door_patches = partition_openings(windows, doors, room)
    if len(inlets) != 6 or len(door_patches) != 2 or len(closed) != 2:
        raise RuntimeError(
            f"expected 6 inlets / 2 doors / 2 closed panels, got "
            f"{len(inlets)} / {len(door_patches)} / {len(closed)}"
        )

    mask_surface = cut_openings(room, list(inlets) + list(door_patches))
    # The two closed end panels are NOT openings: they are sealed panes. Cutting only the eight
    # openings leaves the envelope's own window pocket exposed behind each closed pane, 0.1-0.16 m
    # away, where the mask reads 0.68 and the network can blow air straight through a sealed wall --
    # measured, uvw ~0.35 on window_0 with random weights. Their own bodies are appended to the mask
    # surface as caps, which drops the mask there to exactly 0.000.
    # A flat quad at the aperture plane, not the whole window body: inside the prism the distance to
    # the nearest triangle is ~0.1 m (the back face), so the interpolated mask *at* the pane reads
    # 0.4-0.6 and the sealed panel leaks. A plane gives |y - plane|, which is 0 exactly where the
    # fluid meets it.
    caps = pv.merge([sealed_quad(patch) for patch in closed])
    if not isinstance(mask_surface, pv.PolyData):
        mask_surface = mask_surface.extract_surface(algorithm="dataset_surface")
    mask_surface = mask_surface.merge(caps, inplace=False)
    if not isinstance(mask_surface, pv.PolyData):
        mask_surface = mask_surface.extract_surface(algorithm="dataset_surface")
    geometry = Geometry(
        room=room,
        mask_surface=mask_surface,
        walls=walls,
        closed_windows=closed,
        inlets=inlets,
        doors=door_patches,
        bounds=tuple(float(value) for value in room.bounds),
    )

    def area(mesh: pv.PolyData) -> float:
        return float(np.asarray(mesh.compute_cell_sizes(area=True)["Area"]).sum())

    log.info(
        "geometry: room %d cells / %.2f m2, mask %d cells / %.2f m2",
        room.n_cells,
        area(room),
        mask_surface.n_cells,
        area(mask_surface),
    )
    for patch in closed + inlets + door_patches:
        log.info(
            "  %-9s %-11s plane %7.3f  area %6.4f m2  centre (%.3f, %.3f, %.3f)",
            patch.name,
            patch.kind,
            patch.plane,
            patch.area,
            *patch.centre,
        )
    return geometry


# ---------------------------------------------------------------------------
# Distance grid (Phase 3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DistanceGrid:
    """|d_wall| at the nodes of a uniform grid, metres, plus the geometry to place it."""

    values: np.ndarray  # (nx, ny, nz) float32, >= 0
    origin: Tuple[float, float, float]
    spacing: Tuple[float, float, float]

    @property
    def dims(self) -> Tuple[int, int, int]:
        return (
            int(self.values.shape[0]),
            int(self.values.shape[1]),
            int(self.values.shape[2]),
        )


@dataclass(frozen=True)
class Grids:
    """The two fields a run needs, and they must not be confused with each other."""

    domain: DistanceGrid  # envelope INTACT   -> which voxels are fluid (T-15)
    mask: DistanceGrid  # envelope CUT      -> what the wall mask sees (T-16)


def build_distance_grid(
    surface: pv.PolyData,
    dims: Tuple[int, int, int] = (192, 128, 64),
    pad: float = 0.05,
    smooth_voxels: float = 1.0,
    lattice: Tuple[Sequence[float], Sequence[float]] | None = None,
) -> DistanceGrid:
    """Exact point-to-triangle |d| on the nodes, Gaussian-smoothed, re-clamped to 0 on the surface.

    VTK's implicit-distance filter gives the magnitude and is fast (3 s for 1.5 M nodes). The
    orientation of this export is inconsistent, so the sign is discarded on purpose: the mask only
    ever needs ``tanh(|d| / delta_wall)``, which is 0 on the surface either way.

    ``lattice`` pins origin and spacing so a second grid lands on the same nodes as the first.
    """
    if lattice is None:
        lo = np.array(surface.bounds[::2], dtype=np.float64)
        hi = np.array(surface.bounds[1::2], dtype=np.float64)
        margin = pad * (hi - lo)
        lo, hi = lo - margin, hi + margin
        spacing = (hi - lo) / (np.array(dims, dtype=np.float64) - 1.0)
    else:
        lo = np.asarray(lattice[0], dtype=np.float64)
        spacing = np.asarray(lattice[1], dtype=np.float64)
    dims = (int(dims[0]), int(dims[1]), int(dims[2]))
    probe = pv.ImageData(dimensions=dims, spacing=tuple(spacing), origin=tuple(lo))
    raw = np.asarray(
        probe.compute_implicit_distance(surface)["implicit_distance"], dtype=np.float64
    )
    # VTK hands back ImageData point data with x varying fastest, so a flat array of length
    # nx*ny*nz is (nz, ny, nx) in C order. reshape(dims) scrambles the room on all three axes.
    raw = (
        np.abs(raw).reshape((dims[2], dims[1], dims[0])).transpose(2, 1, 0)
    )  # (nx, ny, nz)
    # Half the LARGEST spacing, not the smallest, and only when the field was blurred.
    #
    # A node can sit half a cell from a wall along ANY axis, so a 0.5*min(spacing) threshold leaves
    # walls whose normal is the coarse axis unclamped. Measured on this export at 192x128x64: the
    # nearest node to the west and east walls is 0.0284 m away against a 0.0274 m threshold, so it
    # escaped the clamp, kept a blurred |d| of 0.075 m, and both the flood fill and the wall mask
    # treated those two walls as 45 % open (ell = tanh(0.075/0.12) = 0.554). The fill walked out of
    # the building: 494.5 m3 of fluid against a 444.8 m3 bounding box.
    #
    # The clamp belongs to the blur. With smooth_voxels = 0 the distance is exact, and zeroing a node
    # 4 cm from a wall would thicken the no-slip layer for nothing -- the domain grid is exactly that
    # unsmoothed case (see build_grids).
    #
    # Measured, this does not disturb the apertures: assert_patch_is_open returns identical centre and
    # core numbers under 0.5*min and 0.5*max (window_3 0.951/0.873 under both, doors 0.999/0.921).
    if smooth_voxels > 0.0:
        on_surface = raw < 0.5 * float(np.max(spacing))
        smoothed = ndimage.gaussian_filter(
            raw, sigma=float(smooth_voxels), mode="nearest"
        )
        smoothed[on_surface] = 0.0
    else:
        smoothed = raw
    return DistanceGrid(
        values=np.asarray(smoothed, dtype=np.float32),
        origin=tuple(float(v) for v in lo),
        spacing=tuple(float(v) for v in spacing),
    )


def build_grids(
    geometry: Geometry,
    dims: Tuple[int, int, int] = (192, 128, 64),
    pad: float = 0.05,
    smooth_voxels: float = 1.0,
) -> Grids:
    """Both grids on the same lattice, so a voxel index means the same place in either one.

    The domain is **not** smoothed. It answers one question -- is this node free air -- and a blur
    only makes it answer wrongly, by lifting the kink at a sub-voxel wall above the passable
    threshold. The mask is a different job: a smooth tanh profile whose second derivative the
    Laplacian needs, so it keeps the smoothing and the on-surface clamp. ``lattice=`` guarantees both
    land on the same nodes.
    """
    domain = build_distance_grid(geometry.room, dims, pad, smooth_voxels=0.0)
    mask = build_distance_grid(
        geometry.mask_surface,
        dims,
        pad,
        smooth_voxels,
        lattice=(domain.origin, domain.spacing),
    )
    return Grids(domain=domain, mask=mask)


def save_grids(grids: Grids, path: Path) -> None:
    """Cache both fields, so a resume does not rebuild them (~12 MB at 192x128x64)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        domain_values=grids.domain.values,
        mask_values=grids.mask.values,
        domain_origin=np.asarray(grids.domain.origin),
        domain_spacing=np.asarray(grids.domain.spacing),
    )


def load_grids(path: Path) -> Grids:
    with np.load(Path(path)) as data:
        origin = tuple(float(v) for v in data["domain_origin"])
        spacing = tuple(float(v) for v in data["domain_spacing"])
        domain = DistanceGrid(
            values=data["domain_values"], origin=origin, spacing=spacing
        )
        mask = DistanceGrid(values=data["mask_values"], origin=origin, spacing=spacing)
    return Grids(domain=domain, mask=mask)


def save_potential_basis(basis: np.ndarray, grid: DistanceGrid, path: Path) -> None:
    """Cache the (n_windows, nx, ny, nz, 3) basis with the lattice it was solved on."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        basis=np.asarray(basis, dtype=np.float32),
        origin=np.asarray(grid.origin),
        spacing=np.asarray(grid.spacing),
        dims=np.asarray(grid.dims),
    )


def load_potential_basis(path: Path, grid: DistanceGrid) -> np.ndarray:
    """Read a cached basis, refusing one solved on a different lattice or of another shape."""
    with np.load(Path(path)) as data:
        basis = data["basis"]
        origin = tuple(float(v) for v in data["origin"])
        spacing = tuple(float(v) for v in data["spacing"])
    if not np.allclose(origin, grid.origin, atol=1e-6) or not np.allclose(
        spacing, grid.spacing, atol=1e-9
    ):
        raise ValueError(
            f"{path} was solved on a different lattice (origin {origin}, spacing {spacing}) than "
            f"this mask (origin {tuple(grid.origin)}, spacing {tuple(grid.spacing)})"
        )
    if tuple(basis.shape) != (6, *grid.dims, 3):
        raise ValueError(
            f"{path} basis shape {basis.shape} does not match dims {grid.dims}"
        )
    return np.asarray(basis, dtype=np.float32)


def potential_basis_record(
    basis: np.ndarray, grid: DistanceGrid, faces_per_window: Sequence[int]
) -> Dict[str, object]:
    """The manifest entry: version, dims, sha256 and the faces each window captured."""
    digest = hashlib.sha256(
        np.ascontiguousarray(basis, dtype=np.float32).tobytes()
    ).hexdigest()
    return {
        "version": POTENTIAL_BASIS_VERSION,
        "dims": list(grid.dims),
        "shape": list(basis.shape),
        "sha256": digest,
        "faces_per_window": [int(value) for value in faces_per_window],
        "boundary_conditions": {
            "windows": "neumann inflow profile tanh(d_edge/delta_frame) at U_max/U_ref",
            "doors": "dirichlet phi = 0 (uniform outlet pressure at the impulsive start)",
            "walls": "neumann 0",
        },
    }


def _vec3(values: np.ndarray) -> Tuple[float, float, float]:
    """First three components as the fixed-length tuple the geometry records declare."""
    floats = [float(v) for v in values]
    return (floats[0], floats[1], floats[2])


def _aperture_specs(geometry: Geometry, scales: Scales) -> Tuple[List[Any], List[Any]]:
    """(window specs, door specs) for the potential solver from the geometry patches.

    ``Any`` because ``ApertureSpec`` is imported lazily (the trainer runs as a script with
    ``training/`` on ``sys.path``, so ``training.potential_flow`` is not importable at module load).
    """
    from training.potential_flow import ApertureSpec

    u_tilde = float(scales.u_max) / float(scales.u_ref)
    windows = [
        ApertureSpec(
            kind="window",
            axis=patch.axis,
            side=float(patch.side),
            plane=float(patch.plane),
            aperture_low=_vec3(patch.aperture_low),
            aperture_high=_vec3(patch.aperture_high),
            speed_tilde=u_tilde,
            delta_frame=float(scales.delta_frame),
        )
        for patch in geometry.inlets
    ]
    doors = [
        ApertureSpec(
            kind="door",
            axis=patch.axis,
            side=float(patch.side),
            plane=float(patch.plane),
            aperture_low=_vec3(patch.aperture_low),
            aperture_high=_vec3(patch.aperture_high),
        )
        for patch in geometry.doors
    ]
    return list(windows), list(doors)


def build_potential_basis(
    geometry: Geometry, grids: Grids, fluid: np.ndarray, scales: Scales
) -> Tuple[np.ndarray, List[int]]:
    """(basis (6, nx, ny, nz, 3), faces per window): one solve per inlet, tapered BC, doors phi = 0."""
    from training.potential_flow import build_face_tables, solve_potential_basis

    windows, doors = _aperture_specs(geometry, scales)
    tables = build_face_tables(
        fluid, grids.mask.origin, grids.mask.spacing, windows, doors
    )
    basis = solve_potential_basis(
        fluid, grids.mask.origin, grids.mask.spacing, windows, doors
    )
    return basis, list(tables.faces_per_window)


def load_or_build_potential_basis(
    geometry: Geometry, grids: Grids, fluid: np.ndarray, scales: Scales, path: Path
) -> Tuple[np.ndarray, List[int]]:
    """The cached basis when present and on the same lattice, else solve it and write the cache."""
    from training.potential_flow import build_face_tables, solve_potential_basis

    windows, doors = _aperture_specs(geometry, scales)
    tables = build_face_tables(
        fluid, grids.mask.origin, grids.mask.spacing, windows, doors
    )
    faces = list(tables.faces_per_window)
    if Path(path).exists():
        try:
            return load_potential_basis(path, grids.mask), faces
        except ValueError as error:
            log.warning("potential basis cache rejected (%s); rebuilding", error)
    basis = solve_potential_basis(
        fluid, grids.mask.origin, grids.mask.spacing, windows, doors
    )
    save_potential_basis(basis, grids.mask, path)
    return basis, faces


def fluid_seeds(geometry: Geometry, inset: float = 0.3) -> List[np.ndarray]:
    """Where to start the flood fill: the room centre, and each opening stepped into the room.

    A patch centre sits *on* the wall plane, where the distance is zero and the node is impassable.
    Stepping 0.3 m along ``inward_normal`` lands in fluid by construction, which is what lets
    ``fluid_voxels`` demand a passable node with no search radius at all: a point outside the room
    then fails loudly instead of quietly adopting the room from a neighbouring voxel.
    """
    seeds = [np.asarray(geometry.room.center, dtype=np.float64)]
    for patch in geometry.inlets + geometry.doors:
        seeds.append(patch.centre + inset * patch.inward_normal)
    return seeds


def fluid_voxels(
    grid: DistanceGrid, seeds: Sequence[Sequence[float] | np.ndarray]
) -> np.ndarray:
    """Boolean (nx, ny, nz): the free region a seed can reach without crossing the surface.

    Nodes closer than half a voxel to the wall are impassable, so a fill started inside the room
    cannot enter a column (it would have to cross the column's own wall, where the distance is zero).
    Seeded from the room centre AND from every opening's centre, so a second enclosed space that an
    opening touches is included too.

    This replaces any inside/outside test: the export's winding is inconsistent, so an
    orientation-based test answers *outside* for a mid-room point (§2.3).

    **The threshold is half the largest spacing, and the fill is 6-connected.** Those two together are
    what make the domain leak-proof, and the measurement below is why. The impassable set used to be
    ``> 0.5 * min(spacing)`` followed by a one-voxel erosion: the threshold left pinholes in the two
    walls whose normal is the coarse axis (the nearest node sat 0.0284 m from a 0.0274 m threshold),
    the erosion closed them, and because ``binary_erosion`` defaults to ``border_value=0`` it also
    zeroed the first and last plane on every axis — so the ``touches`` guard below could never fire.
    Measured on this export with that scheme, the fill walked out of the building: x reached
    -0.627 m against a west wall at 0.058 m, for 494.5 m3 of fluid against a 444.8 m3 bounding box,
    i.e. 0.811 of the grid where the room can hold at most 0.730.

    With the threshold at ``0.5 * max(spacing)`` and 6-connectivity no erosion is needed and none is
    applied: 91.8 % -> 96.3 % of the true section at 192x128x64, ``touches`` False at both grids, every
    seed labelled. Do not restore 27-connectivity: measured at this same threshold it escapes again
    (575.7 m3, a 57.43 m2 section, ``touches`` True), because the IVT bound holds per axis and a
    diagonal step can hop a surface between two nodes that are both further than half a cell from it.

    A domain that still touches the bounding box means the fill escaped, and that raises instead of
    being trained on.
    """
    # 6-connectivity, not 27, and no erosion on top.
    #
    # The IVT argument that makes the threshold exact is per-axis: a surface separating two
    # 6-adjacent nodes leaves at least one of them within 0.5*spacing[axis] <= 0.5*max(spacing) of it,
    # so that node is impassable and the fill cannot cross. A diagonal step breaks the argument --
    # measured with 27-connectivity even at this threshold, the fill escaped: 575.7 m3 of fluid, a
    # 57.43 m2 section, and `touches` True.
    #
    # The old binary_erosion was there to close the pinholes that 0.5*min(spacing) left in the walls,
    # and it made the `touches` guard below unreachable, because it defaults to border_value=0 and
    # zeroed the first and last plane on every axis. With 0.5*max(spacing) every wall plane carries an
    # impassable node, so the erosion only removes a second layer and costs real volume: measured
    # 44.52 m2 of section with it against 46.72 m2 without (192x128x64), and 39.23 against 43.53
    # (96x64x32), `touches` False either way and every seed labelled.
    conn6 = ndimage.generate_binary_structure(3, 1)
    passable = grid.values > 0.5 * float(np.max(grid.spacing))
    labels, count = ndimage.label(passable, structure=conn6)
    wanted: set[int] = set()
    dims = np.array(grid.dims)
    for seed in seeds:
        index = np.round(
            (np.asarray(seed, dtype=np.float64) - np.array(grid.origin))
            / np.array(grid.spacing)
        ).astype(int)
        index = np.clip(index, 0, dims - 1)
        label = int(labels[tuple(int(v) for v in index)])
        if label == 0:
            raise RuntimeError(
                f"seed {tuple(float(v) for v in seed)} is not inside any free region"
            )
        wanted.add(label)

    room = np.isin(labels, sorted(wanted))
    if count and not room.any():
        raise RuntimeError("flood fill produced an empty domain")
    touches = (
        room[0].any()
        or room[-1].any()
        or room[:, 0].any()
        or room[:, -1].any()
        or room[:, :, 0].any()
        or room[:, :, -1].any()
    )
    if touches:
        raise RuntimeError(
            "the flood fill reached the bounding box: the envelope leaked. The fill cannot be "
            "trusted as the fluid domain -- build a finer grid or raise the impassable threshold."
        )
    return room


class FluidMask(nn.Module):
    """``ell(x) = tanh(d_wall(x) / delta_wall)``, with ``d_wall`` trilinearly interpolated.

    The interpolation is differentiable, so the mask contributes to ``d(mask)/dx`` and therefore to
    the residual (the gate set measures exactly that). ``grid_sample`` needs coordinates in [-1, 1]
    with ``align_corners=True``; the transform is a buffer so a checkpoint rebuilds it exactly.

    **The volume is stored transposed, and that is not cosmetic.** A 5-D volume is
    ``(N, C, D, H, W)`` while the last axis of the sampling grid is ``(x, y, z)`` = ``(W, H, D)``, so
    storing ``values`` as ``(nx, ny, nz)`` would map the query's ``x`` onto the ``nz`` axis. Measured
    on a synthetic ``(4, 5, 6)`` volume holding ``100*i + 10*j + k``: the direct layout returns
    **201.67** at node (1, 2, 3) where the value is **123.0**, and the transposed layout returns
    123.0 exactly. A symmetric test volume hides this; a room 15.5 x 9.2 x 3.1 m does not.
    """

    def __init__(
        self,
        grid: DistanceGrid,
        delta_wall: float,
        closed_windows: Sequence[Patch] = (),
        potential_basis: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        volume = torch.as_tensor(grid.values, dtype=torch.float32).permute(
            2, 1, 0
        )  # (nz, ny, nx)
        self.register_buffer(
            "values", volume[None, None]
        )  # (1, 1, nz, ny, nx): W=nx, H=ny
        self.register_buffer("origin", torch.tensor(grid.origin, dtype=torch.float32))
        self.register_buffer("spacing", torch.tensor(grid.spacing, dtype=torch.float32))
        self.register_buffer(
            "dims", torch.tensor(grid.dims, dtype=torch.float32)
        )  # (nx, ny, nz)
        self.delta_wall = float(delta_wall)
        # The two permanently closed panes, as degenerate boxes: in-plane the aperture, collapsed to
        # the aperture plane along the normal. A soft tanh mask cannot seal a panel that falls
        # between two node rows (A2 read 0.0449 at 192x128x64), so the sampled distance is capped by
        # the exact point-to-rectangle distance instead. Doing it here rather than by shrinking
        # delta_wall keeps the open inlets untouched: the window recess wall is 0.143 m away, and
        # any global shift drops the aperture peak under the 0.95 openness floor.
        if closed_windows:
            lows = np.stack([patch.aperture_low for patch in closed_windows])
            highs = np.stack([patch.aperture_high for patch in closed_windows])
            for row, patch in enumerate(closed_windows):
                lows[row, patch.axis] = patch.plane
                highs[row, patch.axis] = patch.plane
            self.register_buffer(
                "sealed_low", torch.as_tensor(lows, dtype=torch.float32)
            )
            self.register_buffer(
                "sealed_high", torch.as_tensor(highs, dtype=torch.float32)
            )
        else:
            self.register_buffer("sealed_low", torch.zeros((0, 3), dtype=torch.float32))
            self.register_buffer(
                "sealed_high", torch.zeros((0, 3), dtype=torch.float32)
            )
        # Impulsive-start potential flow, one field per window at mu_k = 1, sampled exactly like the
        # wall distance. 113 MB at 192x128x64, so it is a buffer on the mask (which the checkpoint
        # already stores) rather than a second module to pass around.
        if potential_basis is not None:
            basis = torch.as_tensor(np.asarray(potential_basis), dtype=torch.float32)
            if basis.ndim != 5 or basis.shape[1:] != tuple(grid.dims) + (3,):
                raise ValueError(
                    "potential_basis must be (n_windows, nx, ny, nz, 3) on the mask lattice, "
                    f"got {tuple(basis.shape)} for dims {tuple(grid.dims)}"
                )
            volume = basis.permute(0, 4, 3, 2, 1).reshape(
                1, 3 * basis.shape[0], *reversed(grid.dims)
            )
            self.register_buffer("potential_basis", volume)
        else:
            self.register_buffer(
                "potential_basis", torch.zeros((0,), dtype=torch.float32)
            )

    def wall_distance(self, coords: torch.Tensor) -> torch.Tensor:
        """(N, 3) metres in (x, y, z) -> (N, 1) metres. Same axis order as ``dims``/``spacing``."""
        unit = (coords - self.origin.to(coords.dtype)) / (
            (self.dims.to(coords.dtype) - 1.0) * self.spacing.to(coords.dtype)
        )
        sample = (2.0 * unit - 1.0).reshape(1, 1, 1, -1, 3)
        values = F.grid_sample(
            self.values.to(coords.dtype),
            sample,
            mode="bilinear",
            align_corners=True,
            padding_mode="border",
        )
        # No sub-voxel deadband here, and the numbers are why. Subtracting one does seal the two
        # closed panes exactly (mean mask 0.067 -> 0.000 at 192x128x64), but the window apertures sit
        # in a recess whose nearest wall is only 0.143 m away, so the same shift drops their peak
        # mask from 0.975 to 0.949 -- under the 0.95 floor assert_patch_is_open enforces, and the run
        # aborts. Half a voxel is far worse: it costs the inlet mean 22 % at 192 and 58 % at 96.
        # The panes are sealed instead by the cap quads, the explicit "sealed" velocity term and the
        # exact distance below.
        distance = values.reshape(-1, 1).clamp_min(0.0)
        sealed_low = _buffer(self, "sealed_low")
        if sealed_low.shape[0] > 0:
            low = sealed_low.to(distance.dtype).unsqueeze(0)  # (1, K, 3)
            high = _buffer(self, "sealed_high").to(distance.dtype).unsqueeze(0)
            diff = coords.unsqueeze(1) - torch.minimum(
                torch.maximum(coords.unsqueeze(1), low), high
            )
            squared = (diff * diff).sum(dim=-1)  # (N, K)
            # NOT .norm(dim=-1): on a sealed pane coords == clamped exactly, so squared == 0 and
            # d/dx ||0|| is 0/0 -> NaN in backward. The pane the term exists to silence is the one
            # point where the naive norm's gradient is undefined, and a NaN there poisons the step.
            # torch.where keeps 0.0 forward and a finite 0.0 derivative backward.
            each = torch.where(
                squared > 0.0,
                squared.clamp_min(1e-24).sqrt(),
                torch.zeros_like(squared),
            )
            distance = torch.minimum(distance, each.min(dim=1, keepdim=True).values)
        return distance

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.wall_distance(coords) / self.delta_wall)

    def potential_velocity(
        self, coords: torch.Tensor, mu: torch.Tensor
    ) -> torch.Tensor:
        """(N, 3) metres + (N, 6) mu -> (N, 3) dimensionless u_pot(x; mu) = sum_k mu_k u_pot^(k)(x).

        Zero when the mask carries no basis and at mu = 0 (the zero-drive room stays exact).
        """
        basis = _buffer(self, "potential_basis")
        if basis.numel() == 0:
            return torch.zeros_like(coords)
        origin = _buffer(self, "origin").to(coords.dtype)
        dims = _buffer(self, "dims").to(coords.dtype)
        spacing = _buffer(self, "spacing").to(coords.dtype)
        unit = (coords - origin) / ((dims - 1.0) * spacing)
        sample = (2.0 * unit - 1.0).reshape(1, 1, 1, -1, 3)
        values = F.grid_sample(
            basis.to(coords.dtype),
            sample,
            mode="bilinear",
            align_corners=True,
            padding_mode="border",
        )  # (1, 3K, 1, 1, N)
        n_windows = basis.shape[1] // 3
        per_window = values.reshape(n_windows, 3, -1).permute(2, 0, 1)  # (N, K, 3)
        return (mu.to(coords.dtype).unsqueeze(-1) * per_window).sum(dim=1)


# ---------------------------------------------------------------------------
# Sampling (Phase 4)
# ---------------------------------------------------------------------------

JET_HALF_ANGLE = np.deg2rad(16.0)  # half angle of the jet cone
DOOR_RADIUS = 3.0  # m, the ball around a door centre
EDGE_BAND = 0.15  # m, how far in-plane from an opening's perimeter
INTERIOR_MIX: Tuple[float, float, float, float] = (
    3250 / 10250,
    3500 / 10250,
    2500 / 10250,
    1000 / 10250,
)
"""bulk / jet / door / edge shares of the interior batch.

The same 3 000 / 3 500 / 2 500 / 1 000 split as before, plus 250 points for the bulk: at the default
10 250-point stage that is 3 250 bulk, 3 500 jet, 2 500 door, 1 000 edge, and at the 6 150-point
coarse stage 1 950 / 2 100 / 1 500 / 600. The bulk is the only stratum that covers the quiescent
corners -- the top-left corner behind the closed pane is 5.6 % of the fluid and holds 168 of the
3 000 bulk points, its uniform share -- and the jets already fit to A7 0.99. Uniform over the fluid:
no corner-specific points."""
EDGE_DEPTH = (
    0.10,
    0.40,
)  # m, how far off the plane -- measured, see the note in `edges`

# The jet's reach is not a constant: `sample_interior` measures it from the inlet plane to the
# fluid's far wall. A 5 m cone stopped at y = 3.84 m and left the four metres in front of the doors
# -- where 30 % of the mass disappears -- with no jet-stratum points at all.

DOOR_PLANE_Y = (
    0.0946  # m, the plane the two doors sit on (`patch.centre[1]` of this export)
)
THROAT_DEPTH = 0.15  # m, how far upstream of it the sixth slab plane sits
SLAB_POSITIONS_Y: Tuple[float, ...] = (
    7.5,
    5.5,
    3.5,
    1.5,
    0.45,
    DOOR_PLANE_Y + THROAT_DEPTH,
)
"""The interior y-planes the slab-flux residual integrates over, in metres.

Four of them span the room and a fifth sits 0.35 m upstream of the door threshold. The sixth is
inside the doorway contraction, `DOOR_PLANE_Y + THROAT_DEPTH` = 0.2446 m: measured on the 20 000-step
field, 20 % of the inflow -- 4.55 m3/s -- disappears between y = 0.48 and the door plane, downstream
of the fifth plane, where only the unnormalised global flux term was left to object.

That value is the physical one, not the snapped one. `sample_slab_planes` takes the nearest grid
plane: on the production grid (origin_y -0.471, dy 0.0794) it is j = 9 at y = 0.2433; on the smoke
grid (dy 0.1601) it is j = 4 at y = 0.1690, the lowest plane the eroded fill holds.
"""

# ---------------------------------------------------------------------------
# Global time coordinate (v8): one monotone network time for the whole horizon
# ---------------------------------------------------------------------------
# The three transient windows share ONE time coordinate instead of a reset local tau. With one
# f(x, mu, s) the window-1 initial condition (rest, theta_room at s = 0) and the handoff from window 2
# (the developed field at the join) sit at different values of s, so they no longer contradict each
# other -- the old reset tau made them the same input and the field collapsed to the steady state.
# s(t) = ln(1 + t / t0) / ln(1 + T / t0) puts the three regimes in ~1/3 of the input each:
#   [0, 15] s -> s in [0, 0.3372], [15, 75] s -> [0.3372, 0.6745], [75, 300] s -> [0.6745, 1].
# Changing LOG_TIME_T0_S or RAMP_TIME_S changes what the time column means: bump MODEL_ARCH.
TIME_HORIZON_S = 300.0
LOG_TIME_T0_S = 5.0
RAMP_TIME_S = 1.0  # THERMAL start-up gate g(t) = tanh(t / 1 s) on the temperature mix
CORRECTION_RAMP_RATE = (
    4.0  # per unit s: g_c(s) = 1 - exp(-4 s); 0 at s = 0, 0.9817 at s = 1
)
_LOG_TIME_DENOM = math.log(1.0 + TIME_HORIZON_S / LOG_TIME_T0_S)  # ln(61) = 4.1109

# One row per stage: (physical seconds low, high, share of the stage's draws, warp power on the
# local fraction in physical seconds). low == high is a single instant (the steady t = 300 s slice).
# Every stage after the first replays the first 15 s so a later stage cannot overwrite the filling.
StageTimeStratum = Tuple[float, float, float, float]
STAGE_TIME_MIX: Tuple[Tuple[StageTimeStratum, ...], ...] = (
    ((0.0, 15.0, 1.0, 1.0),),
    ((15.0, 75.0, 0.60, 2.0), (0.0, 15.0, 0.40, 1.0)),
    ((75.0, 300.0, 0.55, 3.0), (15.0, 75.0, 0.15, 2.0), (0.0, 15.0, 0.30, 1.0)),
    ((300.0, 300.0, 0.65, 1.0), (15.0, 300.0, 0.10, 1.0), (0.0, 15.0, 0.25, 1.0)),
)
# Physical time a stage's exported .vtu snapshot is taken at (window 1..4).
STAGE_SNAPSHOT_S: Tuple[float, ...] = (15.0, 75.0, 300.0, 300.0)
# The three times the progress figure draws.
PROGRESS_TIMES_S: Tuple[float, ...] = (0.0, 10.0, 300.0)
# RAR scores the pool at the end of window 1 and at the steady instant.
RAR_SCORE_TIMES_S: Tuple[float, ...] = (15.0, 300.0)
# Causal time weighting of the four TIME-DERIVATIVE interior PDE terms (momentum x/y/z, energy):
# the residual of a later time bin is weighted by
#   w_m = max(CAUSAL_WEIGHT_FLOOR, exp(-eps * sum_{k<m} L_k / (M_pop * CAUSAL_LOSS_REF)))
# where M_pop is the number of populated bins (stage 1 samples s in [0, 0.337], so most of the
# 16 bins are empty there) and CAUSAL_LOSS_REF is the momentum/energy MSE at which late-time bins
# unlock toward 1.0.
# Calibrated on rans_dynamic_1 (2026-12-23): the old reference 1e-3 sat 20-120x below the real
# residual MSEs (continuity 6.5e-2-1.2e-1, momentum_y 1e-2-2e-2) and every bin after the first
# underflowed to zero (min_w_causal = 0.0000 on all 1 772 lines). 5e-3 with epsilon 0.5-1.5
# unlocks the late bins once the early bins reach ~2e-3 and the floor 0.15 keeps them at no less
# than 15 % of the weight at worst. continuity is NOT causally weighted: incompressibility is an
# instantaneous constraint, and a bin-0-only continuity term was the A4 = 4.34 failure.
# Do NOT normalise by the bins' own mean: that makes the exponent scale-free, so equal residuals
# of any size give w_m = exp(-epsilon m) and stage 4's steady rows never unlock (review finding:
# 7e-30 % of the interior gradient on the 5 931 steady points).
CAUSAL_BINS = 16
CAUSAL_LOSS_REF = 5e-3  # target momentum/energy MSE where the late-time causal weights unlock toward 1.0
CAUSAL_WEIGHT_FLOOR = 0.15  # no populated bin is ever weighted below this
CAUSAL_EPSILON_BY_STAGE: Tuple[float, ...] = (0.5, 1.0, 1.5, 1.0)
CAUSAL_TERM_KEYS: Tuple[str, ...] = ("momentum_x", "momentum_y", "momentum_z", "energy")
"""The four causally weighted interior terms. continuity is deliberately not one of them."""
CAUSAL_FLOOR_WARNING_STEPS = 200
"""Consecutive steps with the minimum weight on the floor before main() warns."""


@overload
def global_time_s(t_seconds: torch.Tensor) -> torch.Tensor: ...


@overload
def global_time_s(t_seconds: float | np.ndarray) -> np.ndarray: ...


def global_time_s(
    t_seconds: float | np.ndarray | torch.Tensor,
) -> np.ndarray | torch.Tensor:
    """Physical seconds in [0, TIME_HORIZON_S] -> the network time s in [0, 1]."""
    if isinstance(t_seconds, torch.Tensor):
        return torch.log1p(t_seconds / LOG_TIME_T0_S) / _LOG_TIME_DENOM
    return (
        np.log1p(np.asarray(t_seconds, dtype=np.float64) / LOG_TIME_T0_S)
        / _LOG_TIME_DENOM
    )


def physical_time_s(s_value: torch.Tensor) -> torch.Tensor:
    """Inverse of global_time_s: the network time s in [0, 1] -> physical seconds."""
    return LOG_TIME_T0_S * torch.expm1(s_value * _LOG_TIME_DENOM)


def startup_ramp_from_s(s_value: torch.Tensor) -> torch.Tensor:
    """g(t(s)) = tanh(t(s) / RAMP_TIME_S): 0 at s = 0 (exact rest IC), 1 by s ~ 0.42 (t = 5 s)."""
    return torch.tanh(physical_time_s(s_value) / RAMP_TIME_S)


def correction_gate(s_value: torch.Tensor) -> torch.Tensor:
    """g_c(s) = 1 - exp(-CORRECTION_RAMP_RATE * s): 0 at s = 0, so the correction vanishes at t = 0.

    v9 gates the rotational velocity correction with this instead of the tanh: the total velocity is
    ell * (u_pot + q_gate * g_c * correction), which is the potential flow at s = 0 and no longer
    zero. Reaches 0.9817 at s = 1 (t = 300 s); the last 1.8 % is absorbed by the correction head.
    """
    return 1.0 - torch.exp(-CORRECTION_RAMP_RATE * s_value)


def ds_dt_tilde(s_value: torch.Tensor, scales: Scales) -> torch.Tensor:
    """ds/d(t~) so that d/d(t~) = (d/ds) * ds_dt_tilde, with t~ = t * u_ref / l_ref.

    d/ds [ln(1 + t/t0)/ln(1 + T/t0)] = t0 / ((t0 + t) ln(1 + T/t0)) and t0 + t = t0 exp(s ln(...)):
    ds/dt~ = 1 / (ln(1 + T/t0) * t0~ * exp(s ln(1 + T/t0))), t0~ = t0 * u_ref / l_ref.
    """
    t0_tilde = LOG_TIME_T0_S * float(scales.u_ref) / float(scales.l_ref)
    return 1.0 / (_LOG_TIME_DENOM * t0_tilde * torch.exp(s_value * _LOG_TIME_DENOM))


def _warped_seconds(
    rng: np.random.Generator, count: int, low: float, high: float, power: float
) -> np.ndarray:
    """(count, 1) physical seconds inside [low, high], density ~ (t - low)**(1/power - 1)."""
    if high <= low:
        return np.full((count, 1), float(low))
    return float(low) + (float(high) - float(low)) * (
        rng.random((count, 1)) ** float(power)
    )


def sample_stage_time_s(
    stage: Stage, count: int, rng: np.random.Generator
) -> np.ndarray:
    """(count, 1) network times drawn from ``STAGE_TIME_MIX[stage.window - 1]``."""
    strata = STAGE_TIME_MIX[stage.window - 1]
    shares = np.array([row[2] for row in strata], dtype=np.float64)
    which = rng.choice(len(strata), size=count, p=shares / shares.sum())
    seconds = np.zeros((count, 1), dtype=np.float64)
    for index, (low, high, _share, power) in enumerate(strata):
        picked = which == index
        if picked.any():
            seconds[picked] = _warped_seconds(rng, int(picked.sum()), low, high, power)
    return np.asarray(global_time_s(seconds), dtype=np.float64).reshape(count, 1)


def stage_vector_times_s(
    stage: Stage, batch_mu: int, rng: np.random.Generator
) -> np.ndarray:
    """(batch_mu, 1) one network time per parameter vector, stratified over the stage's strata.

    Vector 0 is pinned to the first stratum (the stage's own time) and vector 1 to the last (the
    earliest replay) whenever the stage has more than one stratum and batch_mu >= 2, so every batch
    carries both a current-time and a replay-time boundary/flux statement; the flux, door and slab
    rows of one vector then share one instant and q_in(ramp) is consistent with them.
    """
    strata = STAGE_TIME_MIX[stage.window - 1]
    count = int(batch_mu)
    shares = np.array([row[2] for row in strata], dtype=np.float64)
    which = rng.choice(len(strata), size=count, p=shares / shares.sum())
    if len(strata) > 1 and count >= 2:
        which[0] = 0
        which[1] = len(strata) - 1
    seconds = np.zeros((count, 1), dtype=np.float64)
    for index, (low, high, _share, power) in enumerate(strata):
        picked = which == index
        if picked.any():
            seconds[picked] = _warped_seconds(rng, int(picked.sum()), low, high, power)
    return np.asarray(global_time_s(seconds), dtype=np.float64).reshape(count, 1)


@dataclass(frozen=True)
class SampleConfig:
    """How many of what, per step."""

    n_interior: int
    n_per_window: int  # per active window, per mu vector
    n_per_door: int  # per door, per mu vector
    # The global flux term reuses the window and door BC points -- the mass-flux residual is their
    # surface integral, so no separate batch is needed. The SLAB flux does need its own points: it is
    # an interior statement (four y-planes must each carry the inflow), and interior points are not
    # otherwise sampled per plane.
    n_per_slab: int = 0
    slab_positions_y: Tuple[float, ...] = SLAB_POSITIONS_Y
    n_walls: int = 0


@dataclass(frozen=True)
class InteriorSample:
    """The interior batch and what it actually turned out to be, not what it was asked to be."""

    points: np.ndarray  # (n, 3) metres, all inside the fluid
    stratum: np.ndarray  # (n,) "bulk" | "jet" | "door" | "edge"
    mix: Dict[str, float]  # the realised fractions, for the stage log


def _in_plane_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Two unit vectors spanning the plane perpendicular to ``normal``."""
    axis = int(np.argmax(np.abs(normal)))
    helper = np.zeros(3)
    helper[(axis + 1) % 3] = 1.0
    first = np.cross(normal, helper)
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    return first, second / np.linalg.norm(second)


def _in_fluid(grid: DistanceGrid, fluid: np.ndarray, points: np.ndarray) -> np.ndarray:
    index = np.round(
        (np.asarray(points, dtype=np.float64) - np.array(grid.origin))
        / np.array(grid.spacing)
    ).astype(int)
    index = np.clip(index, 0, np.array(grid.dims) - 1)
    return fluid[tuple(index.T)]


def sample_interior(
    n: int,
    grid: DistanceGrid,
    fluid: np.ndarray,
    geometry: Geometry,
    rng: np.random.Generator,
    mix: Tuple[float, float, float, float] = INTERIOR_MIX,
) -> InteriorSample:
    """(n, 3) metres inside the fluid, stratified as the spec requires.

    31.7 % uniform over the fluid voxels, 34.1 % inside the six inlet jet cones (16 deg half angle,
    out to the far wall), 24.4 % within 3 m of a door centre on the room side, 9.8 % within 0.15 m of
    an inlet or door perimeter **in-plane** and 0.10-0.40 m off its plane. The mix is the 30/35/25/10
    split of the measured volumes at full reach on 192x128x64 -- jet 45.3 %, door ball 19.9 %, edge
    band 0.5 %, bulk 49.1 % -- with 250 extra points in the bulk (see ``INTERIOR_MIX``), so
    jet/door/bulk get 0.75x / 1.23x / 0.65x of their shares. The door ball takes parity **plus**
    because the measured defect is entirely in y < 3, which is its region; the bulk is quiescent,
    which is why it used to be the one that paid.

    That last band is measured, not chosen: the domain is the eroded fill, so it starts about one
    voxel inside every wall, and a point 0.05 m below the glass plane is in the rind the erosion
    removed -- measured, the edge stratum delivered 0.4 % of its share instead of 10 % before the
    normal offset was moved out of the rind. Every stratum is drawn with generous over-sampling and
    then filtered to the fluid; anything that cannot deliver its share after that is topped up from
    the uniform pool **and logged**, because silence here is how a run ends up with 100 % bulk points.
    """
    if abs(sum(mix) - 1.0) > 1e-9:
        raise ValueError(f"the stratum mix must sum to 1, got {mix}")
    origin = np.array(grid.origin)
    spacing = np.array(grid.spacing)
    voxels = np.argwhere(fluid)
    if len(voxels) == 0:
        raise RuntimeError("no fluid voxels: the domain is empty")
    centres = origin + voxels * spacing

    def uniform(count: int) -> np.ndarray:
        pick = rng.integers(0, len(voxels), size=count)
        return centres[pick] + (rng.random((count, 3)) - 0.5) * spacing

    # The jet runs to the far wall, measured from the inlet plane rather than from the fluid's own
    # span: the window plane sits 0.22 m inside the bounding box, so `max_y - min_y` overshoots the
    # far wall and the points it loses come back as top-ups.
    ys = origin[1] + np.arange(fluid.shape[1]) * spacing[1]
    occupied = fluid.any(axis=(0, 2))
    inlet_y = max(float(patch.centre[1]) for patch in geometry.inlets)
    reach = max(inlet_y - float(ys[occupied].min()), 1.0)

    # The six inlets and two doors are fixed: their centres, normals and in-plane bases are built
    # once per call and indexed by the draw, not rebuilt per sampled point. Measured: the old code
    # called _in_plane_basis twice per candidate point (2 464 times for a 400-point jet draw) and
    # the jet stratum was 70 % of sample_interior's 0.41 s at 6 400 points. The rng calls stay in
    # the same order, so the draws are bit-identical.
    inlet_centre = np.stack([item.centre for item in geometry.inlets])
    inlet_inward = np.stack([item.inward_normal for item in geometry.inlets])
    inlet_first = np.stack(
        [_in_plane_basis(item.inward_normal)[0] for item in geometry.inlets]
    )
    inlet_second = np.stack(
        [_in_plane_basis(item.inward_normal)[1] for item in geometry.inlets]
    )
    door_centre = np.stack(
        [item.centre + 0.3 * item.inward_normal for item in geometry.doors]
    )

    def jets(count: int) -> np.ndarray:
        pick = rng.integers(0, len(geometry.inlets), size=count)
        centre = inlet_centre[pick]
        inward = inlet_inward[pick]
        depth = reach * np.sqrt(rng.random(count))
        radius = depth * np.tan(JET_HALF_ANGLE) * np.sqrt(rng.random(count))
        angle = rng.random(count) * 2.0 * np.pi
        first = inlet_first[pick]
        second = inlet_second[pick]
        # into the room along inward_normal -- the plan records what -inward does instead
        return (
            centre
            + depth[:, None] * inward
            + (radius * np.cos(angle))[:, None] * first
            + (radius * np.sin(angle))[:, None] * second
        )

    def doors(count: int) -> np.ndarray:
        pick = rng.integers(0, len(geometry.doors), size=count)
        centre = door_centre[pick]
        direction = rng.normal(size=(count, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        radius = DOOR_RADIUS * rng.random(count) ** (1.0 / 3.0)
        return centre + radius[:, None] * direction

    def edges(count: int) -> np.ndarray:
        patch = list(geometry.inlets) + list(geometry.doors)
        which = rng.integers(0, len(patch), size=count)
        out = np.empty((count, 3))
        for i, index in enumerate(which):
            item = patch[int(index)]
            low, high = item.aperture_low, item.aperture_high
            first, second = [axis for axis in range(3) if axis != item.axis]
            point = item.centre.copy()
            # TWO offsets, and the in-plane one is the one that matters: a point on the aperture's
            # perimeter is inside the window frame, where the distance to the wall is 0 and the fluid
            # test rejects it. Measured with the normal offset alone, the edge stratum delivered
            # 0.4 % of its share instead of 10 % and the whole batch was quietly bulk points.
            lateral = rng.random() * EDGE_BAND
            edge = int(rng.integers(0, 4))
            along = rng.random()
            if edge == 0:
                point[first] = low[first] + lateral
                point[second] = low[second] + along * (high[second] - low[second])
            elif edge == 1:
                point[first] = high[first] - lateral
                point[second] = low[second] + along * (high[second] - low[second])
            elif edge == 2:
                point[second] = low[second] + lateral
                point[first] = low[first] + along * (high[first] - low[first])
            else:
                point[second] = high[second] - lateral
                point[first] = low[first] + along * (high[first] - low[first])
            out[i] = point + rng.uniform(*EDGE_DEPTH) * item.inward_normal
        return out

    wanted = {
        "bulk": int(round(mix[0] * n)),
        "jet": int(round(mix[1] * n)),
        "door": int(round(mix[2] * n)),
        "edge": n
        - int(round(mix[0] * n))
        - int(round(mix[1] * n))
        - int(round(mix[2] * n)),
    }
    generators = {"bulk": uniform, "jet": jets, "door": doors, "edge": edges}

    pieces: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    for name, count in wanted.items():
        if count <= 0:
            continue
        candidate_count = int(count * 3) + 32
        points = generators[name](candidate_count)
        kept = points[_in_fluid(grid, fluid, points)]
        if len(kept) < count:
            log.warning(
                "stratum %s short by %d points: topped up from the uniform pool",
                name,
                count - len(kept),
            )
            # top up from the bulk pool, but keep it labelled honestly as a bulk point
            extra = uniform(count - len(kept))
            extra = extra[_in_fluid(grid, fluid, extra)]
            pieces += [kept, extra]
            labels += [np.full(len(kept), name), np.full(len(extra), "bulk")]
            continue
        kept = kept[:count]
        pieces.append(kept)
        labels.append(np.full(len(kept), name))

    points = np.concatenate(pieces)[:n]
    stratum = np.concatenate(labels)[:n]
    return InteriorSample(
        points=points,
        stratum=stratum,
        mix={name: float(np.mean(stratum == name)) for name in wanted},
    )


def sample_slab_planes(
    fluid: np.ndarray,
    grid: "DistanceGrid",
    positions_y: Sequence[float],
    per_plane: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """(S,M,3) metres and (S,) section area in m^2: one grid plane per requested position.

    **The plane is snapped to a grid index, never selected by a distance band.** Half a spacing is
    0.0397 m at 192x128x64 while the nearest node to y = 7.5 m is 0.0304 m away: a band happens to pick
    one plane here, and at another position picks two -- which doubles the area and halves the velocity
    the residual then enforces.

    The area is the domain's node count on that plane times the in-plane cell area.
    """
    spacing = np.asarray(grid.spacing, dtype=float)
    origin = np.asarray(grid.origin, dtype=float)
    ys = origin[1] + np.arange(fluid.shape[1]) * spacing[1]
    points, areas = [], []
    for position in positions_y:
        index = int(np.argmin(np.abs(ys - float(position))))
        ii, kk = np.nonzero(fluid[:, index, :])
        if len(ii) == 0:
            raise ValueError("plane y = %.3f m holds no fluid nodes" % ys[index])
        # Sampled WITH replacement when the plane cannot supply the budget. The mean stays unbiased
        # (the area comes from the plane's node count, not from the sample) and the tensor stays
        # rectangular. Raising instead made the near-door plane a hard failure on a coarse grid: the
        # throat holds 1 809 nodes against the 2 048 a stage-4 step asks for, because the section
        # there is 40 m2 against 47 mid-room.
        count = int(per_plane)
        pick = rng.choice(len(ii), size=count, replace=len(ii) < count)
        points.append(
            np.column_stack(
                [
                    origin[0] + ii[pick] * spacing[0],
                    np.full(count, ys[index]),
                    origin[2] + kk[pick] * spacing[2],
                ]
            )
        )
        areas.append(float(len(ii)) * spacing[0] * spacing[2])
    return np.stack(points), np.asarray(areas, dtype=float)


def sample_patch(patch: Patch, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, 3) metres uniformly on the **aperture**, on ``patch.plane``.

    The aperture -- not the body rectangle -- because that is the rectangle the clip cut, the frame
    taper measures from, and the flux integral weights. Measured across window 2 at the sash plane,
    the mask runs 0.17 at the aperture edge to 0.98 at the centre, so a sample on the body rectangle
    but outside the aperture would land on uncut wall while the taper still asked for flow.
    """
    low, high = patch.aperture_low, patch.aperture_high
    points = np.tile(np.asarray(patch.centre, dtype=np.float64), (n, 1))
    for axis in range(3):
        if axis == patch.axis:
            continue
        points[:, axis] = low[axis] + rng.random(n) * (high[axis] - low[axis])
    return points


def frame_weight(points: np.ndarray, patch: Patch, delta_frame: float) -> np.ndarray:
    """``tanh(d_edge/delta_frame)`` with ``d_edge`` measured from the APERTURE perimeter."""
    low, high = patch.aperture_low, patch.aperture_high
    distances = []
    for axis in range(3):
        if axis == patch.axis:
            continue
        distances.append(
            np.minimum(points[:, axis] - low[axis], high[axis] - points[:, axis])
        )
    edge = np.min(np.stack(distances, axis=1), axis=1).clip(min=0.0)
    return np.tanh(edge / float(delta_frame))[:, None]


def assert_patch_is_open(
    patch: Patch,
    mask: FluidMask,
    delta_wall: float,
    centre_floor: float = 0.95,
    core_floor: float = 0.85,
    spacing: float | None = None,
) -> Dict[str, float]:
    """The mask must be ~1 inside the aperture, or the cut missed the opening.

    Two thresholds, because the mask *is* the no-slip layer and cannot be 1 everywhere:
    ``mask(centre) > 0.95`` and ``mask > 0.85`` on the core at least ``1.5*delta_wall`` inside the
    aperture perimeter. A single ``min()`` check would fail on every patch by construction:
    ``tanh(1.0) = 0.7616``.

    **1.5 delta, not 1.3.** At 1.3 delta the ideal is `tanh(1.3) = 0.862` and the production grid
    reads 0.832 on window_3 -- the trilinear interpolation eats 0.03, and the 0.85 floor then fails on
    a correct cut. Measured on the 192x128x64 grid: core 0.832 at 1.3 delta, 0.873 at 1.5, 0.900 at
    1.7. 1.5 leaves 0.023 of headroom under the same floor.

    **The floors are the production contract, and they need a grid that can resolve `delta_wall`.**
    Measured at the aperture centre: 0.897 at 96x64x32, 0.918 at 128x96x48, 0.951 at 192x128x64. The
    coarse grids are measuring their own trilinear interpolation, not the cut, so when the coarsest
    voxel spacing exceeds ``delta_wall`` the numbers are logged and returned but not asserted -- a
    smoke run must not fail on a layer its grid cannot represent. Pass ``max(grid.spacing)``.
    """
    import torch

    low, high = patch.aperture_low, patch.aperture_high
    centre = np.asarray(patch.centre, dtype=np.float64)[None, :]
    inset = 1.5 * float(delta_wall)
    probes = [centre]
    for axis in range(3):
        if axis == patch.axis:
            continue
        for value in (low[axis] + inset, high[axis] - inset):
            point = np.asarray(patch.centre, dtype=np.float64).copy()
            point[axis] = value
            probes.append(point[None, :])
    points = np.concatenate(probes)
    values = (
        mask(torch.as_tensor(points, dtype=torch.float64)).detach().numpy().reshape(-1)
    )
    numbers = {"centre": float(values[0]), "core": float(values[1:].min())}

    if spacing is not None and float(spacing) > float(delta_wall):
        log.warning(
            "%s: spacing %.3f > delta_wall %.3f, reporting but not enforcing "
            "(centre %.3f, core %.3f)",
            patch.name,
            float(spacing),
            float(delta_wall),
            numbers["centre"],
            numbers["core"],
        )
        return numbers
    if numbers["centre"] <= centre_floor:
        raise AssertionError(
            f"{patch.name}: mask at the aperture centre is {numbers['centre']:.3f} "
            f"<= {centre_floor}: the opening was not cut"
        )
    if numbers["core"] <= core_floor:
        raise AssertionError(
            f"{patch.name}: mask on the core is {numbers['core']:.3f} "
            f"<= {core_floor}: the cut is too small for the aperture"
        )
    return numbers


LOW_SPEED_MU_RANGE = (0.01, 1.0)
LOW_SPEED_BUOYANT_MIN_SPARSE_ROWS = 2
LOW_SPEED_BUOYANT_MU_RANGE = (0.03, 0.15)
LOW_SPEED_BUOYANT_ROOM_RANGE = (0.2, 0.8)
LOW_SPEED_BUOYANT_DELTA_RANGE = (0.3, 0.6)
# np.random.Generator.integers uses an exclusive upper bound: 1..2 windows.
LOW_SPEED_BUOYANT_WINDOW_COUNT_BOUNDS = (1, 3)
OPEN_ISOTHERMAL_MIN_SOBOL_ROWS = 2


def sample_parameters(n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, 8) in [0, 1]^8: [mu_1..mu_6, theta_in, theta_room].

    Sobol covers the eight-dimensional box, sparse rows cover low-speed buoyancy-dominated
    windows, the anchor is the all-closed isothermal room (theta_in == theta_room), and one row
    sits near the all-open high-speed corner.
    """
    n_sobol = int(round(0.70 * n))
    n_sparse = int(round(0.20 * n))
    n_anchor = n - n_sobol - n_sparse
    n_high = 1 if n >= 4 else 0
    if n >= 3:
        n_anchor = max(1, n_anchor)
        n_sparse = max(1, n_sparse)
        n_sobol = max(0, n - n_sparse - n_anchor - n_high)

    engine = torch.quasirandom.SobolEngine(
        dimension=8, scramble=True, seed=int(rng.integers(0, 2**31 - 1))
    )
    sobol = (
        engine.draw(n_sobol).numpy().astype(np.float64) if n_sobol else np.zeros((0, 8))
    )
    if n_sobol >= OPEN_ISOTHERMAL_MIN_SOBOL_ROWS:
        # Open-window isothermal anchor kept for sampling coverage (A12 is exact by construction)
        sobol[0, 6] = sobol[0, 7]

    sparse = np.zeros((n_sparse, 8))
    for row in range(n_sparse):
        if row == 1:
            # row 0 is overwritten by the low-speed buoyant anchor below when n_sparse >= 2, so
            # row 1 is the dedicated single-open window at a moderate/high speed: before this the
            # only single-open rows were the buoyant ones (mu 0.03-0.15) and row 1 always drew
            # 2-3 open windows, so the single-window corner (ft4 door/win 0.797 at mu 0.3) was
            # never trained in an 8-vector batch.
            chosen = rng.choice(6, size=1, replace=False)
            sparse[row, chosen] = rng.uniform(0.2, 1.0, size=1)
        else:
            active = 1 if row % 2 == 0 else int(rng.integers(2, 4))
            chosen = rng.choice(6, size=active, replace=False)
            sparse[row, chosen] = np.exp(
                rng.uniform(np.log(LOW_SPEED_MU_RANGE[0]), 0.0, size=active)
            )
        sparse[row, 6:8] = rng.random(2)

    if n_sparse >= LOW_SPEED_BUOYANT_MIN_SPARSE_ROWS:
        sparse[0, :] = 0.0
        count = int(rng.integers(*LOW_SPEED_BUOYANT_WINDOW_COUNT_BOUNDS))
        chosen = rng.choice(6, size=count, replace=False)
        sparse[0, chosen] = rng.uniform(*LOW_SPEED_BUOYANT_MU_RANGE, size=count)
        t_room = float(rng.uniform(*LOW_SPEED_BUOYANT_ROOM_RANGE))
        # Pick the direction with headroom so clipping cannot shrink the contrast.
        sign = 1.0 if t_room <= 0.5 else -1.0
        span = rng.uniform(*LOW_SPEED_BUOYANT_DELTA_RANGE)
        t_in = float(np.clip(t_room + sign * span, 0.0, 1.0))
        sparse[0, 6] = t_in
        sparse[0, 7] = t_room

    anchor = np.zeros((n_anchor, 8))
    if n_anchor > 0:
        t_amb = rng.random((n_anchor, 1))
        anchor[:, 6:8] = np.repeat(t_amb, 2, axis=1)

    high = np.zeros((n_high, 8), dtype=np.float64)
    if n_high > 0:
        high[:, :6] = rng.uniform(0.80, 1.00, size=(n_high, 6))
        high[:, 6:8] = rng.random((n_high, 2))
    out = np.concatenate([sobol, sparse, anchor, high])[:n]
    rng.shuffle(out, axis=0)
    return out


OPENING_WALL_MARGIN = 0.06  # m


def _opening_distance(points: np.ndarray, patch: Patch) -> np.ndarray:
    low = np.asarray(patch.aperture_low, dtype=np.float64).copy()
    high = np.asarray(patch.aperture_high, dtype=np.float64).copy()
    low[patch.axis] = patch.plane
    high[patch.axis] = patch.plane
    clamped = np.minimum(np.maximum(points, low), high)
    return np.linalg.norm(points - clamped, axis=1)


def wall_surface_pool(
    grid: DistanceGrid,
    fluid: np.ndarray,
    geometry: Geometry,
    band: float = 0.04,
    margin: float = OPENING_WALL_MARGIN,
) -> np.ndarray:
    """(M, 3) metres: wall-band lattice nodes adjacent to fluid, outside open apertures.

    A one-voxel 26-connected dilation of ``fluid`` keeps nodes hugging the real interior walls
    while rejecting lattice nodes behind recessed window pockets or door alcoves that also fall
    inside ``geometry.bounds``. On the smoke grid the eroded fill itself has no nodes in the band,
    so the dilation is required for the pool to be non-empty.
    """
    near_fluid = ndimage.binary_dilation(
        fluid,
        structure=ndimage.generate_binary_structure(3, 2),
        iterations=1,
    )
    indices = np.argwhere((grid.values <= float(band)) & near_fluid)
    if len(indices) == 0:
        raise RuntimeError(f"wall_surface_pool is empty at band={band} m")
    points = np.asarray(grid.origin, dtype=np.float64) + indices * np.asarray(
        grid.spacing, dtype=np.float64
    )
    bounds = np.asarray(geometry.bounds, dtype=np.float64)
    keep = (
        (points[:, 0] >= bounds[0])
        & (points[:, 0] <= bounds[1])
        & (points[:, 1] >= bounds[2])
        & (points[:, 1] <= bounds[3])
        & (points[:, 2] >= bounds[4])
        & (points[:, 2] <= bounds[5])
    )
    for patch in list(geometry.inlets) + list(geometry.doors):
        keep &= _opening_distance(points, patch) > float(margin)
    points = points[keep]
    if len(points) == 0:
        raise RuntimeError(
            f"wall_surface_pool filtered to zero points at band={band} m"
        )
    return points


def structured_batch(mu: np.ndarray, n_patches: int, per_patch: int) -> np.ndarray:
    """(B, 6) -> (B * n_patches * per_patch, 6), grouped by mu then by patch then by point.

    The mass-flux residual needs every mu vector evaluated on **all six inlets and both doors**, with
    the same number of points per patch, so the layout is fixed and never shuffled:

        index = b * (n_patches * per_patch) + patch * per_patch + point

    which lets the flux residual read its sums with one ``reshape(B, n_patches, per_patch)`` instead
    of an index-matching scatter.
    """
    return np.repeat(
        np.asarray(mu, dtype=np.float64), int(n_patches * per_patch), axis=0
    )


def refine_by_residual(
    score, pool: np.ndarray, keep: np.ndarray, fraction: float, rng: np.random.Generator
) -> np.ndarray:
    """Replace ``fraction`` of ``keep`` with the highest-residual members of ``pool``.

    ``pool`` and ``keep`` are **spatial points, (N, 3) metres**, and ``score`` maps points to a
    residual magnitude. The caller closes over mu and must average over several parameter vectors
    there: in the parametric stage the residual of a point depends on mu as much as on x, and
    locking one mu into the pool would quietly turn the refinement into a per-inlet bias.
    """
    if fraction <= 0.0 or len(keep) == 0:
        return keep.copy()
    count = max(1, int(round(float(fraction) * len(keep))))
    values = np.asarray(score(pool), dtype=np.float64).reshape(-1)
    order = np.argsort(values)[::-1][:count]
    refined = np.array(keep, dtype=np.float64, copy=True)
    slots = rng.choice(len(refined), size=min(count, len(refined)), replace=False)
    refined[slots] = pool[order[: len(slots)]]
    return refined


# ---------------------------------------------------------------------------
# Reference scales, manifest and the startup plot (T-13)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scales:
    """Non-dimensionalisation, all in metres and m/s."""

    centre: np.ndarray  # x_c, the bbox centre
    l_ref: float  # 7.7355 m, half the long dimension
    u_ref: float  # 12.510 m/s
    re_0: float  # 6.4085e6
    u_max: float  # m/s, one window's largest speed
    window_edges: Tuple[float, ...]  # (0.0, 15.0, 75.0, 300.0) s
    d_tau: Tuple[float, ...]  # (24.26, 97.03, 363.87) -- one per window
    h_room: float = 3.136  # m, the mixing-length scale; set from the geometry
    # the three layers, copied from RunConfig by the run -- the defaults are pinned by a test that
    # compares them to RunConfig so the two cannot drift
    delta_wall: float = 0.12
    delta_frame: float = 0.05
    # thermal scales
    t_min: float = 10.0
    t_span: float = 30.0
    ri_0: float = 0.0488
    pr_laminar: float = 0.71
    pr_turbulent: float = 0.85

    def tau(self, window: int, t_seconds: float) -> float:
        """Physical time -> this window's local tau in [0, 1]; ``window`` is 0-based.

        Only the geometry/tests use the window mapping now; the network's time column is
        ``global_time_s(t)``.
        """
        low = self.window_edges[window]
        high = self.window_edges[window + 1]
        return float((t_seconds - low) / (high - low))


def reference_scales(
    geometry: Geometry,
    u_max: float,
    nu: float,
    window_edges: Sequence[float],
    t_min: float = 10.0,
    t_max: float = 40.0,
    t_ref_kelvin: float = 298.15,
    gravity: float = 9.81,
    pr_laminar: float = 0.71,
    pr_turbulent: float = 0.85,
) -> Scales:
    """L_ref, U_ref, Re_0 and the geometric windows.

    ``L_ref`` is half the long dimension and ``U_ref`` is ``u_max`` scaled by the inlet-to-outlet
    aperture ratio, so both come out of the export rather than out of a table:

        L_ref = 0.5 * (x_max - x_min) = 0.5 * 15.471 = 7.7355 m
        U_ref = u_max * (sum A_inlet / sum A_door) = 5.0 * (10.5522 / 4.2176) = 12.510 m/s

    ``d_tau`` is per window, not per run: the three windows differ by 15x, so a single value would
    weight the transient term wrongly in two of the three stages. ``d_tau = dt * U_ref / L_ref`` --
    the convective time of the window.
    """
    bounds = geometry.bounds
    l_ref = 0.5 * float(bounds[1] - bounds[0])
    area_in = float(sum(patch.area for patch in geometry.inlets))
    area_out = float(sum(patch.area for patch in geometry.doors))
    u_ref = float(u_max) * area_in / area_out
    re_0 = u_ref * l_ref / float(nu)
    edges = tuple(float(value) for value in window_edges)
    d_tau = tuple(
        (edges[i + 1] - edges[i]) * u_ref / l_ref for i in range(len(edges) - 1)
    )
    centre = np.array(
        [
            0.5 * (bounds[0] + bounds[1]),
            0.5 * (bounds[2] + bounds[3]),
            0.5 * (bounds[4] + bounds[5]),
        ],
        dtype=np.float64,
    )
    h_room = float(bounds[5] - bounds[4])
    t_span = float(t_max - t_min)
    beta_thermal = 1.0 / float(t_ref_kelvin)
    ri_0 = float(gravity) * beta_thermal * t_span * l_ref / (u_ref**2)
    return Scales(
        centre=centre,
        l_ref=l_ref,
        u_ref=u_ref,
        re_0=re_0,
        u_max=float(u_max),
        window_edges=edges,
        d_tau=d_tau,
        h_room=h_room,
        t_min=float(t_min),
        t_span=t_span,
        ri_0=float(ri_0),
        pr_laminar=float(pr_laminar),
        pr_turbulent=float(pr_turbulent),
    )


def _patch_record(patch: Patch) -> dict:
    return {
        "name": patch.name,
        "kind": patch.kind,
        "axis": int(patch.axis),
        "side": float(patch.side),
        "plane": float(patch.plane),
        "area_m2": float(patch.area),
        "inset_m": float(patch.inset),
        "centre": [float(v) for v in patch.centre],
        "outward_normal": [float(v) for v in patch.outward_normal],
        "inward_normal": [float(v) for v in patch.inward_normal],
        "body_low": [float(v) for v in patch.low],
        "body_high": [float(v) for v in patch.high],
    }


def write_manifest(
    geometry: Geometry,
    scales: Scales,
    path: Path,
    basis_record: Dict[str, object] | None = None,
    network: Dict[str, object] | None = None,
) -> None:
    """JSON: every patch's name, kind, centre, normal, area, plus the scales. The run's receipt."""

    def area(mesh: pv.PolyData) -> float:
        return float(np.asarray(mesh.compute_cell_sizes(area=True)["Area"]).sum())

    payload = {
        "geometry": {
            "bounds": [float(v) for v in geometry.bounds],
            "room_cells": int(geometry.room.n_cells),
            "room_area_m2": area(geometry.room),
            "mask_cells": int(geometry.mask_surface.n_cells),
            "mask_area_m2": area(geometry.mask_surface),
        },
        "closed_windows": [_patch_record(patch) for patch in geometry.closed_windows],
        "inlets": [_patch_record(patch) for patch in geometry.inlets],
        "doors": [_patch_record(patch) for patch in geometry.doors],
        "scales": {
            "centre": [float(v) for v in scales.centre],
            "l_ref": float(scales.l_ref),
            "u_ref": float(scales.u_ref),
            "re_0": float(scales.re_0),
            "u_max": float(scales.u_max),
            "window_edges": [float(v) for v in scales.window_edges],
            "d_tau": [float(v) for v in scales.d_tau],
            "t_min": float(scales.t_min),
            "t_span": float(scales.t_span),
            "ri_0": float(scales.ri_0),
            "pr_laminar": float(scales.pr_laminar),
            "pr_turbulent": float(scales.pr_turbulent),
            "log_time_t0_s": float(LOG_TIME_T0_S),
            "ramp_time_s": float(RAMP_TIME_S),
            "correction_ramp_rate": float(CORRECTION_RAMP_RATE),
        },
        "causal_bins": CAUSAL_BINS,
        "causal_loss_ref": float(CAUSAL_LOSS_REF),
        "causal_weight_floor": float(CAUSAL_WEIGHT_FLOOR),
        "causal_epsilon_by_stage": [float(value) for value in CAUSAL_EPSILON_BY_STAGE],
        "network": network or {},
        "potential_basis": basis_record,
        "stage_time_mix": [
            [
                {"low_s": row[0], "high_s": row[1], "share": row[2], "power": row[3]}
                for row in stage
            ]
            for stage in STAGE_TIME_MIX
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _axes(point: Sequence[float], kind: str, mode: str):
    """Map a 3D point onto one panel: "plan" -> (x, y), "elevation" -> (y, z), "cloud" -> 3D."""
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    if kind == "cloud":
        return (x, y, z)
    if kind == "plan":
        return (x, y + 0.1) if mode == "text" else (x, y)
    return (y, z + 0.1) if mode == "text" else (y, z)


def plan_slice(
    geometry: Geometry,
    grid: DistanceGrid,
    fluid: np.ndarray,
    z: float | None = None,
    step: float = 0.1,
) -> np.ndarray:
    """A regular x-y lattice at height ``z``, keeping only the nodes inside the fluid.

    ``fluid`` is the boolean voxel set from ``fluid_voxels``; a lattice node is kept when the
    nearest voxel is fluid. This is the surface the progress plots are drawn on, so it is fixed
    before the first step and identical at every iteration.
    """
    b = geometry.bounds
    height = 0.5 * (b[4] + b[5]) if z is None else float(z)
    xs = np.arange(b[0] + step, b[1], step)
    ys = np.arange(b[2] + step, b[3], step)
    x_mesh, y_mesh = np.meshgrid(xs, ys, indexing="ij")
    points = np.stack(
        [x_mesh.ravel(), y_mesh.ravel(), np.full(x_mesh.size, height)], axis=1
    )
    origin = np.array(grid.origin)
    spacing = np.array(grid.spacing)
    index = np.round((points - origin) / spacing).astype(int)
    index = np.clip(index, 0, np.array(grid.dims) - 1)
    return points[fluid[tuple(index.T)]]


def _arrow(
    panel,
    kind: str,
    start: Sequence[float],
    direction: Sequence[float],
    colour: str,
    length: float,
) -> None:
    """One flow arrow, drawn from ``start`` along ``direction``, inside the axes of that panel."""
    if kind == "cloud":
        panel.quiver(
            *start,
            *(length * np.asarray(direction)),
            color=colour,
            linewidth=1.2,
            arrow_length_ratio=0.5,
        )
        return
    target = np.asarray(start, dtype=float) + length * np.asarray(
        direction, dtype=float
    )
    panel.annotate(
        "",
        xy=_axes(target, kind, "point"),
        xytext=_axes(start, kind, "point"),
        arrowprops={
            "arrowstyle": "-|>",
            "color": colour,
            "lw": 1.6,
            "mutation_scale": 11,
        },
    )


def write_startup_artifacts(
    cfg: RunConfig,
    geometry: Geometry,
    scales: Scales,
    grids: Grids,
    interior: np.ndarray,
    run_dir: Path,
    basis_record: Dict[str, object] | None = None,
) -> StartupPaths:
    """Everything a run should have on disk *before* its first step.

    ``run_config.json`` (the whole configuration, so the run is reproducible from the directory),
    ``geometry_manifest.json`` (every patch, its plane, area and normals -- the run's receipt) and
    ``conditions_initial.png`` (the room, the sampling points and every condition, with the flow
    direction drawn on it). Returns the paths, so the caller can log them.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "run_config.json"
    config_path.write_text(
        json.dumps(
            {
                key: (str(value) if isinstance(value, Path) else value)
                for key, value in asdict(cfg).items()
            },
            indent=2,
        )
        + "\n"
    )
    manifest_path = run_dir / "geometry_manifest.json"
    write_manifest(
        geometry,
        scales,
        manifest_path,
        basis_record=basis_record,
        network={
            "model_arch": MODEL_ARCH,
            "n_f": int(cfg.n_f),
            "width": int(cfg.width),
            "layers": int(cfg.layers),
            "fourier_scales": [float(value) for value in cfg.fourier_scales],
        },
    )
    plot_path = run_dir / "conditions_initial.png"
    plot_training_setup(
        geometry,
        scales,
        interior,
        grids.mask,
        plot_path,
        step=0,
        note="initial conditions, no training yet",
    )
    log.info("startup artefacts in %s", run_dir)
    return StartupPaths(
        run_config=config_path, geometry_manifest=manifest_path, conditions=plot_path
    )


def plot_domain_and_samples(
    geometry: Geometry,
    grids: Grids,
    fluid: np.ndarray,
    sampled: InteriorSample,
    path: Path,
    *,
    step: int | None = None,
) -> float:
    """Two panels on one mid-height plane: the fluid voxels, and the points drawn from them.

    This is the startup sanity picture. The left panel is the domain the residuals will be integrated
    over -- the mask's distance field with the fluid boundary drawn on it, so a domain that stops short
    of a wall or spills through one is visible rather than inferred. The right panel is the sample the
    optimiser will actually see, coloured by stratum, with the openings marked.

    It also returns the fraction of sampled points that land on a fluid voxel. That number is the check
    the picture exists for: the sampler draws inside ``fluid`` by construction, so anything below 1.0
    means the point frame and the voxel frame disagree -- a bug no loss curve would show.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spacing = np.asarray(grids.domain.spacing, dtype=float)
    origin = np.asarray(grids.domain.origin, dtype=float)
    dims = np.asarray(fluid.shape)
    bounds = np.asarray(geometry.bounds, dtype=float)
    xs = origin[0] + np.arange(int(dims[0])) * spacing[0]
    ys = origin[1] + np.arange(int(dims[1])) * spacing[1]
    z_plane = 0.5 * (bounds[4] + bounds[5])
    k = int(
        np.argmin(np.abs(origin[2] + np.arange(int(dims[2])) * spacing[2] - z_plane))
    )
    z_plane = float(origin[2] + k * spacing[2])

    inside = float(fluid.mean())
    points = np.asarray(sampled.points, dtype=float)
    index = np.clip(np.round((points - origin) / spacing).astype(int), 0, dims - 1)
    on_fluid = float(fluid[index[:, 0], index[:, 1], index[:, 2]].mean())

    figure, axes = plt.subplots(1, 2, figsize=(15, 5.6), constrained_layout=True)
    extent = (xs[0], xs[-1], ys[0], ys[-1])

    left = axes[0]
    image = left.imshow(
        grids.mask.values[:, :, k].T,
        origin="lower",
        extent=extent,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
    )
    left.contour(
        xs,
        ys,
        fluid[:, :, k].T.astype(float),
        levels=[0.5],
        colors="white",
        linewidths=0.9,
    )
    figure.colorbar(image, ax=left, shrink=0.85, label="d_wall [m]")
    left.set_title(
        "fluid voxels at the source, z = %.2f m\n%.1f %% of the grid is fluid"
        % (z_plane, 100.0 * inside),
        fontsize=10,
    )

    right = axes[1]
    right.contour(
        xs,
        ys,
        fluid[:, :, k].T.astype(float),
        levels=[0.5],
        colors="0.6",
        linewidths=0.9,
    )
    band = np.abs(points[:, 2] - z_plane) < 0.15
    for name, colour in (
        ("bulk", "0.45"),
        ("jet", "tab:green"),
        ("door", "tab:blue"),
        ("edge", "tab:orange"),
    ):
        selected = band & (np.asarray(sampled.stratum) == name)
        if selected.any():
            right.scatter(
                points[selected, 0],
                points[selected, 1],
                s=5,
                c=colour,
                label="%s (%d)" % (name, int(selected.sum())),
                linewidths=0,
            )
    for patch in list(geometry.inlets) + list(geometry.doors):
        centre = np.asarray(patch.centre, dtype=float)
        colour = "tab:red" if patch.kind == "inlet" else "tab:purple"
        right.plot(
            centre[0],
            centre[1],
            marker="s",
            color=colour,
            markersize=9,
            fillstyle="none",
        )
    right.set_xlim(extent[0], extent[1])
    right.set_ylim(extent[2], extent[3])
    right.set_aspect("equal")
    right.legend(fontsize=7, loc="lower left", framealpha=0.85)
    right.set_title(
        "sampled interior points within 0.15 m of that plane\n"
        "%.1f %% of the sample lands on a fluid voxel" % (100.0 * on_fluid),
        fontsize=10,
    )

    for axis in axes:
        axis.set_xlabel("x [m]", fontsize=8)
        axis.set_ylabel("y [m]", fontsize=8)
        axis.tick_params(labelsize=7)
    if step is not None:
        figure.suptitle("domain and sample, step %d" % step, fontsize=11)
    figure.savefig(path, dpi=110)
    plt.close(figure)
    return on_fluid


def plot_training_setup(
    geometry: Geometry,
    scales: Scales,
    interior: np.ndarray,
    grid: DistanceGrid,
    path: Path,
    *,
    step: int | None = None,
    note: str = "",
) -> None:
    """What the run is about to learn: the domain, the sample and every condition.

    Drawn once at startup (``conditions_initial.png``). Panel 1 the plan view at breathing height
    over the ``d_wall = 0.05 m`` contour of the mask surface, panel 2 the long elevation, panel 3
    the 3-D cloud. Every opening carries a flow arrow drawn *from its centre along the direction
    the air moves*: green into the room at each inlet along ``inward_normal``, blue out of the room
    at each door along ``outward_normal``. The room's flow is windows -> doors, i.e. ``-y`` here,
    and it is stated in the title and drawn once as a long arrow down the middle, so a patch whose
    normal is backwards cannot hide.

    The model's prediction at three times is ``plot_progress_at_times``; this one is the condition
    plot and is not redrawn per iteration.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = geometry.bounds
    y_window = float(np.mean([patch.plane for patch in geometry.inlets]))
    y_door = float(np.mean([patch.plane for patch in geometry.doors]))
    flow = -1.0 if y_door < y_window else 1.0  # the room's flow runs windows -> doors
    window_colour, door_colour = "tab:green", "tab:blue"

    fig = plt.figure(figsize=(18, 6), dpi=110)
    plan = fig.add_subplot(1, 3, 1)
    elevation = fig.add_subplot(1, 3, 2)
    cloud = fig.add_subplot(1, 3, 3, projection="3d")

    z_mid = 0.5 * (b[4] + b[5])
    xs = grid.origin[0] + np.arange(grid.dims[0]) * grid.spacing[0]
    ys = grid.origin[1] + np.arange(grid.dims[1]) * grid.spacing[1]
    zs = grid.origin[2] + np.arange(grid.dims[2]) * grid.spacing[2]
    k = int(np.argmin(np.abs(zs - z_mid)))

    band = np.abs(interior[:, 2] - z_mid) < 0.15
    plan.scatter(
        interior[band, 0], interior[band, 1], s=1, c="0.6", label="interior points"
    )
    plan.set_title("plan view (z = %.2f m)" % z_mid)
    plan.set_xlabel("x [m]")
    plan.set_ylabel("y [m]")

    # the mask surface's wall contour at this height: every solid face, every closed panel, every
    # open inlet gap. If a wall was cut in the wrong place it is visible here, before training.
    plan.contour(
        xs, ys, grid.values[:, :, k].T, levels=[0.05], colors="black", linewidths=0.8
    )

    # room-scale flow arrow: from the window wall towards the door wall, right down the middle
    x_mid = 0.5 * (b[0] + b[1])
    plan.annotate(
        "",
        xy=(x_mid, y_door + 0.6 * flow + 0.9 * flow),
        xytext=(x_mid, y_window - 0.6 * flow),
        arrowprops={
            "arrowstyle": "-|>",
            "color": "0.25",
            "lw": 2.6,
            "mutation_scale": 22,
        },
    )
    plan.text(
        x_mid + 0.25,
        0.5 * (y_window + y_door),
        "airflow: windows -> doors",
        rotation=90 if abs(y_window - y_door) > 0.5 * (b[3] - b[2]) else 0,
        ha="left",
        va="center",
        fontsize=9,
        color="0.25",
    )

    for patch, colour, direction in [
        (patch, window_colour, patch.inward_normal) for patch in geometry.inlets
    ] + [(patch, door_colour, patch.outward_normal) for patch in geometry.doors]:
        length = 1.1
        _arrow(plan, "plan", patch.centre, direction, colour, length)
        _arrow(elevation, "elevation", patch.centre, direction, colour, length)
        _arrow(cloud, "cloud", patch.centre, direction, colour, 0.8)

    # The elevation is a PROJECTION, not a slab: a 0.3 m slice out of a 15.5 m long room holds a
    # couple of hundred of the sample points, and the panel looks broken while the run is fine.
    elevation.scatter(interior[:, 1], interior[:, 2], s=1, c="0.6", alpha=0.35)
    elevation.set_ylabel("z [m]")
    elevation.set_title("elevation (all %d points projected, y-z)" % len(interior))
    elevation.set_xlabel("y [m]")
    elevation.axvline(y_window, color=window_colour, lw=0.9, ls="--")
    elevation.axvline(y_door, color=door_colour, lw=0.9, ls="--")

    cloud.scatter(interior[::20, 0], interior[::20, 1], interior[::20, 2], s=1, c="0.6")
    cloud.set_title("3-D cloud (%d sample points)" % len(interior))
    cloud.set_xlabel("x [m]")
    cloud.set_ylabel("y [m]")
    cloud.set_zlabel("z [m]")

    for panel, kind in ((plan, "plan"), (elevation, "elevation"), (cloud, "cloud")):
        for index, patch in enumerate(geometry.inlets):
            panel.scatter(
                *_axes(patch.centre, kind, "point"), s=42, c=window_colour, zorder=5
            )
            panel.text(
                *_axes(patch.centre, kind, "text"),
                "inlet %d" % (index + 1),
                color=window_colour,
                fontsize=7,
            )
        for patch in geometry.closed_windows:
            panel.scatter(
                *_axes(patch.centre, kind, "point"),
                s=42,
                c="tab:red",
                marker="s",
                zorder=5,
            )
        for index, patch in enumerate(geometry.doors):
            panel.scatter(
                *_axes(patch.centre, kind, "point"), s=42, c=door_colour, zorder=5
            )
            panel.text(
                *_axes(patch.centre, kind, "text"),
                "door %d" % (index + 1),
                color=door_colour,
                fontsize=7,
            )
        panel.scatter([], [], c=window_colour, label="inlet (air into the room)")
        panel.scatter([], [], c="tab:red", marker="s", label="closed end panel")
        panel.scatter([], [], c=door_colour, label="door (air out of the room)")
        panel.legend(loc="lower right", fontsize=7)

    # room for the door arrows, which leave the room by design
    plan.set_ylim(b[2] - 2.0, b[3] + 0.9)
    elevation.set_xlim(b[2] - 2.0, b[3] + 0.9)

    head = (
        "RANS-NS PINN: %d interior / %d inlet / %d closed / %d door patches, "
        "L_ref = %.2f m, U_ref = %.2f m/s, Re_0 = %.2e, t = 0..%.0f s"
        % (
            len(interior),
            len(geometry.inlets),
            len(geometry.closed_windows),
            len(geometry.doors),
            scales.l_ref,
            scales.u_ref,
            scales.re_0,
            scales.window_edges[-1],
        )
    )
    flow_line = "flow: windows (y = %.2f) -> doors (y = %.2f), i.e. %s y" % (
        y_window,
        y_door,
        "-" if flow < 0 else "+",
    )
    if step is not None:
        head = "step %d -- %s" % (step, head)
    if note:
        flow_line = "%s   |   %s" % (flow_line, note)
    thermal_line = (
        "thermal: T %.0f..%.0f C (span %.0f K), Pr_laminar %.2f, Pr_turbulent %.2f, "
        "Ri_0 %.4f"
        % (
            scales.t_min,
            scales.t_min + scales.t_span,
            scales.t_span,
            scales.pr_laminar,
            scales.pr_turbulent,
            scales.ri_0,
        )
    )
    fig.suptitle(head + "\n" + flow_line + "\n" + thermal_line, fontsize=11)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_progress_at_times(
    path: Path,
    geometry: Geometry,
    scales: Scales,
    grid: DistanceGrid,
    slice_points: np.ndarray,
    snapshots: Sequence[Tuple[float, np.ndarray, np.ndarray]],
    *,
    step: int,
    note: str = "",
    theta_in_c: float | None = None,
    theta_room_c: float | None = None,
) -> None:
    """Plan-view speed and temperature at each time in ``snapshots`` on shared colour scales.

    ``snapshots`` is ``(t_seconds, uvw (N, 3) m/s, temperature_c (N,))`` on the same
    ``slice_points``. Speed uses one 0 .. 1.2 u_max scale across columns and iterations; temperature
    uses the fixed physical bounds ``min(t_in, t_room) - 0.5 .. max(t_in, t_room) + 0.5`` so the
    three columns are comparable. Every panel title carries its mean: a collapsed model reads as
    three identical columns and three identical means.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = np.asarray(slice_points, dtype=np.float64)
    b = geometry.bounds
    z_mid = 0.5 * (b[4] + b[5])
    xs = grid.origin[0] + np.arange(grid.dims[0]) * grid.spacing[0]
    ys = grid.origin[1] + np.arange(grid.dims[1]) * grid.spacing[1]
    zs = grid.origin[2] + np.arange(grid.dims[2]) * grid.spacing[2]
    k = int(np.argmin(np.abs(zs - z_mid)))
    speed_max = 1.2 * float(scales.u_max)
    t_in = float(scales.t_min) if theta_in_c is None else float(theta_in_c)
    t_room = (
        float(scales.t_min + scales.t_span)
        if theta_room_c is None
        else float(theta_room_c)
    )
    t_low = min(t_in, t_room) - 0.5
    t_high = max(t_in, t_room) + 0.5
    columns = len(snapshots)
    figure, axes = plt.subplots(
        2, columns, figsize=(6.0 * columns, 9.5), dpi=110, squeeze=False
    )
    thin = max(1, len(points) // 120)
    for column, (seconds, uvw, temperature_c) in enumerate(snapshots):
        uvw = np.asarray(uvw, dtype=np.float64)
        temp = np.asarray(temperature_c, dtype=np.float64).reshape(-1)
        speed = np.linalg.norm(uvw, axis=1)
        top = axes[0][column]
        image = top.scatter(
            points[:, 0],
            points[:, 1],
            c=speed,
            cmap="viridis",
            s=6,
            vmin=0.0,
            vmax=speed_max,
        )
        top.quiver(
            points[::thin, 0],
            points[::thin, 1],
            uvw[::thin, 0],
            uvw[::thin, 1],
            angles="xy",
            scale_units="xy",
            scale=0.8 * max(float(scales.u_max), 1e-6),
            width=0.002,
            color="0.1",
            alpha=0.85,
        )
        top.contour(
            xs,
            ys,
            grid.values[:, :, k].T,
            levels=[0.05],
            colors="black",
            linewidths=0.7,
        )
        top.set_title(
            "t = %.0f s  |  speed mean %.3f  max %.2f m/s\n(T mean %.2f C)"
            % (seconds, float(speed.mean()), float(speed.max()), float(temp.mean())),
            fontsize=10,
        )
        top.set_xlabel("x [m]")
        top.set_ylabel("y [m]")
        top.set_aspect("equal")
        top.set_ylim(b[2] - 0.9, b[3] + 0.9)
        figure.colorbar(image, ax=top, shrink=0.8, label="speed [m/s]")
        bottom = axes[1][column]
        image_t = bottom.scatter(
            points[:, 0],
            points[:, 1],
            c=temp,
            cmap="coolwarm",
            s=6,
            vmin=t_low,
            vmax=t_high,
        )
        bottom.contour(
            xs,
            ys,
            grid.values[:, :, k].T,
            levels=[0.05],
            colors="black",
            linewidths=0.7,
        )
        bottom.set_title(
            "t = %.0f s  |  T mean %.2f  [%.2f, %.2f] C"
            % (seconds, float(temp.mean()), float(temp.min()), float(temp.max())),
            fontsize=10,
        )
        bottom.set_xlabel("x [m]")
        bottom.set_ylabel("y [m]")
        bottom.set_aspect("equal")
        bottom.set_ylim(b[2] - 0.9, b[3] + 0.9)
        figure.colorbar(image_t, ax=bottom, shrink=0.8, label="temperature [C]")
    header = (
        "step %d -- transient progress at t = %s s, z = %.2f m, mu 0.3 all windows, "
        "T_in %.0f C, T_room %.0f C"
        % (step, ", ".join("%.0f" % snap[0] for snap in snapshots), z_mid, t_in, t_room)
    )
    if note:
        header += "  |  " + note
    figure.suptitle(header, fontsize=11)
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


# ---------------------------------------------------------------------------
# The network (Phase 5, spec 5)
# ---------------------------------------------------------------------------


MODEL_ARCH = "fourier_mlp_v10_msrff_silu"
"""Which forward pass a state dict belongs to.

Bumped whenever the input lift or the layer widths change, because the failure it prevents is not
loud: ``load_state_dict`` on a checkpoint from another architecture raises a ``RuntimeError`` about
a size mismatch three frames inside torch, and the operator's next move is to guess.
``load_checkpoint`` compares this string first and names both architectures.

v8_global_time: (N, 12) -> (N, 5), same weights and shapes as ``v7_buoyancy_pressure``, but column 3
is reinterpreted and the forward pass is gated. Column 3 is now the ONE global time
``s = ln(1 + t / TIME_HORIZON_S)``-style log map ``global_time_s(t)`` instead of a window-local tau
that reset at every window edge, and the three fields are multiplied by the start-up gate
``g(t) = tanh(t / RAMP_TIME_S)``:
``mix = q_gate * g_t * sigmoid(temperature)``, ``uvw = g_t * (velocity + dtheta * buoy')``,
``p = pressure + q_gate * g_t * dtheta * buoy'_p``. The gate makes the t = 0 initial condition
structural: ``u = 0``, ``theta = theta_room``, ``p' = 0`` exactly at s = 0. ``g_t = 1.0`` exactly at
t = 300 s, so a v7 weight set evaluated at s = 1 reproduces v7's output bit-for-bit --
``warm_start_from`` accepts ``fourier_mlp_v7_buoyancy_pressure`` for that reason. ``LOG_TIME_T0_S``
and ``RAMP_TIME_S`` change what the time column means: changing either requires a new arch string.
v9_potential_causal: same widths and heads, but the velocity is the impulsive-start potential flow
u = ell * (u_pot(x; mu) + q_gate * g_c(s) * (velocity(hidden) + dtheta * buoy')), where u_pot is
the 6-window linear superposition stored on the mask (FluidMask.potential_basis) and
g_c(s) = 1 - exp(-CORRECTION_RAMP_RATE * s). theta keeps the v8 gate g(t) = tanh(t / RAMP_TIME_S).
The interior PDE terms are causally time-weighted (CAUSAL_BINS, CAUSAL_EPSILON_BY_STAGE).
An earlier airflow weight set is NOT a warm start for v9 (it is a full field, not a correction);
warm_start_from accepts this architecture only.
v10_msrff_silu: same (N, 12) contract and the same heads as v9. The spatial lift is a FIXED
(non-trainable) two-band Gaussian random Fourier feature matrix (n_f = 128, sigmas 1.0 and
4.0, a buffer in the state dict) and the trunk is 5 x 320 with SiLU (no per-unit activation
slopes): 636 745 trainable parameters, 1.50x fewer forward MACs than 6 x 384 AdaptiveGELU.
Continuity is not causally weighted; momentum_x/y/z and energy are, with a 0.15 weight floor.
"""

AIRFLOW_PARAM_DIMS = 7  # tau + six mu; the airflow trunk never sees theta
MU_GATE_DIMS = 6
TEMPERATURE_HEAD_WIDTH = 128
TEMPERATURE_HEAD_BIAS_INIT = -3.0
BUOYANCY_HEAD_WIDTH = 128


class FourierMLP(nn.Module):
    """(N, 12) -> (N, 5): [u~, v~, w~, p~, theta]. Spatial Fourier lift only."""

    def __init__(
        self,
        in_features: int = 12,
        out_features: int = 5,
        n_f: int = 128,
        width: int = 320,
        layers: int = 5,
        fourier_scales: Tuple[float, ...] = (1.0, 4.0),
        seed: int = 0,
    ) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(int(seed))
        self.spatial_dims = 3
        self.param_dims = (
            int(in_features) - self.spatial_dims
        )  # 9 = tau + 6 mu + 2 theta
        scales = tuple(float(value) for value in fourier_scales)
        if not scales or any(value <= 0.0 for value in scales):
            raise ValueError(
                f"fourier_scales must all be positive sigmas, got {scales}"
            )
        per_band = int(n_f) // len(scales)
        if per_band < 1:
            raise ValueError(
                f"n_f={n_f} cannot be split over {len(scales)} Fourier bands"
            )
        bands = []
        for index, sigma in enumerate(scales):
            count = (
                per_band
                if index < len(scales) - 1
                else int(n_f) - per_band * (len(scales) - 1)
            )
            bands.append(
                torch.randn(self.spatial_dims, count, generator=generator) * sigma
            )
        self.register_buffer("frequencies", torch.cat(bands, dim=1))
        self.fourier_scales = scales

        self.encoded_width = 2 * int(n_f) + AIRFLOW_PARAM_DIMS  # 256 + 7 = 263
        self.first = nn.Linear(self.encoded_width, width)
        self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(layers - 1))
        self.velocity = nn.Linear(width, 3)
        self.pressure = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 1))
        self.temperature_input_dims = self.param_dims + MU_GATE_DIMS
        self.temperature = nn.Sequential(
            nn.Linear(width + self.temperature_input_dims, TEMPERATURE_HEAD_WIDTH),
            nn.SiLU(),
            nn.Linear(TEMPERATURE_HEAD_WIDTH, TEMPERATURE_HEAD_WIDTH),
            nn.SiLU(),
            nn.Linear(TEMPERATURE_HEAD_WIDTH, 1),
        )
        # Bias -3 gives a small healthy mixing fraction at step 0 (sigmoid(-3) ~= 0.047) with a
        # useful gradient, instead of a zero-init head whose zero-loss terms trip the balancer.
        temperature_out = self.temperature[-1]
        if not isinstance(temperature_out, nn.Linear):
            raise TypeError("temperature head must end in a Linear layer")
        nn.init.zeros_(temperature_out.weight)
        nn.init.constant_(temperature_out.bias, TEMPERATURE_HEAD_BIAS_INIT)
        # outputs [u', v', w', p']: velocity correction (3) + thermal-pressure perturbation (1)
        self.buoyancy_vel = nn.Sequential(
            nn.Linear(width + self.temperature_input_dims + 1, BUOYANCY_HEAD_WIDTH),
            nn.SiLU(),
            nn.Linear(BUOYANCY_HEAD_WIDTH, BUOYANCY_HEAD_WIDTH),
            nn.SiLU(),
            nn.Linear(BUOYANCY_HEAD_WIDTH, 4),
        )
        buoyancy_out = self.buoyancy_vel[-1]
        if not isinstance(buoyancy_out, nn.Linear):
            raise TypeError("buoyancy branch must end in a Linear layer")
        nn.init.zeros_(buoyancy_out.weight)
        nn.init.zeros_(buoyancy_out.bias)
        # Step 0 is then ell * u_pot at every time. Consequence: the velocity head's zero weight also
        # zeroes the trunk gradient from it on step 0 (d/dh = W^T delta = 0); the temperature and
        # pressure heads still train the trunk, and the velocity head trains from step 1 on.
        nn.init.zeros_(self.velocity.weight)
        nn.init.zeros_(self.velocity.bias)

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_f = int(n_f)
        self.width = int(width)
        self.layers = int(layers)

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        """(N, 12) -> (N, 2*n_f + 7): spatial lift plus the time column and the six mu columns."""
        angle = 2.0 * math.pi * (features[:, : self.spatial_dims] @ self.frequencies)
        airflow_params = features[
            :, self.spatial_dims : self.spatial_dims + AIRFLOW_PARAM_DIMS
        ]
        return torch.cat([torch.sin(angle), torch.cos(angle), airflow_params], dim=-1)

    def forward_fields(
        self, features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(N, 12) -> (uvw, pressure, theta), kept separate for derivative memory.

        ``evaluate`` slices the fields apart immediately after ``forward``; returning them
        separately avoids CatBackward0 dragging every sibling branch into each derivative graph.
        The detached ``mix`` input stops velocity Laplacian passes from double-differentiating
        through the temperature head while still letting ``buoyancy_vel`` train through
        ``momentum``/``continuity`` and keeping the explicit buoyancy coupling in
        ``momentum_residual``. ``buoyancy_vel`` emits four outputs: three velocity corrections
        added to ``velocity(hidden)`` and a thermal-pressure perturbation added to
        ``pressure(hidden)``; all are multiplied by ``dtheta_in`` so isothermal inputs are
        unchanged, and the thermal-pressure perturbation is additionally multiplied by
        ``quiescent_gate(mu)`` so a shut, non-isothermal room has no buoyant pressure field.

        ``mix.detach()`` also drops one term from ``evaluate``'s ``du_dtau``: the velocity depends
        on the time column through ``mix`` inside ``buoyancy_vel``, so
        ``du/dt~ = (du/ds) ds/dt~`` misses ``(du/dmix)(dmix/ds) ds/dt~`` when the buoyancy branch
        responds to ``mix``. It was measured on a finite-difference check (du_dtau agrees to
        1.3e-11 with ``buoyancy_vel`` zeroed, differs when it is large); in ft5 the velocity rows
        of ``buoyancy_vel`` are ~0.002 and the branch already reads the time column directly
        through ``thermal_input``, so the missing term is negligible. Kept as the v6 memory trade.
        """
        encoded = self.encode(features)
        hidden_first = F.silu(self.first(encoded))
        hidden = hidden_first
        for linear in self.hidden:
            hidden = F.silu(linear(hidden))
        s_time = features[:, 3:4]
        g_t = startup_ramp_from_s(s_time)
        mu = features[:, 4:10]
        theta_in = features[:, 10:11]
        theta_room = features[:, 11:12]
        dtheta_in = theta_in - theta_room
        mu_gate = torch.tanh(mu / QUIESCENT_DELTA)
        thermal_input = torch.cat(
            [hidden_first, features[:, self.spatial_dims :], mu_gate], dim=-1
        )
        q_gate = quiescent_gate(mu)
        # g_t is the THERMAL start-up gate: theta = theta_room exactly at s = 0. The velocity
        # correction has its own gate g_c (0 at s = 0) on top of the potential flow.
        mix = q_gate * g_t * torch.sigmoid(self.temperature(thermal_input))
        theta = theta_room + dtheta_in * mix
        buoyancy_input = torch.cat([thermal_input, mix.detach()], dim=-1)
        buoy = self.buoyancy_vel(buoyancy_input)
        g_corr = correction_gate(s_time)
        uvw = g_corr * (self.velocity(hidden) + dtheta_in * buoy[:, :3])
        # the thermal-pressure perturbation is gated by the same inlet-activity envelope that
        # makes the masked velocity exactly zero when every window is shut (evaluate() applies
        # the envelope to uvw; the base pressure head stays ungated, as in v6)
        pressure = self.pressure(hidden) + q_gate * g_corr * dtheta_in * buoy[:, 3:4]
        return uvw, pressure, theta

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.cat(self.forward_fields(features), dim=-1)


def physical_temperature(theta: torch.Tensor, scales: Scales) -> torch.Tensor:
    """Dimensionless theta -> Celsius: T = t_min + t_span * theta."""
    return float(scales.t_min) + float(scales.t_span) * theta


def rans_parameter_count(model: nn.Module) -> int:
    """Trainable parameters. Printed at startup: a 256x6 network that reports 50 k is the wrong one."""
    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )


# ---------------------------------------------------------------------------
# The field and its derivatives (T-22)
# ---------------------------------------------------------------------------


@dataclass
class Field:
    """Everything the residuals need, all with a live graph, all in **dimensionless** coordinates."""

    coords: torch.Tensor  # (N, 3) x tilde
    uvw: torch.Tensor  # (N, 3) u tilde, mask applied
    pressure: torch.Tensor  # (N, 1) p tilde
    theta: torch.Tensor  # (N, 1) dimensionless temperature, NOT masked/gated
    theta_room: torch.Tensor  # (N, 1) baseline room temperature from feature column 11
    jacobian: torch.Tensor | None  # (N, 3, 3) d u_i~ / d x_j~, None when not requested
    laplacian: (
        torch.Tensor | None
    )  # (N, 3)   sum_j d2 u_i~ / d x_j~2, None when not requested
    mask: torch.Tensor  # (N, 1)   ell
    wall_distance: (
        torch.Tensor
    )  # (N, 1)   METRES, kept in the graph (nu_t depends on it)
    tau: torch.Tensor | None = (
        None  # (N, 1) the global network time s, a LEAF when transient
    )
    du_dtau: torch.Tensor | None = (
        None  # (N, 3) d u_i~ / d(t~), None when the time term is off
    )
    grad_theta: torch.Tensor | None = None  # (N, 3) d theta / d x~
    lap_theta: torch.Tensor | None = None  # (N, 1) sum_j d2 theta / dx~_j^2
    dtheta_dtau: torch.Tensor | None = None  # (N, 1) d theta / d(t~)
    div_grad: torch.Tensor | None = (
        None  # (N, 3) grad(div u~) from the Laplacian's passes
    )


def jacobian(field: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """(N,3) -> (N,3,3): d field_i / d coords_j, graph kept. Three backward passes."""
    rows = [
        torch.autograd.grad(
            field[:, i].sum(), coords, create_graph=True, retain_graph=True
        )[0]
        for i in range(field.shape[1])
    ]
    return torch.stack(rows, dim=1)


def laplacian_and_div_grad(
    jac: torch.Tensor, coords: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(N,3,3) -> (lap (N,3), grad(div u~) (N,3)) in nine backward passes total.

    ``grad(div u)`` is ``sum_i d^2 u_i / (dx_i dx_k)`` = ``sum_i`` of the nine gradients at
    ``i == j``, so it falls out of the Laplacian's own loop at no extra pass. ``coords`` is the
    derivative leaf: (N, 3) in a steady pass, (N, 4) when the global time column is a leaf too;
    only the first three columns are spatial.
    """
    rows = []
    div_grad = torch.zeros_like(coords[:, :3])
    for i in range(3):
        row_total = None
        for j in range(3):
            g_ij = torch.autograd.grad(
                jac[:, i, j].sum(), coords, create_graph=True, retain_graph=True
            )[0][:, :3]
            row_total = g_ij[:, j] if row_total is None else row_total + g_ij[:, j]
            if i == j:
                div_grad = div_grad + g_ij
        rows.append(row_total)
    return torch.stack(rows, dim=1), div_grad


def laplacian_from_jacobian(jac: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """(N,3,3) -> (N,3): the second derivatives only, using the Jacobian already in hand."""
    return laplacian_and_div_grad(jac, coords)[0]


QUIESCENT_DELTA = 0.004
"""Width of the inlet-activity gate, in units of the summed parameter vector.

``psi(mu) = tanh(sum(mu) / QUIESCENT_DELTA)`` is exactly 0 at ``mu = 0`` -- audit A3 --
and 0.987 at a single window opened to ``mu = 0.01``, the weakest sparse draw. The old
value 0.02 attenuated mu = 0.01 by 54 %, inflating the learned velocity by 2.16x and
damping low-speed inlet temperature.
"""


def quiescent_gate(mu: torch.Tensor) -> torch.Tensor:
    """(N,1) inlet-activity envelope from the (N,6) parameter block."""
    return torch.tanh(mu.sum(dim=1, keepdim=True) / QUIESCENT_DELTA)


def evaluate(
    model: nn.Module,
    mask_module: FluidMask,
    features: torch.Tensor,
    scales: Scales,
    transient: bool,
    need_jacobian: bool = True,
    need_laplacian: bool = True,
) -> Field:
    """``features`` (N, 12) dimensionless -> ``Field``. Derivatives w.r.t. **x̃**, and w.r.t. **t~**.

    **Pass the flags honestly.** Most of a step's points are boundary samples, and none of them
    needs a second derivative: the windows need ``uvw`` alone (zero backward passes), the doors
    need ``uvw``, ``p`` and the Jacobian (three, first-order), and only the interior
    momentum/continuity batch needs the Laplacian (nine more) and ``du/dt~`` (three).

    Three things this signature must also get right, because both are silent until they crash:

    * the residual is dimensionless, so the spatial leaf is ``x̃`` -- differentiating in metres scales
      advection by ``L_ref = 7.74`` and diffusion by ``L_ref² = 59.8``;
    * the transient term needs du/d(t~), so the time column must be differentiable in the graph.
      In v10 the three spatial columns and the time column share ONE ``(N, 4)`` leaf ``xt``; the
      slices ``x_tilde`` / ``tau`` are built from it and the forward pass reads ``linked`` built
      from those slices, so ``x_tilde`` stays an ancestor of the pressure and viscosity fields
      that ``momentum_residual`` differentiates w.r.t. ``coords``. The network's column is the
      global time s, so the derivative differentiated here is d/ds and multiplied by ``ds/dt~``
      (``ds_dt_tilde``): what comes out is already d/d(t~), which is why ``interior_residuals``
      hands the residual ``dt_tau = 1.0``. A plain ``cat`` of the columns without a leaf raises
      ``One of the differentiated Tensors does not require grad``.
    * three backward passes on ``uvw`` w.r.t. ``xt`` give the Jacobian (columns 0:3) and du/ds
      (column 3) at once, and one on ``theta`` gives grad theta and dtheta/ds.

    The centre is built on ``x_tilde.device``: a CPU tensor here makes every later subtraction fail on
    MPS with ``Expected all tensors to be on the same device``.
    """
    if need_laplacian and not need_jacobian:
        raise ValueError(
            "need_laplacian=True requires need_jacobian=True: the Laplacian is built "
            "from the Jacobian, so asking for it alone would quietly compute both"
        )
    if need_jacobian and not torch.is_grad_enabled():
        # the cryptic failure this replaces is "element 0 of tensors does not require grad", raised
        # from inside autograd three frames away from the caller that wrapped the call in no_grad
        raise RuntimeError(
            "evaluate(need_jacobian=True) inside torch.no_grad(): a derivative needs a "
            "graph. Wrap the call in torch.enable_grad() or pass "
            "need_jacobian=False, need_laplacian=False"
        )
    if transient:
        # One (N, 4) leaf: the three spatial columns and the global time column together. Three
        # backward passes on uvw then give both the Jacobian (columns 0:3) and du/ds (column 3),
        # and one on theta gives both grad theta and dtheta/ds: four fewer passes per step than
        # differentiating x and s separately, with identical values.
        xt = features[:, :4].detach().clone().requires_grad_(True)
        x_tilde = xt[:, :3]
        tau = xt[:, 3:4]
        derivative_leaf = xt
        # Build `linked` from the SLICES x_tilde and tau, not from xt directly: x_tilde is what
        # Field.coords carries, and momentum_residual / interior_residuals differentiate p and
        # nu_eff w.r.t. coords. A sibling slice of xt is NOT in p's graph (xt -> cat -> head),
        # so autograd.grad(p, x_tilde) would raise "One of the differentiated Tensors appears to
        # not have been used in the graph". Through x_tilde the leaf is still xt, so
        # jacobian(uvw, derivative_leaf) and theta_grad w.r.t. xt keep working.
        linked = torch.cat([x_tilde, tau, features[:, 4:]], dim=-1)
    else:
        x_tilde = features[:, :3].detach().clone().requires_grad_(True)
        tau = features[:, 3:4].detach().clone()
        derivative_leaf = x_tilde
        linked = torch.cat([x_tilde, tau, features[:, 4:]], dim=-1)
    if isinstance(model, FourierMLP):
        raw_uvw, raw_pressure, theta = model.forward_fields(linked)
    else:
        raw = model(linked)
        raw_uvw = correction_gate(linked[:, 3:4]) * raw[:, 0:3]
        raw_pressure, theta = raw[:, 3:4], raw[:, 4:5]
    centre = torch.as_tensor(scales.centre, dtype=x_tilde.dtype, device=x_tilde.device)
    coords_m = x_tilde * scales.l_ref + centre
    distance = mask_module.wall_distance(coords_m)  # metres, differentiable
    ell = torch.tanh(distance / mask_module.delta_wall)
    # v9 ansatz, unchanged: the total velocity is the potential flow plus the gated correction
    mu = linked[:, 4:10]
    u_pot = mask_module.potential_velocity(coords_m, mu)
    uvw = ell * (u_pot + quiescent_gate(mu) * raw_uvw)
    # theta is NOT masked by ell or quiescent_gate
    theta_room = linked[:, 11:12]
    chain = ds_dt_tilde(tau.detach(), scales) if transient else None
    full_jac = (
        jacobian(uvw, derivative_leaf) if need_jacobian else None
    )  # (N, 3, 3 or 4)
    jac = full_jac[:, :, :3] if full_jac is not None else None
    du_dtau = None
    if transient:
        if full_jac is not None:
            du_dtau = full_jac[:, :, 3] * chain
        else:
            du_dtau = (
                torch.stack(
                    [
                        torch.autograd.grad(
                            uvw[:, i].sum(),
                            derivative_leaf,
                            create_graph=True,
                            retain_graph=True,
                        )[0][:, 3]
                        for i in range(3)
                    ],
                    dim=1,
                )
                * chain
            )
    lap = None
    div_grad = None
    if need_laplacian and jac is not None:
        lap, div_grad = laplacian_and_div_grad(jac, derivative_leaf)
    grad_theta = None
    lap_theta = None
    dtheta_dtau = None
    if need_jacobian:
        theta_grad = torch.autograd.grad(
            theta,
            derivative_leaf,
            torch.ones_like(theta),
            create_graph=True,
            retain_graph=True,
        )[0]
        grad_theta = theta_grad[:, :3]
        if transient:
            dtheta_dtau = theta_grad[:, 3:4] * chain
    elif transient:
        time_grad = torch.autograd.grad(
            theta,
            derivative_leaf,
            torch.ones_like(theta),
            create_graph=True,
            retain_graph=True,
        )[0]
        dtheta_dtau = time_grad[:, 3:4] * chain
    if need_laplacian and grad_theta is not None:
        lap_theta = torch.stack(
            [
                torch.autograd.grad(
                    grad_theta[:, j].sum(),
                    derivative_leaf,
                    create_graph=True,
                    retain_graph=True,
                )[0][:, j]
                for j in range(3)
            ],
            dim=1,
        ).sum(dim=1, keepdim=True)
    return Field(
        coords=x_tilde,
        uvw=uvw,
        pressure=raw_pressure,
        theta=theta,
        theta_room=theta_room,
        jacobian=jac,
        laplacian=lap,
        mask=ell,
        wall_distance=distance,
        tau=tau if transient else None,
        du_dtau=du_dtau,
        grad_theta=grad_theta,
        lap_theta=lap_theta,
        dtheta_dtau=dtheta_dtau,
        div_grad=div_grad,
    )


# ---------------------------------------------------------------------------
# The residual engine (T-23, T-24)
# ---------------------------------------------------------------------------


def eddy_viscosity(
    uvw: torch.Tensor,
    wall_distance: torch.Tensor,
    h_room: float,
    l_ref: float,
    eps_u: float = 1e-3,
) -> torch.Tensor:
    """(N,1): ``nu_t = 0.03874 * sqrt(|u|^2 + eps^2) * l_m / L_ref``, ``l_m = (H/10) tanh(kappa d/(H/10))``.

    Chen & Xu. The tanh saturation replaces ``min(kappa d, 0.1 H)`` so ``d nu_t / dx`` is continuous;
    ``l_m -> 0`` on the wall, so ``nu_t -> 0`` there and the closed end panels cannot carry an
    artificial flux. ``eps_u`` keeps the speed gradient finite at exactly zero.
    """
    kappa = 0.41
    h_ten = float(h_room) / 10.0
    mixing_length = h_ten * torch.tanh(kappa * wall_distance / h_ten)
    speed = torch.sqrt((uvw**2).sum(dim=1, keepdim=True) + eps_u**2)
    return 0.03874 * speed * (mixing_length / float(l_ref))


def continuity(field: Field) -> torch.Tensor:
    """``R_cont`` (N,1) = du/dx + dv/dy + dw/dz, the trace of the Jacobian."""
    if field.jacobian is None:
        raise ValueError(
            "continuity needs field.jacobian: call evaluate with need_jacobian=True"
        )
    return field.jacobian.diagonal(dim1=1, dim2=2).sum(dim=1, keepdim=True)


def momentum_residual(
    uvw: torch.Tensor,
    p: torch.Tensor,
    coords: torch.Tensor,
    nu_eff: torch.Tensor,
    dt_tau: float | None = None,
    du_dtau: torch.Tensor | None = None,
    keep_divergence: bool = True,
    jac: torch.Tensor | None = None,
    lap: torch.Tensor | None = None,
    div_grad: torch.Tensor | None = None,
    nu_grad: torch.Tensor | None = None,
    theta: torch.Tensor | None = None,
    theta_room: torch.Tensor | None = None,
    ri_0: float = 0.0,
) -> torch.Tensor:
    """``R_mom`` (N,3), the pure function the gates call (no model, no Field).

        alpha/dt_tau * du_i/dtau + u_j du_i/dx_j + dp/dx_i                      <- the graph's terms
        - 2 * d nu_eff/dx_j * S_ij - nu_eff * (laplacian(u_i) + d R_cont/dx_i)   <- the stress

    ``coords`` is **x̃**, so every derivative here is dimensionless; ``dt_tau`` is 1.0 with the global
    time coordinate (``du_dtau`` from ``evaluate`` is already d/d(t~), the chain factor ds/dt~ is
    applied there), and ``du_dtau`` is supplied by ``evaluate`` because only it holds the time leaf.
    ``dt_tau=None`` skips the time term (steady scoring), and passing a ``dt_tau`` without
    ``du_dtau`` is an error rather than a silent zero.
    ``jac``/``lap`` are optional precomputed derivatives: the trainer always passes them, the gates
    never do. ``div_grad`` is the optional precomputed ``grad(div u~)`` (``evaluate``'s Laplacian
    loop produces it) and ``nu_grad`` the optional ``grad nu_eff`` (``interior_residuals``
    computes it once for momentum and energy together); when omitted they are computed here.
    ``keep_divergence=False`` drops ``nu*dR_cont/dx_i``; the gate measures that difference
    against ``nu*|dR_cont/dx_i|`` so nobody can "simplify" the term away later.

    Three details that are sign errors waiting to happen:

    * the advection is ``u_j du_i/dx_j`` -- a contraction over ``j``, the *derivative* index. An
      ``einsum("ni,nij->nj")`` computes ``∇(|u|^2/2)`` instead, which is only equal when the field is
      divergence-free and irrotational; on a trigonometric test field it is wrong by 8.7 against a
      residual of order 10;
    * ``S_ij`` is symmetric, and the product-rule term is ``-2 (d nu_eff/dx_j) S_ij``, again a
      contraction over ``j``;
    * ``d R_cont/dx_i`` stays **inside** the viscous term. Dropping it assumes divergence-free, which
      is false until convergence.
    """
    if dt_tau is not None and du_dtau is None:
        raise ValueError(
            "dt_tau without du_dtau: a transient window would silently train as steady"
        )
    if jac is None:
        jac = jacobian(uvw, coords)
    if lap is None:
        lap = laplacian_from_jacobian(jac, coords)

    divergence = jac.diagonal(dim1=1, dim2=2).sum(dim=1, keepdim=True)
    # Skew-symmetric advection: C_skew(u) = (u.grad)u + 0.5 u (div u). Identical to (u.grad)u
    # wherever the field is divergence-free -- which is every converged answer -- and its volume
    # integral satisfies int(u . C_skew) dV = oint(0.5 |u|^2 (u.n)) dA, i.e. it creates no interior
    # kinetic energy even while div u != 0 mid-training. The plain form injects
    # -0.5 |u|^2 div u in every converging region, and the throat ahead of door_0 is one
    # (docs/RANS_EVAL_i25996.md section 4): that energy appeared as the 13.17 m/s jet.
    advection = (jac * uvw.unsqueeze(1)).sum(dim=-1) + 0.5 * uvw * divergence
    # (N,3): the x component alone would drop dp/dy and dp/dz from the momentum equation.
    # Explicit grad_outputs ones is the same seed as p.sum() but avoids an MPS higher-order
    # autograd NaN when the pressure head is returned separately from the other branches.
    pressure_gradient = torch.autograd.grad(
        p, coords, torch.ones_like(p), create_graph=True, retain_graph=True
    )[0]
    strain = 0.5 * (jac + jac.transpose(1, 2))
    if nu_grad is not None:
        nu_gradient = nu_grad
    elif nu_eff.requires_grad:
        nu_gradient = torch.autograd.grad(
            nu_eff.sum(), coords, create_graph=True, retain_graph=True
        )[0]
    else:
        # A constant viscosity is a legitimate configuration -- the laminar comparison uses one -- and
        # its gradient is exactly zero. autograd would raise "does not require grad" instead, which
        # says nothing about the physics.
        nu_gradient = torch.zeros_like(coords)
    product_rule = -2.0 * (strain * nu_gradient.unsqueeze(1)).sum(dim=-1)
    if keep_divergence:
        if div_grad is not None:
            divergence_gradient = div_grad
        elif divergence.requires_grad:
            divergence_gradient = torch.autograd.grad(
                divergence.sum(), coords, create_graph=True, retain_graph=True
            )[0]
        else:
            # An identically-zero or analytically-constant field has a divergence with no graph --
            # autograd returns a detached constant for a linear function, and asking again raises
            # "does not require grad". Its gradient is zero, which is the answer, not an error.
            divergence_gradient = torch.zeros_like(coords)
        viscous = -nu_eff * (lap + divergence_gradient)
    else:
        viscous = -nu_eff * lap
    residual = advection + pressure_gradient + product_rule + viscous
    if dt_tau is not None and du_dtau is not None:
        residual = residual + du_dtau / float(dt_tau)
    if (theta is None) != (theta_room is None):
        raise ValueError("theta and theta_room must be provided together")
    if theta is not None and theta_room is not None and float(ri_0) != 0.0:
        buoyancy_z = float(ri_0) * (theta - theta_room).reshape(-1)
        buoyancy = torch.stack(
            [torch.zeros_like(buoyancy_z), torch.zeros_like(buoyancy_z), buoyancy_z],
            dim=1,
        )
        residual = residual - buoyancy
    return residual


def energy_residual(
    uvw: torch.Tensor,
    theta: torch.Tensor,
    theta_room: torch.Tensor,
    coords: torch.Tensor,
    alpha_eff: torch.Tensor,
    dt_tau: float | None = None,
    dtheta_dtau: torch.Tensor | None = None,
    jac: torch.Tensor | None = None,
    grad_theta: torch.Tensor | None = None,
    lap_theta: torch.Tensor | None = None,
    alpha_grad: torch.Tensor | None = None,
) -> torch.Tensor:
    """R_energy (N, 1): skew-symmetric variable-diffusivity thermal transport.

    R = dtheta/dtau / dt_tau + u_j dtheta/dx_j + 0.5 (theta - theta_room) div(u)
        - d alpha_eff/dx_j dtheta/dx_j - alpha_eff laplacian(theta).
    All derivatives are w.r.t. x~; dt_tau = 1.0 with the global time coordinate (``dtheta_dtau``
    is already d/d(t~)). ``alpha_grad`` is the optional precomputed ``grad alpha_eff``.
    """
    if dt_tau is not None and dtheta_dtau is None:
        raise ValueError("dt_tau without dtheta_dtau in transient energy residual")
    if grad_theta is None:
        grad_theta = torch.autograd.grad(
            theta,
            coords,
            torch.ones_like(theta),
            create_graph=True,
            retain_graph=True,
        )[0]
    if lap_theta is None:
        lap_theta = torch.stack(
            [
                torch.autograd.grad(
                    grad_theta[:, j].sum(), coords, create_graph=True, retain_graph=True
                )[0][:, j]
                for j in range(3)
            ],
            dim=1,
        ).sum(dim=1, keepdim=True)
    if jac is None:
        jac = jacobian(uvw, coords)

    divergence = jac.diagonal(dim1=1, dim2=2).sum(dim=1, keepdim=True)
    advection = (uvw * grad_theta).sum(dim=1, keepdim=True) + 0.5 * (
        theta - theta_room
    ) * divergence
    if alpha_grad is not None:
        alpha_gradient = alpha_grad
    elif alpha_eff.requires_grad:
        alpha_gradient = torch.autograd.grad(
            alpha_eff.sum(), coords, create_graph=True, retain_graph=True
        )[0]
    else:
        alpha_gradient = torch.zeros_like(coords)
    diffusion = (
        -(alpha_gradient * grad_theta).sum(dim=1, keepdim=True) - alpha_eff * lap_theta
    )
    residual = advection + diffusion
    if dt_tau is not None and dtheta_dtau is not None:
        residual = residual + dtheta_dtau / float(dt_tau)
    return residual


DOOR_GRAD_SCALE = 0.05
"""Dimensionless weight on ``du~/dn~ = 0`` at a door, against ``p~ = 0``.

A stated scale, not a transport coefficient. ``2 * nu_eff`` looked physical and was inert: near the
doors nu_eff measures 5e-5 (0.05 m from the wall at |u| = 0.5) to 1.4e-3 (1 m away at |u| = 1), so
under the squared loss its gradient contribution scales as (2 nu_eff)^2 = 4e-9 .. 7e-6 against p^2
-- five to eight orders weaker, i.e. a row that only prints. 0.05 is 0.39 m of physical relaxation
length, the order of the doorway's own dimensions (the throat slab sits 0.24 m upstream of the door
plane), so the row is the same size as the gauge it sits beside.
"""


def window_residual(
    field: Field,
    patch_index: torch.Tensor,
    mu: torch.Tensor,
    frame: torch.Tensor,
    inward: torch.Tensor,
    u_max_over_u_ref: float,
    ramp: torch.Tensor,
) -> torch.Tensor:
    """``R_win`` (N,3) = u - (U_max/U_ref) * mu_k * w_frame * g(tau) * n_in.

    ``patch_index`` selects each row's inlet (0-5), ``mu`` (N,6) holds the parameter vector, ``frame``
    the aperture taper, ``ramp`` the start-up ``g(tau)`` and ``inward`` the unit normal per row.
    """
    index = patch_index.reshape(-1, 1).long()
    drive = mu.gather(1, index) if mu.shape[1] > 1 else mu
    target = float(u_max_over_u_ref) * drive * frame * ramp * inward
    return field.uvw - target


def door_residual(
    field: Field,
    outward: torch.Tensor,
) -> torch.Tensor:
    """``R_door`` (N, 5) = [p~, DOOR_GRAD_SCALE * (grad u~) . n_out,
    DOOR_GRAD_SCALE * (grad theta) . n_out].

    Three independent statements, one per column block, so none can pay for another: the gauge
    ``p~ = 0`` on the outflow plane (column 0), the homogeneous Neumann condition
    ``du~/dn_out = 0`` (columns 1-3), and zero normal temperature gradient (column 4).
    Summing them into one traction let the network spike the local normal gradient inside door_0
    and park the bill on p -- that is the 13.17 m/s jet.

    There is **no backflow panel** (decided in review): net throughflow is enforced by ``flux``,
    ``door_flux`` and the throat ``slab_flux`` plane, and a local "an outlet must not reverse" row
    was the one that wanted to share a column with p.
    """
    if field.jacobian is None or field.grad_theta is None:
        raise ValueError(
            "door_residual needs field.jacobian and field.grad_theta: call evaluate with "
            "need_jacobian=True"
        )
    normal = outward.reshape(-1, 3)
    du_dn = (field.jacobian * normal.unsqueeze(1)).sum(dim=-1)  # (N, 3)
    dtheta_dn = (field.grad_theta * normal).sum(dim=-1, keepdim=True)  # (N, 1)
    return torch.cat(
        [field.pressure, DOOR_GRAD_SCALE * du_dn, DOOR_GRAD_SCALE * dtheta_dn], dim=1
    )


def flux_residual(
    uvw_windows: torch.Tensor,
    uvw_doors: torch.Tensor,
    areas_m2: torch.Tensor,
    inward: torch.Tensor,
    outward: torch.Tensor,
    l_ref: float,
    q_ref: float,
) -> torch.Tensor:
    """``R_flux`` (B,1), computed from the boundary batches -- no separate flux points.

    ``uvw_windows`` is ``(B, 6, M, 3)`` and ``uvw_doors`` ``(B, 2, Q, 3)``, exactly the rows the
    window and door residuals already evaluate. ``areas_m2`` is ``(8,)`` in **square metres**.

    **Divide the areas by ``L_ref²`` before they meet the velocity.** The residual is dimensionless:
    its terms are ``Ã_k * mean(u.n)`` with ``Ã_k = A_k / L_ref²``. Passing ``A`` in m² multiplies the
    residual by ``L_ref² = 59.8`` and the loss by ``L_ref⁴ = 3581``, which the loss balancer hides but
    the raw total in the log does not.

    **And divide the imbalance by ``q_ref``**, the plug inflow of six fully open windows (0.0705 at
    this geometry). Unnormalised, its gradient was ``1/q_ref² = 201`` times weaker than
    ``slab_flux``'s at the same residual, which is why the term sat at 0.1 % of the total.
    """
    tilde_areas = areas_m2 / float(l_ref) ** 2
    inflow = (
        tilde_areas[:6] * (uvw_windows * inward.view(1, 6, 1, 3)).sum(-1).mean(dim=-1)
    ).sum(-1, keepdim=True)
    outflow = (
        tilde_areas[6:] * (uvw_doors * outward.view(1, 2, 1, 3)).sum(-1).mean(dim=-1)
    ).sum(-1, keepdim=True)
    return (inflow - outflow) / float(q_ref)


def door_throughflow(
    uvw_doors: torch.Tensor,
    outward: torch.Tensor,
    areas_m2: torch.Tensor,
    l_ref: float,
    q_in: torch.Tensor,
    q_ref: float,
) -> torch.Tensor:
    """(B,1): the doors' net outflow less the inflow the windows were told to supply, over q_ref.

    ``uvw_doors`` is (B, 2, Q, 3) -- the rows ``door_residual`` already evaluates -- ``outward`` (2, 3),
    ``areas_m2`` (8,) in square metres with the doors last, ``q_in`` (B,) from :func:`window_inflow`.

    Why this exists. ``flux`` states the same balance but unnormalised, so its gradient at a residual
    of 7.7e-3 is 1/q_ref^2 = 201 times weaker than ``slab_flux``'s at the same size: the optimiser
    keeps the air down to y = 0.45 (the last plain slab) and lets it evaporate in the final 40 cm,
    where the doors offer only a traction condition. Measured on the 20 000-step field, 20 % of the
    inflow is lost between y = 0.48 and the door plane and 30 % in the last 2 m.

    Normalised by ``q_ref`` so a stage-start residual is O(1), like ``slab_flux``.
    """
    n_doors = uvw_doors.shape[1]
    tilde = areas_m2[-n_doors:].reshape(1, n_doors) / float(l_ref) ** 2
    net_out = (
        tilde * (uvw_doors * outward.reshape(1, n_doors, 1, 3)).sum(-1).mean(dim=2)
    ).sum(dim=1, keepdim=True)
    return (net_out - q_in.reshape(-1, 1)) / float(q_ref)


def window_thermal_residual(
    theta: torch.Tensor,
    drive: torch.Tensor,
    theta_in: torch.Tensor,
    theta_room: torch.Tensor,
    ramp: torch.Tensor,
    frame: torch.Tensor,
    delta: float = QUIESCENT_DELTA,
) -> torch.Tensor:
    """(N, 1): theta - [gamma_k theta_in + (1 - gamma_k) theta_room],
    gamma = tanh(drive / delta) * ramp * frame.

    ``frame`` is the same aperture frame taper used by the velocity inlet condition: it is 1 in
    the window core and 0 on the sash, so open-window temperature blends to theta_room at the
    frame instead of forming an artificial discontinuity with walls_t. ``ramp`` multiplies after
    the tanh so the aperture temperature follows the 1 s velocity gate g(t) instead of saturating
    within ~10 ms of t = 0 while the gated velocity is still ~0.
    """
    gate = torch.tanh(drive / float(delta)) * ramp * frame
    target = gate * theta_in + (1.0 - gate) * theta_room
    return theta - target


def balanced_window_weights(drive: torch.Tensor) -> torch.Tensor:
    """(B, W, M) or (B, W, M, 1) -> detached sqrt weights, 50/50 per mixed row."""
    orig_shape = drive.shape
    d = drive.squeeze(-1) if (drive.ndim == 4 and drive.shape[-1] == 1) else drive
    if d.ndim != 3:
        raise ValueError(f"Expected (B, W, M) or (B, W, M, 1), got {tuple(orig_shape)}")
    is_open = (d > 0.0).to(d.dtype)
    open_frac = is_open.mean(dim=(1, 2), keepdim=True)
    closed_frac = 1.0 - open_frac
    mixed = (open_frac > 0.0) & (closed_frac > 0.0)
    w_mixed = torch.where(
        d > 0.0,
        0.5 / open_frac.clamp(min=1e-4),
        0.5 / closed_frac.clamp(min=1e-4),
    )
    weight = torch.where(mixed, w_mixed, torch.ones_like(d))
    return weight.sqrt().reshape(orig_shape).detach()


# ---------------------------------------------------------------------------
# Losses, balancing and one step (Phase 6)
# ---------------------------------------------------------------------------


FEATURE_DIM = 12
PARAM_DIM = 8
# mu = 0.3 (1.5 m/s), theta_in = 0.2 (16 C), theta_room = 0.4 (22 C)
SNAPSHOT_PARAMS = np.array([[0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.2, 0.4]], dtype=np.float64)


def to_features(
    points_m: np.ndarray, tau: np.ndarray, params: np.ndarray, scales: Scales
) -> torch.Tensor:
    """Metres + network time + 8 parameters -> the network's (N, 12) input.

    Column order: ``x̃, ỹ, z̃, s, μ_1 .. μ_6, θ_in, θ_room``, where ``s`` is the global time
    ``global_time_s(t_seconds)`` in [0, 1] (the argument is named ``tau`` for the callers that
    still pass the scalar model's tau). The spatial part is non-dimensionalised here, once, so no
    residual ever sees metres.
    """
    points = np.asarray(points_m, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] == 0:
        return torch.zeros((0, FEATURE_DIM), dtype=torch.float64)
    x_tilde = (points - np.asarray(scales.centre, dtype=np.float64)) / float(
        scales.l_ref
    )
    tau_column = np.asarray(tau, dtype=np.float64).reshape(-1, 1)
    param_columns = np.asarray(params, dtype=np.float64).reshape(points.shape[0], -1)
    stacked = np.concatenate([x_tilde, tau_column, param_columns], axis=1)
    if stacked.shape[1] != FEATURE_DIM:
        raise ValueError(
            "expected 12 features (3 space + tau + 6 mu + theta_in + theta_room), "
            f"got {stacked.shape[1]}"
        )
    return torch.as_tensor(stacked, dtype=torch.float64)


def _tile_rows(rows: np.ndarray, count: int) -> np.ndarray:
    """(count, P): parameter rows repeated to cover every point."""
    rows = np.asarray(rows, dtype=np.float64).reshape(len(rows), -1)
    per_row = max(1, -(-int(count) // len(rows)))
    return np.repeat(rows, per_row, axis=0)[: int(count)]


def batch_geometry(geometry: Geometry) -> GeometryArrays:
    """The opening arrays a training step needs, in the layout ``flux_residual`` expects.

    Windows first, then doors, so ``areas_m2[:6]`` and ``inward`` line up and ``areas_m2[6:]`` and
    ``outward`` do too -- the same convention as the residual's slicing.
    """
    patches = list(geometry.inlets) + list(geometry.doors)
    return {
        "inward": torch.as_tensor(
            np.stack([patch.inward_normal for patch in geometry.inlets]),
            dtype=torch.float64,
        ),
        "outward": torch.as_tensor(
            np.stack([patch.outward_normal for patch in geometry.doors]),
            dtype=torch.float64,
        ),
        "areas_m2": torch.as_tensor(
            [patch.area for patch in patches], dtype=torch.float64
        ),
        "aperture_low": torch.as_tensor(
            np.stack([patch.aperture_low for patch in patches]), dtype=torch.float64
        ),
        "aperture_high": torch.as_tensor(
            np.stack([patch.aperture_high for patch in patches]), dtype=torch.float64
        ),
        "in_plane": torch.as_tensor(
            [[axis != patch.axis for axis in range(3)] for patch in patches]
        ),
    }


@dataclass(frozen=True)
class Batch:
    """One step's points, already in feature space, plus the opening arrays they refer to."""

    interior: torch.Tensor  # (N, 12)
    windows: torch.Tensor  # (B, 6, M, 12)
    doors: torch.Tensor  # (B, 2, Q, 12)
    mu: torch.Tensor  # (B, 6)
    point_counts: Tuple[int, int]  # (M, Q)
    inward: torch.Tensor  # (6, 3)
    outward: torch.Tensor  # (2, 3)
    areas_m2: torch.Tensor  # (8,)
    aperture_low: torch.Tensor  # (8, 3)
    aperture_high: torch.Tensor  # (8, 3)
    in_plane: torch.Tensor  # (8, 3) bool
    closed: torch.Tensor | None = (
        None  # (Nc, 12) the two sealed panes, target velocity zero
    )
    slabs: torch.Tensor | None = (
        None  # (S, B, M, 12) interior y-planes for the flux residual
    )
    slab_areas: torch.Tensor | None = (
        None  # (S, 1) each plane's fluid section, in L_ref^2 units
    )
    walls: torch.Tensor | None = None  # (Nw, 12) sealed panes + near-wall thermal nodes


@dataclass
class Stage:
    """One booked stretch: which row of ``STAGE_TIME_MIX``, which parameters, how long."""

    label: str
    window: int  # 1..4: the index into STAGE_TIME_MIX (window 4 is steady + replay)
    iterations: int
    lr: float
    parameterised: bool
    points: SampleConfig
    nu_floor: float = (
        0.0  # dimensionless floor on the laminar part; 0.0 is the unmodified PDE
    )
    causal_epsilon: float = (
        0.0  # causal time-weight sharpness; 0 disables the weighting
    )


LossKey = Literal[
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
]
"""The thirteen term names, as a type: a bare ``str`` key is how a typo becomes a silent weight."""

LOSS_KEYS: Tuple[LossKey, ...] = (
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

Weights = Mapping[LossKey, float]
TermValues = Dict[LossKey, float]
TermTensors = Mapping[LossKey, "torch.Tensor"]

BALANCED_KEYS: Tuple[LossKey, ...] = tuple(key for key in LOSS_KEYS if key != "sealed")
"""Every loss term except ``sealed``.

``sealed`` is 0.0e+00 on every logged step: the exact-pane cap in ``FluidMask.wall_distance``
holds the two closed panes still structurally, so the term only consumed a balancer weight
(0.11-0.31 on rans_dynamic_1). It stays in the log and the CSV as the A2 cross-check, weighted
by zero: ``_weighted_loss`` reads ``weights.get("sealed", 0.0)``.
"""


class Residuals(TypedDict, total=False):
    """One step's raw residuals, in the shapes the reductions need.

    ``total=False`` is not laziness: ``interior_residuals`` produces only ``momentum`` and
    ``continuity``, ``boundary_residuals`` produces only the rest, and ``scalar_losses`` accepts
    either. The shapes differ per key, which is the reason this is a TypedDict and not a tensor dict.
    """

    momentum: "torch.Tensor"  # (N, 3) dimensionless momentum residual
    continuity: "torch.Tensor"  # (N,)
    energy: "torch.Tensor"  # (N, 1) thermal transport residual
    windows: "torch.Tensor"  # (N, 3)
    windows_t: "torch.Tensor"  # (N, 1) window temperature target residual
    doors: "torch.Tensor"  # (N, 5): gauge, 3 velocity gradients, thermal gradient
    walls_t: "torch.Tensor"  # (Nw, 1) wall thermal condition residual
    flux: "torch.Tensor"  # (B,)
    slab_flux: "torch.Tensor"  # (S, B)
    door_flux: "torch.Tensor"  # (B, 1)
    sealed: "torch.Tensor"  # (Nc, 3)

    # ``total=False`` is not laziness: ``interior_residuals`` produces only ``momentum``,
    # ``continuity`` and ``energy``, ``boundary_residuals`` produces only the rest, and
    # ``scalar_losses`` accepts either.


class ScalarLosses(TypedDict, total=False):
    """The thirteen scalars, before the weights. Same ``total=False`` reason as ``Residuals``."""

    momentum_x: "torch.Tensor"
    momentum_y: "torch.Tensor"
    momentum_z: "torch.Tensor"
    continuity: "torch.Tensor"
    energy: "torch.Tensor"
    windows: "torch.Tensor"
    windows_t: "torch.Tensor"
    doors: "torch.Tensor"
    walls_t: "torch.Tensor"
    flux: "torch.Tensor"
    slab_flux: "torch.Tensor"
    door_flux: "torch.Tensor"
    sealed: "torch.Tensor"


class GeometryArrays(TypedDict):
    """What every batch needs to know about the eight openings, in patch order."""

    inward: "torch.Tensor"  # (6, 3)
    outward: "torch.Tensor"  # (2, 3)
    areas_m2: "torch.Tensor"  # (8,)
    aperture_low: "torch.Tensor"  # (8, 3) metres
    aperture_high: "torch.Tensor"  # (8, 3) metres
    in_plane: "torch.Tensor"  # (8, 3) bool


class StratumMix(TypedDict):
    """The realised share of each interior stratum -- the measured mix, not the requested one."""

    bulk: float
    jet: float
    door: float
    edge: float


class AuditNumbers(TypedDict):
    """Every number ``audit_field`` writes to ``audit.json``. A1-A8, named.

    Complete on purpose: the function accumulates into a plain float dictionary and returns this
    shape once, so a missing check is a type error rather than a silently absent key. A5 may be
    ``nan`` -- that is a value, not a gap.
    """

    A1_flux_ratio: float
    A1_door0_ratio: float
    A1_door1_ratio: float
    A2_sealed_mask_mean: float
    A2_sealed_mean_speed_ms: float
    A2_sealed_max_speed_ms: float
    A3_quiescent_max_speed: float
    A4_divergence_ratio: float
    A5_wall_slope: float
    A6_sensitivity_mean: float
    A6_sensitivity_min: float
    A7_jet_ratio_mean: float
    A7_jet_ratio_min: float
    A9_door_throughflow_ratio: float
    A8_door0_share: float
    A8_door1_share: float
    A8_door_share_spread: float
    A10_monotone: float  # 1.0 pass, 0.0 fail: Q_win must RISE with every mu
    A10_worst_slope: float  # nan when no parameter was swept
    A11_thermal_bounds_violation: float  # deg C, maximum principle violation
    A12_isothermal_drift: float  # RMS Delta u / RMS u at isothermal 0.2 vs 0.8
    A12_isothermal_theta_dev: float  # max |theta - theta_room| on an isothermal field
    A13_buoyancy_delta_w_ms: float  # m/s, mean w_hot - w_cold in the low-speed jet
    A14_thermal_response: (
        float  # RMS(theta - theta_room) at mu=0.5, theta_in=0, theta_room=0.5
    )
    A15_t0_inlet_ratio: (
        float  # measured aperture speed at s = 0 over the imposed, like A7
    )
    A15_t0_flux_ratio: float  # Q_door / Q_win at s = 0, like A1 (nan when no inflow)
    A15_t10_to_t300_cooling_ratio: float  # (T(0) - T(10 s)) / (T(0) - T(300 s)) of the interior mean; 1 = collapsed


class StartupPaths(TypedDict):
    """The three files a run has on disk before its first step."""

    run_config: Path
    geometry_manifest: Path
    conditions: Path


class StepRow(TypedDict, total=False):
    """One step's log row: the total and every term.

    This is the dictionary that made ``Dict[str, float]`` a lie: it carries ``weights_after``, which
    is a mapping, next to floats. ``total=False`` because a batch without closed-panel points has
    no ``sealed``, and an interior chunk alone has no boundary terms.
    """

    loss: float
    weights_after: TermValues
    momentum_x: float
    momentum_y: float
    momentum_z: float
    continuity: float
    energy: float
    windows: float
    windows_t: float
    doors: float
    walls_t: float
    flux: float
    slab_flux: float
    door_flux: float
    sealed: float
    min_w_causal: float
    causal_term_weights: Dict[str, float]


def _step_row(
    total: float,
    values: TermValues,
    weights_after: TermValues | None = None,
    min_w_causal: float = 1.0,
    causal_term_weights: Mapping[str, float] | None = None,
) -> StepRow:
    """Build the log row from the detached term values. One place, so the keys cannot drift."""
    row = StepRow(loss=total)
    for key, value in values.items():
        row[key] = value
    if weights_after is not None:
        row["weights_after"] = weights_after
    row["min_w_causal"] = float(min_w_causal)
    row["causal_term_weights"] = dict(causal_term_weights or {})
    return row


def scalar_losses(
    residuals: Residuals,
    window_scale: float = 1.0,
    time_s: torch.Tensor | None = None,
    causal_epsilon: float = 0.0,
) -> TermTensors:
    """The thirteen numbers the optimiser sees, with stable keys.

    Momentum and continuity are mean squares; the boundary terms are the mean L1 norm over the
    three components (a boundary that is 0.1 m/s wrong everywhere must not be worth less than one
    that is 1 m/s wrong in one place); flux is a mean square over the batch.

    ``sealed`` is the two closed end panels, whose target is zero velocity. It is a term of its own
    because the mask cannot be relied on to hold them: its mean over a sealed pane is 0.02 at
    96x64x32 but 0.23 at 128x96x48, so the panes are told to be still rather than assumed still.

    With ``time_s`` (the interior rows' network time s) and ``causal_epsilon > 0`` the four
    time-derivative interior terms (momentum_x/y/z, energy) are causally time-weighted by
    ``causal_time_weights``; continuity is always the plain mean square over all sampled times.
    ``epsilon = 0`` (or no ``time_s``) reproduces the unweighted means bit-for-bit.
    """

    def interior_mean(squared: torch.Tensor) -> torch.Tensor:
        """Mean square over the points, causally weighted by s when epsilon > 0."""
        if time_s is None or float(causal_epsilon) <= 0.0:
            return squared.mean()
        weights, _ = causal_time_weights(squared, time_s, float(causal_epsilon))
        return (weights * squared.reshape(-1)).sum() / weights.sum().clamp_min(1e-20)

    momentum = residuals.get("momentum")
    losses: TermTensors = {}
    if momentum is not None:
        losses["momentum_x"] = interior_mean(momentum[:, 0].pow(2))
        losses["momentum_y"] = interior_mean(momentum[:, 1].pow(2))
        losses["momentum_z"] = interior_mean(momentum[:, 2].pow(2))
    # the boundary terms are absent when this is called on an interior chunk alone, which is how
    # accumulate_step keeps the memory of one chunk while summing to the full-batch gradient
    if "continuity" in residuals:
        # Incompressibility is an instantaneous constraint, not a time-marching equation: it is
        # averaged over every sampled time and never causally down-weighted (on rans_dynamic_1
        # the weighted continuity was a bin-0 statistic while A4 scored 4.34 at 75 s).
        losses["continuity"] = residuals["continuity"].pow(2).mean()
    if "energy" in residuals:
        losses["energy"] = interior_mean(residuals["energy"].pow(2))
    if "windows" in residuals:
        # Squared, not L1. Measured in stage 4: `windows` fell 1.3x in 2 000 steps while the squared
        # terms fell 14-21x, because an L1 gradient has magnitude 1 whether an inlet is 0.05 or
        # 4.5 m/s off. window_scale = (U_ref/u_max)^2 = 6.260 turns the loss at one full window speed
        # (u = 0.4 in tilde units) into ~1.0, so it is O(1) like continuity and the squared fluxes.
        losses["windows"] = residuals["windows"].pow(2).sum(dim=1).mean() * float(
            window_scale
        )
    if "windows_t" in residuals:
        losses["windows_t"] = residuals["windows_t"].pow(2).mean()
    if "doors" in residuals:
        # Squared, because the residual is now a gauge (p~) beside a gradient: an L1 norm over a
        # vector whose columns carry different units is not a norm of anything.
        losses["doors"] = residuals["doors"].pow(2).sum(dim=1).mean()
    if "walls_t" in residuals:
        losses["walls_t"] = residuals["walls_t"].pow(2).mean()
    if "door_flux" in residuals:
        losses["door_flux"] = residuals["door_flux"].pow(2).mean()
    if "flux" in residuals:
        losses["flux"] = residuals["flux"].pow(2).mean()
    if "slab_flux" in residuals:
        losses["slab_flux"] = residuals["slab_flux"].pow(2).mean()
    if "sealed" in residuals:
        losses["sealed"] = residuals["sealed"].abs().sum(dim=1).mean()
    return losses


def causal_bin_weights(
    bin_losses: torch.Tensor, epsilon: float, populated: torch.Tensor | None = None
) -> torch.Tensor:
    """(M,) detached w_m = max(CAUSAL_WEIGHT_FLOOR, exp(-eps * sum_{k<m} L_k / (M_pop * ref))).

    The denominator is a FIXED loss reference times the number of populated bins, not the bins'
    own mean: a mean-normalised exponent is scale-free and therefore independent of convergence
    (equal residuals of any size give w_m = exp(-eps * m)). With the fixed reference,
    unconverged early bins hold the late ones back and converged bins release them; the floor
    keeps any populated bin from being starved to zero gradient (measured on rans_dynamic_1:
    continuity e-245, momentum_y e-42 at epsilon 5, reference 1e-3).
    """
    detached = bin_losses.detach()
    if populated is None:
        masked = detached
        n_pop = max(1, int(detached.numel()))
    else:
        present = populated.to(detached.device).bool()
        # zero the unpopulated bins before the cumulative sum so a dummy value left in an empty
        # bin (causal_time_weights writes 0, but the helper is public) cannot leak into every
        # later bin's weight
        masked = torch.where(present, detached, torch.zeros_like(detached))
        n_pop = max(1, int(present.sum().item()))
    shifted = torch.zeros_like(masked)
    shifted[1:] = torch.cumsum(masked[:-1], dim=0)
    raw = torch.exp(-float(epsilon) * shifted / (float(n_pop) * CAUSAL_LOSS_REF))
    return raw.clamp_min(float(CAUSAL_WEIGHT_FLOOR)).detach()


def causal_time_weights(
    squared: torch.Tensor, s_values: torch.Tensor, epsilon: float
) -> Tuple[torch.Tensor, float]:
    """(N,) per-point squared residual + (N,) s -> (per-point weights, smallest populated-bin weight)."""
    values = squared.reshape(-1)
    bins = (
        (s_values.detach().reshape(-1) * CAUSAL_BINS).long().clamp(0, CAUSAL_BINS - 1)
    )
    counts = torch.bincount(bins, minlength=CAUSAL_BINS).to(values.dtype)
    sums = torch.zeros(CAUSAL_BINS, dtype=values.dtype, device=values.device)
    sums.scatter_add_(0, bins, values.detach())
    populated = counts > 0
    weights = causal_bin_weights(
        sums / counts.clamp_min(1.0), epsilon, populated=populated
    )
    smallest = float(weights[populated].min()) if bool(populated.any()) else 1.0
    return weights[bins], smallest


def causal_term_min_weights(
    residuals: Residuals, s_values: torch.Tensor, epsilon: float
) -> Dict[str, float]:
    """Per-term smallest populated-bin causal weight over the four time-derivative terms."""
    squared: Dict[str, torch.Tensor] = {}
    momentum = residuals.get("momentum")
    if momentum is not None:
        for index, name in enumerate(CAUSAL_TERM_KEYS[:3]):
            squared[name] = momentum[:, index].pow(2)
    energy = residuals.get("energy")
    if energy is not None:
        squared["energy"] = energy.reshape(-1).pow(2)
    if not squared:
        return {}
    return {
        name: causal_time_weights(item, s_values, epsilon)[1]
        for name, item in squared.items()
    }


def causal_min_weight(
    residuals: Residuals, s_values: torch.Tensor, epsilon: float
) -> float:
    """Smallest causal weight over the populated bins across the four weighted PDE terms."""
    weights = causal_term_min_weights(residuals, s_values, epsilon)
    return min(weights.values()) if weights else 1.0


BalancerKey = TypeVar("BalancerKey")

BALANCER_WARMUP_STEPS = 100


class LossBalancer(Generic[BalancerKey]):
    """ReLoBraLo (Bischof & Kraus): weights follow the relative progress of each term.

    r_prev = L_s / (T * max(L_prev_s, ref_floor) + eps), capped at ratio_cap
    r_init = L_s / (T * max(L_init_s, ref_floor) + eps), capped at ratio_cap
    lam_prev = K * softmax(r_prev), lam_init = K * softmax(r_init)
    rho      = 1 with probability beta, else 0  (the random lookback)
    w       <- alpha * (rho*w + (1-rho)*lam_init) + (1-alpha) * lam_prev

    Ratios cancel every scale, so the scheme is scale-invariant by construction and, with no floors,
    the weights sum to the number of terms. Floors break that sum deliberately: when one binds, the
    total loss is larger than an unfloored balancer would produce, which is the point of a floor. A term sitting flat at its initial value keeps ``r ≈ 1`` while a term that
    dropped tenfold gets ``r ≈ 0.1``, so the flat term is the one that gets pushed. Weighting by
    ``1/L`` instead -- the obvious thing -- does the opposite: it starves the unsolved term.
    """

    def __init__(
        self,
        keys: Sequence[BalancerKey],
        alpha: float = 0.95,
        beta: float = 0.99,
        temperature: float = 1.0,
        eps: float = 1e-12,
        ref_floor: float = 1e-4,
        ratio_cap: float = 10.0,
        warmup_steps: int = BALANCER_WARMUP_STEPS,
        base_weight: float = 1.0,
        enabled: bool = True,
        generator: torch.Generator | None = None,
        floors: Mapping[BalancerKey, float] | None = None,
    ) -> None:
        self.keys = list(keys)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.temperature = float(temperature)
        self.eps = float(eps)
        self.warmup_steps = int(warmup_steps)
        self.steps = 0
        # A term whose reference value is ~0 (walls_t and energy at the baseline temperature init)
        # otherwise gets a ratio of ~1e8, the softmax puts the whole K budget on it and zeroes the
        # others: measured, the worst draw put 14.3 on one term and starved unfloored ic/ic_t to
        # 0.052 for ~14 steps. Flooring the denominator at 1e-4 and capping the ratio at 10 kept
        # the same trajectory at max 13.22 with the ic/ic_t dip at 0.131 and no existing balancer
        # test changed.
        self.ref_floor = float(ref_floor)
        self.ratio_cap = float(ratio_cap)
        self.enabled = bool(enabled)
        self.generator = generator
        # A floor overrides the balancer's judgement: relative progress cannot see that a term is flat
        # because it is being ignored. It has to be in the INITIAL weights as well as in update(),
        # because update() returns early on its first call -- before the clamp at the end -- so a floor
        # applied only there would leave the first step of every stage unfloored.
        # The numbers are not invented: 3.73 is the weight flux was already holding unaided at step
        # 1 500 of the 20 474-step run, while continuity sat at 0.70.
        self.floors: Dict[BalancerKey, float] = dict(floors or {})
        self.weights: Dict[BalancerKey, float] = {
            key: float(self.floors.get(key, base_weight)) for key in self.keys
        }
        self.initial: Dict[BalancerKey, float] | None = None
        self.previous: Dict[BalancerKey, float] = {}

    def initial_weights(self) -> Dict[BalancerKey, float]:
        """The weights to start with: all ones, on the first step of a stage."""
        return dict(self.weights)

    def update(
        self, terms: Mapping[BalancerKey, torch.Tensor]
    ) -> Dict[BalancerKey, float]:
        """Called once per step with the detached scalar terms; returns the next step's weights."""
        if not self.enabled:
            return dict(self.weights)
        values = {
            key: max(float(value), 0.0)
            for key, value in terms.items()
            if key in self.weights
        }
        if not values:
            return dict(self.weights)
        self.steps += 1
        if self.steps <= self.warmup_steps:
            self.previous = dict(values)
            return dict(self.weights)
        if self.initial is None:
            self.initial = dict(values)
            self.previous = dict(values)
            return dict(self.weights)

        ratios_previous = {
            key: self._ratio(value, self.previous.get(key, value))
            for key, value in values.items()
        }
        ratios_initial = {
            key: self._ratio(value, self.initial.get(key, value))
            for key, value in values.items()
        }
        lam_previous = self._softmax_times_k(ratios_previous)
        lam_initial = self._softmax_times_k(ratios_initial)
        draw = torch.rand(1, generator=self.generator).item()
        rho = 1.0 if draw < self.beta else 0.0
        for key, value in values.items():
            self.weights[key] = (
                self.alpha * (rho * self.weights[key] + (1.0 - rho) * lam_initial[key])
                + (1.0 - self.alpha) * lam_previous[key]
            )
        self.previous = values
        for key, floor in self.floors.items():
            if key in self.weights:
                self.weights[key] = max(self.weights[key], float(floor))
        return dict(self.weights)

    def _ratio(self, current: float, reference: float) -> float:
        """Relative progress, with a floored denominator and a capped ratio.

        ``ref_floor`` stops a term that started at ~0 from generating a ~1e8 ratio; ``ratio_cap``
        bounds how much a genuine tenfold worsening can win the softmax for one step.
        """
        denominator = self.temperature * max(reference, self.ref_floor) + self.eps
        return min(current / denominator, self.ratio_cap)

    def _softmax_times_k(
        self, ratios: Dict[BalancerKey, float]
    ) -> Dict[BalancerKey, float]:
        values = torch.tensor([ratios[key] for key in ratios], dtype=torch.float64)
        # no / self.temperature here: the ratios already carry it (L_s / (T * L_ref + eps)), so
        # dividing again made the effective temperature T^2
        scaled = torch.exp(values - values.max())
        probabilities = scaled / scaled.sum()
        return {
            key: float(probabilities[index]) * len(ratios)
            for index, key in enumerate(ratios)
        }


def slab_flux_residual(
    uvw_planes: torch.Tensor,
    areas_tilde: torch.Tensor,
    imposed: torch.Tensor,
    q_ref: float,
) -> torch.Tensor:
    """(S,B): net -y volume flux through each interior plane, less the inflow it must carry.

    ``uvw_planes`` is (S,B,M,3) in x-tilde units, ``areas_tilde`` (S,1) each plane's fluid section in
    units of ``L_ref^2``, ``imposed`` (B,) that vector's window inflow **including the profile taper** (v9: no
    start-up ramp -- the potential IC carries the full inflow at t = 0+),
    and ``q_ref`` the plug inflow of a fully open window so the residual is O(1).

    The mean of ``-v`` over a plane is the area-weighted net flux *including* recirculation: a
    counter-flowing cell cancels inside the mean, which is the point -- the room may swirl, it may not
    swallow air. A single global flux scalar per mu cannot see which plane loses it.

    Measured, the section the domain can offer is 46.72 m2 against the room's 48.52 m2, because the
    flood fill cannot use the half-cell rind at the walls. That 3.7 % is a bias in a loss term, not a
    contradiction: the field is asked to carry the inflow through the *sampled* section.
    """
    flux = areas_tilde.reshape(-1, 1) * (-uvw_planes[:, :, :, 1]).mean(dim=2)
    return (flux - imposed.reshape(1, -1)) / float(q_ref)


def frame_weight_rows(
    points_m: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    in_plane: torch.Tensor,
    delta_frame: float,
) -> torch.Tensor:
    """(N,1) taper from each row's own aperture: in-plane distance to the nearest edge, tanh-scaled."""
    distances = torch.minimum(points_m - low, high - points_m)
    far = torch.full_like(distances, 1e9)
    edge = torch.where(in_plane, distances, far).min(dim=1).values.clamp(min=0.0)
    return torch.tanh(edge / float(delta_frame)).unsqueeze(1)


def _effective_viscosities(
    field: Field, scales: Scales, nu_floor: float = 0.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(nu_eff, alpha_eff) in ONE ``eddy_viscosity`` call.

    ``nu_eff = max(1/Re_0, nu_floor) + nu_t`` and
    ``alpha_eff = max(1/Re_0, nu_floor)/Pr_laminar + nu_t/Pr_turbulent``. The two diffusivities
    share ``nu_t`` (and therefore its gradient: ``d alpha_eff/dx = (d nu_eff/dx)/Pr_turbulent``
    because the laminar part is a constant), which is why the residual engine computes both once.

    ``nu_floor`` raises the laminar part for a stage that asks for it -- a continuation device for a
    stiff start, never a default. It is a change of PDE, not a numerical trick: the first review's
    2.0e-3 is 12 800x the laminar 1/Re_0 = 1.56e-7, i.e. an effective Reynolds number of about 500
    in a room whose Re_0 is 6.4e6. Any non-zero value is a measured decision and lands in
    run_config.json with the rest of the config.
    """
    turbulence = eddy_viscosity(
        field.uvw, field.wall_distance, scales.h_room, scales.l_ref
    )
    laminar = torch.clamp(
        torch.as_tensor(
            1.0 / scales.re_0, dtype=turbulence.dtype, device=turbulence.device
        ),
        min=float(nu_floor),
    )
    nu_eff = laminar + turbulence
    alpha_eff = laminar / float(scales.pr_laminar) + turbulence / float(
        scales.pr_turbulent
    )
    return nu_eff, alpha_eff


def _effective_viscosity(
    field: Field, scales: Scales, nu_floor: float = 0.0
) -> torch.Tensor:
    """(N, 1) dimensionless viscosity: laminar 1/Re_0 plus Chen & Xu's nu_t (gates and tests)."""
    return _effective_viscosities(field, scales, nu_floor)[0]


def _effective_diffusivity(
    field: Field, scales: Scales, nu_floor: float = 0.0
) -> torch.Tensor:
    """(N, 1) alpha_eff = max(1/Re_0, nu_floor)/Pr_laminar + nu_t / Pr_turbulent."""
    return _effective_viscosities(field, scales, nu_floor)[1]


def _weighted_loss(terms: TermTensors, weights: Weights) -> torch.Tensor:
    """sum_k w_k * L_k as a tensor. Written out because ``sum()`` starts at the integer 0."""
    total = torch.zeros(
        (),
        dtype=next(iter(terms.values())).dtype,
        device=next(iter(terms.values())).device,
    )
    for key, value in terms.items():
        total = total + weights.get(key, 0.0) * value
    return total


MOMENTUM_FORCE_SCALE_REF_MU = 0.5
MOMENTUM_FORCE_SCALE_FLOOR = (
    0.012  # raw force units (~0.30 * ref_scale; max ~11x squared weight)
)
CONTINUITY_SCALE_FLOOR = 0.10  # max 5x residual (25x squared) boost at low mu


def continuity_velocity_scale(features: torch.Tensor) -> torch.Tensor:
    """(N, 1) detached per-row speed scale normalized to 1.0 at mu=0.5 and mu=0."""
    mu_max = features[:, 4:10].amax(dim=1, keepdim=True)
    scale = (
        torch.clamp(mu_max, min=CONTINUITY_SCALE_FLOOR) / MOMENTUM_FORCE_SCALE_REF_MU
    )
    return torch.where(mu_max > 0.0, scale, torch.ones_like(scale)).detach()


def momentum_force_scale(
    features: torch.Tensor,
    scales: Scales,
    min_scale: float = MOMENTUM_FORCE_SCALE_FLOOR,
) -> torch.Tensor:
    """(N, 1) detached per-row force scale normalized to 1.0 at mu=0.5 and mu=0."""
    u_ratio = float(scales.u_max) / float(scales.u_ref)
    mu_max = features[:, 4:10].amax(dim=1, keepdim=True)
    inertia = (mu_max * u_ratio) ** 2
    buoyancy = float(scales.ri_0) * (features[:, 10:11] - features[:, 11:12]).abs()
    ref_scale = (MOMENTUM_FORCE_SCALE_REF_MU * u_ratio) ** 2
    raw = torch.maximum(
        torch.maximum(inertia, buoyancy),
        torch.full_like(inertia, float(min_scale)),
    )
    scale = raw / ref_scale
    # Do not amplify closed-room (mu == 0) rows where u == 0 identically.
    return torch.where(mu_max > 0.0, scale, torch.ones_like(scale)).detach()


def interior_residuals(
    model: nn.Module,
    mask_module: FluidMask,
    features: torch.Tensor,
    scales: Scales,
    stage: Stage,
    *,
    transient: bool = True,
) -> Residuals:
    """The second-order part: momentum (N, 3) and continuity (N,) on one slice of interior points.

    This is the only part of a step that needs the Laplacian, so it is the only part whose graph is
    large enough to matter: measured at the real grid, a 2 400-point slice peaks at 14 GB and a
    4 800-point one at 21 GB, because fifteen backward passes each keep their intermediates. Split
    into chunks and accumulated, the peak belongs to one chunk while the gradient is still the
    full-batch gradient.

    ``dt_tau = 1.0`` when the time term is on: ``du_dtau`` from ``evaluate`` is already d/d(t~)
    (the chain factor ds/dt~ is applied there), so the residual adds ``du_dtau / 1.0``, the
    physical-time derivative.
    """
    dt_tau = 1.0 if transient else None
    interior = evaluate(model, mask_module, features, scales, transient)
    nu_eff, alpha_eff = _effective_viscosities(interior, scales, stage.nu_floor)
    if nu_eff.requires_grad:
        nu_grad = torch.autograd.grad(
            nu_eff.sum(),
            interior.coords,
            create_graph=True,
            retain_graph=True,
        )[0]
    else:
        nu_grad = torch.zeros_like(interior.coords)
    mom = momentum_residual(
        interior.uvw,
        interior.pressure,
        interior.coords,
        nu_eff,
        dt_tau=dt_tau,
        du_dtau=interior.du_dtau,
        jac=interior.jacobian,
        lap=interior.laplacian,
        div_grad=interior.div_grad,
        nu_grad=nu_grad,
        theta=interior.theta,
        theta_room=interior.theta_room,
        ri_0=scales.ri_0,
    )
    force_scale = momentum_force_scale(features, scales)
    return {
        "momentum": mom / force_scale,
        "continuity": continuity(interior) / continuity_velocity_scale(features),
        "energy": energy_residual(
            interior.uvw,
            interior.theta,
            interior.theta_room,
            interior.coords,
            alpha_eff,
            dt_tau=dt_tau,
            dtheta_dtau=interior.dtheta_dtau,
            jac=interior.jacobian,
            grad_theta=interior.grad_theta,
            lap_theta=interior.lap_theta,
            alpha_grad=nu_grad / float(scales.pr_turbulent),
        ),
    }


def window_inflow(
    batch: Batch, scales: Scales, frame: torch.Tensor, ramp: torch.Tensor
) -> Tuple[torch.Tensor, float]:
    """(q_in (B,), q_ref float): the inflow the window boundary condition imposes, per mu vector.

    ``q_in`` is ``sum_k (U_max/U_ref) * ramp * mu_k * c_k * A~_k`` with ``c_k`` the taper the target
    already carries (the mean of ``frame`` over that window's rows) and ``A~ = A / L_ref^2``. ``q_ref``
    is the same sum with ``mu_k`` and the ramp at 1, so ``q_in / q_ref`` is O(1) and a residual divided
    by it has a gradient 1/q_ref^2 = 201 times the unnormalised one.

    One implementation, because two of them drift: the slab term and the door throughflow must state
    the same inflow or the loss asks the room to carry two different amounts of air.
    """
    batch_mu, n_windows, per_window = batch.windows.shape[:3]
    c_k = frame.reshape(batch_mu, n_windows, per_window).mean(dim=2)
    tilde_inlet = (batch.areas_m2[:n_windows] / float(scales.l_ref) ** 2).reshape(
        1, n_windows
    )
    q_in = (
        (scales.u_max / scales.u_ref)
        * ramp.reshape(-1, 1)
        * (batch.mu * c_k * tilde_inlet)
    ).sum(dim=1)
    q_ref = float((batch.areas_m2[:n_windows] / float(scales.l_ref) ** 2).sum()) * (
        scales.u_max / scales.u_ref
    )
    return q_in, q_ref


def _fuse_rows(
    rows: Sequence[torch.Tensor],
) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
    """Concatenate (N_i, 12) row blocks and return each block's (start, stop) span."""
    spans: List[Tuple[int, int]] = []
    cursor = 0
    for rows_i in rows:
        spans.append((cursor, cursor + len(rows_i)))
        cursor += len(rows_i)
    return torch.cat(list(rows), dim=0), spans


def boundary_residuals(
    model: nn.Module, mask_module: FluidMask, batch: Batch, scales: Scales, stage: Stage
) -> Residuals:
    """Everything that needs at most a first derivative: windows, windows_t, doors, walls_t,
    flux, slab_flux, door_flux and sealed."""
    dtype = batch.interior.dtype
    device = batch.interior.device
    # device as well as dtype: on mps a CPU tensor here fails at the first subtraction inside
    # frame_weight_rows with "found at least two devices, mps:0 and cpu"
    centre = torch.as_tensor(scales.centre, dtype=dtype, device=device)
    residuals: Residuals = {}

    batch_mu, n_windows, per_window = batch.windows.shape[:3]
    # transient=False on every boundary group: a window needs uvw alone and a door needs the
    # Jacobian, so asking for du/dtau spent six backward passes per step on 9 600 points that
    # never use it. One derivative-free forward covers the windows, the wall thermal nodes, the
    # slab planes and the sealed panes: none of them needs a Jacobian or the time derivative, so
    # they share a single MPS launch (21 072 rows at the fine budget). The doors stay separate
    # below because they need the Jacobian.
    window_rows = batch.windows.reshape(-1, FEATURE_DIM)
    groups: List[torch.Tensor] = [window_rows]
    group_names: List[str] = []
    if batch.walls is not None and len(batch.walls) > 0:
        groups.append(batch.walls)
        group_names.append("walls")
    if batch.slabs is not None and batch.slab_areas is not None:
        groups.append(batch.slabs.reshape(-1, FEATURE_DIM))
        group_names.append("slabs")
    if batch.closed is not None and len(batch.closed) > 0:
        groups.append(batch.closed)
        group_names.append("closed")
    fused_tensor, fused_spans = _fuse_rows(groups)
    span_by_name: Dict[str, Tuple[int, int]] = {
        name: fused_spans[index + 1] for index, name in enumerate(group_names)
    }
    fused_field = evaluate(
        model,
        mask_module,
        fused_tensor,
        scales,
        False,
        need_jacobian=False,
        need_laplacian=False,
    )

    def _sliced_field(start: int, stop: int) -> Field:
        return Field(
            coords=fused_field.coords[start:stop],
            uvw=fused_field.uvw[start:stop],
            pressure=fused_field.pressure[start:stop],
            theta=fused_field.theta[start:stop],
            theta_room=fused_field.theta_room[start:stop],
            jacobian=None,
            laplacian=None,
            mask=fused_field.mask[start:stop],
            wall_distance=fused_field.wall_distance[start:stop],
        )

    window_field = _sliced_field(*fused_spans[0])
    window_index = (
        torch.arange(n_windows, device=device)
        .repeat_interleave(per_window)
        .repeat(batch_mu)
    )
    mu_rows = batch.mu.repeat_interleave(n_windows * per_window, dim=0)
    points_m = window_field.coords * scales.l_ref + centre
    frame = frame_weight_rows(
        points_m,
        batch.aperture_low[window_index],
        batch.aperture_high[window_index],
        batch.in_plane[window_index],
        scales.delta_frame,
    )
    # One start-up ramp for every stage: g(t) = tanh(t / 1 s) as a function of the network time s.
    # Window 1 starts from rest; later stages replay t < 15 s at the same gate, so the gate is a
    # function of the coordinate alone and needs no stage branch.
    ramp = startup_ramp_from_s(batch.windows[..., 3:4].reshape(-1, 1))
    # v9: the velocity BC is a step at t = 0+, carried by the potential-flow IC, so it has no ramp;
    # the aperture temperature still ramps from theta_room with g(t) (window_thermal_residual).
    residuals["windows"] = window_residual(
        window_field,
        window_index,
        mu_rows,
        frame,
        batch.inward[window_index],
        scales.u_max / scales.u_ref,
        torch.ones_like(ramp),
    )
    theta_in_win = batch.windows[..., 10].reshape(-1, 1)
    theta_room_win = batch.windows[..., 11].reshape(-1, 1)
    drive = mu_rows.gather(1, window_index.reshape(-1, 1))
    win_t_weights = balanced_window_weights(
        drive.reshape(batch_mu, n_windows, per_window, 1)
    ).reshape(-1, 1)
    residuals["windows_t"] = (
        window_thermal_residual(
            window_field.theta, drive, theta_in_win, theta_room_win, ramp, frame
        )
        * win_t_weights
    )

    n_doors, per_door = batch.doors.shape[1], batch.doors.shape[2]
    door_field = evaluate(
        model,
        mask_module,
        batch.doors.reshape(-1, FEATURE_DIM),
        scales,
        False,
        need_jacobian=True,
        need_laplacian=False,
    )
    door_index = (
        torch.arange(n_doors, device=device)
        .repeat_interleave(per_door)
        .repeat(batch_mu)
    )
    residuals["doors"] = door_residual(door_field, batch.outward[door_index])

    if batch.walls is not None and len(batch.walls) > 0:
        wall_field = _sliced_field(*span_by_name["walls"])
        residuals["walls_t"] = wall_field.theta - wall_field.theta_room

    # The imposed inflow, once, for every mass statement below. ``ramp_b`` is (B,), not the window
    # rows' (N, 1) ``ramp``: passing that one broadcasts silently into a q_in of the wrong length.
    # v9: ones, the potential IC carries the full inflow at t = 0+ (no start-up ramp).
    ramp_b = torch.ones(batch.windows.shape[0], dtype=dtype, device=device)
    q_in, q_ref = window_inflow(batch, scales, frame, ramp_b)

    # The measured-vs-measured balance, normalised by the plug inflow: O(1) by construction, so the
    # floor on it means something. Unnormalised, its gradient was 1/q_ref^2 = 201x weaker than
    # slab_flux at the same residual and the term was dead (0.1 % of the total).
    residuals["flux"] = flux_residual(
        window_field.uvw.reshape(batch_mu, n_windows, per_window, 3),
        door_field.uvw.reshape(batch_mu, n_doors, per_door, 3),
        batch.areas_m2,
        batch.inward,
        batch.outward,
        scales.l_ref,
        q_ref,
    )

    # The doors must pass what the windows were TOLD to supply. ``flux`` balances the two MEASURED
    # sides, so a field that under-delivers at both ends could satisfy it; this one cannot be evaded
    # that way, and it is the statement the throat is currently missing.
    residuals["door_flux"] = door_throughflow(
        door_field.uvw.reshape(batch_mu, n_doors, per_door, 3),
        batch.outward,
        batch.areas_m2,
        scales.l_ref,
        q_in,
        q_ref,
    )

    if batch.slabs is not None and batch.slab_areas is not None:
        n_slabs, _, per_slab, _ = batch.slabs.shape
        # transient=False: the slab residual uses uvw alone. Passing the stage's transient flag would
        # spend three autograd.grad(..., tau) passes per step on 4 x 8 x 256 points for nothing.
        slab_field = _sliced_field(*span_by_name["slabs"])
        residuals["slab_flux"] = slab_flux_residual(
            slab_field.uvw.reshape(n_slabs, batch_mu, per_slab, 3),
            batch.slab_areas,
            q_in,
            q_ref,
        )

    if batch.closed is not None and len(batch.closed) > 0:
        # the two sealed end panels: zero velocity, no derivatives. transient=False is deliberate:
        # the target is zero at every instant, so du/dtau on these points would be three wasted passes.
        sealed_field = _sliced_field(*span_by_name["closed"])
        residuals["sealed"] = sealed_field.uvw

    return residuals


def training_step(
    model: nn.Module,
    mask_module: FluidMask,
    batch: Batch,
    scales: Scales,
    stage: Stage,
    balancer: LossBalancer[LossKey],
    weights: Weights,
) -> Tuple[torch.Tensor, StepRow]:
    """One forward + residual + weighted loss. Returns ``(loss, log row)``.

    The transient term is ``du_dtau`` with ``dt_tau = 1.0``: ``evaluate`` already returns d/d(t~)
    (it multiplies d/ds by ds/dt~), so there is no per-window coefficient any more -- the time
    coordinate itself carries the weighting.

    The balancer is updated at the end of the step with this step's detached terms; the weights it
    returns are next step's, in ``row["weights_after"]``.

    This is the whole batch in one graph. ``accumulate_step`` is the memory-bounded equivalent and
    produces the same gradient; use it for anything larger than a few thousand interior points.
    """
    interior = interior_residuals(model, mask_module, batch.interior, scales, stage)
    residuals: Residuals = {
        **interior,
        **boundary_residuals(model, mask_module, batch, scales, stage),
    }
    window_scale = (scales.u_ref / scales.u_max) ** 2
    terms = scalar_losses(
        residuals,
        window_scale=window_scale,
        time_s=batch.interior[:, 3],
        causal_epsilon=stage.causal_epsilon,
    )
    total = _weighted_loss(terms, weights)
    values: TermValues = {key: float(value.detach()) for key, value in terms.items()}
    next_weights = balancer.update(
        {key: value.detach() for key, value in terms.items()}
    )
    term_weights = causal_term_min_weights(
        interior, batch.interior[:, 3], stage.causal_epsilon
    )
    min_weight = min(term_weights.values()) if term_weights else 1.0
    return total, _step_row(
        float(total.detach()), values, next_weights, min_weight, term_weights
    )


def accumulate_step(
    model: nn.Module,
    mask_module: FluidMask,
    batch: Batch,
    scales: Scales,
    stage: Stage,
    balancer: LossBalancer[LossKey],
    weights: Weights,
    chunks: int,
) -> Tuple[float, StepRow, TermValues]:
    """The same step, with the interior batch split and its gradients accumulated.

    Each chunk's loss is ``mean over that chunk`` scaled by ``len(chunk)/len(interior)``, so the sum
    of the backwards is the full-batch gradient exactly -- the boundary terms are added once at the
    end. The peak memory is one chunk's graph; the log row still reports the full-batch mean of every
    term, which is what the balancer must see.

    The caller owns ``optimiser.zero_grad()``; this function only calls ``backward()``. Returns
    ``(total, row, next_weights)`` -- the weights come out separately because ``row`` holds floats.

    With ``stage.causal_epsilon > 0`` the five interior terms are weighted by causal bin weights
    computed from each chunk's own residuals, so the exact full-batch identity below holds for the
    unweighted terms and for the boundary terms only; the weighted interior sum is exact at
    ``chunks == 1``. The weights are detached constants per chunk.
    """
    total_points = int(len(batch.interior))
    chunk_size = max(1, int(round(total_points / max(1, chunks))))
    totals: Dict[str, torch.Tensor] = {}
    # Tensors, not floats, until the end of the step: `float(tensor)` is a synchronisation, and the
    # 27 of them this function used to do (9 terms x 3 chunks) were 27 Metal queue flushes with the
    # GPU idle between each one. 18.2 % of a production step was this bucket, measured in T3.1.
    total = torch.zeros((), dtype=batch.interior.dtype, device=batch.interior.device)
    window_scale = (scales.u_ref / scales.u_max) ** 2
    term_weights: Dict[str, float] = {name: 1.0 for name in CAUSAL_TERM_KEYS}
    for start in range(0, total_points, chunk_size):
        piece = batch.interior[start : start + chunk_size]
        share = len(piece) / total_points
        chunk_residuals = interior_residuals(model, mask_module, piece, scales, stage)
        terms = scalar_losses(
            chunk_residuals,
            window_scale=window_scale,
            time_s=piece[:, 3],
            causal_epsilon=stage.causal_epsilon,
        )
        for name, value in causal_term_min_weights(
            chunk_residuals, piece[:, 3], stage.causal_epsilon
        ).items():
            if name in term_weights:
                term_weights[name] = min(term_weights[name], value)
        chunk_loss = _weighted_loss(terms, weights)
        (chunk_loss * share).backward()
        total = total + chunk_loss.detach() * share
        for key, value in terms.items():
            part = value.detach() * share
            totals[key] = totals.get(key, torch.zeros_like(part)) + part

    boundary = scalar_losses(
        boundary_residuals(model, mask_module, batch, scales, stage),
        window_scale=window_scale,
    )
    boundary_loss = _weighted_loss(boundary, weights)
    boundary_loss.backward()
    total = total + boundary_loss.detach()
    for key, value in boundary.items():
        part = value.detach()
        totals[key] = totals.get(key, torch.zeros_like(part)) + part

    # ONE host transfer per step, not one per term per chunk. Iterating LOSS_KEYS rather than the
    # dict keeps the keys typed as LossKey, which is what TermValues wants.
    present: list[LossKey] = []
    parts: list[torch.Tensor] = []
    for name in LOSS_KEYS:
        if name in totals:
            present.append(name)
            parts.append(totals[name].reshape(()))
    values = torch.stack(parts).cpu().tolist()
    terms_total: TermValues = {}
    for name, value in zip(present, values):
        terms_total[name] = float(value)
    next_weights = balancer.update(
        {key: torch.tensor(value) for key, value in terms_total.items()}
    )
    smallest_weight = min(term_weights.values()) if term_weights else 1.0
    return (
        float(total),
        _step_row(
            float(total), terms_total, next_weights, smallest_weight, term_weights
        ),
        next_weights,
    )


# ---------------------------------------------------------------------------
# The training loop and its artefacts (Phase 8)
# ---------------------------------------------------------------------------


def stage_points(cfg: RunConfig) -> Tuple[SampleConfig, SampleConfig]:
    """(COARSE, FINE), all derived from the config so ``--smoke`` reaches them.

    ``coarse_factor = 0.6`` scales the stage-1 budget from the stage 2-4 budget. Module-level
    constants would silently run the full budget under ``--smoke``, and the smoke run would then
    take hours.
    """

    def scaled(factor: float) -> SampleConfig:
        return SampleConfig(
            n_interior=max(4, round(cfg.points_interior * factor)),
            n_per_window=max(4, round(cfg.points_per_window * factor)),
            n_per_door=max(4, round(cfg.points_per_door * factor)),
            # NOT scaled by the stage factor: a slab mean is a Monte Carlo estimate of an area
            # integral, and its squared loss carries a Var/M floor that flattens jet contrast. The
            # slab is a forward-only pass, so full resolution is cheap in every stage.
            n_per_slab=max(4, int(cfg.points_per_slab)),
            n_walls=(
                max(4, round(cfg.points_walls * factor)) if cfg.points_walls > 0 else 0
            ),
        )

    return scaled(cfg.coarse_factor), scaled(1.0)


def plan_stages(cfg: RunConfig) -> List[Stage]:
    """The four stages: one global time coordinate, a replay share in every later stage.

    window 1  ``stage1_w1`` steps, time mix row 1 (t in [0, 15] s),   lr 5e-4, COARSE
    window 2  ``stage1_w2`` steps, time mix row 2 (15..75 s + replay), lr 3e-4, COARSE
    window 3  ``stage2_w3`` steps, time mix row 3 (75..300 s + replay), lr 3e-4, FINE
    window 4  ``stage3``    steps, time mix row 4 (steady + replay),   lr 3e-4, FINE

    All four stages train the transient PDE: the time term is d/d(t~) at whatever instant each row
    was drawn at, and the start-up gate g(t) is a function of the coordinate, so there is no
    stage branch for the ramp, the initial condition or the handoff. ``STAGE_TIME_MIX`` decides
    where the points of each stage are in time; every stage after the first replays the first 15 s
    so a later stage cannot overwrite the filling. There is no fifth stage: this run is data-free,
    so nothing external exists to compare against -- T-42's audit is what replaces the spec's
    OpenFOAM comparison.
    """
    coarse, fine = stage_points(cfg)
    lengths = [cfg.stage1_w1, cfg.stage1_w2, cfg.stage2_w3, cfg.stage3]
    floors = [cfg.nu_floor_w1, cfg.nu_floor_w2, cfg.nu_floor_w3, cfg.nu_floor_steady]
    if cfg.max_iters > 0:
        lengths = [cfg.max_iters] * 4
    # window 1 starts at twice the base rate; the rest run at it. Deriving the list from cfg.lr is
    # what makes --lr do anything -- it used to be parsed and then ignored here.
    lrs = [cfg.lr_window1, cfg.lr, cfg.lr, cfg.lr]
    points = [coarse, coarse, fine, fine]
    labels = [
        "window 1 [0, 15] s",
        "window 2 [15, 75] s + replay",
        "window 3 [75, 300] s + replay",
        "steady + replay",
    ]
    stages: List[Stage] = []
    for index, (label, length, lr, budget) in enumerate(
        zip(labels, lengths, lrs, points)
    ):
        stages.append(
            Stage(
                label=label,
                window=index + 1,
                iterations=int(length),
                lr=float(lr),
                # every stage: sampling mu only in stage 4 is what let stages 1-3 memorise
                # mu = 0.5 over 24 000 steps, and A6 halved when stage 4 finally moved off it
                parameterised=True,
                points=budget,
                nu_floor=float(floors[index]),
                causal_epsilon=float(CAUSAL_EPSILON_BY_STAGE[index]),
            )
        )
    return stages


def max_iters_notice(cfg: RunConfig) -> str | None:
    """Warning text when ``max_iters`` overrides every stage length, else None.

    ``plan_stages`` sets ``lengths = [cfg.max_iters] * 4``: passing ``--max-iters 8000`` turned
    the configured 8 000/4 000/4 000/4 000 = 20 000 steps into 4 x 8 000 = 32 000 in
    rans_dynamic_1 with nothing on the log line saying so.
    """
    if cfg.max_iters <= 0:
        return None
    planned = (cfg.stage1_w1, cfg.stage1_w2, cfg.stage2_w3, cfg.stage3)
    return (
        f"--max-iters {cfg.max_iters} overrides every stage length: this run is "
        f"4 x {cfg.max_iters} = {4 * cfg.max_iters} steps, not the configured "
        f"{'/'.join(str(value) for value in planned)} = {sum(planned)} schedule"
    )


def resolve_device(requested: str) -> str:
    """``auto`` -> mps, then cuda, then cpu. Recorded in the config and the manifest."""
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def dtype_for(device: str) -> torch.dtype:
    """float32 on every device: one dtype, portable checkpoints, and MPS is happy.

    MPS has no float64 kernel, so a float64 trainer could only ever run on the CPU -- and measured on
    this machine at 600 interior points with the real 6x256 network, float32 is faster even there:
    2.130 s/step in cpu float64, 1.399 in cpu float32, 0.550 on mps float32, same loss to four digits.
    Choosing one dtype makes a checkpoint loadable on either device and removes the whole class of
    mixed-precision bugs that only appears on the accelerator.

    float64 has not gone away: the equation gates and the residual tests pin their own DTYPE and keep
    checking the maths in double precision, which is where it belongs. This function is about runs.
    """
    del device  # kept in the signature: the caller states what it asked for
    return torch.float32


def make_batch(
    model: nn.Module,
    mask_module: FluidMask,
    geometry: Geometry,
    grids: Grids,
    fluid: np.ndarray,
    scales: Scales,
    stage: Stage,
    rng: np.random.Generator,
    batch_mu: int = 8,
    anchors: np.ndarray | None = None,
    wall_pool: np.ndarray | None = None,
) -> Batch:
    """Assemble one step's batch from the samplers.

    Every time column is the global network time ``s`` drawn from ``STAGE_TIME_MIX[stage.window - 1]``:
    the interior rows and the sealed panes / wall nodes each get their own stratified draw, and the
    window, door and slab rows share one draw per parameter vector (``stage_vector_times_s``) so
    ``q_in(ramp)`` and the flux statements of one vector are all at the same instant.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    config = stage.points
    geometry_arrays = batch_geometry(geometry)
    # the configured number of parameter vectors, not a hardcoded 8: --smoke asks for 2 and used to
    # get 8 anyway, so the cheap path ran four times the batch it declared
    batch_mu = int(batch_mu) if stage.parameterised else 1
    extra = len(anchors) if anchors is not None else 0
    # The anchors come out of the fresh draw's budget, so the interior point count stays what the
    # stage asked for; `sampled.stratum` therefore describes the fresh rows only, not the batch.
    fresh = max(4, int(config.n_interior) - extra)
    sampled = sample_interior(fresh, grids.mask, fluid, geometry, rng)
    if extra > 0 and anchors is not None:
        points = np.concatenate([sampled.points, anchors], axis=0)[
            : int(config.n_interior)
        ]
    else:
        points = sampled.points.copy()
    # Always shuffle so every mu/param row in stages 1-4 sees all strata
    # (bulk/jet/door/edge), not one geometric region per mu vector.
    rng.shuffle(points, axis=0)

    # The network time column s is drawn from the stage's mix, not pinned and not a window-local
    # tau: stage 1 samples only [0, 15] s, and every later stage mixes its own interval with a
    # replay of the first 15 s (STAGE_TIME_MIX), so no stage can overwrite the filling front.
    s_interior = sample_stage_time_s(stage, len(points), rng)
    s_window = stage_vector_times_s(stage, batch_mu, rng)

    # parameters come from the planned 70/20/10 thermal mix, not from a uniform draw.
    params = (
        sample_parameters(batch_mu, rng)
        if stage.parameterised
        else np.full((batch_mu, PARAM_DIM), 0.5)
    )
    mu = params[:, :6]
    params_interior = (
        _tile_rows(params, len(points))
        if stage.parameterised
        else np.full((len(points), PARAM_DIM), 0.5)
    )
    interior = to_features(points, s_interior, params_interior, scales).to(
        device=device, dtype=dtype
    )
    # The budgets in RunConfig are per STEP, not per parameter vector: 6 400 points over the six
    # inlets and 3 200 over the two doors, however many mu vectors the step carries. Multiplying by
    # batch_mu instead -- the first version of this function did -- puts 307 200 boundary points in a
    # stage-4 step, twenty times the plan's cost, and the inner loop never finishes.
    n_inlets, n_doors = len(geometry.inlets), len(geometry.doors)
    per_window = max(4, round(config.n_per_window / (n_inlets * batch_mu)))
    per_door = max(4, round(config.n_per_door / (n_doors * batch_mu)))
    window_columns = []
    for patch in geometry.inlets:
        points = sample_patch(patch, batch_mu * per_window, rng)
        rows = np.repeat(params, per_window, axis=0)
        taus = np.repeat(s_window, per_window, axis=0)
        window_columns.append(
            to_features(points, taus, rows, scales).reshape(
                batch_mu, per_window, FEATURE_DIM
            )
        )
    doors_columns = []
    for patch in geometry.doors:
        points = sample_patch(patch, batch_mu * per_door, rng)
        rows = np.repeat(params, per_door, axis=0)
        taus = np.repeat(s_window, per_door, axis=0)
        doors_columns.append(
            to_features(points, taus, rows, scales).reshape(
                batch_mu, per_door, FEATURE_DIM
            )
        )

    # The slabs are built the way the window columns are: one mu-major block per parameter vector, and
    # each block carries that vector's own tau. In window 1 the inflow is ramped, so a slab evaluated
    # at tau = 1 while the field trains at tau = 0.02 would ask the room to carry more air than enters
    # -- a contradiction with the initial condition at t = 0.
    slabs = None
    slab_areas = None
    if config.n_per_slab > 0:
        # Per (plane, mu), NOT per step. Dividing by batch_mu gave 32 nodes per slice in stage 4 --
        # against a jet that occupies 5-8 % of a 46.72 m2 section, so a slice missed the core about
        # one draw in nine and the squared loss carried a variance floor that flattened the jets.
        # 4 x 8 x 256 forward-only points cost tens of milliseconds.
        per_slab = max(4, int(config.n_per_slab))
        plane_points, plane_areas_m2 = sample_slab_planes(
            fluid, grids.domain, config.slab_positions_y, batch_mu * per_slab, rng
        )
        slab_columns = []
        for points in plane_points:
            rows = np.repeat(params, per_slab, axis=0)
            taus = np.repeat(s_window, per_slab, axis=0)
            slab_columns.append(
                to_features(points, taus, rows, scales).reshape(
                    batch_mu, per_slab, FEATURE_DIM
                )
            )
        slabs = torch.stack(slab_columns, dim=0).to(device=device, dtype=dtype)
        slab_areas = torch.as_tensor(
            plane_areas_m2, device=device, dtype=dtype
        ).reshape(-1, 1) / (scales.l_ref**2)

    closed_points = np.concatenate(
        [sample_patch(patch, 200, rng) for patch in geometry.closed_windows]
    )
    # same stage time mix as everything else in the step: the panes are walls at every instant and
    # at every window speed, so querying them at a single instant left most of the time axis
    # unsupervised on the sealed surfaces.
    closed_tau = sample_stage_time_s(stage, len(closed_points), rng)
    closed_params = (
        _tile_rows(params, len(closed_points))
        if stage.parameterised
        else np.full((len(closed_points), PARAM_DIM), 0.5)
    )
    closed = to_features(closed_points, closed_tau, closed_params, scales).to(
        device=device, dtype=dtype
    )

    walls = None
    if config.n_walls > 0:
        if wall_pool is None or len(wall_pool) == 0:
            raise ValueError(
                "stage requests wall points but wall_pool is empty/missing"
            )
        wall_points = wall_pool[
            rng.integers(0, len(wall_pool), size=int(config.n_walls))
        ]
        wall_tau = sample_stage_time_s(stage, len(wall_points), rng)
        wall_params = (
            _tile_rows(params, len(wall_points))
            if stage.parameterised
            else np.full((len(wall_points), PARAM_DIM), 0.5)
        )
        wall_features = to_features(wall_points, wall_tau, wall_params, scales).to(
            device=device, dtype=dtype
        )
        walls = torch.cat([closed, wall_features], dim=0)
    elif len(closed) > 0:
        walls = closed

    # dtype as well as device: on mps/cuda the batch is float32, and a float64 geometry array here
    # fails in frame_weight_rows with "expected Double but got Float" -- the mixed-precision trap that
    # only bites on the accelerators, never on the float64 CPU path the gates were measured on
    def moved(array: torch.Tensor) -> torch.Tensor:
        return array.to(device=device, dtype=dtype)

    # in_plane is a BOOLEAN mask and must stay one: casting it to the run dtype makes torch.where
    # inside frame_weight_rows fail with "expected condition to be a boolean tensor"
    in_plane = geometry_arrays["in_plane"].to(device=device)

    return Batch(
        interior=interior,
        windows=torch.stack(window_columns, dim=1).to(device=device, dtype=dtype),
        doors=torch.stack(doors_columns, dim=1).to(device=device, dtype=dtype),
        mu=torch.as_tensor(mu, device=device, dtype=dtype),
        point_counts=(per_window, per_door),
        closed=closed,
        slabs=slabs,
        slab_areas=slab_areas,
        inward=moved(geometry_arrays["inward"]),
        outward=moved(geometry_arrays["outward"]),
        areas_m2=moved(geometry_arrays["areas_m2"]),
        aperture_low=moved(geometry_arrays["aperture_low"]),
        aperture_high=moved(geometry_arrays["aperture_high"]),
        in_plane=in_plane,
        walls=walls,
    )


def plot_losses(history_path: Path, path: Path) -> None:
    """Semilog plot of every term and the total, with the stage boundaries drawn.

    Rewritten in place every ``plot_every`` steps, so it is always the current picture and never a
    growing file on disk.
    """
    import csv as _csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with Path(history_path).open() as handle:
        rows = list(_csv.DictReader(handle))
    if not rows:
        return
    iterations = [int(row["iteration"]) for row in rows]
    keys = [key for key in rows[0] if key.startswith("L_")]

    fig, axis = plt.subplots(figsize=(11, 6), dpi=110)
    axis.semilogy(
        iterations,
        [float(row["total"]) for row in rows],
        color="0.15",
        lw=2.2,
        label="total",
    )
    for key in keys:
        # a term the stage does not have is written as 0: plot it as a gap, not as 1e-16, or the
        # steady stage looks as though the initial-condition loss were being driven to nothing
        values = [
            float(row[key]) if float(row[key]) > 1e-10 else float("nan") for row in rows
        ]
        if all(np.isnan(values)):
            continue
        axis.semilogy(iterations, values, lw=1.1, label=key[2:])
    for row in rows:
        if row.get("stage_start") == "1":
            axis.axvline(int(row["iteration"]), color="0.6", ls=":", lw=1.0)
    axis.set_xlabel("iteration")
    axis.set_ylabel("loss (mean square / mean L1, weighted sum for total)")
    axis.set_title("training: every term, every stage boundary")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, ncol=2, loc="lower left")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def export_snapshot(
    model: nn.Module,
    mask_module: FluidMask,
    scales: Scales,
    grid: DistanceGrid,
    fluid: np.ndarray,
    dims: Tuple[int, int, int],
    params: np.ndarray | torch.Tensor,
    t_seconds: float,
    path: Path,
) -> Path:
    """Interior points of a coarse grid -> ``.vtu`` with physical flow and thermal arrays.

    ``velocity_u/v/w`` and ``velocity_magnitude`` in m/s, ``pressure`` dimensionless,
    ``pressure_pa`` = p~ * rho * U_ref^2 (rho = 1.204 kg/m^3), ``eddy_viscosity`` in m^2/s,
    ``temperature_dimless`` and ``temperature_c`` in Celsius. ``t_seconds`` is physical seconds;
    the network's time column is ``global_time_s(t_seconds)`` and the .vtu ``time_s`` array carries
    the physical value.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    # One stride per axis, from the mask grid to the requested inference grid. A single stride over
    # np.argwhere's C-order rows is not a downsample: whenever it shares a factor with nz it keeps
    # every nz-th z-plane and skips the rest, so ParaView shows striped sheets rather than a volume.
    node_shape = np.array(grid.dims)
    steps = np.maximum(
        1, np.round(node_shape / np.array(dims, dtype=float)).astype(int)
    )
    fluid_nodes = np.argwhere(fluid)
    keep = (
        (fluid_nodes[:, 0] % steps[0] == 0)
        & (fluid_nodes[:, 1] % steps[1] == 0)
        & (fluid_nodes[:, 2] % steps[2] == 0)
    )
    nodes = fluid_nodes[keep] if keep.any() else fluid_nodes
    points = np.array(grid.origin) + nodes * np.array(grid.spacing)
    s_value = float(global_time_s(np.asarray(t_seconds)))
    tau = np.full((len(points), 1), s_value)
    param_rows = np.repeat(np.asarray(params).reshape(1, -1), len(points), axis=0)
    if param_rows.shape[1] != PARAM_DIM:
        raise ValueError(f"export_snapshot expects {PARAM_DIM} parameter columns")
    features = to_features(points, tau, param_rows, scales).to(
        device=device, dtype=dtype
    )

    model.eval()
    with torch.no_grad():
        field = evaluate(
            model,
            mask_module,
            features,
            scales,
            transient=False,
            need_jacobian=False,
            need_laplacian=False,
        )
        velocity = field.uvw.detach().cpu().numpy() * scales.u_ref
        pressure = field.pressure.detach().cpu().numpy().ravel()
        theta = field.theta.detach().cpu().numpy().ravel()
        turbulence = (
            eddy_viscosity(field.uvw, field.wall_distance, scales.h_room, scales.l_ref)
            .detach()
            .cpu()
            .numpy()
            .ravel()
        )
    model.train()

    rho = 1.204
    # a point cloud is a PolyData, which refuses a .vtu name: cast it to an UnstructuredGrid with one
    # vertex cell per point so the file is the .vtu the run directory promises (and ParaView reads)
    cloud = pv.PolyData(points).cast_to_unstructured_grid()
    cloud["velocity_u"] = velocity[:, 0]
    cloud["velocity_v"] = velocity[:, 1]
    cloud["velocity_w"] = velocity[:, 2]
    cloud["velocity_magnitude"] = np.linalg.norm(velocity, axis=1)
    cloud["pressure"] = pressure
    cloud["pressure_pa"] = pressure * rho * scales.u_ref**2
    cloud["eddy_viscosity"] = turbulence * scales.u_ref * scales.l_ref
    cloud["temperature_dimless"] = theta
    cloud["temperature_c"] = float(scales.t_min) + float(scales.t_span) * theta
    cloud["time_s"] = np.full(len(points), float(t_seconds))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cloud.save(path)
    return path


def write_pvd(path: Path, entries: Sequence[Tuple[float, str]]) -> None:
    """A ParaView collection: one ``DataSet`` per snapshot, in time order."""
    import xml.sax.saxutils as saxutils

    parts = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1">',
        "  <Collection>",
    ]
    for moment, dataset in entries:
        parts.append(
            '    <DataSet timestep="%f" group="" part="0" file="%s"/>'
            % (float(moment), saxutils.escape(str(dataset)))
        )
    parts += ["  </Collection>", "</VTKFile>"]
    Path(path).write_text("\n".join(parts) + "\n")


def _buffer(module: nn.Module, name: str) -> torch.Tensor:
    """A typed read of a registered buffer: ``nn.Module`` types these as ``Tensor | Module``."""
    value = getattr(module, name)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} is not a tensor buffer")
    return value


def _triple(value: torch.Tensor) -> Tuple[float, float, float]:
    """First three components, as the tuple ``DistanceGrid`` declares."""
    flat = [float(v) for v in value.detach().cpu().reshape(-1)]
    return (flat[0], flat[1], flat[2])


def _potential_basis_payload(mask_module: FluidMask) -> torch.Tensor:
    """(n_windows, nx, ny, nz, 3) physical layout, or an empty tensor when the mask has no basis."""
    basis = _buffer(mask_module, "potential_basis")
    if basis.numel() == 0:
        return torch.zeros((0,))
    n_windows = basis.shape[1] // 3
    volume = basis.detach().cpu().reshape(n_windows, 3, *basis.shape[2:])
    return volume.permute(0, 4, 3, 2, 1).contiguous()


def save_checkpoint(
    path: Path,
    model: nn.Module,
    mask_module: FluidMask,
    cfg: RunConfig,
    scales: Scales,
    stage_index: int,
    iteration: int,
    history: Sequence[StepRow],
    stage_step: int = 0,
    optimiser: torch.optim.Optimizer | None = None,
    balancer_weights: Mapping[LossKey, float] | None = None,
) -> Path:
    """Everything needed to resume: weights, the mask's buffers, the config, the position.

    The mask's volume is stored in its **physical** ``(nx, ny, nz)`` layout, not as the transposed
    5-D buffer the module samples from: ``FluidMask`` transposes on construction, so saving the buffer
    and feeding it back through ``DistanceGrid`` permutes it a second time and the rebuild dies with
    "number of dimensions in the tensor input does not match the length of the desired ordering".
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    volume = _buffer(mask_module, "values")
    torch.save(
        {
            "model": model.state_dict(),
            "model_arch": MODEL_ARCH,
            "model_shape": {
                "n_f": getattr(model, "n_f", cfg.n_f),
                "width": getattr(model, "width", cfg.width),
                "layers": getattr(model, "layers", cfg.layers),
                "fourier_scales": [
                    float(value)
                    for value in getattr(model, "fourier_scales", cfg.fourier_scales)
                ],
                "in_features": getattr(model, "in_features", 12),
                "out_features": getattr(model, "out_features", 5),
            },
            "mask": {
                "values": volume.detach().cpu()[0, 0].permute(2, 1, 0),
                "origin": _buffer(mask_module, "origin").detach().cpu(),
                "spacing": _buffer(mask_module, "spacing").detach().cpu(),
                "dims": _buffer(mask_module, "dims").detach().cpu(),
                "delta_wall": float(mask_module.delta_wall),
                # the sealed panes are part of the mask: without them a resumed run has the panes
                # the grid cannot resolve again, and A2 drifts back to 0.0449
                "sealed_low": _buffer(mask_module, "sealed_low").detach().cpu(),
                "sealed_high": _buffer(mask_module, "sealed_high").detach().cpu(),
                "potential_basis": _potential_basis_payload(mask_module),
            },
            "config": {
                key: (str(value) if isinstance(value, Path) else value)
                for key, value in asdict(cfg).items()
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
                "log_time_t0_s": float(LOG_TIME_T0_S),
                "ramp_time_s": float(RAMP_TIME_S),
                "correction_ramp_rate": float(CORRECTION_RAMP_RATE),
            },
            "stage_index": int(stage_index),
            "stage_step": int(stage_step),
            "iteration": int(iteration),
            # Both are what makes a resume seamless rather than approximate: without the moments the
            # first steps after a boundary undo the last ones, and without the weights the balancer
            # restarts from all-ones at a point where it had spent thousands of steps learning the mix.
            "optimiser": (optimiser.state_dict() if optimiser is not None else None),
            "balancer_weights": (
                dict(balancer_weights) if balancer_weights is not None else None
            ),
            "history": list(history)[-50:],
        },
        path,
    )
    return path


def load_checkpoint(
    path: Path, device: str = "cpu"
) -> Tuple[FourierMLP, FluidMask, RunConfig, Dict]:
    """Rebuild model and mask from the checkpoint alone; verify in/out features.

    The file is always read onto the CPU and moved afterwards. ``map_location=device`` looks equivalent
    and is not: loading a float64 checkpoint with ``map_location="mps"`` dies inside ``torch.load``
    with "Cannot convert a MPS Tensor to float64 dtype", three frames below the check that is supposed
    to explain it.
    """
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    saved_arch = str(payload.get("model_arch", "fourier_all_v1"))
    if saved_arch != MODEL_ARCH:
        raise ValueError(
            f"{path} was written by model architecture {saved_arch!r}; this trainer builds "
            f"{MODEL_ARCH!r}. The weights are not loadable, and resuming would train a "
            "different network than the one the run was about. Start a new run with a new --tag."
        )
    shape = payload["model_shape"]
    # the run's dtype, not the file's: every run is float32, so a checkpoint is loaded as float32 on
    # whatever device asked for it and there is no second dtype to keep coherent
    run_dtype = dtype_for(device)
    model = FourierMLP(
        n_f=shape["n_f"],
        width=shape["width"],
        layers=shape["layers"],
        fourier_scales=tuple(float(value) for value in shape["fourier_scales"]),
        in_features=shape["in_features"],
        out_features=shape.get("out_features", 5),
    ).to(device=device, dtype=run_dtype)
    model.load_state_dict(payload["model"])
    mask_data = payload["mask"]
    grid = DistanceGrid(
        values=mask_data["values"].numpy(),
        origin=_triple(mask_data["origin"]),
        spacing=_triple(mask_data["spacing"]),
    )
    saved_basis = mask_data.get("potential_basis")
    basis_values = (
        saved_basis.numpy()
        if saved_basis is not None and int(saved_basis.numel()) > 0
        else None
    )
    mask_module = FluidMask(
        grid, delta_wall=float(mask_data["delta_wall"]), potential_basis=basis_values
    ).to(device=device, dtype=run_dtype)
    sealed_low = mask_data.get("sealed_low")
    if sealed_low is not None and sealed_low.numel():
        # to the device as well as the dtype: the checkpoint always stores them on the CPU, and a
        # resume on mps crashed on its first forward inside wall_distance with "Expected all tensors
        # to be on the same device" -- the mask had been moved, these two had not.
        mask_module.sealed_low = sealed_low.to(device=device, dtype=run_dtype)
        mask_module.sealed_high = mask_data["sealed_high"].to(
            device=device, dtype=run_dtype
        )
    config_values = dict(payload["config"])
    saved_geometry = Path(config_values["geometry_dir"])
    if not saved_geometry.exists():
        # checkpoints written on another machine (or before the repo moved) carry an absolute
        # geometry_dir that does not exist here; the local checkout has the same STLs
        log.warning(
            "checkpoint geometry_dir %s does not exist here; using %s instead",
            saved_geometry,
            GEOMETRY_DIR,
        )
        saved_geometry = GEOMETRY_DIR
    config_values["geometry_dir"] = saved_geometry
    config_values["fourier_scales"] = tuple(
        float(value) for value in config_values["fourier_scales"]
    )
    config_values["window_edges"] = tuple(config_values["window_edges"])
    config_values["grid_dims"] = tuple(config_values["grid_dims"])
    config_values["inference_dims"] = tuple(config_values["inference_dims"])
    config = RunConfig(**config_values)
    return model, mask_module, config, payload


def warm_start_from(
    path: Path,
    model: FourierMLP,
    mask_module: FluidMask,
    scales: Scales,
) -> Tuple[FourierMLP, FluidMask]:
    """Start a new run from another run's weights, refusing a checkpoint from another room or net.

    This is the weights-only half of ``--resume``: the caller keeps its fresh optimiser, scheduler,
    balancer and history and still begins at stage 1, iteration 0. The checkpoint's position is
    deliberately ignored -- a finished run's ``model_final.pth`` carries ``stage_index = len(stages)``,
    which ``--resume`` treats as "nothing left to do" and exits after zero steps.

    The compatibility checks are equations, not cosmetics: the weights live in the dimensionless
    frame built from ``scales`` (``u_ref``/``l_ref``/``re_0``/``centre``) and are evaluated through
    the checkpoint's wall mask, so a different room, speed range, viscosity or grid would silently
    change what the loaded weights mean. The mask buffers are verified too, not copied: a run
    rebuilds them from its own cached grid, and they must agree.
    """
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    saved_arch = str(payload.get("model_arch", "fourier_all_v1"))
    if saved_arch != MODEL_ARCH:
        raise ValueError(
            f"{path} was written by model architecture {saved_arch!r}; this trainer builds "
            f"{MODEL_ARCH!r}. v9 adds the potential-flow basis to the velocity, so an earlier "
            "full-field weight set is not a correction for it: warm-start from a v9 checkpoint "
            "or start fresh."
        )
    shape = payload["model_shape"]
    for name, loaded, wanted in (
        ("n_f", shape["n_f"], model.n_f),
        ("width", shape["width"], model.width),
        ("layers", shape["layers"], model.layers),
    ):
        if int(loaded) != int(wanted):
            raise ValueError(
                f"{path} has {name}={loaded}, this run builds {name}={wanted}; a warm start "
                "needs the same network shape (change the flag or start this run without "
                "--warm-start)."
            )
    saved_fourier_scales = tuple(float(value) for value in shape["fourier_scales"])
    if saved_fourier_scales != tuple(float(value) for value in model.fourier_scales):
        raise ValueError(
            f"{path} was built with fourier_scales={saved_fourier_scales}, this run builds "
            f"{tuple(model.fourier_scales)}; a warm start needs the same input lift "
            "(the frequency matrix is a buffer in the state dict)."
        )
    wanted_in = int(model.in_features)
    wanted_out = int(model.out_features)
    loaded_in = int(shape["in_features"])
    loaded_out = int(shape.get("out_features", 5))
    if (loaded_in, loaded_out) != (wanted_in, wanted_out):
        raise ValueError(
            f"{path} has in_features={loaded_in}, out_features={loaded_out}, this warm-start "
            f"branch needs ({wanted_in}, {wanted_out})."
        )
    saved = payload["scales"]
    for name in ("l_ref", "u_ref", "re_0", "u_max", "delta_wall", "delta_frame"):
        before, now = float(saved[name]), float(getattr(scales, name))
        if not math.isclose(before, now, rel_tol=1e-4, abs_tol=1e-6):
            raise ValueError(
                f"{path} was written for {name}={before:.6g}, this run has {name}={now:.6g}; "
                "a warm start must use the same room and scales."
            )
    for name in ("t_min", "t_span", "ri_0", "pr_laminar", "pr_turbulent"):
        if name not in saved:
            continue
        before, now = float(saved[name]), float(getattr(scales, name))
        if not math.isclose(before, now, rel_tol=1e-4, abs_tol=1e-6):
            raise ValueError(
                f"{path} was written for {name}={before:.6g}, this run has {name}={now:.6g}; "
                "a warm start must use the same thermal scales."
            )
    # The time column means s(t) with these constants, and the velocity correction is gated by
    # CORRECTION_RAMP_RATE; a run with a different t0, ramp or correction rate would read a v9
    # weight set as a different coordinate (MODEL_ARCH is bumped when they change, so this only
    # catches an edited constant or a hand-built payload).
    for name, now in (
        ("log_time_t0_s", float(LOG_TIME_T0_S)),
        ("ramp_time_s", float(RAMP_TIME_S)),
        ("correction_ramp_rate", float(CORRECTION_RAMP_RATE)),
    ):
        if name not in saved:
            if saved_arch == MODEL_ARCH:
                raise ValueError(
                    f"{path} has no {name} in its scales; it cannot be a {MODEL_ARCH!r} file."
                )
            continue
        before = float(saved[name])
        if not math.isclose(before, now, rel_tol=1e-4, abs_tol=1e-9):
            raise ValueError(
                f"{path} was written for {name}={before:.6g}, this run has {name}={now:.6g}; "
                "a warm start must use the same time coordinate, or the weights mean a different "
                "s(t)."
            )
    if not np.allclose(
        np.asarray(saved["centre"], dtype=float),
        np.asarray(scales.centre, dtype=float),
        atol=1e-4,
    ):
        raise ValueError(
            f"{path} was written for room centre {np.asarray(saved['centre'])}, this run has "
            f"{np.asarray(scales.centre)}; a warm start must use the same room."
        )
    if list(saved["window_edges"]) != list(scales.window_edges):
        raise ValueError(
            f"{path} was written for window_edges {list(saved['window_edges'])}, this run has "
            f"{list(scales.window_edges)}."
        )
    if not np.allclose(
        np.asarray(saved["d_tau"], dtype=float),
        np.asarray(scales.d_tau, dtype=float),
        rtol=1e-4,
        atol=1e-9,
    ):
        raise ValueError(
            f"{path} was written for d_tau {list(saved['d_tau'])}, this run has "
            f"{list(scales.d_tau)}."
        )
    mask_data = payload["mask"]
    loaded_grid = DistanceGrid(
        values=mask_data["values"].numpy(),
        origin=_triple(mask_data["origin"]),
        spacing=_triple(mask_data["spacing"]),
    )
    saved_basis = mask_data.get("potential_basis")
    basis_values = (
        saved_basis.numpy()
        if saved_basis is not None and int(saved_basis.numel()) > 0
        else None
    )
    loaded_mask = FluidMask(
        loaded_grid,
        delta_wall=float(mask_data["delta_wall"]),
        potential_basis=basis_values,
    )
    local_basis = _buffer(mask_module, "potential_basis")
    loaded_basis = _buffer(loaded_mask, "potential_basis").to(device=local_basis.device)
    if tuple(local_basis.shape) != tuple(loaded_basis.shape) or (
        loaded_basis.numel() > 0
        and not torch.allclose(local_basis.float(), loaded_basis.float(), atol=1e-6)
    ):
        raise ValueError(
            f"{path} carries a potential-flow basis that differs from this run's; a warm "
            "start must use the same grid_dims and the same basis version."
        )
    local_volume = _buffer(mask_module, "values")
    loaded_volume = _buffer(loaded_mask, "values").to(device=local_volume.device)
    if tuple(local_volume.shape) != tuple(loaded_volume.shape) or not torch.allclose(
        local_volume.float(), loaded_volume.float(), atol=1e-4
    ):
        raise ValueError(
            f"{path} carries a wall-distance mask that differs from this run's grid; a warm "
            "start must use the same grid_dims, grid_pad and grid_smooth_voxels."
        )
    model.load_state_dict(payload["model"])
    return model, mask_module


def wall_band_indices(
    grid: DistanceGrid,
    fluid: np.ndarray,
    geometry: Geometry,
    low: float = 0.05,
    high: float = 0.12,
) -> np.ndarray:
    """Nodes in the ``low < |d| < high`` band that are inside the room.

    ``grids.mask`` covers the whole padded bounding box and stores an UNSIGNED ``|d|``, so about half
    of the nodes in that band sit outside the building -- above the ceiling slab, below the floor,
    outside the walls -- where the network is never trained. Fitting A5's log-log slope through them
    measures the padding, not the wall layer.

    ``fluid`` is the interior test: at 192x128x64 its threshold is 0.5*max(spacing) = 0.0446 m, below
    the 0.05 m band floor, so every interior node in the band is in it. On a coarse grid the threshold
    exceeds the band and the fallback is the room's bounding box -- which is all a grid that cannot
    resolve delta_wall can support.
    """
    near_wall = (np.abs(grid.values) > low) & (np.abs(grid.values) < high)
    inside = np.argwhere(near_wall & fluid)
    if len(inside) >= 25:
        return inside
    coarse = np.argwhere(near_wall)
    if len(coarse) == 0:
        return coarse
    points = np.asarray(grid.origin, dtype=float) + coarse * np.asarray(
        grid.spacing, dtype=float
    )
    bounds = np.asarray(geometry.bounds, dtype=float)
    keep = (
        (points[:, 0] > bounds[0])
        & (points[:, 0] < bounds[1])
        & (points[:, 1] > bounds[2])
        & (points[:, 1] < bounds[3])
        & (points[:, 2] > bounds[4])
        & (points[:, 2] < bounds[5])
    )
    return coarse[keep]


def a4_from_jacobian(jacobian: "torch.Tensor", uvw: "torch.Tensor") -> float:
    """mean|div u~| / mean|u~|. Both are already dimensionless, so there is no length factor.

    ``evaluate``'s contract is that derivatives are taken with respect to ``x~`` and that it returns
    ``u~``; so ``jacobian`` is ``du~_i/dx~_j``, its trace is the dimensionless divergence, and the
    ratio of the two means is the divergence relative to the velocity divided by ``L_ref``. The
    version this replaces multiplied that ratio by ``scales.l_ref``, which made the result a length:
    every A4 reported before this fix was ``L_REF`` times too large (31.4 was really 4.06).

    For a field ``u~ = (a*x~, 0, 0)`` the ratio is ``1/mean|x~|`` -- a pure number, as it must be.
    """
    divergence = jacobian.diagonal(dim1=1, dim2=2).sum(dim=1).abs().mean()
    speed = uvw.norm(dim=1).mean()
    return float((divergence / speed.clamp(min=1e-12)).detach().cpu())


THERMAL_GATE_ITERATION = 200
# Dimensionless spatial std floor for ``theta_std_noniso``. A frozen/echoing head reads 0; a
# spatially uniform bias offset does not count as a temperature field.
THERMAL_COLLAPSE_DEVIATION_FLOOR = 0.002


def theta_deviation(theta: np.ndarray, theta_room: float) -> float:
    """RMS of dimensionless ``theta - theta_room``; 0 for a field that merely echoes the room."""
    values = np.asarray(theta, dtype=np.float64).reshape(-1)
    return float(np.sqrt(((values - float(theta_room)) ** 2).mean()))


class ThermalResponse(TypedDict):
    """Early health numbers for the temperature field at t = t_seconds (default 300 s) and mu = 0.5."""

    theta_deviation_noniso: float
    theta_std_noniso: float
    theta_response_cold_hot: float


def thermal_response(
    model: nn.Module,
    mask_module: FluidMask,
    scales: Scales,
    grid: DistanceGrid,
    fluid: np.ndarray,
    samples: int = 512,
    t_seconds: float = TIME_HORIZON_S,
) -> ThermalResponse:
    """Is temperature responding to the inlet, or only echoing theta_room?

    ``theta_deviation_noniso`` is the RMS of ``theta - theta_room`` at mu = 0.5, theta_in = 0.0,
    theta_room = 0.5 (a cold-jet room, 10 C inlet into 25 C) and the physical time ``t_seconds``
    (300 s by default; ``main`` passes 15 s so the gate reads a time stage 1 actually samples).
    A baseline head that predicts only ``theta_room`` reads 0, as the collapsed v4 checkpoint did
    (std 0.00016) and as the new v5 baseline does at step 0. ``theta_response_cold_hot`` is logged
    for information only: the v5 baseline reads 0.6 there from step 0 even when untrained, so it
    must not be gated on.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    rng = np.random.default_rng(0)
    nodes = np.argwhere(fluid)
    centres = np.asarray(grid.origin, dtype=np.float64) + nodes * np.asarray(
        grid.spacing, dtype=np.float64
    )
    points = centres[rng.integers(0, len(centres), samples)]
    half = np.full((samples, 6), 0.5)
    s_value = float(global_time_s(np.asarray(t_seconds)))

    def theta_at(theta_in: float, theta_room: float) -> np.ndarray:
        params = np.concatenate(
            [
                half,
                np.full((samples, 1), float(theta_in)),
                np.full((samples, 1), float(theta_room)),
            ],
            axis=1,
        )
        features = to_features(
            points, np.full((samples, 1), s_value), params, scales
        ).to(device=device, dtype=dtype)
        with torch.no_grad():
            field = evaluate(
                model,
                mask_module,
                features,
                scales,
                transient=False,
                need_jacobian=False,
                need_laplacian=False,
            )
        return field.theta.detach().cpu().numpy().reshape(-1)

    noniso = theta_at(0.0, 0.5)
    cold = theta_at(0.2, 0.2)
    hot = theta_at(0.8, 0.8)
    return ThermalResponse(
        theta_deviation_noniso=theta_deviation(noniso, 0.5),
        theta_std_noniso=float(noniso.std()),
        theta_response_cold_hot=float(np.sqrt(((hot - cold) ** 2).mean())),
    )


def audit_field(
    model: nn.Module,
    mask_module: FluidMask,
    scales: Scales,
    geometry: Geometry,
    grid: DistanceGrid,
    fluid: np.ndarray,
    cfg: RunConfig,
    samples: int = 3000,
) -> AuditNumbers:
    """Integral and asymptotic checks on the trained field. Every number goes to ``audit.json``.

    A1 mass balance   Q_out/Q_in over the eight patches at mu = 0.5*1, t = 300 s
    A2 leakage        mean mask and mean |u.n| on the two closed end panels
    A3 quiescence     max |u| at mu = 0, t = 300 s
    A4 divergence     volume integral of |div u|, normalised by U_ref/L_ref
    A5 wall slope     slope of log(|u| + 1e-8) against log d over d in [0.05, 0.12] m
    A6 sensitivity    field change between mu_k = 0.2 and mu_k = 1 on inlet k alone
    A7 jet momentum   flux-weighted mean speed at each inlet, divided by c_k
    A8 door split     share of Q_out through each door, and its spread over 20 random mu
    A15 transient     at t = 0 (s = 0) the inlet delivery and the door/win ratio of the
                      potential-flow IC (measured like A7/A1), then the fraction of the room-mean
                      T(0) -> T(300 s) change already present at t = 10 s, at SNAPSHOT_PARAMS

    No reference data is involved: this bounds what the field *is*, and makes no claim about what
    the room *does*.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    rng = np.random.default_rng(cfg.seed)

    def field_at(
        points: np.ndarray,
        mu_rows: np.ndarray,
        s_value: float,
        need_jacobian: bool = False,
        theta_in: float = 0.5,
        theta_room: float = 0.5,
    ):
        """Evaluate at network time ``s_value``; the steady checks pass 1.0 (the 300 s slice),
        A15 passes s(0) and s(10 s) as well."""
        mu_rows = np.asarray(mu_rows, dtype=np.float64).reshape(len(points), -1)
        if mu_rows.shape[1] == 6:
            params = np.concatenate(
                [
                    mu_rows,
                    np.full((len(points), 1), float(theta_in)),
                    np.full((len(points), 1), float(theta_room)),
                ],
                axis=1,
            )
        elif mu_rows.shape[1] == PARAM_DIM:
            params = mu_rows
        else:
            raise ValueError("audit expects 6 mu columns or 8 parameter columns")
        features = to_features(
            points, np.full((len(points), 1), s_value), params, scales
        )
        # a Jacobian needs a graph, and no_grad would leave uvw without one: the audit's A4 is the only
        # caller that asks, and it must build the graph it differentiates.
        context = torch.enable_grad() if need_jacobian else torch.no_grad()
        with context:
            return evaluate(
                model,
                mask_module,
                features.to(device=device, dtype=dtype),
                scales,
                transient=False,
                need_jacobian=need_jacobian,
                need_laplacian=False,
            )

    numbers: Dict[str, float] = {}
    half = np.full((1, 6), 0.5)

    # ---- A1 mass balance, and A7 the per-inlet momentum
    inflow = 0.0
    outflow = 0.0
    door_flux: List[float] = []
    jet_ratios = []
    for patch in list(geometry.inlets) + list(geometry.doors):
        points = sample_patch(patch, samples, rng)
        field = field_at(points, np.repeat(half, samples, axis=0), 1.0)
        normal = patch.outward_normal if patch.kind == "outlet" else patch.inward_normal
        mean_normal = float((field.uvw.detach().cpu().numpy() @ normal).mean())
        flux = mean_normal * patch.area
        if patch.kind == "outlet":
            outflow += flux
            door_flux.append(flux)
        else:
            inflow += flux
            # A7 compares the measured mean normal speed with the mean the boundary condition
            # imposes at this query: mu_k = 0.5 (the half-full vector A1 uses), U_max/U_ref, tapered
            # by the frame over the aperture. Multiplying the measured speed by the frame again would
            # weight it twice -- an exact field then scored mean(frame^2)/mean(frame) = 0.91 of the
            # truth, and dropping the 0.5 as well put it at 0.455.
            frame = frame_weight(points, patch, scales.delta_frame).ravel()
            c_k = float(frame.mean())
            imposed = 0.5 * (scales.u_max / scales.u_ref) * c_k
            jet_ratios.append(mean_normal / max(imposed, 1e-12))
    numbers["A1_flux_ratio"] = float(outflow / inflow) if inflow else float("nan")
    # Per door, in the same units. A total of 1.0 can hide one door pushing air out and the other
    # pulling it back in, and A8's share reads 0.5 in exactly that case -- so the split is what tells
    # a symmetric exhaust from a door that has reversed.
    for door_index, door_value in enumerate(door_flux[:2]):
        numbers["A1_door%d_ratio" % door_index] = (
            float(door_value / inflow) if inflow else float("nan")
        )
    # ---- A9 door throughflow against the inflow the boundary condition IMPOSES. A1 divides by the
    # measured window flux, so windows and doors under-delivering together would still score 1.0; this
    # denominator is the condition itself, which is the quantity door_flux holds the loss to.
    imposed = 0.0
    for patch in geometry.inlets:
        points = sample_patch(patch, samples, rng)
        frame = frame_weight(points, patch, scales.delta_frame).ravel()
        imposed += (
            patch.area * 0.5 * (scales.u_max / scales.u_ref) * float(frame.mean())
        )
    numbers["A9_door_throughflow_ratio"] = (
        float(outflow / imposed) if imposed else float("nan")
    )

    numbers["A7_jet_ratio_mean"] = (
        float(np.mean(jet_ratios)) if jet_ratios else float("nan")
    )
    numbers["A7_jet_ratio_min"] = (
        float(np.min(jet_ratios)) if jet_ratios else float("nan")
    )

    # ---- A2 leakage on the sealed panes
    closed_points = np.concatenate(
        [sample_patch(patch, samples, rng) for patch in geometry.closed_windows]
    )
    closed_field = field_at(
        closed_points, np.repeat(half, len(closed_points), axis=0), 1.0
    )
    numbers["A2_sealed_mask_mean"] = float(closed_field.mask.mean().detach().cpu())
    # in m/s, and both numbers: the mean says whether air drifts through the pane, the maximum says
    # whether any single point does. Reporting the dimensionless mean of one component told neither.
    closed_speed = closed_field.uvw.detach().cpu().numpy() * scales.u_ref
    numbers["A2_sealed_mean_speed_ms"] = float(
        np.linalg.norm(closed_speed, axis=1).mean()
    )
    numbers["A2_sealed_max_speed_ms"] = float(
        np.linalg.norm(closed_speed, axis=1).max()
    )

    # ---- A3 quiescence: every inlet closed
    nodes = np.argwhere(fluid)
    interior_points = np.array(grid.origin) + nodes[
        rng.integers(0, len(nodes), samples)
    ] * np.array(grid.spacing)
    quiet = field_at(interior_points, np.zeros((samples, 6)), 1.0)
    numbers["A3_quiescent_max_speed"] = (
        float(quiet.uvw.abs().max().detach().cpu()) * scales.u_ref
    )

    # ---- A4 divergence, mean|div u~| / mean|u~| -- dimensionless, no L_ref (see a4_from_jacobian)
    busy = field_at(
        interior_points, np.full((samples, 6), 0.7), 1.0, need_jacobian=True
    )
    numbers["A4_divergence_ratio"] = a4_from_jacobian(busy.jacobian, busy.uvw)

    # ---- A5 wall slope. The band is sampled from the DISTANCE GRID, not from the fluid voxels: the
    # eroded fill starts about one voxel inside the wall, so at coarse resolutions it contains no
    # points at all with d < 0.12 m and the fit had nothing to fit (the smoke run reported nan).
    band_index = wall_band_indices(grid, fluid, geometry)
    if len(band_index) == 0:
        slope = float("nan")
    else:
        pick = band_index[
            rng.integers(0, len(band_index), min(len(band_index), samples))
        ]
        band_points = np.array(grid.origin) + pick * np.array(grid.spacing)
        band_field = field_at(band_points, np.full((len(band_points), 6), 0.7), 1.0)
        band_distance = band_field.wall_distance.detach().cpu().numpy().ravel()
        band_speed = band_field.uvw.norm(dim=1).detach().cpu().numpy()
        usable = (band_distance > 0.05) & (band_distance < 0.12) & (band_speed > 1e-6)
        slope = (
            float(
                np.polyfit(
                    np.log(band_distance[usable]), np.log(band_speed[usable] + 1e-8), 1
                )[0]
            )
            if usable.sum() > 20
            else float("nan")
        )
    numbers["A5_wall_slope"] = float(slope)

    # ---- A6 parameter sensitivity, one inlet at a time
    changes = []
    for index in range(6):
        low = np.full((samples, 6), 0.2)
        high = np.full((samples, 6), 0.2)
        low[:, index] = 0.2
        high[:, index] = 1.0
        one = field_at(interior_points, low, 1.0).uvw.detach().cpu().numpy()
        other = field_at(interior_points, high, 1.0).uvw.detach().cpu().numpy()
        denominator = max(float(np.sqrt((other**2).sum(axis=1).mean())), 1e-12)
        changes.append(
            float(np.sqrt(((other - one) ** 2).sum(axis=1).mean()) / denominator)
        )
    numbers["A6_sensitivity_mean"] = float(np.mean(changes))
    numbers["A6_sensitivity_min"] = float(np.min(changes))

    # ---- A8 door split and its stability
    shares = []
    for _ in range(20):
        draw = rng.random(6)
        per_door = []
        for patch in geometry.doors:
            points = sample_patch(patch, 400, rng)
            field = field_at(points, np.repeat(draw[None, :], 400, axis=0), 1.0)
            per_door.append(
                float(
                    (field.uvw.detach().cpu().numpy() @ patch.outward_normal).mean()
                    * patch.area
                )
            )
        total = sum(per_door)
        shares.append(
            [
                value / total if abs(total) > 1e-12 else float("nan")
                for value in per_door
            ]
        )
    shares_array = np.array(shares)
    numbers["A8_door0_share"] = float(np.nanmean(shares_array[:, 0]))
    numbers["A8_door1_share"] = float(np.nanmean(shares_array[:, 1]))
    numbers["A8_door_share_spread"] = float(np.nanstd(shares_array[:, 0]))

    # ---- A10 monotone window discharge in every parameter
    # The fitness function for the inlet inversion: Q_win has to RISE with each mu. One ladder per
    # parameter, the other five held at 0.7, and the discharge is the median over the two doors so
    # that neither the door split nor a single nozzle decides the verdict.
    ladder = np.linspace(0.0, 1.0, 5)
    rows = np.tile(np.full(6, 0.7), (6 * len(ladder), 1))
    for index in range(6):
        rows[index * len(ladder) : (index + 1) * len(ladder), index] = ladder
    door_points = [sample_patch(patch, 200, rng) for patch in geometry.doors]
    discharge = np.empty(len(rows))
    for row_index, row in enumerate(rows):
        per_door = []
        for points, patch in zip(door_points, geometry.doors):
            field = field_at(points, np.repeat(row[None, :], len(points), axis=0), 1.0)
            per_door.append(
                float(
                    (field.uvw.detach().cpu().numpy() @ patch.outward_normal).mean()
                    * patch.area
                )
            )
        discharge[row_index] = float(np.median(per_door))
    monotone = a10_monotone(discharge, rows)
    numbers["A10_monotone"] = 1.0 if monotone["passed"] else 0.0
    # nan when the ladder moved no parameter, because then nothing was measured -- a 0.0 slope
    # would read as "flat response", which is a different and wrong diagnosis. When the discharge
    # really is flat, the slope is 0.0 and must stay 0.0.
    numbers["A10_worst_slope"] = (
        float("nan")
        if monotone["reason"] == "no parameter was swept"
        else monotone["worst_slope"]
    )

    # ---- A11 thermal bounds (maximum principle), A12 isothermal invariance, A13 buoyancy sign
    a11_violations = []
    for theta_in, theta_room in (
        (0.0, 0.5),
        (0.2, 0.8),
        (0.5, 0.5),
        (0.8, 0.2),
        (1.0, 0.5),
    ):
        thermal_field = field_at(
            interior_points,
            np.repeat(half, len(interior_points), axis=0),
            1.0,
            theta_in=theta_in,
            theta_room=theta_room,
        )
        theta_values = thermal_field.theta.detach().cpu().numpy().ravel()
        low, high = min(theta_in, theta_room), max(theta_in, theta_room)
        violation = np.maximum(0.0, np.maximum(low - theta_values, theta_values - high))
        a11_violations.append(float(violation.max()) * scales.t_span)
    numbers["A11_thermal_bounds_violation"] = float(max(a11_violations))

    cold = field_at(
        interior_points,
        np.repeat(half, len(interior_points), axis=0),
        1.0,
        theta_in=0.2,
        theta_room=0.2,
    )
    hot = field_at(
        interior_points,
        np.repeat(half, len(interior_points), axis=0),
        1.0,
        theta_in=0.8,
        theta_room=0.8,
    )
    cold_u = cold.uvw.detach().cpu().numpy()
    hot_u = hot.uvw.detach().cpu().numpy()
    rms_u = float(np.sqrt((cold_u**2).sum(axis=1).mean()))
    delta_u = float(np.sqrt(((hot_u - cold_u) ** 2).sum(axis=1).mean()))
    numbers["A12_isothermal_drift"] = delta_u / max(rms_u, 1e-12)
    numbers["A12_isothermal_theta_dev"] = float(
        max(
            float(np.abs(cold.theta.detach().cpu().numpy() - 0.2).max()),
            float(np.abs(hot.theta.detach().cpu().numpy() - 0.8).max()),
        )
    )

    inlet_idx, patch = next(
        (index, item)
        for index, item in enumerate(geometry.inlets)
        if item.name == "window_2"
    )
    first, second = _in_plane_basis(patch.inward_normal)
    angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    offsets = 0.15 * (
        np.cos(angles)[:, None] * first + np.sin(angles)[:, None] * second
    )
    probe = patch.centre + 1.5 * patch.inward_normal + offsets
    in_fluid_mask = _in_fluid(grid, fluid, probe)
    if in_fluid_mask.any():
        probe = probe[in_fluid_mask]
    else:
        probe = interior_points[: min(64, len(interior_points))]
    mu_probe = np.zeros(6, dtype=np.float64)
    mu_probe[inlet_idx] = 0.08
    probe_rows = np.repeat(mu_probe[None, :], len(probe), axis=0)
    cold_jet = field_at(probe, probe_rows, 1.0, theta_in=0.0, theta_room=0.5)
    hot_jet = field_at(probe, probe_rows, 1.0, theta_in=1.0, theta_room=0.5)
    w_cold = cold_jet.uvw[:, 2].detach().cpu().numpy() * scales.u_ref
    w_hot = hot_jet.uvw[:, 2].detach().cpu().numpy() * scales.u_ref
    numbers["A13_buoyancy_delta_w_ms"] = float(w_hot.mean() - w_cold.mean())
    # A14 is the same non-isothermal deviation the iteration-200 gate logs, so the live gate and
    # audit.json report one number; the isothermal span is NOT used (the baseline reads 0.6 there).
    numbers["A14_thermal_response"] = thermal_response(
        model, mask_module, scales, grid, fluid
    )["theta_deviation_noniso"]

    # ---- A15 transient: at t = 0 the field is the potential-flow IC, so its inlet delivery and
    # door/win ratio are measured here (not a structural zero: the basis is a lattice field and the
    # BC is imposed at face centres, so they differ by the discretisation error), and the field
    # must still be moving at 10 s. SNAPSHOT_PARAMS is the non-isothermal room the progress figure
    # and the .vtu snapshots use (mu 0.3, 16 C inlet, 22 C room); the three instants go through
    # global_time_s like every other consumer. The ratio is the share of the room-mean
    # T(0) -> T(300 s) change already present at 10 s: 1.0 means 10 s equals 300 s (the transient
    # collapsed), 0.0 means 10 s still equals t = 0 (frozen); nan when the room mean does not move.
    snapshot_rows = np.repeat(SNAPSHOT_PARAMS, len(interior_points), axis=0)
    at_t0 = field_at(
        interior_points, snapshot_rows, float(global_time_s(np.asarray(0.0)))
    )
    at_t10 = field_at(
        interior_points, snapshot_rows, float(global_time_s(np.asarray(10.0)))
    )
    at_t300 = field_at(interior_points, snapshot_rows, 1.0)
    mean_t = [
        float(scales.t_min + scales.t_span * field.theta.detach().cpu().numpy().mean())
        for field in (at_t0, at_t10, at_t300)
    ]
    swing = mean_t[0] - mean_t[2]
    numbers["A15_t10_to_t300_cooling_ratio"] = (
        (mean_t[0] - mean_t[1]) / swing if abs(swing) > 1e-9 else float("nan")
    )
    t0_rows = np.repeat(half, samples, axis=0)
    t0_inflow = 0.0
    t0_outflow = 0.0
    t0_inlet_ratios = []
    for patch in list(geometry.inlets) + list(geometry.doors):
        points = sample_patch(patch, samples, rng)
        field = field_at(points, t0_rows, 0.0)
        normal = patch.outward_normal if patch.kind == "outlet" else patch.inward_normal
        mean_normal = float((field.uvw.detach().cpu().numpy() @ normal).mean())
        flux = mean_normal * patch.area
        if patch.kind == "outlet":
            t0_outflow += flux
        else:
            t0_inflow += flux
            frame = frame_weight(points, patch, scales.delta_frame).ravel()
            imposed = 0.5 * (scales.u_max / scales.u_ref) * float(frame.mean())
            t0_inlet_ratios.append(mean_normal / max(imposed, 1e-12))
    numbers["A15_t0_inlet_ratio"] = float(np.mean(t0_inlet_ratios))
    numbers["A15_t0_flux_ratio"] = (
        float(t0_outflow / t0_inflow) if t0_inflow else float("nan")
    )

    return AuditNumbers(
        A1_flux_ratio=numbers["A1_flux_ratio"],
        A1_door0_ratio=numbers["A1_door0_ratio"],
        A1_door1_ratio=numbers["A1_door1_ratio"],
        A2_sealed_mask_mean=numbers["A2_sealed_mask_mean"],
        A2_sealed_mean_speed_ms=numbers["A2_sealed_mean_speed_ms"],
        A2_sealed_max_speed_ms=numbers["A2_sealed_max_speed_ms"],
        A3_quiescent_max_speed=numbers["A3_quiescent_max_speed"],
        A4_divergence_ratio=numbers["A4_divergence_ratio"],
        A5_wall_slope=numbers["A5_wall_slope"],
        A6_sensitivity_mean=numbers["A6_sensitivity_mean"],
        A6_sensitivity_min=numbers["A6_sensitivity_min"],
        A7_jet_ratio_mean=numbers["A7_jet_ratio_mean"],
        A7_jet_ratio_min=numbers["A7_jet_ratio_min"],
        A9_door_throughflow_ratio=numbers["A9_door_throughflow_ratio"],
        A8_door0_share=numbers["A8_door0_share"],
        A8_door1_share=numbers["A8_door1_share"],
        A8_door_share_spread=numbers["A8_door_share_spread"],
        A10_monotone=numbers["A10_monotone"],
        A10_worst_slope=numbers["A10_worst_slope"],
        A11_thermal_bounds_violation=numbers["A11_thermal_bounds_violation"],
        A12_isothermal_drift=numbers["A12_isothermal_drift"],
        A12_isothermal_theta_dev=numbers["A12_isothermal_theta_dev"],
        A13_buoyancy_delta_w_ms=numbers["A13_buoyancy_delta_w_ms"],
        A14_thermal_response=numbers["A14_thermal_response"],
        A15_t0_inlet_ratio=numbers["A15_t0_inlet_ratio"],
        A15_t0_flux_ratio=numbers["A15_t0_flux_ratio"],
        A15_t10_to_t300_cooling_ratio=numbers["A15_t10_to_t300_cooling_ratio"],
    )


def _write_audit(
    numbers: AuditNumbers | Mapping[str, float], path: Path, tag: str, iteration: int
) -> None:
    """``audit.json`` is the newest field; ``audit_<iteration>.json`` is the run's history.

    The archive is what makes two audits comparable. Without it the 10 000-step audit is gone the
    moment 20 000 lands -- which is exactly what happened on the 20 474-step stop, so there is no
    intermediate record of that run to compare a change against.
    """
    payload = (
        json.dumps(
            {
                "run": tag,
                "iteration": int(iteration),
                "data_free": True,
                "note": "consistency only: no measurement or CFD reference exists "
                "for this room in this repository",
                "numbers": dict(numbers),
            },
            indent=2,
        )
        + "\n"
    )
    path.write_text(payload)
    path.with_name("audit_%06d.json" % int(iteration)).write_text(payload)


class A10Result(TypedDict):
    """What ``a10_monotone`` decides, and why. ``reason`` is empty only when it swept something.

    The key is ``passed``, not ``pass``: the latter is a keyword and cannot name a TypedDict field.
    """

    passed: bool
    worst_slope: float
    best_slope: float
    swept: list[int]
    reason: str


def a10_monotone(
    values: np.ndarray,
    mu_rows: np.ndarray,
    spread: float = 0.15,
    min_range: float = 0.15,
) -> A10Result:
    """Is the window discharge monotone in every parameter that was swept?

    ``values`` is one window-discharge scalar per row of ``mu_rows`` (B, 6). A parameter counts as
    swept when the ladder moved it by at least ``min_range``. The test is ``dQ / dmu_j > 0`` on the
    signed discharge: the inlet boundary condition is linear in mu, so the discharge is linear in mu
    too. An earlier version fitted Q^2 against mu^2, which was blind to a door that reverses *harder*
    as mu rises -- -0.1 -> -0.5 squared to 0.01 -> 0.25 and passed as a rising discharge.
    A run whose Q_win barely moves at all fails with ``reason`` set, since a flat response passes a
    monotonicity check for entirely the wrong reason.

    ``spread`` is the floor on ``span / mean`` below which the ladder is called flat. A one-window
    ladder with the other five held at 0.7 has an exact linear span/mean of 1.0 / 4.0 = 0.25, so
    the old 0.30 threshold always returned "Q_win barely moves" for it (ft4 measured 0.257 while
    every ladder rose 13.05 -> 16.90 m3/s, slope +3.85). 0.15 admits it and still rejects a flat
    or barely-moving discharge.

    The returned slopes pool all six ladders (every row is fitted against one window column with
    the other five held at 0.7), which attenuates a per-ladder slope by 15/19: ft4's 3.85 m3/s
    per unit mu reads as 3.04 in ``A10_worst_slope``. Pass/fail is unaffected.
    """
    values = np.asarray(values, dtype=float).reshape(-1)
    rows = np.asarray(mu_rows, dtype=float).reshape(len(values), -1)
    if len(values) < 3:
        return A10Result(
            **{
                "passed": False,
                "worst_slope": 0.0,
                "best_slope": 0.0,
                "swept": [],
                "reason": "fewer than three samples",
            }
        )
    span = float(values.max() - values.min())
    if span <= 0.0 or span / max(abs(float(values.mean())), 1e-12) < spread:
        return A10Result(
            **{
                "passed": False,
                "worst_slope": 0.0,
                "best_slope": 0.0,
                "swept": [],
                "reason": "Q_win barely moves",
            }
        )
    swept: list[int] = []
    worst = float("inf")
    best = float("-inf")
    for index in range(rows.shape[1]):
        column = rows[:, index]
        if float(column.max() - column.min()) < min_range:
            continue
        # the signed discharge against mu: Q scales linearly with the imposed inlet velocity, and
        # squaring it would let a reversing door (-0.1 -> -0.5) pass as a rising one
        slope = float(np.polyfit(column, values, 1)[0])
        swept.append(index)
        worst = min(worst, slope)
        best = max(best, slope)
    if not swept:
        return A10Result(
            **{
                "passed": False,
                "worst_slope": 0.0,
                "best_slope": 0.0,
                "swept": [],
                "reason": "no parameter was swept",
            }
        )
    return A10Result(
        **{
            "passed": worst > 0.0,
            "worst_slope": worst,
            "best_slope": best,
            "swept": swept,
            "reason": "" if worst > 0.0 else "a swept parameter inverts",
        }
    )


def summarise_audit(numbers: AuditNumbers) -> Dict[str, float]:
    """The audit rounded for the log line. Written key by key: ``numbers.items()`` on a TypedDict
    yields ``object`` values, and a comprehension over it will not type-check.
    """
    return {
        "A1_flux_ratio": round(numbers["A1_flux_ratio"], 4),
        "A1_door0_ratio": round(numbers["A1_door0_ratio"], 4),
        "A1_door1_ratio": round(numbers["A1_door1_ratio"], 4),
        "A2_sealed_mask_mean": round(numbers["A2_sealed_mask_mean"], 4),
        "A2_sealed_mean_speed_ms": round(numbers["A2_sealed_mean_speed_ms"], 6),
        "A2_sealed_max_speed_ms": round(numbers["A2_sealed_max_speed_ms"], 6),
        "A3_quiescent_max_speed": round(numbers["A3_quiescent_max_speed"], 4),
        "A4_divergence_ratio": round(numbers["A4_divergence_ratio"], 4),
        "A5_wall_slope": round(numbers["A5_wall_slope"], 4),
        "A6_sensitivity_mean": round(numbers["A6_sensitivity_mean"], 4),
        "A6_sensitivity_min": round(numbers["A6_sensitivity_min"], 4),
        "A7_jet_ratio_mean": round(numbers["A7_jet_ratio_mean"], 4),
        "A7_jet_ratio_min": round(numbers["A7_jet_ratio_min"], 4),
        "A9_door_throughflow_ratio": round(numbers["A9_door_throughflow_ratio"], 4),
        "A8_door0_share": round(numbers["A8_door0_share"], 4),
        "A8_door1_share": round(numbers["A8_door1_share"], 4),
        "A8_door_share_spread": round(numbers["A8_door_share_spread"], 4),
        "A10_monotone": round(numbers["A10_monotone"], 1),
        "A10_worst_slope": round(numbers["A10_worst_slope"], 4),
        "A11_thermal_bounds_violation": round(
            numbers["A11_thermal_bounds_violation"], 4
        ),
        "A12_isothermal_drift": round(numbers["A12_isothermal_drift"], 4),
        "A12_isothermal_theta_dev": round(numbers["A12_isothermal_theta_dev"], 4),
        "A13_buoyancy_delta_w_ms": round(numbers["A13_buoyancy_delta_w_ms"], 4),
        "A14_thermal_response": round(numbers["A14_thermal_response"], 4),
        "A15_t0_inlet_ratio": round(numbers["A15_t0_inlet_ratio"], 4),
        "A15_t0_flux_ratio": round(numbers["A15_t0_flux_ratio"], 4),
        "A15_t10_to_t300_cooling_ratio": round(
            numbers["A15_t10_to_t300_cooling_ratio"], 4
        ),
    }


def audit_due(iteration: int, every: int, last: int) -> bool:
    """Is this iteration's audit new? The last step of a run often lands on the cadence, and a second
    identical audit there buys nothing but 40 s and a duplicated line in launch.log."""
    return every > 0 and iteration % every == 0 and iteration != last


def _next_weights(candidate: object, fallback: TermValues) -> TermValues:
    """The balancer's next weights, read out of the step's log row without trusting its type.

    Only the known keys are taken, and each must be a number: the same row also carries ``loss``
    and ``weights_after``, so a blind ``dict(candidate)`` would hand the balancer a mapping whose
    values are not weights.
    """
    if not isinstance(candidate, dict):
        return fallback
    weights = dict(fallback)
    for key in weights:
        value = candidate.get(key)
        if isinstance(value, float | int):
            weights[key] = float(value)
    return weights


@lru_cache(maxsize=1)
def _renderer():
    """``scripts/show_image.py`` loaded by file path, once.

    Not ``import scripts.show_image``: this module is run as a script
    (``python training/rans_train.py``), which puts ``training/`` on ``sys.path`` and not the repo
    root, so a package import fails with "No module named 'scripts.show_image'" -- measured, that is
    exactly the warning a run printed. Loading by location needs no PYTHONPATH and no sys.path edit.
    """
    location = REPO_ROOT / "scripts" / "show_image.py"
    spec = importlib.util.spec_from_file_location("rans_show_image", location)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load a renderer from {location}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def show_image(
    path: Path,
    width: int | None = None,
    panels: int = 1,
    enabled: bool = True,
    cfg_protocol: str = "auto",
) -> bool:
    """Draw a PNG in the terminal as ANSI half-blocks. Returns whether anything was drawn.

    ``width=None`` means "as wide as this terminal allows": a picture wider than the terminal does not
    shrink, the terminal wraps every row and the image shears into a diagonal. ``panels`` splits a wide
    multi-panel figure so that each panel gets the full width instead of a third of it.

    Never raises, and does nothing when stdout is not a terminal: a run started under ``nohup ... >
    training_console.log`` must not fill its log with escape codes, and a missing renderer must never
    stop a 32 000-step run over a plotting nicety.
    """
    if not enabled:
        return False
    stream = sys.stdout
    if not (hasattr(stream, "isatty") and stream.isatty()):
        log.debug("not a terminal; %s stays on disk", path)
        return False
    try:
        renderer = _renderer()
        protocol = renderer.image_protocol(cfg_protocol)
        if protocol == "kitty":
            columns = renderer.terminal_width(width)
            print(renderer.kitty_payload(renderer.png_bytes(path), columns=columns))
            sys.stdout.flush()
            return True
        if protocol == "iterm":
            # a pixel width near the terminal's own, so the drawing is not wider than the window
            columns = renderer.terminal_width(width)
            print(
                renderer.iterm_payload(renderer.png_bytes(path), width_px=columns * 9)
            )
            sys.stdout.flush()
            return True
        pieces = renderer.render_panels(path, width, panels)
    except (ImportError, OSError, ValueError, KeyError, IndexError) as error:
        log.warning("could not draw %s in the terminal: %s", path, error)
        return False
    for index, piece in enumerate(pieces):
        if panels > 1:
            print("panel %d/%d" % (index + 1, panels))
        print(piece)
    return True


def checkpoint_paths(run_dir: Path, stopped: bool) -> List[Path]:
    """Which checkpoints the end of ``main`` writes.

    A stopped run is not final. It writes ``model_interrupted.pth`` -- the resumable one -- and also
    refreshes ``model_latest.pth``, which is otherwise written only on the ``snapshot_every`` cadence,
    so a reviewer reading ``model_latest`` silently gets a field several thousand steps old. Measured
    on the 20 474-step stop: ``model_latest.pth`` was at 20 000 while the interrupted weights were in
    ``model_interrupted.pth``, and ``model_final.pth`` claimed ``stage_index = 3``.

    A completed run writes ``model_final.pth`` alone.
    """
    if stopped:
        return [run_dir / "model_interrupted.pth", run_dir / "model_latest.pth"]
    return [run_dir / "model_final.pth"]


def finish_stage(
    run_dir: Path,
    model: nn.Module,
    mask_module: FluidMask,
    cfg: RunConfig,
    scales: Scales,
    index: int,
    iteration: int,
    optimiser: torch.optim.Optimizer | None = None,
    weights: TermValues | None = None,
) -> None:
    """Write the checkpoint that starts the NEXT stage (``model_stage{k}.pth``).

    It records ``stage_step=0`` because resuming from ``model_stage{k}.pth`` means "stage k is done,
    begin k+1". Written the other way round -- ``stage_step`` equal to this stage's length -- a
    resume with ``model_stage1.pth`` ran ``range(8000, 4000)``, skipped window 2 entirely, and
    overwrote ``model_stage2.pth`` with window 1's weights.
    """
    save_checkpoint(
        run_dir / ("model_stage%d.pth" % (index + 1)),
        model,
        mask_module,
        cfg,
        scales,
        index + 1,
        iteration,
        [],
        stage_step=0,
        optimiser=optimiser,
        balancer_weights=weights,
    )


GRID_CACHE_VERSION = 3
"""Bumped when the grid build changes in a way an existing cache would silently defeat.

The cache name used to be the dims alone, so a fix to ``build_distance_grid`` or ``fluid_voxels``
would have loaded the old leaking grid from disk and looked like a no-op: the pre-fix cache reports a
0.811 fluid fraction where the room allows at most 0.730.

3: ``grid_smooth_voxels`` was raised to 1.5 and put back to 1.0 in the same phase, so the *grid
content* is unchanged from 2 -- but the bump stays. A v2 cache written before the fix reported a
0.811 fluid fraction where the room allows at most 0.730, and a stale file that is only *probably*
fine is exactly what this counter exists to rule out. Rebuilding is 7 s.
"""

POTENTIAL_BASIS_VERSION = 2
"""Bumped when the solver, the BCs, the taper profile or the gradient stencil change.

2: potential_basis_from_phi builds ghost values per (axis, direction) with _shifted instead of one
shared padded array. The shared array let a ghost write in one direction overwrite a ghost in
another (not only 1-voxel walls: any solid boundary cell face-adjacent to two fluid cells, e.g. a
corner -- measured on the 96x64x32 room lattice: 8 283 of the boundary nodes differed, max 0.58).
A v1 cache file is rejected and rebuilt on the next run.
"""


def main(argv: Sequence[str] | None = None) -> int:
    """Build everything, write the startup artefacts, train the four stages, audit, exit."""
    cfg = parse_args(sys.argv[1:] if argv is None else argv)
    saved_date = ""
    if cfg.resume and Path(cfg.resume).exists():
        # Only the config block is needed here, and the weights are loaded again a few lines below;
        # the alternative is resolving the date after run_dir has already been created. A missing
        # checkpoint is left for load_checkpoint to report, with its own message.
        saved_date = str(
            torch.load(Path(cfg.resume), map_location="cpu", weights_only=False)
            .get("config", {})
            .get("run_date", "")
        )
    cfg = replace(cfg, run_date=resolve_run_date(cfg.run_date, saved_date))
    device = resolve_device(cfg.device)
    dtype = dtype_for(device)
    run_dir = OUTPUT_ROOT / cfg.run_date / cfg.tag
    if cfg.warm_start and (run_dir / "loss_history.csv").exists():
        # A warm start is a new run and must not write into the directory of the run it may be
        # starting from: `--tag` defaults to the same name and the date to today, which on the day
        # the source run finished IS that directory. The "w" history open below would wipe the
        # finished run's history and its checkpoints would be overwritten.
        print(
            "[warm start] %s already holds a run; pass --tag or --run-date for the new run"
            % run_dir,
            file=sys.stderr,
        )
        return 2
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(run_dir / "launch.log"),
        ],
    )
    log.info("run %s on %s (%s), data_free=%s", run_dir, device, dtype, cfg.data_free)

    print("[1/7] geometry ........", end=" ", flush=True)
    geometry = load_geometry(cfg.geometry_dir)
    scales = replace(
        reference_scales(
            geometry,
            cfg.u_max,
            cfg.nu,
            cfg.window_edges,
            cfg.t_min,
            cfg.t_max,
            cfg.t_ref_kelvin,
            cfg.gravity,
            cfg.pr_laminar,
            cfg.pr_turbulent,
        ),
        delta_wall=cfg.delta_wall,
        delta_frame=cfg.delta_frame,
    )
    print(
        "%d inlets, %d closed, %d doors, L_ref %.4f m"
        % (
            len(geometry.inlets),
            len(geometry.closed_windows),
            len(geometry.doors),
            scales.l_ref,
        )
    )

    print("[2/7] distance grid ...", end=" ", flush=True)
    # The two distance fields cost seconds of VTK work and depend only on the geometry, the dims, the
    # pad and the smoothing, so a resume should read them. The dims are checked after loading: a cache
    # written by a run with a different grid_dims would otherwise be used silently.
    cache_path = run_dir / (
        "distance_grids_v%d_%dx%dx%d.npz" % (GRID_CACHE_VERSION, *cfg.grid_dims)
    )
    if cache_path.exists():
        grids = load_grids(cache_path)
        if tuple(int(v) for v in grids.mask.values.shape) != tuple(cfg.grid_dims):
            log.warning("grid cache %s has the wrong shape; rebuilding", cache_path)
            grids = build_grids(
                geometry,
                dims=cfg.grid_dims,
                pad=cfg.grid_pad,
                smooth_voxels=cfg.grid_smooth_voxels,
            )
        else:
            print("(cached) ", end=" ", flush=True)
    else:
        grids = build_grids(
            geometry,
            dims=cfg.grid_dims,
            pad=cfg.grid_pad,
            smooth_voxels=cfg.grid_smooth_voxels,
        )
        save_grids(grids, cache_path)
    print(
        "%dx%dx%d, max |d| %.2f m" % (*grids.mask.dims, float(grids.mask.values.max()))
    )

    print("[3/7] fluid volume ....", end=" ", flush=True)
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    print("%.1f %% of the bbox" % (100.0 * float(fluid.mean())))
    wall_pool = wall_surface_pool(grids.mask, fluid, geometry, band=cfg.wall_band)
    log.info(
        "wall pool: %d lattice nodes within %.3f m of a wall",
        len(wall_pool),
        cfg.wall_band,
    )

    basis_path = run_dir / (
        "potential_basis_v%d_%dx%dx%d.npz" % (POTENTIAL_BASIS_VERSION, *cfg.grid_dims)
    )
    print("[3/7] potential basis .", end=" ", flush=True)
    basis_started = time.time()
    basis_was_cached = basis_path.exists()
    basis, basis_faces = load_or_build_potential_basis(
        geometry, grids, fluid, scales, basis_path
    )
    basis_record = potential_basis_record(basis, grids.mask, basis_faces)
    print(
        "%d windows, %s, max |u| %.2f U_ref, %.1f s"
        % (
            basis.shape[0],
            "cached" if basis_was_cached else "solved",
            float(np.abs(basis).max()),
            time.time() - basis_started,
        )
    )

    for patch in list(geometry.inlets) + list(geometry.doors):
        assert_patch_is_open(
            patch,
            FluidMask(grids.mask, cfg.delta_wall),
            cfg.delta_wall,
            spacing=max(grids.mask.spacing),
        )

    rng = np.random.default_rng(cfg.seed)
    stages = plan_stages(cfg)
    notice = max_iters_notice(cfg)
    if notice is not None:
        log.warning("%s", notice)
    sampled = sample_interior(cfg.points_interior, grids.mask, fluid, geometry, rng)
    print(
        "[4/7] samples ......... %d interior, mix %s"
        % (len(sampled.points), {k: round(v, 2) for k, v in sampled.mix.items()})
    )

    print("[5/7] setup figure ....", end=" ", flush=True)
    paths = write_startup_artifacts(
        cfg, geometry, scales, grids, sampled.points, run_dir, basis_record=basis_record
    )
    print(paths["conditions"])
    show_image(
        paths["conditions"],
        panels=cfg.terminal_panels,
        enabled=cfg.terminal_images,
        cfg_protocol=cfg.terminal_protocol,
    )

    # The domain and the sample, side by side, before a single step is taken: the voxels the residuals
    # will be integrated over, and the points the optimiser will actually see. A domain that stops
    # short of a wall, or a sample whose frame disagrees with the voxel frame, is visible here and
    # invisible in a loss curve.
    print("[5/7] voxels and points", end=" ", flush=True)
    domain_path = run_dir / "domain_and_samples.png"
    on_fluid = plot_domain_and_samples(
        geometry, grids, fluid, sampled, domain_path, step=0
    )
    print(
        "%s (%.1f %% of the sample on a fluid voxel)" % (domain_path, 100.0 * on_fluid)
    )
    show_image(
        domain_path,
        panels=cfg.terminal_panels,
        enabled=cfg.terminal_images,
        cfg_protocol=cfg.terminal_protocol,
    )

    if cfg.dry_run:
        print("[dry run] geometry, mask and figures only; no training")
        return 0

    torch.manual_seed(cfg.seed)
    model = FourierMLP(
        in_features=12,
        out_features=5,
        n_f=cfg.n_f,
        width=cfg.width,
        layers=cfg.layers,
        fourier_scales=cfg.fourier_scales,
        seed=cfg.seed,
    )
    model = model.to(device=device, dtype=dtype)
    mask_module = FluidMask(
        grids.mask,
        cfg.delta_wall,
        closed_windows=geometry.closed_windows,
        potential_basis=basis,
    ).to(device=device, dtype=dtype)
    del basis  # the mask buffer holds the tensor copy; release the 113 MB host array
    if cfg.warm_start:
        model, mask_module = warm_start_from(
            Path(cfg.warm_start), model, mask_module, scales
        )
        log.info(
            "warm start from %s: stage 1 at iteration 0 with a fresh optimiser, scheduler, "
            "balancer and history",
            cfg.warm_start,
        )
    log.info(
        "network: %d parameters (%d layers x %d wide, n_f %d)",
        rans_parameter_count(model),
        cfg.layers,
        cfg.width,
        cfg.n_f,
    )

    history_path = run_dir / "loss_history.csv"
    header = (
        [
            "iteration",
            "stage",
            "window",
            "seconds",
            "lr",
            "total",
            "stage_start",
            "min_w_causal",
            "min_w_momentum_x",
            "min_w_momentum_y",
            "min_w_momentum_z",
            "min_w_energy",
        ]
        + [f"L_{key}" for key in LOSS_KEYS]
        + [f"w_{key}" for key in LOSS_KEYS]
    )
    # a resume appends to the history it was resumed from; opening "w" here wiped every row of the
    # run the checkpoint came from
    if not (cfg.resume and history_path.exists()):
        with history_path.open("w", newline="") as handle:
            csv.writer(handle).writerow(header)

    progress = run_dir / "progress"
    state = {"stop": False, "collapse": False}

    def _request_stop(signum, frame):
        log.warning("SIGINT: finishing the current step and saving")
        state["stop"] = True

    signal.signal(signal.SIGINT, _request_stop)

    progress = run_dir / "progress"
    inference = run_dir / "inference"
    slice_points = plan_slice(geometry, grids.mask, fluid)
    iteration = 0
    stage_index = 0
    last_audit = -1
    # Loop-scoped index/step are not readable after the loop ends, and the post-loop save needs to
    # know which stage was running and how far it got. These two are the answer, updated as the loop
    # advances rather than reconstructed from the loop variables.
    active_stage = stage_index
    completed_step = 0
    thermal_gate_done = False
    started = time.time()
    snapshots: List[Tuple[float, str]] = []

    stage_step = 0
    resumed_optimiser: Dict | None = None
    resumed_weights: Dict | None = None
    if cfg.resume:
        model, mask_module, _, payload = load_checkpoint(
            Path(cfg.resume), device=device
        )
        iteration = int(payload["iteration"])
        stage_index = int(payload["stage_index"])
        stage_step = int(payload.get("stage_step", 0))
        # the two halves of a warm resume: the moments and the mix. Both are restored below, on the
        # objects that are built after this block.
        resumed_optimiser = payload.get("optimiser")
        resumed_weights = payload.get("balancer_weights")
        log.info(
            "resumed from %s at stage %d, iteration %d, step %d of that stage",
            cfg.resume,
            stage_index,
            iteration,
            stage_step,
        )

    # After the resume block, not before it: these two are what the post-loop save writes, so a
    # resume interrupted before its first step must report the stage and step it resumed at.
    active_stage = stage_index
    completed_step = stage_step
    thermal_gate_done = False

    # One Adam for the whole run: at a stage boundary only the rate changes. Rebuilding the
    # optimizer threw away exp_avg and exp_avg_sq, so steps 12 001, 18 001 and 24 001 each started
    # from v_t = 0 and spent their first hundred steps walking back into the basin.
    first_stage = stages[min(stage_index, len(stages) - 1)]
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=first_stage.lr,
        betas=(cfg.beta1, cfg.beta2),
        # one fused kernel per parameter group instead of a Python loop per tensor. Measured in this
        # venv rather than assumed: torch 2.14.0, and both this and clip_grad_norm_ carry `foreach`.
        foreach=True,
    )
    if resumed_optimiser is not None:
        optimiser.load_state_dict(resumed_optimiser)
        log.info("restored the optimizer state from %s", cfg.resume)
    # in scope for the end-of-run save even when a resume skips every stage (`weights` is otherwise
    # only bound inside the loop body)
    weights: TermValues = {}
    # The RAR anchors persist across steps and across the two stages that use them; a fresh draw
    # every step would refine nothing, which is why the sampler alone could never provide this.
    rar_anchors: np.ndarray | None = None

    for index, stage in enumerate(stages):
        if index < stage_index:
            continue
        active_stage = index
        keys: List[LossKey] = list(BALANCED_KEYS)

        def score_points(points: np.ndarray) -> np.ndarray:
            """Mean (|R_cont| + sum_i |R_mom,i| + |R_en|) over mu cases at RAR_SCORE_TIMES_S.

            The two instants are the end of window 1 (15 s, scored WITH the time term: ds/dt~ is
            7.5e-3 there and a scoring pass without it would rank points where the missing term is
            largest) and the steady t = 300 s slice (time term skipped: this equals the old
            scoring pass). Chunked at the training step's own graph size: `interior_residuals`
            holds fifteen backward passes, so a 16 000-point pool in one call is 45-90 GB. Two
            parameter vectors because a pool carrying one mu bakes one inlet into the refinement,
            and the mesh then becomes a one-inlet mesh -- the failure A10 exists to catch.
            """
            # Capped at 1 600 rows whatever the training chunk is: the scorer has no backward pass
            # to free its graph, and with interior_chunks = 1 the training size would put a
            # 10 000-point forward graph on top of the 16 000-candidate pool.
            chunk = max(
                200, min(1_600, stage.points.n_interior // max(1, cfg.interior_chunks))
            )
            scores = np.zeros(len(points), dtype=np.float64)
            rar_cases = (
                # Low speed + cold jet (buoyancy-dominated plume edge)
                np.array(
                    [[0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.05, 0.50]],
                    dtype=np.float64,
                ),
                # High speed + warm jet (shear-dominated jet edge)
                np.array(
                    [[0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.95, 0.50]],
                    dtype=np.float64,
                ),
            )
            for params_row in rar_cases:
                for t_seconds in RAR_SCORE_TIMES_S:
                    s_value = float(global_time_s(np.asarray(t_seconds)))
                    transient = bool(t_seconds < TIME_HORIZON_S)
                    # one weight per (parameter case, scoring instant) so the score stays a mean
                    # residual; the ranking tolerates any scale but the log line should not drift
                    score_weight = 1.0 / (len(rar_cases) * len(RAR_SCORE_TIMES_S))
                    for start in range(0, len(points), chunk):
                        sub = points[start : start + chunk]
                        block = to_features(
                            sub,
                            np.full((len(sub), 1), s_value),
                            np.repeat(params_row, len(sub), axis=0),
                            scales,
                        ).to(device=device, dtype=dtype)
                        residuals = interior_residuals(
                            model,
                            mask_module,
                            block,
                            scales,
                            stage,
                            transient=transient,
                        )
                        # .detach() before .cpu().numpy() is mandatory, not stylistic: `continuity`
                        # is the trace of a Jacobian built with create_graph=True, so it carries
                        # requires_grad and numpy() raises "Can't call numpy() on Tensor that
                        # requires grad" without it.
                        scores[start : start + len(sub)] += score_weight * (
                            residuals["continuity"]
                            .detach()
                            .abs()
                            .reshape(-1)
                            .cpu()
                            .numpy()
                            + residuals["momentum"]
                            .detach()
                            .abs()
                            .sum(dim=1)
                            .cpu()
                            .numpy()
                            + residuals["energy"]
                            .detach()
                            .abs()
                            .reshape(-1)
                            .cpu()
                            .numpy()
                        )
                        # Free this chunk's graph before the next is allocated; on MPS the cache
                        # does not release it on scope exit alone.
                        del residuals, block
            # Do NOT call torch.mps.empty_cache() here: measured on MPS this stall cost ~50 s when
            # the allocator still held the previous 25 GB training step's cached blocks, while the
            # next training step's peak was only 25.4 GB vs 25.1 GB without clearing. The allocator
            # reuses the cached blocks, so clearing is a performance loss with no peak benefit.
            return scores

        for group in optimiser.param_groups:
            group["lr"] = stage.lr
        # cosine to 5 % of the stage's rate. lr_decay = 0.999947 was calibrated for 80 000-step
        # stages: over 8 000 it only reaches 0.65 of the starting rate, so the schedule this run
        # actually uses would have decayed almost not at all, and a different --max-iters would
        # silently mean a different decay.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=max(1, stage.iterations), eta_min=stage.lr * 0.05
        )
        # Annotated on purpose: a bare dict literal is inferred as dict[str, float], which unifies
        # BalancerKey to str and degrades the balancer to LossBalancer[str] for every caller below it.
        floors: Dict[LossKey, float] = {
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
        balancer = LossBalancer(
            keys,
            alpha=cfg.balance_alpha,
            beta=cfg.balance_beta,
            floors=floors,
            temperature=cfg.balance_temperature,
            base_weight=0.25,
            enabled=cfg.balance_enabled,
            generator=torch.Generator().manual_seed(cfg.seed + index),
        )
        weights = balancer.initial_weights()
        if cfg.resume and index == stage_index and isinstance(resumed_weights, dict):
            # The moments come back above; the mix has to come back too, or a resumed stage
            # re-learns it from all-ones at a point where the run had spent thousands of steps on
            # it. The floor is re-applied because a checkpoint written before a floor changed must
            # not resurrect the weaker bound.
            for key in keys:
                if key in resumed_weights:
                    balancer.weights[key] = max(
                        float(resumed_weights[key]), float(floors.get(key, 0.0))
                    )
            weights = balancer.initial_weights()
            log.info("restored balancer weights from %s", cfg.resume)
        log.info(
            "stage %d %s: warm Adam, fresh scheduler/balancer, lr %.1e, %d keys",
            index + 1,
            stage.label,
            stage.lr,
            len(keys),
        )
        stage_started = time.time()
        floor_bound_steps = 0
        floor_warning_given = False
        start_step = stage_step if (cfg.resume and index == stage_index) else 0
        completed_step = start_step
        if start_step:
            # the scheduler starts at last_epoch = -1, i.e. at stage.lr, so a resumed stage would
            # restart its cosine from the top instead of continuing where it stopped
            for _ in range(start_step):
                scheduler.step()
            log.info(
                "stage %d resumes at step %d of %d",
                index + 1,
                start_step,
                stage.iterations,
            )

        for step in range(start_step, stage.iterations):
            if state["stop"]:
                break

            if index >= 2 and cfg.rar_every > 0 and step % cfg.rar_every == 0:
                # No `step > 0` guard: --smoke runs step = 0..9 with rar_every = 10, so excluding 0
                # removes the only multiple in the stage and the verification line never prints.
                n_keep = max(1, int(round(cfg.rar_fraction * stage.points.n_interior)))
                candidates = sample_interior(
                    cfg.rar_pool, grids.mask, fluid, geometry, rng
                ).points
                if rar_anchors is None or len(rar_anchors) != n_keep:
                    rar_anchors = sample_interior(
                        n_keep, grids.mask, fluid, geometry, rng
                    ).points
                # fraction, not 1.0: refine_by_residual replaces that share of the kept set with the
                # pool's worst offenders, so the anchors persist and turn over about twice across
                # the run. 1.0 would redraw the whole set and give rar_fraction two meanings.
                rar_anchors = refine_by_residual(
                    score_points, candidates, rar_anchors, cfg.rar_fraction, rng
                )
                log.info("RAR refresh at %d: %d anchors", iteration, len(rar_anchors))
            batch = make_batch(
                model,
                mask_module,
                geometry,
                grids,
                fluid,
                scales,
                stage,
                rng,
                cfg.batch_mu,
                rar_anchors,
                wall_pool=wall_pool,
            )
            optimiser.zero_grad(set_to_none=True)
            if cfg.interior_chunks > 1:
                # memory-bounded: the interior graph is built one chunk at a time and the gradient is
                # accumulated, so the peak belongs to a chunk rather than to the whole batch
                _, row, next_weights = accumulate_step(
                    model,
                    mask_module,
                    batch,
                    scales,
                    stage,
                    balancer,
                    weights,
                    cfg.interior_chunks,
                )
                loss_value = row["loss"]
            else:
                loss, row = training_step(
                    model, mask_module, batch, scales, stage, balancer, weights
                )
                loss.backward()
                loss_value = float(loss.detach())
                next_weights = _next_weights(row.get("weights_after"), weights)
            if not np.isfinite(loss_value):
                bad = {
                    key: value
                    for key, value in row.items()
                    if isinstance(value, float) and not np.isfinite(value)
                }
                log.error(
                    "non-finite loss at iteration %d (bad=%s); stopping", iteration, bad
                )
                state["stop"] = True
                break
            # NOT foreach=True: torch 2.14.0 raises "can't use the foreach API on mps tensors" for
            # clip_grad_norm_, and it raises on the first step of a run, not at construction --
            # the same failure shape as torch.compile. Measured, not assumed: `Adam(foreach=True)`
            # is fine on MPS, `clip_grad_norm_(foreach=True)` is not.
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimiser.step()
            if balancer.enabled:
                weights = next_weights
            iteration += 1
            completed_step = step + 1

            if iteration >= THERMAL_GATE_ITERATION and not thermal_gate_done:
                thermal_gate_done = True
                health = thermal_response(
                    model, mask_module, scales, grids.mask, fluid, t_seconds=15.0
                )
                log.info("thermal health at %d (t = 15 s): %s", iteration, health)
                if health["theta_std_noniso"] < THERMAL_COLLAPSE_DEVIATION_FLOOR:
                    log.error(
                        "temperature field is collapsed at %d: theta_std_noniso %.5f < %.5f; "
                        "stopping",
                        iteration,
                        health["theta_std_noniso"],
                        THERMAL_COLLAPSE_DEVIATION_FLOOR,
                    )
                    state["collapse"] = True
                    state["stop"] = True
                    break

            # The text line and the figures have separate cadences on purpose: the line is cheap and
            # the only sign of life during a 34-hour run (every 10 steps), while each figure costs a
            # render (500 for the loss plot, 5 000 for the prediction, 10 000 for the inference file).
            if iteration % cfg.log_every == 0:
                done = step - start_step + 1
                rate = (time.time() - stage_started) / max(done, 1)
                # All thirteen terms: the line used to print momentum_x alone and hide
                # momentum_y, momentum_z, sealed and the fluxes, so the numbers that make up
                # the total were invisible while it was being read.
                log.info(
                    "Stage %d %s | %d/%d | total %.3e | momx %.1e momy %.1e momz %.1e | "
                    "cont %.1e en %.1e | win %.1e wint %.1e door %.1e wallt %.1e "
                    "seal %.1e flux %.1e slab %.1e dflux %.1e | "
                    "lr %.2e minw %.2f | %.2f s/step | ETA %s",
                    index + 1,
                    stage.label,
                    step + 1,
                    stage.iterations,
                    row["loss"],
                    row.get("momentum_x", 0.0),
                    row.get("momentum_y", 0.0),
                    row.get("momentum_z", 0.0),
                    row.get("continuity", 0.0),
                    row.get("energy", 0.0),
                    row.get("windows", 0.0),
                    row.get("windows_t", 0.0),
                    row.get("doors", 0.0),
                    row.get("walls_t", 0.0),
                    row.get("sealed", 0.0),
                    row.get("flux", 0.0),
                    row.get("slab_flux", 0.0),
                    row.get("door_flux", 0.0),
                    scheduler.get_last_lr()[0],
                    row.get("min_w_causal", 1.0),
                    rate,
                    time.strftime(
                        "%Hh%M", time.gmtime(rate * (stage.iterations - step - 1))
                    ),
                )
                term_weights = row.get("causal_term_weights", {})
                if term_weights:
                    binding = min(term_weights, key=lambda key: term_weights[key])
                    log.info(
                        "causal last-bin weights at %d: %s | binding %s",
                        iteration,
                        " ".join(
                            f"{key} {value:.3f}" for key, value in term_weights.items()
                        ),
                        binding,
                    )

            if iteration % cfg.plot_every == 0 or step == 0:
                with history_path.open("a", newline="") as handle:
                    csv.writer(handle).writerow(
                        [
                            iteration,
                            index + 1,
                            stage.window,
                            round(time.time() - started, 1),
                            f"{scheduler.get_last_lr()[0]:.3e}",
                            f"{row['loss']:.6e}",
                            int(step == 0),
                            f"{row.get('min_w_causal', 1.0):.4f}",
                            f"{row.get('causal_term_weights', {}).get('momentum_x', 1.0):.4f}",
                            f"{row.get('causal_term_weights', {}).get('momentum_y', 1.0):.4f}",
                            f"{row.get('causal_term_weights', {}).get('momentum_z', 1.0):.4f}",
                            f"{row.get('causal_term_weights', {}).get('energy', 1.0):.4f}",
                        ]
                        + [f"{row.get(key, 0.0):.6e}" for key in LOSS_KEYS]
                        + [f"{weights.get(key, 0.0):.4f}" for key in LOSS_KEYS]
                    )
                plot_losses(history_path, run_dir / "loss.png")

            if stage.causal_epsilon > 0.0:
                if float(row.get("min_w_causal", 1.0)) <= CAUSAL_WEIGHT_FLOOR + 1e-4:
                    floor_bound_steps += 1
                else:
                    floor_bound_steps = 0
                if (
                    floor_bound_steps == CAUSAL_FLOOR_WARNING_STEPS
                    and not floor_warning_given
                ):
                    floor_warning_given = True
                    now = row.get("causal_term_weights", {})
                    binding = min(now, key=lambda key: now[key]) if now else "unknown"
                    log.warning(
                        "causal weights have sat on the %.2f floor for %d consecutive steps "
                        "at %d (binding %s): only the earliest time bin is training",
                        CAUSAL_WEIGHT_FLOOR,
                        CAUSAL_FLOOR_WARNING_STEPS,
                        iteration,
                        binding,
                    )

            if iteration % cfg.progress_every == 0:
                # named progress_snapshots, NOT snapshots: main's snapshots list holds the .vtu
                # entries for write_pvd and a rebound 3-tuple list crashes it
                progress_snapshots: List[Tuple[float, np.ndarray, np.ndarray]] = []
                model.eval()
                for moment_s in PROGRESS_TIMES_S:
                    s_value = float(global_time_s(np.asarray(moment_s)))
                    sliced = to_features(
                        slice_points,
                        np.full((len(slice_points), 1), s_value),
                        np.repeat(SNAPSHOT_PARAMS, len(slice_points), axis=0),
                        scales,
                    ).to(device=device, dtype=dtype)
                    with torch.no_grad():
                        field = evaluate(
                            model,
                            mask_module,
                            sliced,
                            scales,
                            transient=False,
                            need_jacobian=False,
                            need_laplacian=False,
                        )
                    predicted = field.uvw.detach().cpu().numpy() * scales.u_ref
                    temperature_c = (
                        float(scales.t_min)
                        + float(scales.t_span)
                        * field.theta.detach().cpu().numpy().ravel()
                    )
                    progress_snapshots.append((moment_s, predicted, temperature_c))
                model.train()
                progress_path = progress / ("iter_%06d.png" % iteration)
                plot_progress_at_times(
                    progress_path,
                    geometry,
                    scales,
                    grids.mask,
                    slice_points,
                    progress_snapshots,
                    step=iteration,
                    note="total %.2e" % row["loss"],
                    theta_in_c=float(
                        scales.t_min + scales.t_span * SNAPSHOT_PARAMS[0, 6]
                    ),
                    theta_room_c=float(
                        scales.t_min + scales.t_span * SNAPSHOT_PARAMS[0, 7]
                    ),
                )
                show_image(
                    progress_path,
                    panels=cfg.terminal_panels,
                    enabled=cfg.terminal_images,
                    cfg_protocol=cfg.terminal_protocol,
                )

            if iteration % cfg.inference_every == 0:
                # the physical time this stage stands at: a window-1 snapshot at 15 s, not 300 s
                moment = STAGE_SNAPSHOT_S[min(stage.window, len(STAGE_SNAPSHOT_S)) - 1]
                target = export_snapshot(
                    model,
                    mask_module,
                    scales,
                    grids.mask,
                    fluid,
                    cfg.inference_dims,
                    SNAPSHOT_PARAMS,
                    moment,
                    inference
                    / ("iter_%06d_t%03.0f_mu0.30_Tin16_Tr22.vtu" % (iteration, moment)),
                )
                snapshots.append((float(iteration), str(target.relative_to(run_dir))))
                write_pvd(inference / "flow.pvd", snapshots)

            if cfg.snapshot_every > 0 and iteration % cfg.snapshot_every == 0:
                save_checkpoint(
                    run_dir / "model_latest.pth",
                    model,
                    mask_module,
                    cfg,
                    scales,
                    index,
                    iteration,
                    [row],
                    stage_step=step + 1,
                    optimiser=optimiser,
                    balancer_weights=weights,
                )

            if audit_due(iteration, cfg.audit_every, last_audit):
                numbers = audit_field(
                    model, mask_module, scales, geometry, grids.mask, fluid, cfg
                )
                log.info(
                    "audit at %d (stage %d): %s",
                    iteration,
                    index + 1,
                    summarise_audit(numbers),
                )
                _write_audit(numbers, run_dir / "audit.json", cfg.tag, iteration)
                last_audit = iteration

            scheduler.step()

        if state["stop"]:
            break
        finish_stage(
            run_dir,
            model,
            mask_module,
            cfg,
            scales,
            index,
            iteration,
            optimiser=optimiser,
            weights=weights,
        )

    # one audit at the end whatever the cadence, so a run shorter than audit_every -- or one stopped
    # early -- still describes its final field; skipped only when this very iteration was just audited
    if last_audit != iteration:
        numbers = audit_field(
            model, mask_module, scales, geometry, grids.mask, fluid, cfg
        )
        log.info("final audit at %d: %s", iteration, summarise_audit(numbers))
        _write_audit(numbers, run_dir / "audit.json", cfg.tag, iteration)

    for path in checkpoint_paths(run_dir, bool(state["stop"])):
        if state["stop"]:
            save_checkpoint(
                path,
                model,
                mask_module,
                cfg,
                scales,
                active_stage,
                iteration,
                [],
                stage_step=completed_step,
                optimiser=optimiser,
                balancer_weights=weights,
            )
        else:
            # stage_index = len(stages), not 3: finish_stage already writes model_stage4.pth with
            # stage_index 4, and a resume skips by `if index < stage_index`, so 3 would silently
            # re-run the steady stage from step 0.
            save_checkpoint(
                path,
                model,
                mask_module,
                cfg,
                scales,
                len(stages),
                iteration,
                [],
                optimiser=optimiser,
                balancer_weights=weights,
            )
    elapsed = time.time() - started
    print("[7/7] done ........... %d steps, %.1f s, %s" % (iteration, elapsed, run_dir))
    return 1 if state["collapse"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
