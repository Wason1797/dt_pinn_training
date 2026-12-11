"""One room, one model: a 3D RANS Navier-Stokes PINN conditioned on six window speeds.

Run:
    .venv/bin/python training/rans_train.py --tag baseline
    .venv/bin/python training/rans_train.py --smoke           # 20 steps per stage, tiny batch
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pyvista as pv
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F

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
    progress_every: int = 5_000     # conditions + prediction plot, so the field can be watched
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
            inference_every=20, progress_every=20, plot_every=5, snapshot_every=20, rar_every=10,
            rar_pool=400,
            stage1_w1=20, stage1_w2=20, stage2_w3=20, stage3=20,
        )
    return replace(cfg, run_date=cfg.run_date or time.strftime("%Y-%m-%d"))


# ---------------------------------------------------------------------------
# Geometry (spec 2.1-2.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Patch:
    """One opening: where it is, which way it faces, how big its **aperture** is, and its plane."""

    name: str                        # "window_1", "door_2"
    kind: str                        # "inlet" | "closed_wall" | "outlet"
    body: pv.PolyData                # the STL body it came from
    axis: int                        # axis the opening is normal to (1 = y here)
    side: float                      # +1 on the high-coordinate face of `axis`, -1 on the low one
    low: Tuple[float, float, float]  # the opening body's rectangle, in metres
    high: Tuple[float, float, float]
    plane: float                     # the coordinate along `axis` where the fluid meets the opening
    inset: float                     # in-plane margin shared by the cut, the sampling and the taper
    area: float                      # m^2, the APERTURE (body rectangle minus 2*inset on each axis)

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
    room: pv.PolyData             # RoomVolume.stl, the fluid envelope (INTACT: the domain)
    mask_surface: pv.PolyData     # the envelope with the eight openings clipped out (the mask)
    walls: pv.PolyData            # RoomVolume_Walls.stl, all 10 bodies
    closed_windows: Tuple[Patch, Patch]
    inlets: Tuple[Patch, ...]     # exactly 6
    doors: Tuple[Patch, ...]      # exactly 2
    bounds: Tuple[float, ...]     # (x0,x1,y0,y1,z0,z1)


def split_windows(windows_stl: pv.PolyData) -> List[pv.PolyData]:
    """The 8 window bodies, sorted west -> east by centroid x."""
    return sorted(list(windows_stl.split_bodies()), key=lambda body: float(body.center[0]))


def patch_from_body(body: pv.PolyData, name: str, kind: str,
                    room_bounds: Sequence[float], inset: float = 0.02) -> Patch:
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
    return Patch(name=name, kind=kind, body=body, axis=axis, side=side,
                 low=tuple(low), high=tuple(high), plane=plane, inset=float(inset),
                 area=float(aperture))


def partition_openings(windows_stl: pv.PolyData, doors_stl: pv.PolyData, room: pv.PolyData,
                       drop_from_ends: int = 1) -> Tuple[Tuple[Patch, Patch],
                                                         Tuple[Patch, ...],
                                                         Tuple[Patch, ...]]:
    """8 windows -> 2 closed end windows + 6 active inlets; 2 doors. All normals computed.

    The two outermost window bodies are kept as solid panels by name (``window_0``, ``window_7``),
    not by position, so the patch names survive a re-export that reorders the STL bodies.
    """
    bodies = split_windows(windows_stl)
    if len(bodies) - 2 * drop_from_ends < 1:
        raise ValueError(f"cannot drop {drop_from_ends} bodies from each end of {len(bodies)} windows")
    bounds = room.bounds
    closed = tuple(patch_from_body(bodies[i], f"window_{i}", "closed_wall", bounds)
                   for i in list(range(drop_from_ends)) + list(range(len(bodies) - drop_from_ends,
                                                                     len(bodies))))
    inlets = tuple(patch_from_body(bodies[i], f"window_{i}", "inlet", bounds)
                   for i in range(drop_from_ends, len(bodies) - drop_from_ends))
    door_bodies = sorted(list(doors_stl.split_bodies()), key=lambda body: float(body.center[0]))
    doors = tuple(patch_from_body(body, f"door_{j}", "outlet", bounds)
                  for j, body in enumerate(door_bodies))
    return closed, inlets, doors


def cut_openings(room: pv.PolyData, openings: Sequence[Patch],
                 margin: float = 0.05) -> pv.PolyData:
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
            f"{len(inlets)} / {len(door_patches)} / {len(closed)}")

    mask_surface = cut_openings(room, list(inlets) + list(door_patches))
    geometry = Geometry(room=room, mask_surface=mask_surface, walls=walls,
                        closed_windows=closed, inlets=inlets, doors=door_patches,
                        bounds=tuple(float(value) for value in room.bounds))

    def area(mesh: pv.PolyData) -> float:
        return float(np.asarray(mesh.compute_cell_sizes(area=True)["Area"]).sum())

    log.info("geometry: room %d cells / %.2f m2, mask %d cells / %.2f m2",
             room.n_cells, area(room), mask_surface.n_cells, area(mask_surface))
    for patch in closed + inlets + door_patches:
        log.info("  %-9s %-11s plane %7.3f  area %6.4f m2  centre (%.3f, %.3f, %.3f)",
                 patch.name, patch.kind, patch.plane, patch.area, *patch.centre)
    return geometry


# ---------------------------------------------------------------------------
# Distance grid (Phase 3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DistanceGrid:
    """|d_wall| at the nodes of a uniform grid, metres, plus the geometry to place it."""

    values: np.ndarray            # (nx, ny, nz) float32, >= 0
    origin: Tuple[float, float, float]
    spacing: Tuple[float, float, float]

    @property
    def dims(self) -> Tuple[int, int, int]:
        return (int(self.values.shape[0]), int(self.values.shape[1]), int(self.values.shape[2]))


@dataclass(frozen=True)
class Grids:
    """The two fields a run needs, and they must not be confused with each other."""

    domain: DistanceGrid          # envelope INTACT   -> which voxels are fluid (T-15)
    mask: DistanceGrid            # envelope CUT      -> what the wall mask sees (T-16)


def build_distance_grid(surface: pv.PolyData, dims: Tuple[int, int, int] = (192, 128, 64),
                        pad: float = 0.05, smooth_voxels: float = 1.0,
                        lattice: Tuple[Sequence[float], Sequence[float]] | None = None) -> DistanceGrid:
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
    raw = np.asarray(probe.compute_implicit_distance(surface)["implicit_distance"],
                     dtype=np.float64)
    # VTK hands back ImageData point data with x varying fastest, so a flat array of length
    # nx*ny*nz is (nz, ny, nx) in C order. reshape(dims) scrambles the room on all three axes.
    raw = np.abs(raw).reshape((dims[2], dims[1], dims[0])).transpose(2, 1, 0)   # (nx, ny, nz)
    on_surface = raw < 0.5 * float(np.min(spacing))
    if smooth_voxels > 0.0:
        smoothed = ndimage.gaussian_filter(raw, sigma=float(smooth_voxels), mode="nearest")
    else:
        smoothed = raw
    smoothed[on_surface] = 0.0
    return DistanceGrid(values=np.asarray(smoothed, dtype=np.float32),
                        origin=tuple(float(v) for v in lo),
                        spacing=tuple(float(v) for v in spacing))


def build_grids(geometry: Geometry, dims: Tuple[int, int, int] = (192, 128, 64), pad: float = 0.05,
                smooth_voxels: float = 1.0) -> Grids:
    """Both grids on the same lattice, so a voxel index means the same place in either one."""
    domain = build_distance_grid(geometry.room, dims, pad, smooth_voxels)
    mask = build_distance_grid(geometry.mask_surface, dims, pad, smooth_voxels,
                               lattice=(domain.origin, domain.spacing))
    return Grids(domain=domain, mask=mask)


def save_grids(grids: Grids, path: Path) -> None:
    """Cache both fields, so a resume does not rebuild them (~12 MB at 192x128x64)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, domain_values=grids.domain.values, mask_values=grids.mask.values,
                        domain_origin=np.asarray(grids.domain.origin),
                        domain_spacing=np.asarray(grids.domain.spacing))


def load_grids(path: Path) -> Grids:
    with np.load(Path(path)) as data:
        origin = tuple(float(v) for v in data["domain_origin"])
        spacing = tuple(float(v) for v in data["domain_spacing"])
        domain = DistanceGrid(values=data["domain_values"], origin=origin, spacing=spacing)
        mask = DistanceGrid(values=data["mask_values"], origin=origin, spacing=spacing)
    return Grids(domain=domain, mask=mask)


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


def fluid_voxels(grid: DistanceGrid,
                 seeds: Sequence[Sequence[float] | np.ndarray]) -> np.ndarray:
    """Boolean (nx, ny, nz): the free region a seed can reach without crossing the surface.

    Nodes closer than half a voxel to the wall are impassable, so a fill started inside the room
    cannot enter a column (it would have to cross the column's own wall, where the distance is zero).
    Seeded from the room centre AND from every opening's centre, so a second enclosed space that an
    opening touches is included too.

    This replaces any inside/outside test: the export's winding is inconsistent, so an
    orientation-based test answers *outside* for a mid-room point (§2.3).

    **The impassable set is eroded by one voxel before labelling, and that is not cosmetic.** Where a
    triangle sheet falls between two nodes, both nodes sample a distance of just over half a spacing
    and the sheet is not sampled at all — a one-node-thick channel through the envelope. Measured on
    this export, without the erosion the fill escapes and returns the whole box:

        dims          components  passable  room   touches the bbox boundary
        96, 64, 32    1           0.881     0.881  yes  <- leaked
        192, 128, 64  1           0.958     0.958  yes  <- leaked
        eroded, 96, 64, 32    1   0.881     0.634  no
        eroded, 192, 128, 64  4   0.958     0.811  no

    The eroded component is then **kept as it is, not dilated back**. Dilating by one voxel re-crosses
    the very gap the erosion closed: measured, it merges the room with the 1–2 node air layer inside
    the envelope, and the "domain" jumps from 0.634 to 0.826 of the box. The 1-voxel rind the erosion
    costs is a layer the wall mask covers anyway, so the domain is the eroded room and nothing else.
    A domain that still touches the bounding box means the fill escaped, and that raises instead of
    being trained on.
    """
    structure = np.ones((3, 3, 3), dtype=np.int32)
    passable = grid.values > 0.5 * float(np.min(grid.spacing))
    sealed = ndimage.binary_erosion(passable, structure=structure)
    labels, count = ndimage.label(sealed, structure=structure)
    wanted: set[int] = set()
    dims = np.array(grid.dims)
    for seed in seeds:
        index = np.round((np.asarray(seed, dtype=np.float64) - np.array(grid.origin))
                         / np.array(grid.spacing)).astype(int)
        index = np.clip(index, 0, dims - 1)
        label = int(labels[tuple(int(v) for v in index)])
        if label == 0:
            raise RuntimeError(
                f"seed {tuple(float(v) for v in seed)} is not inside any free region")
        wanted.add(label)

    room = np.isin(labels, sorted(wanted))
    if count and not room.any():
        raise RuntimeError("flood fill produced an empty domain")
    touches = (room[0].any() or room[-1].any()
               or room[:, 0].any() or room[:, -1].any()
               or room[:, :, 0].any() or room[:, :, -1].any())
    if touches:
        raise RuntimeError(
            "the flood fill reached the bounding box: the envelope leaked. The fill cannot be "
            "trusted as the fluid domain -- build a finer grid or raise the impassable threshold.")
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

    def __init__(self, grid: DistanceGrid, delta_wall: float) -> None:
        super().__init__()
        volume = torch.as_tensor(grid.values, dtype=torch.float32).permute(2, 1, 0)  # (nz, ny, nx)
        self.register_buffer("values", volume[None, None])       # (1, 1, nz, ny, nx): W=nx, H=ny
        self.register_buffer("origin", torch.tensor(grid.origin, dtype=torch.float32))
        self.register_buffer("spacing", torch.tensor(grid.spacing, dtype=torch.float32))
        self.register_buffer("dims", torch.tensor(grid.dims, dtype=torch.float32))   # (nx, ny, nz)
        self.delta_wall = float(delta_wall)

    def wall_distance(self, coords: torch.Tensor) -> torch.Tensor:
        """(N, 3) metres in (x, y, z) -> (N, 1) metres. Same axis order as ``dims``/``spacing``."""
        unit = (coords - self.origin.to(coords.dtype)) / (
            (self.dims.to(coords.dtype) - 1.0) * self.spacing.to(coords.dtype))
        sample = (2.0 * unit - 1.0).reshape(1, 1, 1, -1, 3)
        values = F.grid_sample(self.values.to(coords.dtype), sample, mode="bilinear",
                               align_corners=True, padding_mode="border")
        return values.reshape(-1, 1).clamp_min(0.0)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.wall_distance(coords) / self.delta_wall)


# ---------------------------------------------------------------------------
# Reference scales, manifest and the startup plot (T-13)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scales:
    """Non-dimensionalisation, all in metres and m/s."""

    centre: np.ndarray                # x_c, the bbox centre
    l_ref: float                      # 7.7355 m, half the long dimension
    u_ref: float                      # 12.510 m/s
    re_0: float                       # 6.4085e6
    u_max: float
    window_edges: Tuple[float, ...]   # (0.0, 15.0, 75.0, 300.0) s
    d_tau: Tuple[float, ...]          # (24.26, 97.03, 363.87) -- one per window

    def tau(self, window: int, t_seconds: float) -> float:
        """Physical time -> this window's local tau in [0, 1]; ``window`` is 0-based."""
        low = self.window_edges[window]
        high = self.window_edges[window + 1]
        return float((t_seconds - low) / (high - low))

    def dt_tau(self, window: int) -> float:
        """The dimensionless length of this window; the transient term divides by it."""
        return float(self.d_tau[window])


def reference_scales(geometry: Geometry, u_max: float, nu: float,
                     window_edges: Sequence[float]) -> Scales:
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
    d_tau = tuple((edges[i + 1] - edges[i]) * u_ref / l_ref for i in range(len(edges) - 1))
    centre = np.array([0.5 * (bounds[0] + bounds[1]),
                       0.5 * (bounds[2] + bounds[3]),
                       0.5 * (bounds[4] + bounds[5])], dtype=np.float64)
    return Scales(centre=centre, l_ref=l_ref, u_ref=u_ref, re_0=re_0, u_max=float(u_max),
                  window_edges=edges, d_tau=d_tau)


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


def write_manifest(geometry: Geometry, scales: Scales, path: Path) -> None:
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
        },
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


def plan_slice(geometry: Geometry, grid: DistanceGrid, fluid: np.ndarray,
               z: float | None = None, step: float = 0.1) -> np.ndarray:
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
    points = np.stack([x_mesh.ravel(), y_mesh.ravel(),
                       np.full(x_mesh.size, height)], axis=1)
    origin = np.array(grid.origin)
    spacing = np.array(grid.spacing)
    index = np.round((points - origin) / spacing).astype(int)
    index = np.clip(index, 0, np.array(grid.dims) - 1)
    return points[fluid[tuple(index.T)]]


def _arrow(panel, kind: str, start: Sequence[float], direction: Sequence[float],
           colour: str, length: float) -> None:
    """One flow arrow, drawn from ``start`` along ``direction``, inside the axes of that panel."""
    if kind == "cloud":
        panel.quiver(*start, *(length * np.asarray(direction)), color=colour, linewidth=1.2,
                     arrow_length_ratio=0.5)
        return
    target = np.asarray(start, dtype=float) + length * np.asarray(direction, dtype=float)
    panel.annotate("", xy=_axes(target, kind, "point"), xytext=_axes(start, kind, "point"),
                   arrowprops={"arrowstyle": "-|>", "color": colour, "lw": 1.6,
                               "mutation_scale": 11})


def write_startup_artifacts(cfg: RunConfig, geometry: Geometry, scales: Scales, grids: Grids,
                            interior: np.ndarray, run_dir: Path) -> dict:
    """Everything a run should have on disk *before* its first step.

    ``run_config.json`` (the whole configuration, so the run is reproducible from the directory),
    ``geometry_manifest.json`` (every patch, its plane, area and normals -- the run's receipt) and
    ``conditions_initial.png`` (the room, the sampling points and every condition, with the flow
    direction drawn on it). Returns the paths, so the caller can log them.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "run_config.json"
    config_path.write_text(json.dumps(
        {key: (str(value) if isinstance(value, Path) else value) for key, value in asdict(cfg).items()},
        indent=2) + "\n")
    manifest_path = run_dir / "geometry_manifest.json"
    write_manifest(geometry, scales, manifest_path)
    plot_path = run_dir / "conditions_initial.png"
    plot_training_setup(geometry, scales, interior, grids.mask, plot_path, step=0,
                        note="initial conditions, no training yet")
    log.info("startup artefacts in %s", run_dir)
    return {"run_config": config_path, "geometry_manifest": manifest_path, "conditions": plot_path}


def plot_training_setup(geometry: Geometry, scales: Scales, interior: np.ndarray,
                        grid: DistanceGrid, path: Path, *,
                        coords: np.ndarray | None = None, uvw: np.ndarray | None = None,
                        step: int | None = None, note: str = "") -> None:
    """What the run is about to learn, and -- once it has learned something -- what it predicts.

    Always drawn: panel 1 the plan view at breathing height over the ``d_wall = 0.05 m`` contour of
    the mask surface, panel 2 the long elevation, panel 3 the 3-D cloud. Every opening carries a flow
    arrow drawn *from its centre along the direction the air moves*: green into the room at each inlet
    along ``inward_normal``, blue out of the room at each door along ``outward_normal``. The room's
    flow is windows -> doors, i.e. ``-y`` here, and it is stated in the title and drawn once as a
    long arrow down the middle, so a patch whose normal is backwards cannot hide.

    With ``coords`` and ``uvw`` (metres and m/s, any point set) the same three panels show the
    prediction instead of the sampling points: speed on the plan slice with a velocity quiver, speed
    against ``y`` (how much flow reaches the doors), and the cloud coloured by speed. One colour
    scale for all three panels and every iteration -- ``0 .. 1.2 * u_max`` -- so two plots from two
    iterations can be put side by side.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = geometry.bounds
    y_window = float(np.mean([patch.plane for patch in geometry.inlets]))
    y_door = float(np.mean([patch.plane for patch in geometry.doors]))
    flow = -1.0 if y_door < y_window else 1.0          # the room's flow runs windows -> doors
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

    predicted = coords is not None and uvw is not None
    speed_max = 1.2 * float(scales.u_max)
    if predicted:
        speed = np.linalg.norm(uvw, axis=1)
        plan.scatter(coords[:, 0], coords[:, 1], c=speed, cmap="viridis", s=9,
                     vmin=0.0, vmax=speed_max)
        # ~150 arrows, each `speed / (0.8 u_max)` metres long, so a 5 m/s jet is 1.25 m of arrow:
        # dense enough to read the direction, sparse enough that the arrows are arrows
        thin = max(1, len(coords) // 150)
        plan.quiver(coords[::thin, 0], coords[::thin, 1], uvw[::thin, 0], uvw[::thin, 1],
                    angles="xy", scale_units="xy", scale=0.8 * max(float(scales.u_max), 1e-6),
                    width=0.0018, color="0.1", alpha=0.9, zorder=4)
        plan.set_title("plan view z = %.2f m -- speed [m/s] and u, v" % z_mid)
    else:
        band = np.abs(interior[:, 2] - z_mid) < 0.15
        plan.scatter(interior[band, 0], interior[band, 1], s=1, c="0.6", label="interior points")
        plan.set_title("plan view (z = %.2f m)" % z_mid)
    plan.set_xlabel("x [m]")
    plan.set_ylabel("y [m]")

    # the mask surface's wall contour at this height: every solid face, every closed panel, every
    # open inlet gap. If a wall was cut in the wrong place it is visible here, before training.
    plan.contour(xs, ys, grid.values[:, :, k].T, levels=[0.05], colors="black", linewidths=0.8)

    # room-scale flow arrow: from the window wall towards the door wall, right down the middle
    x_mid = 0.5 * (b[0] + b[1])
    plan.annotate("", xy=(x_mid, y_door + 0.6 * flow + 0.9 * flow),
                  xytext=(x_mid, y_window - 0.6 * flow),
                  arrowprops={"arrowstyle": "-|>", "color": "0.25", "lw": 2.6,
                              "mutation_scale": 22})
    plan.text(x_mid + 0.25, 0.5 * (y_window + y_door), "airflow: windows -> doors",
              rotation=90 if abs(y_window - y_door) > 0.5 * (b[3] - b[2]) else 0,
              ha="left", va="center", fontsize=9, color="0.25")

    for patch, colour, direction in (
            [(patch, window_colour, patch.inward_normal) for patch in geometry.inlets]
            + [(patch, door_colour, patch.outward_normal) for patch in geometry.doors]):
        length = 1.1
        _arrow(plan, "plan", patch.centre, direction, colour, length)
        _arrow(elevation, "elevation", patch.centre, direction, colour, length)
        _arrow(cloud, "cloud", patch.centre, direction, colour, 0.8)

    # The elevation is a PROJECTION, not a slab: a 0.3 m slice out of a 15.5 m long room holds a
    # couple of hundred of the 19 200 points, and the panel looks broken while the run is fine.
    if predicted:
        bins = np.linspace(b[2], b[3], 48)
        centre = 0.5 * (bins[1:] + bins[:-1])
        which = np.clip(np.digitize(coords[:, 1], bins) - 1, 0, len(centre) - 1)
        mean = np.full(len(centre), np.nan)
        for index in range(len(centre)):
            picked = which == index
            if picked.any():
                mean[index] = float(speed[picked].mean())
        elevation.plot(centre, mean, color="tab:purple", lw=1.4,
                       label="mean speed across y")
        elevation.fill_between(centre, 0.0, mean, color="tab:purple", alpha=0.2)
        elevation.set_ylim(0.0, speed_max)
        elevation.set_ylabel("mean speed [m/s]")
        elevation.set_title("elevation -- speed against y, the window wall is on the right")
    else:
        elevation.scatter(interior[:, 1], interior[:, 2], s=1, c="0.6", alpha=0.35)
        elevation.set_ylabel("z [m]")
        elevation.set_title("elevation (all %d points projected, y-z)" % len(interior))
    elevation.set_xlabel("y [m]")
    elevation.axvline(y_window, color=window_colour, lw=0.9, ls="--")
    elevation.axvline(y_door, color=door_colour, lw=0.9, ls="--")

    if predicted:
        thin = max(1, len(coords) // 3000)
        cloud.scatter(coords[::thin, 0], coords[::thin, 1], coords[::thin, 2], s=2,
                      c=speed[::thin], cmap="viridis", vmin=0.0, vmax=speed_max)
        cloud.set_title("3-D cloud, coloured by speed")
    else:
        cloud.scatter(interior[::20, 0], interior[::20, 1], interior[::20, 2], s=1, c="0.6")
        cloud.set_title("3-D cloud")
    cloud.set_xlabel("x [m]")
    cloud.set_ylabel("y [m]")
    cloud.set_zlabel("z [m]")

    for panel, kind in ((plan, "plan"), (elevation, "elevation"), (cloud, "cloud")):
        for index, patch in enumerate(geometry.inlets):
            panel.scatter(*_axes(patch.centre, kind, "point"), s=42, c=window_colour, zorder=5)
            panel.text(*_axes(patch.centre, kind, "text"), "inlet %d" % (index + 1),
                       color=window_colour, fontsize=7)
        for patch in geometry.closed_windows:
            panel.scatter(*_axes(patch.centre, kind, "point"), s=42, c="tab:red", marker="s",
                          zorder=5)
        for index, patch in enumerate(geometry.doors):
            panel.scatter(*_axes(patch.centre, kind, "point"), s=42, c=door_colour, zorder=5)
            panel.text(*_axes(patch.centre, kind, "text"), "door %d" % (index + 1),
                       color=door_colour, fontsize=7)
        panel.scatter([], [], c=window_colour, label="inlet (air into the room)")
        panel.scatter([], [], c="tab:red", marker="s", label="closed end panel")
        panel.scatter([], [], c=door_colour, label="door (air out of the room)")
        panel.legend(loc="lower right", fontsize=7)

    # room for the door arrows, which leave the room by design
    plan.set_ylim(b[2] - 2.0, b[3] + 0.9)
    elevation.set_xlim(b[2] - 2.0, b[3] + 0.9)

    head = ("RANS-NS PINN: %d interior / %d inlet / %d closed / %d door patches, "
            "L_ref = %.2f m, U_ref = %.2f m/s, Re_0 = %.2e, t = 0..%.0f s"
            % (len(interior), len(geometry.inlets), len(geometry.closed_windows),
               len(geometry.doors), scales.l_ref, scales.u_ref, scales.re_0,
               scales.window_edges[-1]))
    flow_line = ("flow: windows (y = %.2f) -> doors (y = %.2f), i.e. %s y"
                 % (y_window, y_door, "-" if flow < 0 else "+"))
    if step is not None:
        head = "step %d -- %s" % (step, head)
    if note:
        flow_line = "%s   |   %s" % (flow_line, note)
    fig.suptitle(head + "\n" + flow_line, fontsize=11)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
