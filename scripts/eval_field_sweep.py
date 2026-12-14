"""Sweep a trained RANS checkpoint over inlet speed and over how many windows are open.

The loss curve cannot tell a physical field from a lucky one, so this evaluates the
checkpoint itself: for every case it draws the trainer's own three-panel field figure,
writes the volume snapshot the figure is drawn from, and prints the statements that
decide whether the field is physical.

  speed    all six inlets at ``mu = v / u_max`` for v = 1..5 m/s. That is the model's own
           input scale; the frame taper makes the *mean* aperture speed 0.857 v, and both
           are printed.
  closing  1..6 of the six inlets shut (``mu = 0``), the rest at ``mu = 1``. The air must
           go where the openings are, a shut window must carry no flux, and shutting all
           six must leave the room exactly still (the A3 anchor).

Per case it reports, in physical units:

  * ``Q_imp``, the inflow the boundary condition imposes, from the patch areas and the
    frame taper;
  * ``Q_win``, the flux measured through the inlet apertures, and ``Q_door`` through the
    doors, so ``Q_win / Q_imp`` is inlet fidelity (the audit's A7) and
    ``Q_door / Q_win`` is the mass balance (A1) without the audit's fixed ``mu = 0.5``;
  * the leak through a shut window, per patch;
  * speed statistics on the volume, and the no-slip band against the interior, which is
    the wall boundary condition in physical units;
  * the divergence ratio twice: by the audit's definition
    (``mean|div u~| / mean|u~|``, from the network's own Jacobian) and by central
    differences on the same lattice. The two differ by a factor that is still
    unexplained, so both are printed for every case.

The figure is ``plot_training_setup``: the run's own plotting path, one fixed colour scale
for every panel and every case. Panel 1 projects the whole volume onto the plan -- the
trainer's fixed title still reads "z = 1.56 m" because its progress figures draw a plane
there, so the suptitle states which point set is being shown. The ``.vtu`` beside each
``.png`` is the volume itself, for ParaView.

    python scripts/eval_field_sweep.py outputs/2026-12-13/rans_ns2/model_stage3.pth
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pyvista
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from training.rans_train import (  # noqa: E402
    GRID_CACHE_VERSION,
    DistanceGrid,
    FluidMask,
    Geometry,
    RunConfig,
    Scales,
    build_grids,
    dtype_for,
    evaluate,
    export_snapshot,
    fluid_seeds,
    fluid_voxels,
    frame_weight,
    load_checkpoint,
    load_geometry,
    load_grids,
    plan_slice,
    plot_training_setup,
    reference_scales,
    resolve_device,
    sample_patch,
    save_grids,
    to_features,
)

WALL_BAND = 0.40  # m: inside this the soft wall mask dominates, |div| lives here
INTERIOR_BAND = 0.80  # m: beyond this the field should be the room's own
NOMINAL_MAX = 5.0  # m/s, RunConfig.u_max: the largest speed one window may carry


@dataclass(frozen=True)
class Case:
    """One boundary-condition set: the six inlet openings, and which are shut on purpose."""

    label: str
    mu: np.ndarray
    note: str
    shut: Tuple[int, ...]

    @property
    def open_count(self) -> int:
        return int(np.count_nonzero(self.mu > 0.0))


@dataclass(frozen=True)
class Setup:
    """Everything one evaluation needs, built once."""

    model: torch.nn.Module
    mask_module: FluidMask
    cfg: RunConfig
    scales: Scales
    geometry: Geometry
    domain: DistanceGrid
    mask: DistanceGrid
    fluid: np.ndarray
    device: str
    dtype: torch.dtype
    iteration: int
    out: Path
    points: str


@dataclass
class Row:
    """One case's numbers. Typed, because a dict of ``object`` cannot be formatted."""

    case: str
    mu: str
    open: int
    Q_imp: float
    Q_win: float
    Q_door: float
    win_over_imp: float
    door_over_win: float
    leak: float
    leak_ratio: float
    max_speed: float
    p50_speed: float
    p99_speed: float
    above_1_pct: float
    wall_speed: float
    interior_speed: float
    div_audit: float
    div_audit_rms: float
    div_fd: float
    inlet_ratios: str


def make_cases(
    speeds: Sequence[float], closing_speed: float, windows: int
) -> List[Case]:
    """The two sweeps, as cases. ``mu`` is the model's own opening in [0, 1]."""
    cases: List[Case] = []
    for speed in speeds:
        mu = np.full(windows, float(speed) / NOMINAL_MAX)
        cases.append(
            Case(
                label="speed_v%g" % speed,
                mu=mu,
                note="all %d open, mu %.2f (nominal %.1f m/s)"
                % (windows, mu[0], speed),
                shut=(),
            )
        )
    opening = min(1.0, float(closing_speed) / NOMINAL_MAX)
    for closed in range(1, windows + 1):
        mu = np.full(windows, opening)
        mu[:closed] = 0.0
        cases.append(
            Case(
                label="closed_%d" % closed,
                mu=mu,
                note="%d of %d shut (1-%d), rest mu %.2f"
                % (closed, windows, closed, opening),
                shut=tuple(range(closed)),
            )
        )
    return cases


def grids_for(
    cfg: RunConfig, geometry: Geometry, run_dir: Path
) -> Tuple[DistanceGrid, DistanceGrid]:
    """The domain and mask distance fields, from the run's cache when it is there.

    A missing or wrongly shaped cache is rebuilt rather than trusted: ``fluid_voxels``
    answers "is this node free air" from the domain grid, and a stale one silently moves
    the room's boundary.
    """
    cache = run_dir / (
        "distance_grids_v%d_%dx%dx%d.npz" % (GRID_CACHE_VERSION, *cfg.grid_dims)
    )
    if cache.exists():
        grids = load_grids(cache)
        if tuple(int(v) for v in grids.mask.values.shape) == tuple(cfg.grid_dims):
            return grids.domain, grids.mask
        print("  grid cache %s has the wrong shape; rebuilding" % cache)
    grids = build_grids(
        geometry,
        dims=cfg.grid_dims,
        pad=cfg.grid_pad,
        smooth_voxels=cfg.grid_smooth_voxels,
    )
    save_grids(grids, cache)
    return grids.domain, grids.mask


def patch_fluxes(
    setup: Setup, case: Case, samples: int, rng: np.random.Generator
) -> Dict[str, List[float]]:
    """Inflow the BC imposes and the flux each patch actually carries, in m3/s at tau = 1.

    ``evaluate`` returns the dimensionless velocity, so a mean normal speed becomes m3/s
    only after ``u_ref`` and the patch area are put back. The imposed inflow uses the
    same frame taper the residual targets, which is what makes the ratio comparable with
    the audit's A7.
    """
    imposed: List[float] = []
    measured_in: List[float] = []
    measured_out: List[float] = []
    rows = np.repeat(case.mu.reshape(1, 6), samples, axis=0)
    for index, patch in enumerate(setup.geometry.inlets):
        points = sample_patch(patch, samples, rng)
        frame = frame_weight(points, patch, setup.scales.delta_frame).ravel()
        imposed.append(
            float(patch.area)
            * float(case.mu[index])
            * setup.scales.u_max
            * float(frame.mean())
        )
        measured_in.append(_flux(setup, points, rows, patch.inward_normal, patch.area))
    for patch in setup.geometry.doors:
        points = sample_patch(patch, samples, rng)
        measured_out.append(
            _flux(setup, points, rows, patch.outward_normal, patch.area)
        )
    return {"imposed": imposed, "inlet": measured_in, "door": measured_out}


def _flux(
    setup: Setup, points: np.ndarray, rows: np.ndarray, normal: np.ndarray, area: float
) -> float:
    features = to_features(points, np.ones((len(points), 1)), rows, setup.scales).to(
        device=setup.device, dtype=setup.dtype
    )
    with torch.no_grad():
        field = evaluate(
            setup.model,
            setup.mask_module,
            features,
            setup.scales,
            transient=False,
            need_jacobian=False,
            need_laplacian=False,
        )
        mean_normal = float((field.uvw.detach().cpu().numpy() @ normal).mean())
    return mean_normal * float(setup.scales.u_ref) * float(area)


def analytic_divergence(
    setup: Setup, case: Case, points: np.ndarray, chunk: int = 30000
) -> Tuple[float, float]:
    """``mean|div u~| / mean|u~|`` and ``rms(div u~) / mean|u~|``, from the network's Jacobian.

    The audit's A4 is the first of these; the loss it trains against is a mean *square*,
    i.e. the second. They can move in opposite directions on a field whose divergence is
    heavy-tailed, so a report that quotes only one is unanswerable. Chunked because a
    133k-point Jacobian holds three first-order graphs at once.
    """
    total_abs = 0.0
    total_sq = 0.0
    total_speed = 0.0
    count = 0
    setup.model.eval()
    with torch.enable_grad():
        for start in range(0, len(points), chunk):
            block = points[start : start + chunk]
            rows = np.repeat(case.mu.reshape(1, 6), len(block), axis=0)
            features = to_features(
                block, np.ones((len(block), 1)), rows, setup.scales
            ).to(device=setup.device, dtype=setup.dtype)
            field = evaluate(
                setup.model,
                setup.mask_module,
                features,
                setup.scales,
                transient=False,
                need_jacobian=True,
                need_laplacian=False,
            )
            jac = field.jacobian
            if jac is None:
                raise RuntimeError(
                    "evaluate returned no Jacobian although it was asked for"
                )
            div = jac.diagonal(dim1=1, dim2=2).sum(dim=1).detach().cpu().numpy()
            speed = field.uvw.norm(dim=1).detach().cpu().numpy()
            total_abs += float(np.abs(div).sum())
            total_sq += float((div * div).sum())
            total_speed += float(speed.sum())
            count += len(block)
    if count == 0:
        return float("nan"), float("nan")
    mean_speed = max(total_speed / count, 1e-12)
    return (
        (total_abs / count) / mean_speed,
        float(np.sqrt(total_sq / count)) / mean_speed,
    )


def lattice_divergence(points: np.ndarray, uvw: np.ndarray, l_ref: float) -> float:
    """The same ratio by central differences on the snapshot, as ``|div u| * L_ref / mean|u|``.

    That is the audit's scale, so the two readings are comparable. The snapshot is a
    strided subset of the mask grid, so the data are scattered back onto their own index
    triplet rather than being assumed contiguous.
    """
    axes = [np.unique(np.round(points[:, axis], 5)) for axis in range(3)]
    dims = (len(axes[0]), len(axes[1]), len(axes[2]))
    if min(dims) < 3:
        return float("nan")
    spacing = [float(axis[1] - axis[0]) for axis in axes]
    index = [
        np.searchsorted(axes[axis], np.round(points[:, axis], 5)) for axis in range(3)
    ]

    def volume(column: np.ndarray) -> np.ndarray:
        out = np.full(dims, np.nan)
        out[index[0], index[1], index[2]] = column
        return out

    def gradient(values: np.ndarray, step: float, axis: int) -> np.ndarray:
        out = np.full_like(values, np.nan)
        centre = [slice(None)] * 3
        centre[axis] = slice(1, -1)
        low = [slice(None)] * 3
        low[axis] = slice(0, -2)
        high = [slice(None)] * 3
        high[axis] = slice(2, None)
        out[tuple(centre)] = (values[tuple(high)] - values[tuple(low)]) / (2.0 * step)
        return out

    div = (
        gradient(volume(uvw[:, 0]), spacing[0], 0)
        + gradient(volume(uvw[:, 1]), spacing[1], 1)
        + gradient(volume(uvw[:, 2]), spacing[2], 2)
    )
    local = np.abs(div[index[0], index[1], index[2]])
    speed = np.linalg.norm(uvw, axis=1)
    ok = np.isfinite(local)
    if not ok.any():
        return float("nan")
    return float(np.mean(local[ok]) * l_ref / np.mean(speed[ok]))


def wall_bands(
    points: np.ndarray, speed: np.ndarray, grid: DistanceGrid
) -> Tuple[float, float]:
    """Mean speed within ``WALL_BAND`` of a wall and beyond ``INTERIOR_BAND``, in m/s."""
    origin = np.array(grid.origin, dtype=np.float64)
    spacing = np.array(grid.spacing, dtype=np.float64)
    index = np.rint((points - origin) / spacing).astype(int)
    index = np.clip(index, 0, np.array(grid.dims) - 1)
    distance = grid.values[index[:, 0], index[:, 1], index[:, 2]]
    near = distance < WALL_BAND
    far = distance > INTERIOR_BAND
    near_speed = float(np.mean(speed[near])) if near.any() else float("nan")
    far_speed = float(np.mean(speed[far])) if far.any() else float("nan")
    return near_speed, far_speed


def _velocity(setup: Setup, points: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """m/s at arbitrary points for one parameter vector, through the trainer's own evaluator."""
    rows = np.repeat(mu.reshape(1, 6), len(points), axis=0)
    features = to_features(points, np.ones((len(points), 1)), rows, setup.scales).to(
        device=setup.device, dtype=setup.dtype
    )
    with torch.no_grad():
        field = evaluate(
            setup.model,
            setup.mask_module,
            features,
            setup.scales,
            transient=False,
            need_jacobian=False,
            need_laplacian=False,
        )
    return field.uvw.detach().cpu().numpy() * float(setup.scales.u_ref)


def run_case(setup: Setup, case: Case, samples: int, rng: np.random.Generator) -> Row:
    """One case: snapshot, figure, and every number that decides whether the field is physical."""
    vtu = setup.out / ("%s.vtu" % case.label)
    export_snapshot(
        setup.model,
        setup.mask_module,
        setup.scales,
        setup.domain,
        setup.fluid,
        setup.cfg.inference_dims,
        case.mu,
        300.0,
        vtu,
    )
    cloud = pyvista.read(str(vtu))
    points = np.asarray(cloud.points, dtype=np.float64)
    uvw = np.column_stack(
        [
            np.asarray(cloud[name], dtype=np.float64)
            for name in ("velocity_u", "velocity_v", "velocity_w")
        ]
    )
    speed = np.linalg.norm(uvw, axis=1)

    fluxes = patch_fluxes(setup, case, samples, rng)
    imposed = float(np.sum(fluxes["imposed"]))
    window = float(np.sum(fluxes["inlet"]))
    door = float(np.sum(fluxes["door"]))
    shut = [abs(float(fluxes["inlet"][index])) for index in case.shut]
    leak = max(shut, default=0.0)

    div_audit, div_audit_rms = analytic_divergence(setup, case, points)
    div_fd = lattice_divergence(points, uvw, setup.scales.l_ref)
    near, far = wall_bands(points, speed, setup.mask)
    dims = [len(np.unique(np.round(points[:, axis], 5))) for axis in range(3)]

    # Two point sets, because they answer different questions. The volume is the field; the plane
    # is the set the run's own progress figures draw, so a case is directly comparable with any
    # iteration of the training. Panel 1 of the volume figure is a projection and its title still
    # says "z = 1.56 m", hence the note.
    if setup.points in ("volume", "both"):
        plot_training_setup(
            setup.geometry,
            setup.scales,
            points,
            setup.mask,
            setup.out / ("%s.png" % case.label),
            coords=points,
            uvw=uvw,
            step=setup.iteration,
            note="%s | VOLUME %dx%dx%d, panel 1 projects every z | Q_imp %.2f m3/s"
            % (case.note, dims[0], dims[1], dims[2], imposed),
        )
    if setup.points in ("plane", "both"):
        plane = plan_slice(setup.geometry, setup.mask, setup.fluid)
        plane_uvw = _velocity(setup, plane, case.mu)
        plot_training_setup(
            setup.geometry,
            setup.scales,
            plane,
            setup.mask,
            setup.out / ("%s_plane.png" % case.label),
            coords=plane,
            uvw=plane_uvw,
            step=setup.iteration,
            note="%s | PLANE z = %.2f m (the run's progress set) | Q_imp %.2f m3/s"
            % (
                case.note,
                0.5 * (setup.geometry.bounds[4] + setup.geometry.bounds[5]),
                imposed,
            ),
        )

    return Row(
        case=case.label,
        mu=" ".join("%.2f" % value for value in case.mu),
        open=case.open_count,
        Q_imp=imposed,
        Q_win=window,
        Q_door=door,
        win_over_imp=window / imposed if imposed else float("nan"),
        door_over_win=door / window if window else float("nan"),
        leak=leak,
        leak_ratio=leak / imposed if imposed else float("nan"),
        max_speed=float(np.max(speed)),
        p50_speed=float(np.median(speed)),
        p99_speed=float(np.percentile(speed, 99)),
        above_1_pct=100.0 * float(np.mean(speed > 1.0)),
        wall_speed=near,
        interior_speed=far,
        div_audit=div_audit,
        div_audit_rms=div_audit_rms,
        div_fd=div_fd,
        inlet_ratios=" ".join(
            "%.2f" % (measured / asked if asked > 1e-9 else float("nan"))
            for measured, asked in zip(fluxes["inlet"], fluxes["imposed"])
        ),
    )


def print_rows(rows: Sequence[Row]) -> None:
    print(
        "\n%-11s %5s %8s %8s %8s %7s %7s %8s %8s %7s %7s %7s"
        % (
            "case",
            "open",
            "Q_imp",
            "Q_win",
            "Q_door",
            "win/im",
            "door/wi",
            "max m/s",
            "p50 m/s",
            "wall",
            "div A4",
            "div fd",
        )
    )
    for row in rows:
        print(
            "%-11s %5d %8.2f %8.2f %8.2f %7.3f %7.3f %8.3f %8.3f %7.3f %7.2f %7.2f"
            % (
                row.case,
                row.open,
                row.Q_imp,
                row.Q_win,
                row.Q_door,
                row.win_over_imp,
                row.door_over_win,
                row.max_speed,
                row.p50_speed,
                row.wall_speed,
                row.div_audit,
                row.div_fd,
            )
        )


def print_checks(rows: Sequence[Row], speeds: Sequence[float], windows: int) -> None:
    """The physical statements, each with the number that settles it."""
    by_case = {row.case: row for row in rows}
    speed_rows = [
        by_case[key]
        for key in ("speed_v%g" % speed for speed in speeds)
        if key in by_case
    ]
    closing_rows = [
        by_case[key]
        for key in ("closed_%d" % closed for closed in range(1, windows + 1))
        if key in by_case
    ]
    loaded = [row for row in rows if row.Q_imp > 0.2]
    checks: List[Tuple[str, bool, str]] = []

    print("\n  physical checks")
    still = by_case.get("closed_%d" % windows)
    if still is not None:
        checks.append(
            (
                "every window shut -> still air",
                still.max_speed < 0.01,
                "max speed %.4f m/s" % still.max_speed,
            )
        )
    if len(speed_rows) > 1:
        maxima = [row.max_speed for row in speed_rows]
        inflows = [row.Q_win for row in speed_rows]
        checks.append(
            (
                "faster inlet -> faster field",
                all(b > a for a, b in zip(maxima, maxima[1:])),
                "max speed " + " < ".join("%.2f" % value for value in maxima),
            )
        )
        checks.append(
            (
                "faster inlet -> more mass",
                all(b > a for a, b in zip(inflows, inflows[1:])),
                "Q_win " + " < ".join("%.2f" % value for value in inflows),
            )
        )
    fidelities = [row.win_over_imp for row in loaded]
    if fidelities:
        checks.append(
            (
                "inlets deliver what the BC asks (0.85-1.15)",
                all(0.85 <= value <= 1.15 for value in fidelities),
                "range %.2f-%.2f" % (min(fidelities), max(fidelities)),
            )
        )
    balances = [row.door_over_win for row in loaded]
    if balances:
        checks.append(
            (
                "what enters leaves (0.85-1.15)",
                all(0.85 <= value <= 1.15 for value in balances),
                "range %.2f-%.2f" % (min(balances), max(balances)),
            )
        )
    if closing_rows:
        # The all-shut case has Q_imp = 0, so its ratio is 0/0: NaN fails `< 0.05` and the check
        # printed NO while the worst *measured* leak was 3.0 % of that case's imposed inflow.
        # np.isfinite as well as the Q_imp filter: a NaN in an older summary.csv must not resurrect
        # the false negative.
        leaks = [
            row.leak_ratio
            for row in closing_rows
            if row.Q_imp > 0.2 and np.isfinite(row.leak_ratio)
        ]
        checks.append(
            (
                "a shut window carries no flux (< 5 % of Q_imp)",
                bool(leaks) and all(value < 0.05 for value in leaks),
                "worst %.3f" % max(leaks) if leaks else "no row with an imposed inflow",
            )
        )
    no_slip = [row.wall_speed < row.interior_speed for row in loaded]
    if no_slip:
        checks.append(
            (
                "wall band slower than the interior",
                all(no_slip),
                "%d of %d cases" % (sum(no_slip), len(no_slip)),
            )
        )
    for name, passed, detail in checks:
        print("    %-46s %-4s  %s" % (name, "ok" if passed else "NO", detail))

    ratios = [row.div_audit / row.div_fd for row in rows if row.div_fd > 1e-9]
    if ratios:
        print(
            "    %-46s      %.2f-%.2f, mean %.2f"
            % (
                "divergence: audit A4 / finite difference",
                min(ratios),
                max(ratios),
                sum(ratios) / len(ratios),
            )
        )


def build_setup(checkpoint: Path, device: str, out: Path, points: str) -> Setup:
    """Checkpoint, geometry, grids and fluid set, with the checkpoint's scaling re-verified."""
    dtype = dtype_for(device)
    model, mask_module, cfg, payload = load_checkpoint(checkpoint, device=device)
    geometry = load_geometry(Path(cfg.geometry_dir))
    scales = reference_scales(geometry, cfg.u_max, cfg.nu, cfg.window_edges)
    stored: Dict[str, Any] = dict(payload.get("scales", {}))
    for name in ("l_ref", "u_ref"):
        if name in stored and abs(float(stored[name]) - getattr(scales, name)) > 1e-4:
            raise SystemExit(
                "checkpoint %s %.4f does not match the geometry's %.4f"
                % (name, float(stored[name]), getattr(scales, name))
            )
    run_dir = checkpoint.parent
    domain, mask = grids_for(cfg, geometry, run_dir)
    fluid = fluid_voxels(domain, fluid_seeds(geometry))
    return Setup(
        model=model,
        mask_module=mask_module,
        cfg=cfg,
        scales=scales,
        geometry=geometry,
        domain=domain,
        mask=mask,
        fluid=fluid,
        device=device,
        dtype=dtype,
        iteration=int(payload.get("iteration", 0)),
        out=out,
        points=points,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "checkpoint", help="model_*.pth written by training/rans_train.py"
    )
    parser.add_argument(
        "--out", default="", help="output directory (outputs/evals/<run>_<checkpoint>)"
    )
    parser.add_argument(
        "--speeds",
        default="1,2,3,4,5",
        help="nominal inlet speeds to sweep, m/s (1,2,3,4,5)",
    )
    parser.add_argument(
        "--closing-speed",
        type=float,
        default=5.0,
        help="inlet speed kept in the closing sweep (5)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=2000,
        help="points per patch for the fluxes (2000)",
    )
    parser.add_argument(
        "--points",
        default="both",
        choices=("plane", "volume", "both"),
        help="point set to draw: the run's progress plane, the volume, or both (both)",
    )
    parser.add_argument(
        "--device", default="auto", help="auto, mps, cuda or cpu (auto)"
    )
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.exists():
        print("no such checkpoint: %s" % checkpoint)
        return 2
    device = resolve_device(args.device)
    speeds = [float(value) for value in args.speeds.split(",") if value.strip()]
    out = (
        Path(args.out).expanduser().resolve()
        if args.out
        else Path(REPO_ROOT)
        / "outputs"
        / "evals"
        / ("%s_%s" % (checkpoint.parent.name, checkpoint.stem))
    )
    out.mkdir(parents=True, exist_ok=True)

    setup = build_setup(checkpoint, device, out, args.points)
    print(
        "%s\n  iteration %d, device %s, %d fluid voxels\n  out %s"
        % (checkpoint, setup.iteration, device, int(setup.fluid.sum()), out)
    )

    cases = make_cases(speeds, args.closing_speed, len(setup.geometry.inlets))
    rng = np.random.default_rng(0)
    rows: List[Row] = []
    for index, case in enumerate(cases):
        print("  [%2d/%2d] %s" % (index + 1, len(cases), case.note), flush=True)
        rows.append(run_case(setup, case, args.samples, rng))
        if device == "mps":
            torch.mps.empty_cache()

    print_rows(rows)
    print_checks(rows, speeds, len(setup.geometry.inlets))

    csv_path = out / "summary.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    print("\n  %d figures, %d snapshots, %s" % (len(rows), len(rows), csv_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
