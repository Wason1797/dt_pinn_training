"""Acceptance metrics for the v9 dynamic airflow at SNAPSHOT_PARAMS (data-free consistency only).

    PYTHONPATH= .venv/bin/python scripts/probe_v9_dynamics.py \
        outputs/2026-12-23/rans_v9_potential --checkpoint model_stage1.pth

Prints one row per physical time: the scale-invariant shape distance
||u/|u| - u_300/|u_300||| (0 for any rescaled field), the amplitude departure
||u(t) - u(300 s)|| / ||u(300 s)||, the interior rms vorticity (1/s) and the window-side jet decay
length (m), on 2000 interior fluid points (seed 0).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, TypedDict

import numpy as np

PROBE_TIMES_S: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 300.0)
PROBE_POINTS = 2000
PROBE_SEED = 0
INTERIOR_WALL_DISTANCE_M = 0.4  # "interior" = further than this from every wall
JET_DISTANCES_FROM_PLANE_M: Tuple[float, ...] = (
    0.24,
    0.44,
    0.84,
    1.34,
    1.84,
    2.84,
    3.84,
    4.84,
    5.84,
    6.84,
    7.34,
    7.84,
    8.34,
)
JET_FIT_DEPTH_M = 1.84


class ProbeRow(TypedDict):
    t_s: float
    shape_distance: float
    relative_distance: float
    curl_rms_inv_s: float
    jet_decay_length_m: float


def shape_distance(velocity: np.ndarray, reference: np.ndarray) -> float:
    """||u/|u| - r/|r||||: 0 for any rescaled copy of the reference field (ft6: 0.021 at 1 s).

    Scale-invariant, so it is the metric that rules out a rank-1 ramp: u(t) = c(t) * u_300 has
    shape_distance 0 whatever c(t) does. nan when either field is identically zero.
    """
    velocity_flat = np.asarray(velocity, dtype=np.float64).reshape(-1)
    reference_flat = np.asarray(reference, dtype=np.float64).reshape(-1)
    velocity_norm = np.linalg.norm(velocity_flat)
    reference_norm = np.linalg.norm(reference_flat)
    if velocity_norm == 0.0 or reference_norm == 0.0:
        return float("nan")
    return float(
        np.linalg.norm(velocity_flat / velocity_norm - reference_flat / reference_norm)
    )


def relative_distance(velocity: np.ndarray, reference: np.ndarray) -> float:
    """||u - r|| / ||r||: the amplitude-and-shape departure (a rank-1 c(t) * r reads |1 - c(t)|)."""
    reference_flat = np.asarray(reference, dtype=np.float64).reshape(-1)
    difference = np.asarray(velocity, dtype=np.float64).reshape(-1) - reference_flat
    return float(np.linalg.norm(difference) / np.linalg.norm(reference_flat))


def curl_rms(jacobian: np.ndarray) -> float:
    """rms |curl u~| from the (N, 3, 3) Jacobian d u_i / d x_j (dimensionless per tilde length)."""
    curl_z = jacobian[:, 1, 0] - jacobian[:, 0, 1]
    curl_y = jacobian[:, 0, 2] - jacobian[:, 2, 0]
    curl_x = jacobian[:, 2, 1] - jacobian[:, 1, 2]
    magnitude2 = curl_x**2 + curl_y**2 + curl_z**2
    return float(np.sqrt(magnitude2.mean()))


def jet_decay_length(
    offsets_m: np.ndarray, speeds: np.ndarray, fit_depth_m: float
) -> float:
    offsets = np.asarray(offsets_m, dtype=np.float64)
    select = offsets <= float(fit_depth_m)
    slope = float(np.polyfit(offsets[select], np.log(np.asarray(speeds)[select]), 1)[0])
    return float("nan") if slope >= 0.0 else float(-1.0 / slope)


def _interior_points(payload: Dict, count: int, fluid: np.ndarray) -> np.ndarray:
    """Random lattice nodes inside the fluid domain and further than the threshold from a wall.

    ``payload["mask"]["values"]`` is the UNSIGNED wall distance over the padded bounding box, so
    ``values > threshold`` also selects nodes outside the building -- those are untrained (the
    mask only caps the distance at sealed panes) and reach 100 m/s. ``fluid`` is the boolean voxel
    set from ``fluid_voxels`` and is what restricts the sample to the room, exactly as the
    training samplers and the audit do.
    """
    mask_data = payload["mask"]
    values = mask_data["values"].numpy()
    origin = np.asarray(mask_data["origin"].numpy(), dtype=np.float64)
    spacing = np.asarray(mask_data["spacing"].numpy(), dtype=np.float64)
    if fluid.shape != values.shape:
        raise ValueError(f"fluid lattice {fluid.shape} != mask lattice {values.shape}")
    candidates = np.argwhere((values > INTERIOR_WALL_DISTANCE_M) & fluid)
    if len(candidates) == 0:
        raise SystemExit(
            "no fluid node is further than the interior threshold from a wall"
        )
    rng = np.random.default_rng(PROBE_SEED)
    chosen = candidates[
        rng.choice(len(candidates), size=min(count, len(candidates)), replace=False)
    ]
    return origin + chosen * spacing


def _check_probe_speed(
    velocity: np.ndarray, u_ref: float, u_max: float, t_s: float
) -> float:
    """Peak physical speed of one probe field; raises when it exceeds 2 * u_max."""
    peak = float(np.linalg.norm(np.asarray(velocity), axis=1).max()) * float(u_ref)
    if not np.isfinite(peak) or peak > 2.0 * float(u_max):
        raise ValueError(
            f"probe speed {peak:.1f} m/s at t = {t_s:g} s exceeds 2 * u_max = "
            f"{2.0 * float(u_max):.1f}: a probe point is outside the fluid domain"
        )
    return peak


def _jet_offsets(points_inlet_offsets: List[np.ndarray], geometry) -> np.ndarray:
    """(n_inlets, n_offsets, 3) points along each inlet's inward normal."""
    return np.stack(points_inlet_offsets, axis=0)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir", type=Path, help="run directory holding the checkpoint"
    )
    parser.add_argument("--checkpoint", default="model_stage1.pth")
    parser.add_argument("--json", type=Path, default=None, help="write the rows here")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import torch

    from training.train_rans_temperature import (
        GRID_CACHE_VERSION,
        SNAPSHOT_PARAMS,
        evaluate,
        fluid_seeds,
        fluid_voxels,
        global_time_s,
        load_checkpoint,
        load_geometry,
        load_grids,
        reference_scales,
        to_features,
    )

    checkpoint = Path(args.run_dir) / args.checkpoint
    try:
        model, mask_module, config, payload = load_checkpoint(checkpoint, device="cpu")
    except ValueError as error:
        print(f"checkpoint refused: {error}")
        return 1
    geometry = load_geometry(Path(config.geometry_dir))
    scales = replace(
        reference_scales(
            geometry,
            config.u_max,
            config.nu,
            config.window_edges,
            config.t_min,
            config.t_max,
            config.t_ref_kelvin,
            config.gravity,
            config.pr_laminar,
            config.pr_turbulent,
        ),
        delta_wall=config.delta_wall,
        delta_frame=config.delta_frame,
    )

    grid_cache = Path(args.run_dir) / (
        "distance_grids_v%d_%dx%dx%d.npz" % (GRID_CACHE_VERSION, *config.grid_dims)
    )
    if not grid_cache.exists():
        print(f"the probe needs the run's distance grids; {grid_cache} is missing")
        return 1
    grids = load_grids(grid_cache)
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    points = _interior_points(payload, PROBE_POINTS, fluid)
    rows_params = np.repeat(SNAPSHOT_PARAMS, len(points), axis=0)
    inlet_points = [
        np.asarray(patch.centre, dtype=np.float64)[None, :]
        + np.asarray(patch.inward_normal, dtype=np.float64)[None, :]
        * np.asarray(JET_DISTANCES_FROM_PLANE_M, dtype=np.float64)[:, None]
        for patch in geometry.inlets
    ]
    jet_points = _jet_offsets(inlet_points, geometry).reshape(-1, 3)
    jet_params = np.repeat(SNAPSHOT_PARAMS, len(jet_points), axis=0)

    def _evaluate(where: np.ndarray, params: np.ndarray, t_s: float, jacobian: bool):
        features = to_features(
            where,
            np.full((len(where), 1), float(global_time_s(np.asarray(t_s)))),
            params,
            scales,
        ).to(torch.float32)
        return evaluate(
            model,
            mask_module,
            features,
            scales,
            transient=False,
            need_jacobian=jacobian,
            need_laplacian=False,
        )

    velocities: Dict[float, np.ndarray] = {}
    for t_s in PROBE_TIMES_S:
        field = _evaluate(points, rows_params, t_s, jacobian=False)
        velocities[t_s] = field.uvw.detach().cpu().numpy().astype(np.float64)
    for t_s, velocity in velocities.items():
        try:
            _check_probe_speed(
                velocity, float(scales.u_ref), float(scales.u_max), float(t_s)
            )
        except ValueError as error:
            raise SystemExit(str(error))
    reference = velocities[PROBE_TIMES_S[-1]]
    reference_norm = float(np.linalg.norm(reference))
    if reference_norm == 0.0:
        print("the t = 300 s field is identically zero: nothing to compare against")
        return 1

    rows: List[ProbeRow] = []
    print(
        "%8s %16s %18s %14s %18s"
        % (
            "t_s",
            "shape_distance",
            "relative_distance",
            "curl_rms_1/s",
            "jet_decay_length_m",
        )
    )
    for t_s in PROBE_TIMES_S:
        velocity = velocities[t_s]
        distance = shape_distance(velocity, reference)
        if not np.isfinite(distance):
            continue
        relative = relative_distance(velocity, reference)
        jacobian_field = _evaluate(points, rows_params, t_s, jacobian=True)
        keep = (
            jacobian_field.wall_distance.detach().cpu().numpy().reshape(-1)
            > INTERIOR_WALL_DISTANCE_M
        )
        jacobian = jacobian_field.jacobian.detach().cpu().numpy().astype(np.float64)
        vorticity = (
            curl_rms(jacobian[keep]) * float(scales.u_ref) / float(scales.l_ref)
            if keep.any()
            else float("nan")
        )
        jet_field = _evaluate(jet_points, jet_params, t_s, jacobian=False)
        jet_velocity = jet_field.uvw.detach().cpu().numpy().astype(np.float64)
        speed = np.linalg.norm(jet_velocity, axis=1) * float(scales.u_ref)
        speeds = speed.reshape(
            len(geometry.inlets), len(JET_DISTANCES_FROM_PLANE_M)
        ).mean(axis=0)
        decay = jet_decay_length(
            np.asarray(JET_DISTANCES_FROM_PLANE_M), speeds, JET_FIT_DEPTH_M
        )
        rows.append(
            ProbeRow(
                t_s=float(t_s),
                shape_distance=distance,
                relative_distance=relative,
                curl_rms_inv_s=float(vorticity),
                jet_decay_length_m=decay,
            )
        )
        print(
            "%8.1f %16.4f %18.4f %14.4e %18.4f"
            % (t_s, distance, relative, vorticity, decay)
        )
    if args.json is not None:
        args.json.write_text(json.dumps({"rows": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
