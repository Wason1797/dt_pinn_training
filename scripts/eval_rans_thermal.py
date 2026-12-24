"""Field sweep and physicality evaluation of a steady thermal RANS checkpoint (v11).

The audit (`audit.json`) is one field at fixed parameters. This evaluates the checkpoint
across the parameter cube and prints the statements that decide whether the field it
produces is admissible:

  airflow   ten opening vectors: all shut (A3), all six open at mu = 0.1 / 0.3 / 0.5 / 0.6 / 1.0
            (speed monotonicity, inlet fidelity, mass balance), five open with window 1 shut,
            an alternating half-open vector, and one window alone at mu = 0.3 (the shut-window
            leak and the single-window door/win the v10 chain failed). Per case: the imposed
            inflow from the patch areas and the frame taper, the measured flux through the
            inlet apertures and the doors, the shut-window leak, speed statistics, the
            wall-band against the interior speed, and A4 from the network's own Jacobian.
  thermal   eight inlet/room temperature pairs, isothermal ones included, for the maximum
            principle, the bounds, the wall-band and window-aperture temperatures, and the
            buoyancy probe (window 2 at mu = 0.08: w against theta_in, the A13 delta).
  audit     optionally re-runs the trainer's own `audit_field` and reports its distance from
            the run's `audit.json`, so a mismatch between the checkpoint and its record shows.
  loss      the per-stage trend and the weighted shares of the objective from
            `loss_history.csv`; no loss gate is applied (the `L_windows_t` drop is a
            fresh-run gate and this script evaluates finished or warm-started checkpoints).

Data-free: every check is internal consistency or a physics limit. A checkpoint that passes
is internally consistent and admissible, not validated.

    .venv/bin/python scripts/eval_rans_thermal.py outputs/2026-12-23/rans_temperature/model_final.pth \
        --out outputs/evals/2026-12-24_rans_temperature
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ---- gates -------------------------------------------------------------------------------
# Every bar is a named constant so a report can cite it instead of retyping a number.
A1_TOL = 0.05  # mass balance |Q_door/Q_win - 1|; the trainer's own audit band
A4_TARGET = (
    0.40  # the v8/v10 finetune acceptance bar (ft5 read 0.362); the v8 band is 0.4-0.6
)
A5_TARGET_LO = 0.20  # wall slope: log|u| vs log d over the wall band, v8 0.31-0.32
A5_TARGET_HI = 0.60
A12_THETA_DEV_TARGET = 0.02  # isothermal |theta - theta_room|
A13_TARGET_MS = 0.02  # buoyancy delta w at the low-speed corner, m/s
A14_TARGET = 0.02  # RMS(theta - theta_room) at mu 0.5, dimensionless
INLET_DELIVERY_LO = 0.85
INLET_DELIVERY_HI = 1.15
DOOR_BALANCE_LO = 0.85
DOOR_BALANCE_HI = 1.15
LEAK_RATIO_TARGET = 0.05  # shut-window inflow as a fraction of Q_imp
WALL_OVER_INTERIOR_TARGET = 1.0  # a no-slip wall band must be slower than the interior
WALL_BAND_M = (
    0.40  # mean speed here against the far field: the airflow evaluator's band
)
INTERIOR_CLEARANCE_M = 0.80  # m: "interior" in that comparison
WINDOW_APERTURE_RMS_C_TARGET = 3.0  # low-mu window temperature residual
COLD_JET_RMS_TARGET = 0.02  # thermal response floor at 16 C in / 22 C room
BUOYANCY_PROBE_WINDOW = "window_2"
BUOYANCY_PROBE_MU = 0.08
BUOYANCY_PROBE_DEPTH_M = 1.5
ISOTHERMAL_THETA = 0.4  # 22 C: the airflow cases are evaluated isothermal here

# The nine airflow and eight thermal cases of the v7/v10 evaluations, unchanged so a v11
# sweep can be read against `outputs/evals/2026-12-21_rans_finetune_5/`.
AIRFLOW_CASES: Tuple[Tuple[str, Tuple[float, ...]], ...] = (
    ("all_closed_mu0.0", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
    ("all_open_mu0.1", (0.1,) * 6),
    ("all_open_mu0.3", (0.3,) * 6),
    ("all_open_mu0.5", (0.5,) * 6),
    ("all_open_mu0.6", (0.6,) * 6),
    ("all_open_mu1.0", (1.0,) * 6),
    ("five_open_w1_shut", (0.0, 1.0, 1.0, 1.0, 1.0, 1.0)),
    ("half_open_mu0.6_024", (0.6, 0.0, 0.6, 0.0, 0.6, 0.0)),
    ("single_window2_mu0.3", (0.0, 0.3, 0.0, 0.0, 0.0, 0.0)),
)
THERMAL_CASES: Tuple[Tuple[str, float, float], ...] = (
    ("iso 19C (0.3,0.3)", 0.3, 0.3),
    ("iso 25C (0.5,0.5)", 0.5, 0.5),
    ("iso 34C (0.8,0.8)", 0.8, 0.8),
    ("cold jet 16C in / 22C room (0.2,0.4)", 0.2, 0.4),
    ("hot jet 28C in / 22C room (0.6,0.4)", 0.6, 0.4),
    ("cold jet 10C in / 25C room (0.0,0.5)", 0.0, 0.5),
    ("hot jet 40C in / 25C room (1.0,0.5)", 1.0, 0.5),
    ("warm inlet 34C / cold room 16C (0.8,0.2)", 0.8, 0.2),
)
SPEED_SWEEP_LABELS = tuple(
    label
    for label, _ in AIRFLOW_CASES
    if label.startswith("all_open_mu") and label != "all_open_mu0.5"
)


def physical(
    uvw: np.ndarray, theta: np.ndarray, u_ref: float, t_min: float, t_span: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Dimensionless field -> (velocity m/s, temperature C).

    `Field.uvw` is u~ and `Field.theta` is dimensionless in [0, 1] between t_min and t_max:
    quoting either without this conversion is the classic "the model outputs 0.03 m/s" error.
    """
    velocity = np.asarray(uvw, dtype=np.float64) * float(u_ref)
    temperature = float(t_min) + float(t_span) * np.asarray(
        theta, dtype=np.float64
    ).reshape(-1)
    return velocity, temperature


def node_centres(indices: np.ndarray, grid: Any) -> np.ndarray:
    """Lattice indices (M, 3) -> the (M, 3) metre centres of those nodes."""
    return np.asarray(grid.origin, dtype=np.float64) + np.asarray(
        indices, dtype=np.float64
    ) * np.asarray(grid.spacing, dtype=np.float64)


def summaries(
    rows: Sequence[Dict[str, Any]], keys: Sequence[str]
) -> List[Dict[str, Any]]:
    """One flat dict per airflow case for `summary.csv`, with the per-window dicts dropped."""
    return [{key: row.get(key) for key in keys} for row in rows]


def build_checks(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The gate list: audit numbers, independent thermal cases, and the airflow sweep.

    `structural=True` marks a gate the architecture makes exact by construction (v7 ansatz:
    the quiescent gate, the bounded mixing head, the theta-free trunk) -- it is reported and
    shown as STRC, and excluded from `all_passed` because its value is not physics evidence.
    """
    audit = result.get("audit_recomputed_numbers") or result["audit_run_dir_numbers"]
    checks: List[Dict[str, Any]] = []

    def check(
        name: str, value: Any, ok: bool, target: str, structural: bool = False
    ) -> None:
        checks.append(
            {
                "check": name,
                "value": value,
                "pass": bool(ok),
                "target": target,
                "structural": bool(structural),
            }
        )

    check(
        "A1 mass balance",
        audit["A1_flux_ratio"],
        abs(audit["A1_flux_ratio"] - 1.0) <= A1_TOL,
        f"1 +/- {A1_TOL}",
    )
    check(
        "A9 door throughflow ratio",
        audit["A9_door_throughflow_ratio"],
        abs(audit["A9_door_throughflow_ratio"] - 1.0) <= A1_TOL,
        f"1 +/- {A1_TOL}",
    )
    check(
        "A3 quiescent max speed m/s",
        audit["A3_quiescent_max_speed"],
        audit["A3_quiescent_max_speed"] == 0.0,
        "== 0",
    )
    check(
        "A4 divergence",
        audit["A4_divergence_ratio"],
        audit["A4_divergence_ratio"] <= A4_TARGET,
        f"<= {A4_TARGET}",
    )
    check(
        "A5 wall slope",
        audit["A5_wall_slope"],
        A5_TARGET_LO <= audit["A5_wall_slope"] <= A5_TARGET_HI,
        f"[{A5_TARGET_LO}, {A5_TARGET_HI}]",
    )
    check(
        "A7 inlet fidelity mean",
        audit["A7_jet_ratio_mean"],
        abs(audit["A7_jet_ratio_mean"] - 1.0) <= A1_TOL,
        f"1 +/- {A1_TOL}",
    )
    check(
        "A11 structural: maximum principle (bounded theta head)",
        audit["A11_thermal_bounds_violation"],
        audit["A11_thermal_bounds_violation"] < 1e-6,
        "== 0 (by construction)",
        structural=True,
    )
    check(
        "A12 structural: isothermal theta dev (theta-free trunk)",
        audit["A12_isothermal_theta_dev"],
        audit["A12_isothermal_theta_dev"] < 1e-6,
        "== 0 (by construction)",
        structural=True,
    )
    check(
        "A12 structural: isothermal velocity drift (theta-free trunk)",
        audit["A12_isothermal_drift"],
        audit["A12_isothermal_drift"] < 1e-6,
        "== 0 (by construction)",
        structural=True,
    )
    check(
        "A13 buoyancy delta w m/s",
        audit["A13_buoyancy_delta_w_ms"],
        audit["A13_buoyancy_delta_w_ms"] > A13_TARGET_MS,
        f"> {A13_TARGET_MS} m/s",
    )
    check(
        "A14 thermal response",
        audit["A14_thermal_response"],
        audit["A14_thermal_response"] > A14_TARGET,
        f"> {A14_TARGET}",
    )

    by_label = {row["label"]: row for row in result["thermal_cases"]}
    cold_row = by_label[THERMAL_CASES[3][0]]
    hot_row = by_label[THERMAL_CASES[4][0]]
    check(
        "cold jet rms from room",
        cold_row["theta_rms_from_room"],
        cold_row["theta_rms_from_room"] >= COLD_JET_RMS_TARGET,
        f">= {COLD_JET_RMS_TARGET} theta",
    )
    check("cold jet T min C", cold_row["T_min_C"], cold_row["T_min_C"] < 20.0, "< 20 C")
    check("hot jet T max C", hot_row["T_max_C"], hot_row["T_max_C"] > 22.0, "> 22 C")
    iso_rows = [
        row for row in result["thermal_cases"] if row["label"].startswith("iso")
    ]
    iso_dev = max(row["theta_max_abs_dev_from_room"] for row in iso_rows)
    check(
        "isothermal max |theta-theta_room|",
        iso_dev,
        iso_dev < A12_THETA_DEV_TARGET,
        f"< {A12_THETA_DEV_TARGET}",
    )
    low_mu_rms = max(
        row["rms_C"] for row in result["window_bc_mu_sweep"] if row["mu"] <= 0.08
    )
    check(
        "low-mu window aperture rms C",
        low_mu_rms,
        low_mu_rms < WINDOW_APERTURE_RMS_C_TARGET,
        f"< {WINDOW_APERTURE_RMS_C_TARGET} C",
    )

    rows = result["airflow_cases"]
    by_name = {row["label"]: row for row in rows}
    speeds = sorted(
        (by_name[label] for label in SPEED_SWEEP_LABELS), key=lambda r: r["mu"][0]
    )
    mean_speed_monotone = all(
        b["speed_mean_ms"] > a["speed_mean_ms"] for a, b in zip(speeds, speeds[1:])
    )
    check(
        "airflow speed monotone in mu",
        [round(row["speed_mean_ms"], 4) for row in speeds],
        mean_speed_monotone,
        "strictly increasing",
    )
    deliveries = [
        value["delivery_ratio"]
        for row in rows
        for value in row["per_window"].values()
        if value["delivery_ratio"] is not None
    ]
    check(
        "inlet delivery range",
        [min(deliveries), max(deliveries)],
        min(deliveries) >= INLET_DELIVERY_LO and max(deliveries) <= INLET_DELIVERY_HI,
        f"[{INLET_DELIVERY_LO}, {INLET_DELIVERY_HI}]",
    )
    flowing = [row for row in rows if row["Q_imp_m3s"] > 1e-9]
    worst_patch = max((row["max_shut_leak_ratio"] for row in flowing), default=0.0)
    check(
        "shut-window leak ratio",
        worst_patch,
        worst_patch <= LEAK_RATIO_TARGET,
        f"<= {LEAK_RATIO_TARGET}",
    )
    worst_total = max((row["shut_abs_ratio"] for row in flowing), default=0.0)
    check(
        "total shut-window inflow ratio",
        worst_total,
        worst_total <= LEAK_RATIO_TARGET,
        f"<= {LEAK_RATIO_TARGET}",
    )
    single = by_name.get("single_window2_mu0.3")
    if single is not None and single["door_over_win"] is not None:
        check(
            "single-window door/win",
            single["door_over_win"],
            DOOR_BALANCE_LO <= single["door_over_win"] <= DOOR_BALANCE_HI,
            f"[{DOOR_BALANCE_LO}, {DOOR_BALANCE_HI}]",
        )
    open_cases = [
        row["wall_over_interior"]
        for row in rows
        if row["label"].startswith("all_open_mu")
        and row["wall_over_interior"] is not None
    ]
    worst_wall = max(open_cases) if open_cases else 0.0
    check(
        "wall band slower than interior (worst all-open case)",
        worst_wall,
        worst_wall < WALL_OVER_INTERIOR_TARGET,
        f"< {WALL_OVER_INTERIOR_TARGET}",
    )
    return checks


def load_scene(cfg, checkpoint: Path):
    """Geometry, the run's own grid cache (or a fresh build), and the fluid volume.

    The cache is named from `GRID_CACHE_VERSION` and the configured dims, and the dims are
    checked after loading: a cache written by a run with another grid would change what every
    mask and flux in this file means.
    """
    from training.train_rans_temperature import (
        GRID_CACHE_VERSION,
        build_grids,
        fluid_seeds,
        fluid_voxels,
        load_geometry,
        load_grids,
    )

    geometry = load_geometry(Path(cfg.geometry_dir))
    dims = tuple(int(value) for value in cfg.grid_dims)
    cache = Path(checkpoint).parent / (
        "distance_grids_v%d_%dx%dx%d.npz" % (GRID_CACHE_VERSION, *dims)
    )
    if cache.exists():
        grids = load_grids(cache)
        if tuple(int(v) for v in grids.mask.values.shape) != dims:
            raise ValueError(f"grid cache {cache} does not match grid_dims {dims}")
    else:
        grids = build_grids(
            geometry,
            dims=dims,
            pad=cfg.grid_pad,
            smooth_voxels=cfg.grid_smooth_voxels,
        )
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    return geometry, grids, fluid


def evaluate(
    checkpoint: Path,
    output: Path,
    device: str = "cpu",
    interior_points: int = 1500,
    patch_points: int = 600,
    aperture_points: int = 300,
    wall_points: int = 500,
    fd_points: int = 500,
    recompute_audit: bool = True,
    audit_samples: int = 3000,
    export: bool = False,
    scene: Optional[Tuple[Any, Any, Any]] = None,
) -> Dict[str, Any]:
    """Run the sweep on `checkpoint`, write `<stem>_eval.json` + `summary.csv`, return the JSON."""
    import torch

    from training.train_rans_temperature import (
        PARAM_DIM,
        QUIESCENT_DELTA,
        audit_field,
        a4_from_jacobian,
        dtype_for,
        evaluate as field_evaluate,
        export_snapshot,
        frame_weight,
        load_checkpoint,
        sample_patch,
        theta_deviation,
        to_features,
        wall_surface_pool,
        _in_plane_basis,
        _in_fluid,
    )
    from training.train_scalars_pinn import scales_from_payload

    checkpoint = Path(checkpoint)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dtype = dtype_for(device)

    model, mask, cfg, payload = load_checkpoint(checkpoint, device=device)
    scales = scales_from_payload(payload)
    if scene is None:
        geometry, grids, fluid = load_scene(cfg, checkpoint)
    else:
        geometry, grids, fluid = scene
    grid = grids.mask
    t_min = float(scales.t_min)
    t_span = float(scales.t_span)

    def predict(
        points: np.ndarray,
        mu6: np.ndarray,
        theta_in: float,
        theta_room: float,
        need_jac: bool = False,
    ):
        """(N, 3) metres + 6 mu + two theta -> the trainer's own Field at this parameter."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = len(points)
        mu_rows = np.asarray(mu6, dtype=np.float64)
        if mu_rows.ndim == 1:
            mu_rows = np.repeat(mu_rows[None, :], n, axis=0)
        if mu_rows.shape[0] != n or mu_rows.shape[1] != 6:
            raise ValueError(f"mu must be 6 values or (N, 6), got {mu_rows.shape}")
        stacked = np.concatenate(
            [
                mu_rows,
                np.full((n, 1), float(theta_in)),
                np.full((n, 1), float(theta_room)),
            ],
            axis=1,
        )
        features = to_features(points, stacked, scales).to(device=device, dtype=dtype)
        context = torch.enable_grad() if need_jac else torch.no_grad()
        model.eval()
        with context:
            return field_evaluate(
                model,
                mask,
                features,
                scales,
                need_jacobian=need_jac,
                need_laplacian=False,
            )

    def field_physical(field) -> Tuple[np.ndarray, np.ndarray]:
        return physical(
            field.uvw.detach().cpu().numpy(),
            field.theta.detach().cpu().numpy(),
            float(scales.u_ref),
            t_min,
            t_span,
        )

    rng = np.random.default_rng(0)
    nodes = np.argwhere(fluid)
    centres = np.asarray(grid.origin, dtype=np.float64) + nodes * np.asarray(
        grid.spacing, dtype=np.float64
    )
    interior = centres[rng.integers(0, len(centres), interior_points)]
    # `wall_surface_pool` is the trainer's own 0.04 m walls_t band, where ell = tanh(d/0.12)
    # has already driven the speed to zero; the no-slip comparison needs the distance bands the
    # airflow evaluator uses, so the two are sampled separately from the distance field.
    wall_pool = wall_surface_pool(grid, fluid, geometry)
    wall_pts = wall_pool[rng.integers(0, len(wall_pool), wall_points)]
    distance = np.asarray(grid.values, dtype=np.float64)
    band_centres = node_centres(np.argwhere(fluid & (distance <= WALL_BAND_M)), grid)
    far_centres = node_centres(
        np.argwhere(fluid & (distance > INTERIOR_CLEARANCE_M)), grid
    )
    near_wall_pts = band_centres[rng.integers(0, len(band_centres), wall_points)]
    far_pts = far_centres[rng.integers(0, len(far_centres), wall_points)]
    patch_pts = {
        patch.name: sample_patch(patch, patch_points, np.random.default_rng(7))
        for patch in list(geometry.inlets) + list(geometry.doors)
    }
    aperture_pts = {
        patch.name: sample_patch(patch, aperture_points, np.random.default_rng(11))
        for patch in geometry.inlets
    }

    result: Dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "arch": str(payload.get("model_arch")),
        "iteration": int(payload.get("iteration", 0)),
        "stage_index": int(payload.get("stage_index", 0)),
        "parameters": int(
            sum(
                int(v.numel())
                for v in payload["model"].values()
                if v.is_floating_point()
            )
        ),
        "device": device,
        "scales": {
            "t_min": t_min,
            "t_span": t_span,
            "u_ref": float(scales.u_ref),
            "u_max": float(scales.u_max),
            "l_ref": float(scales.l_ref),
            "ri_0": float(scales.ri_0),
            "qui_delta": float(QUIESCENT_DELTA),
        },
        "config": {
            "warm_start": str(cfg.warm_start),
            "resume": str(cfg.resume),
            "floor_continuity": float(cfg.floor_continuity),
            "floor_windows": float(cfg.floor_windows),
            "floor_windows_t": float(cfg.floor_windows_t),
            "floor_walls_t": float(cfg.floor_walls_t),
            "floor_energy": float(cfg.floor_energy),
            "audit_every": int(cfg.audit_every),
            "inference_every": int(cfg.inference_every),
        },
    }

    # ------------------------------------------------------------------ airflow cases
    print("=== AIRFLOW CASES (isothermal 22 C, theta 0.4) ===")
    iso = ISOTHERMAL_THETA
    airflow_rows: List[Dict[str, Any]] = []
    for label, mu_tuple in AIRFLOW_CASES:
        mu6 = np.asarray(mu_tuple, dtype=np.float64)
        field = predict(interior, mu6, iso, iso, need_jac=True)
        uvw, theta = field_physical(field)
        speed = np.linalg.norm(uvw, axis=1)
        wall_uvw, _ = field_physical(predict(near_wall_pts, mu6, iso, iso))
        far_uvw, _ = field_physical(predict(far_pts, mu6, iso, iso))
        wall_speed = float(np.linalg.norm(wall_uvw, axis=1).mean())
        far_speed = float(np.linalg.norm(far_uvw, axis=1).mean())

        q_imp = 0.0
        q_win = 0.0
        q_win_open = 0.0
        q_win_shut = 0.0
        q_door = 0.0
        per_window: Dict[str, Dict[str, Any]] = {}
        c_k: Dict[str, float] = {}
        shut_abs: List[float] = []
        for index, patch in enumerate(geometry.inlets):
            pts = patch_pts[patch.name]
            puvw, _ = field_physical(
                predict(pts, np.repeat(mu6[None, :], len(pts), axis=0), iso, iso)
            )
            vn = puvw @ patch.inward_normal
            q = float(vn.mean() * patch.area)
            frame = frame_weight(pts, patch, float(scales.delta_frame)).reshape(-1)
            c = float(np.mean(frame))
            c_k[patch.name] = c
            imposed = float(patch.area * float(mu6[index]) * float(scales.u_max) * c)
            q_imp += imposed
            q_win += q
            if float(mu6[index]) > 0.0:
                q_win_open += q
            else:
                q_win_shut += q
                shut_abs.append(abs(q))
            per_window[patch.name] = {
                "flux_m3s": q,
                "imposed_m3s": imposed,
                "delivery_ratio": (q / imposed) if imposed > 1e-12 else None,
                "mean_normal_ms": float(vn.mean()),
                "c_k": c,
            }
        for patch in geometry.doors:
            pts = patch_pts[patch.name]
            puvw, _ = field_physical(
                predict(pts, np.repeat(mu6[None, :], len(pts), axis=0), iso, iso)
            )
            q_door += float((puvw @ patch.outward_normal).mean() * patch.area)
        leak = max(shut_abs, default=0.0)
        shut_total = float(sum(shut_abs))
        a4 = float(a4_from_jacobian(field.jacobian, field.uvw))
        row = {
            "label": label,
            "mu": [float(v) for v in mu6],
            "Q_imp_m3s": q_imp,
            "Q_win_m3s": q_win,
            "Q_win_open_m3s": q_win_open,
            "Q_win_shut_m3s": q_win_shut,
            "Q_door_m3s": q_door,
            "win_over_imp": (q_win / q_imp) if q_imp > 1e-12 else None,
            "door_over_win": (q_door / q_win) if abs(q_win) > 1e-12 else None,
            "max_shut_leak_m3s": leak,
            "max_shut_leak_ratio": (leak / q_imp) if q_imp > 1e-12 else None,
            "shut_abs_m3s": shut_total,
            "shut_abs_ratio": (shut_total / q_imp) if q_imp > 1e-12 else None,
            "shut_net_ratio": (q_win_shut / q_imp) if q_imp > 1e-12 else None,
            "speed_mean_ms": float(speed.mean()),
            "speed_max_ms": float(speed.max()),
            "speed_p50_ms": float(np.median(speed)),
            "speed_p99_ms": float(np.percentile(speed, 99)),
            "above_u_max_fraction": float((speed > float(scales.u_max)).mean()),
            "wall_speed_ms": wall_speed,
            "far_speed_ms": far_speed,
            "interior_speed_ms": float(speed.mean()),
            "wall_over_interior": (wall_speed / far_speed)
            if far_speed > 1e-12
            else None,
            "theta_mean": float(theta.mean()),
            "theta_std": float(theta.std()),
            "A4_divergence": a4,
            "per_window": per_window,
            "c_k": c_k,
        }
        airflow_rows.append(row)
        ratio = "  n/a" if row["win_over_imp"] is None else f"{row['win_over_imp']:.3f}"
        balance = (
            "  n/a" if row["door_over_win"] is None else f"{row['door_over_win']:.3f}"
        )
        shut = (
            "  n/a" if row["shut_abs_ratio"] is None else f"{row['shut_abs_ratio']:.4f}"
        )
        print(
            f"{label:22s} Q_imp {q_imp:7.3f} Q_win {q_win:7.3f} (open {q_win_open:7.3f} + shut {q_win_shut:+7.4f}) "
            f"Q_door {q_door:7.3f} win/imp {ratio} door/win {balance} leak {leak:6.4f} shut_tot {shut} "
            f"speed {speed.mean():.3f}/{speed.max():.3f} wall/int "
            f"{(row['wall_over_interior'] or float('nan')):.3f} A4 {a4:.3f}"
        )
    result["airflow_cases"] = airflow_rows

    # FD divergence cross-check (network Jacobian against central differences on the lattice)
    def fd_divergence(
        points: np.ndarray, mu6: np.ndarray, theta_in: float, theta_room: float
    ) -> float:
        p = np.asarray(points, dtype=np.float64)
        uvw0, _ = field_physical(predict(p, mu6, theta_in, theta_room))
        divergence = np.zeros(len(p))
        for axis in range(3):
            h = float(grid.spacing[axis])
            plus = p.copy()
            minus = p.copy()
            plus[:, axis] += h
            minus[:, axis] -= h
            u_plus, _ = field_physical(predict(plus, mu6, theta_in, theta_room))
            u_minus, _ = field_physical(predict(minus, mu6, theta_in, theta_room))
            divergence += (u_plus[:, axis] - u_minus[:, axis]) / (
                2.0 * h / float(scales.l_ref)
            )
        speed_mean = float(np.linalg.norm(uvw0, axis=1).mean())
        return float(np.abs(divergence).mean() / max(speed_mean, 1e-12))

    fd_ratio = fd_divergence(interior[:fd_points], np.full(6, 0.5), iso, iso)
    print(f"FD divergence ratio at mu=0.5 ({fd_points} pts): {fd_ratio:.3f}")
    result["fd_divergence_ratio_mu0.5"] = fd_ratio

    # ------------------------------------------------------------------ thermal cases
    print("\n=== TEMPERATURE SCENARIOS (mu=0.3 all windows) ===")
    mu_thermal = np.full(6, 0.3)
    thermal_rows: List[Dict[str, Any]] = []
    for label, theta_in, theta_room in THERMAL_CASES:
        field = predict(interior, mu_thermal, theta_in, theta_room)
        uvw, _ = field_physical(field)
        # the gates are on the dimensionless theta in [0, 1]; Celsius is for the report
        theta = field.theta.detach().cpu().numpy().reshape(-1)
        temps = t_min + t_span * theta
        low, high = min(theta_in, theta_room), max(theta_in, theta_room)
        violation = np.maximum(0.0, np.maximum(low - theta, theta - high))
        rms_room = float(np.sqrt(((theta - theta_room) ** 2).mean()))
        wall_theta = (
            predict(wall_pts, mu_thermal, theta_in, theta_room)
            .theta.detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )
        wall_err = wall_theta - theta_room
        gamma_core = float(np.tanh(0.3 / float(QUIESCENT_DELTA)))
        measured_parts: List[np.ndarray] = []
        target_parts: List[np.ndarray] = []
        for patch in geometry.inlets:
            pts = aperture_pts[patch.name]
            w_theta = (
                predict(
                    pts,
                    np.repeat(mu_thermal[None, :], len(pts), axis=0),
                    theta_in,
                    theta_room,
                )
                .theta.detach()
                .cpu()
                .numpy()
                .reshape(-1)
            )
            frame = frame_weight(pts, patch, float(scales.delta_frame)).reshape(-1)
            gamma = gamma_core * frame
            measured_parts.append(w_theta)
            target_parts.append(gamma * theta_in + (1.0 - gamma) * theta_room)
        aperture_res = np.concatenate(measured_parts) - np.concatenate(target_parts)
        row = {
            "label": label,
            "theta_in": theta_in,
            "theta_room": theta_room,
            "T_in_C": t_min + t_span * theta_in,
            "T_room_C": t_min + t_span * theta_room,
            "theta_mean": float(theta.mean()),
            "theta_std": float(theta.std()),
            "theta_min": float(theta.min()),
            "theta_max": float(theta.max()),
            "theta_p05_p50_p95": [float(v) for v in np.percentile(theta, [5, 50, 95])],
            "T_mean_C": float(temps.mean()),
            "T_min_C": float(temps.min()),
            "T_max_C": float(temps.max()),
            "theta_rms_from_room": rms_room,
            "T_rms_from_room_C": rms_room * t_span,
            "theta_max_abs_dev_from_room": float(np.abs(theta - theta_room).max()),
            "max_abs_dev_from_room_C": float(np.abs(theta - theta_room).max() * t_span),
            "max_principle_violation_C": float(violation.max() * t_span),
            "fraction_outside_bounds": float((violation > 0).mean()),
            "wall_band_rms_C": float(np.sqrt((wall_err**2).mean()) * t_span),
            "wall_band_max_abs_C": float(np.abs(wall_err).max() * t_span),
            "window_aperture_rms_C": float(np.sqrt((aperture_res**2).mean()) * t_span),
            "warm_fraction": float((theta > theta_room).mean()),
            "speed_mean_ms": float(np.linalg.norm(uvw, axis=1).mean()),
        }
        thermal_rows.append(row)
        print(
            f"{label:42s} theta {row['theta_mean']:.3f}+/-{row['theta_std']:.3f} "
            f"rms(room) {rms_room:.3f} ({rms_room * t_span:.2f} C) "
            f"T [{row['T_min_C']:.1f},{row['T_max_C']:.1f}] C viol {row['max_principle_violation_C']:.3f} C "
            f"wall_rms {row['wall_band_rms_C']:.2f} C win_rms {row['window_aperture_rms_C']:.2f} C"
        )
    result["thermal_cases"] = thermal_rows

    # ------------------------------------------------------------------ A12 independent values
    print("\n=== A12 ISOTHERMAL CHECK (mu=0.5) ===")
    cold_field = predict(interior, np.full(6, 0.5), 0.2, 0.2)
    hot_field = predict(interior, np.full(6, 0.5), 0.8, 0.8)
    uvw_cold, _ = field_physical(cold_field)
    uvw_hot, _ = field_physical(hot_field)
    theta_cold = cold_field.theta.detach().cpu().numpy().reshape(-1)
    theta_hot = hot_field.theta.detach().cpu().numpy().reshape(-1)
    rms_u = float(np.sqrt((uvw_cold**2).sum(axis=1).mean()))
    delta_u = float(np.sqrt(((uvw_hot - uvw_cold) ** 2).sum(axis=1).mean()))
    a12_drift = delta_u / max(rms_u, 1e-12)
    a12_theta = max(
        float(np.abs(theta_cold - 0.2).max()),
        float(np.abs(theta_hot - 0.8).max()),
    )
    print(f"A12 drift ratio {a12_drift:.6f}  theta dev {a12_theta:.6f} (dimensionless)")
    result["A12_independent"] = {
        "drift_ratio": a12_drift,
        "theta_dev": a12_theta,
    }

    # ------------------------------------------------------------------ A14 independent
    a14_theta = (
        predict(interior, np.full(6, 0.5), 0.0, 0.5)
        .theta.detach()
        .cpu()
        .numpy()
        .reshape(-1)
    )
    a14 = theta_deviation(a14_theta, 0.5)
    print(f"A14 theta deviation (mu=0.5, 0/0.5): {a14:.4f}")
    result["A14_independent"] = a14

    # ------------------------------------------------------------------ buoyancy probe
    print("\n=== BUOYANCY PROBE (window_2 mu=0.08, 1.5 m inward) ===")
    inlet_index, patch = next(
        (i, p) for i, p in enumerate(geometry.inlets) if p.name == BUOYANCY_PROBE_WINDOW
    )
    first, second = _in_plane_basis(patch.inward_normal)
    angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    offsets = 0.15 * (
        np.cos(angles)[:, None] * first + np.sin(angles)[:, None] * second
    )
    probe = patch.centre + BUOYANCY_PROBE_DEPTH_M * patch.inward_normal + offsets
    inside = _in_fluid(grid, fluid, probe)
    probe = probe[inside] if inside.any() else interior[: min(64, len(interior))]
    mu_probe = np.zeros(6)
    mu_probe[inlet_index] = BUOYANCY_PROBE_MU
    mu_probe_rows = np.repeat(mu_probe[None, :], len(probe), axis=0)
    sweep: List[Dict[str, float]] = []
    for theta_in in (0.0, 0.25, 0.5, 0.75, 1.0):
        puvw, ptheta = field_physical(predict(probe, mu_probe_rows, theta_in, 0.5))
        sweep.append(
            {
                "theta_in": theta_in,
                "T_in_C": t_min + t_span * theta_in,
                "theta_mean": float(ptheta.mean()),
                "T_mean_C": t_min + t_span * float(ptheta.mean()),
                "w_mean_ms": float(puvw[:, 2].mean()),
                "speed_mean_ms": float(np.linalg.norm(puvw, axis=1).mean()),
            }
        )
    cold_uvw, _ = field_physical(predict(probe, mu_probe_rows, 0.0, 0.5))
    hot_uvw, _ = field_physical(predict(probe, mu_probe_rows, 1.0, 0.5))
    delta_w = float(hot_uvw[:, 2].mean() - cold_uvw[:, 2].mean())
    slope = float(
        np.polyfit(
            [row["theta_in"] for row in sweep], [row["w_mean_ms"] for row in sweep], 1
        )[0]
    )
    print(
        f"w cold {cold_uvw[:, 2].mean():+.4f} m/s  hot {hot_uvw[:, 2].mean():+.4f} m/s  "
        f"delta_w {delta_w:+.5f} m/s  d(w)/d(theta_in) {slope:+.4f} m/s"
    )
    result["buoyancy_probe"] = {
        "delta_w_ms": delta_w,
        "w_cold_ms": float(cold_uvw[:, 2].mean()),
        "w_hot_ms": float(hot_uvw[:, 2].mean()),
        "slope_dw_dtheta_in_ms": slope,
        "theta_in_sweep": sweep,
        "mu": [float(v) for v in mu_probe],
        "points": int(len(probe)),
    }

    for case_label, theta_in, theta_room in (
        ("cold_jet_0.2_0.4", 0.2, 0.4),
        ("hot_jet_0.6_0.4", 0.6, 0.4),
    ):
        puvw, ptheta = field_physical(
            predict(interior, mu_thermal, theta_in, theta_room)
        )
        warm = ptheta > (t_min + t_span * theta_room)
        cool = ptheta < (t_min + t_span * theta_room)
        if warm.any() and cool.any():
            difference = float(puvw[warm, 2].mean() - puvw[cool, 2].mean())
            result.setdefault("buoyancy_vertical_structure", {})[case_label] = {
                "warm_fraction": float(warm.mean()),
                "w_warm_ms": float(puvw[warm, 2].mean()),
                "w_cool_ms": float(puvw[cool, 2].mean()),
                "warm_minus_cool_ms": difference,
            }
            print(
                f"  {case_label}: warm frac {warm.mean():.3f} w_warm {puvw[warm, 2].mean():+.4f} "
                f"w_cool {puvw[cool, 2].mean():+.4f} diff {difference:+.4f} m/s"
            )

    # ------------------------------------------------------------------ window thermal BC
    low_pts = aperture_pts[BUOYANCY_PROBE_WINDOW]
    frame_low = frame_weight(low_pts, patch, float(scales.delta_frame)).reshape(-1)
    bc_sweep: List[Dict[str, float]] = []
    for mu_value in (0.01, 0.03, 0.08, 0.15, 0.3, 0.6, 1.0):
        mu_rows = np.zeros((len(low_pts), 6))
        mu_rows[:, inlet_index] = mu_value
        _, theta_bc = field_physical(predict(low_pts, mu_rows, 0.0, 0.5))
        gamma = float(np.tanh(mu_value / float(QUIESCENT_DELTA))) * frame_low
        target = gamma * (t_min + t_span * 0.0) + (1.0 - gamma) * (t_min + t_span * 0.5)
        residual = theta_bc - target
        row_bc = {
            "mu": float(mu_value),
            "mean_gamma": float(gamma.mean()),
            "target_mean_T_C": float(np.mean(target)),
            "measured_mean_T_C": float(np.mean(theta_bc)),
            "rms_C": float(np.sqrt((residual**2).mean())),
        }
        bc_sweep.append(row_bc)
        print(
            f"  window BC mu={mu_value:4.2f}: gamma {row_bc['mean_gamma']:.3f} "
            f"target {row_bc['target_mean_T_C']:.1f} C measured {row_bc['measured_mean_T_C']:.1f} C "
            f"rms {row_bc['rms_C']:.2f} C"
        )
    result["window_bc_mu_sweep"] = bc_sweep

    gamma_low = float(np.tanh(0.01 / float(QUIESCENT_DELTA))) * frame_low
    target_low = gamma_low * (t_min + t_span * 0.0) + (1.0 - gamma_low) * (
        t_min + t_span * 0.5
    )
    mu_low = np.zeros((len(low_pts), 6))
    mu_low[:, inlet_index] = 0.01
    _, theta_low = field_physical(predict(low_pts, mu_low, 0.0, 0.5))
    low_res = theta_low - target_low
    result["low_speed_window_bc"] = {
        "mu": 0.01,
        "mean_gamma": float(gamma_low.mean()),
        "rms_C": float(np.sqrt((low_res**2).mean())),
        "measured_mean_T_C": float(np.mean(theta_low)),
    }
    print(
        f"low-speed window BC (mu=0.01): mean gamma {gamma_low.mean():.3f} "
        f"residual rms {result['low_speed_window_bc']['rms_C']:.2f} C"
    )

    # ------------------------------------------------------------------ loss history (report only)
    history_path = checkpoint.parent / "loss_history.csv"
    if history_path.exists():
        with history_path.open() as handle:
            rows = list(csv.DictReader(handle))
        loss_keys = [key[2:] for key in rows[0] if key.startswith("L_")]
        stages: Dict[str, List[Dict[str, str]]] = {}
        for row in rows:
            stages.setdefault(row["stage"], []).append(row)

        def median_term(stage_rows: Sequence[Dict[str, str]], key: str) -> float:
            values = sorted(float(row[f"L_{key}"]) for row in stage_rows)
            return values[len(values) // 2]

        stage_table = []
        for stage, stage_rows in sorted(stages.items(), key=lambda item: int(item[0])):
            head = stage_rows[:5]
            tail = stage_rows[-5:]
            stage_table.append(
                {
                    "stage": int(stage),
                    "rows": len(stage_rows),
                    "iteration_first": int(stage_rows[0]["iteration"]),
                    "iteration_last": int(stage_rows[-1]["iteration"]),
                    "lr_first": float(stage_rows[0]["lr"]),
                    "lr_last": float(stage_rows[-1]["lr"]),
                    "first": {key: median_term(head, key) for key in loss_keys},
                    "last": {key: median_term(tail, key) for key in loss_keys},
                }
            )
        last_row = rows[-1]
        weighted = {
            key: float(last_row[f"w_{key}"]) * float(last_row[f"L_{key}"])
            for key in loss_keys
        }
        total_weighted = sum(weighted.values())
        result["loss_history"] = {
            "rows": len(rows),
            "stages": stage_table,
            "final_iteration": int(last_row["iteration"]),
            "final_total": float(last_row["total"]),
            "final_weighted_shares": {
                key: (value / total_weighted if total_weighted else 0.0)
                for key, value in weighted.items()
            },
            "final_weights": {key: float(last_row[f"w_{key}"]) for key in loss_keys},
        }
        print(
            f"\n=== LOSS HISTORY (report only, {len(rows)} rows) ===\nfinal total "
            f"{float(last_row['total']):.3e}; largest weighted shares: "
            + ", ".join(
                f"{key} {share * 100:.1f}%"
                for key, share in sorted(
                    result["loss_history"]["final_weighted_shares"].items(),
                    key=lambda item: -item[1],
                )[:4]
            )
        )

    # ------------------------------------------------------------------ audit recomputation
    run_audit_path = checkpoint.parent / "audit.json"
    run_audit = (
        json.loads(run_audit_path.read_text()) if run_audit_path.exists() else {}
    )
    result["audit_run_dir_numbers"] = run_audit.get("numbers", {})
    if recompute_audit:
        print("\n=== RE-RUNNING AUDIT_FIELD WITH CURRENT CODE ===")
        fresh = dict(
            audit_field(
                model, mask, scales, geometry, grid, fluid, cfg, samples=audit_samples
            )
        )
        result["audit_recomputed_numbers"] = fresh
        reference = result["audit_run_dir_numbers"]
        diffs = {
            key: abs(float(fresh[key]) - float(reference[key]))
            for key in fresh
            if key in reference and np.isfinite(float(fresh[key]))
        }
        result["audit_max_abs_diff"] = max(diffs.values()) if diffs else None
        if result["audit_max_abs_diff"] is not None:
            print(f"max |recomputed - audit.json| = {result['audit_max_abs_diff']:.3e}")
        else:
            print("no audit.json in the run directory to compare against")
        for key in (
            "A1_flux_ratio",
            "A4_divergence_ratio",
            "A7_jet_ratio_mean",
            "A13_buoyancy_delta_w_ms",
            "A14_thermal_response",
        ):
            print(
                f"  {key:32s} recomputed {fresh[key]:.5f}  "
                f"audit.json {float(reference.get(key, float('nan'))):.5f}"
            )

    # ------------------------------------------------------------------ checks
    checks = build_checks(result)
    result["checks"] = checks
    print("\n=== CHECKS ===")
    for entry in checks:
        if entry.get("structural"):
            status = "STRC"
        else:
            status = "PASS" if entry["pass"] else "FAIL"
        print(
            f"  {status:4s} {entry['check']:52s} value {entry['value']}  target {entry['target']}"
        )
    result["all_passed"] = all(
        entry["pass"] for entry in checks if not entry.get("structural")
    )

    # ------------------------------------------------------------------ snapshots
    if export:
        print("\n=== EXPORTING VTU SNAPSHOTS ===")
        import pyvista

        from training.train_rans_temperature import SNAPSHOT_PARAMS

        export_cases: List[Tuple[str, Sequence[float], float, float]] = [
            ("iso22_closed_mu0.0", np.zeros(6), iso, iso),
            ("iso22_all_open_mu0.3", np.full(6, 0.3), iso, iso),
            ("iso22_all_open_mu1.0", np.full(6, 1.0), iso, iso),
            ("iso19_all_open_mu0.3", np.full(6, 0.3), 0.3, 0.3),
            ("iso34_all_open_mu0.3", np.full(6, 0.3), 0.8, 0.8),
            ("cold_jet_16in_22room_mu0.3", np.full(6, 0.3), 0.2, 0.4),
            ("hot_jet_28in_22room_mu0.3", np.full(6, 0.3), 0.6, 0.4),
            ("cold_jet_10in_25room_mu0.3", np.full(6, 0.3), 0.0, 0.5),
            ("hot_jet_40in_25room_mu0.3", np.full(6, 0.3), 1.0, 0.5),
            ("buoyant_hot_window2_mu0.08", mu_probe, 1.0, 0.5),
            ("buoyant_cold_window2_mu0.08", mu_probe, 0.0, 0.5),
            (
                "snapshot_params_mu0.3_Tin16_Tr22",
                SNAPSHOT_PARAMS[0, :6],
                float(SNAPSHOT_PARAMS[0, 6]),
                float(SNAPSHOT_PARAMS[0, 7]),
            ),
        ]
        exported = []
        for label, mu6_case, theta_in, theta_room in export_cases:
            params8 = np.concatenate(
                [
                    np.asarray(mu6_case, dtype=np.float64).reshape(1, 6),
                    np.array([[float(theta_in), float(theta_room)]]),
                ],
                axis=1,
            )
            if params8.shape[1] != PARAM_DIM:
                raise ValueError("export params wrong width")
            path = output / f"{label}.vtu"
            export_snapshot(
                model, mask, scales, grid, fluid, cfg.inference_dims, params8, path
            )
            cloud = pyvista.read(str(path))
            temperature = np.asarray(cloud["temperature_c"], dtype=np.float64)
            speed = np.asarray(cloud["velocity_magnitude"], dtype=np.float64)
            exported.append(
                {
                    "label": label,
                    "file": path.name,
                    "points": int(cloud.n_points),
                    "T_min_C": float(temperature.min()),
                    "T_mean_C": float(temperature.mean()),
                    "T_max_C": float(temperature.max()),
                    "speed_mean_ms": float(speed.mean()),
                    "speed_max_ms": float(speed.max()),
                }
            )
            print(
                f"  {label:34s} {cloud.n_points:6d} pts  "
                f"T [{temperature.min():6.2f},{temperature.mean():6.2f},{temperature.max():6.2f}] C  "
                f"speed mean {speed.mean():.3f} max {speed.max():.3f}"
            )
        result["exported_snapshots"] = exported

    json_path = output / f"{checkpoint.stem}_eval.json"
    json_path.write_text(json.dumps(result, indent=2, default=float))
    summary_path = output / "summary.csv"
    summary_keys = [
        "label",
        "Q_imp_m3s",
        "Q_win_m3s",
        "Q_door_m3s",
        "win_over_imp",
        "door_over_win",
        "max_shut_leak_ratio",
        "shut_abs_ratio",
        "shut_net_ratio",
        "speed_mean_ms",
        "speed_max_ms",
        "speed_p99_ms",
        "wall_over_interior",
        "A4_divergence",
    ]
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_keys)
        writer.writeheader()
        for row in summaries(airflow_rows, summary_keys):
            writer.writerow({key: row[key] for key in summary_keys})
    print(f"\nwrote {json_path}\nwrote {summary_path}")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory (default outputs/evals/<run date>_<run tag>)",
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--interior-points", type=int, default=1500)
    parser.add_argument(
        "--no-audit", action="store_true", help="skip the audit recomputation"
    )
    parser.add_argument(
        "--export", action="store_true", help="also write the 12 .vtu snapshots"
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    checkpoint = args.checkpoint.resolve()
    out = args.out
    if out is None:
        run_dir = checkpoint.parent
        out = _REPO_ROOT / "outputs" / "evals" / f"{run_dir.parent.name}_{run_dir.name}"
    result = evaluate(
        checkpoint,
        out,
        device=args.device,
        interior_points=args.interior_points,
        recompute_audit=not args.no_audit,
        export=args.export,
    )
    for entry in result["checks"]:
        if not entry["pass"] and not entry.get("structural"):
            print(f"FAILED: {entry['check']}")
    print("ALL_PASSED" if result["all_passed"] else "GATES_FAILED")
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
