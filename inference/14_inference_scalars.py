"""Autoregressive 5-minute scalar rollout from an airflow checkpoint + a scalar checkpoint.

    .venv/bin/python inference/14_inference_scalars.py \
      --flow-checkpoint outputs/2026-12-15/rans_temperature/model_final.pth \
      --scalars-checkpoint outputs/2026-12-15/scalars_pinn/model_final.pth \
      --sensors-json sensors.json \
      --window-velocities 1.2 1.2 0 0 1.2 0 \
      --outdoor-co2 420 --outdoor-temp 16 --outdoor-rh 45 \
      --people 15,15,25 --resolution 24 --output-dir rollout/

``sensors.json`` maps the nine names in ``SENSOR_NAMES`` to
``{"co2_ppm": ..., "temp_c": ..., "rh_pct": ...}``.

Writes ``predictions.csv`` (probe series + room mean per 5-minute step),
``fields.npz`` (points, u/v/w m/s, temperature_c, co2_dry_ppm, co2_wet_ppm,
x_h2o, rh_pct per step) and ``manifest.json`` (checkpoints, fingerprints, settings).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from training.train_rans_temperature import load_geometry
from training.train_scalars_pinn import (
    ANCHOR_COORDS_M,
    DELTA_T_C,
    SENSOR_COORDS_M,
    SENSOR_NAMES,
    T_MIN_C,
    FrozenFlowBackbone,
    InitialFieldBasis,
    ModuleAReconstructor,
    build_conditioning_vectors,
    co2_wet_from_dry,
    load_scalar_checkpoint,
    prior_delta_vent,
    rh_to_xh2o_np,
    scalar_field_with_prior,
    xh2o_to_rh,
)


def assert_flow_matches(payload: dict, flow_fingerprint: str) -> None:
    """Refuse a scalar checkpoint trained on another airflow checkpoint."""
    recorded = str(payload.get("flow", {}).get("sha256", ""))
    if recorded != flow_fingerprint:
        raise ValueError(
            "flow/scalar checkpoint mismatch: scalar records "
            f"{recorded!r}, supplied airflow checkpoint has {flow_fingerprint!r}"
        )


def load_pair(flow_checkpoint: Path, scalars_checkpoint: Path, device: str = "cpu"):
    flow = FrozenFlowBackbone(flow_checkpoint, device=device)
    model, cfg, basis, payload = load_scalar_checkpoint(
        scalars_checkpoint, device=device
    )
    assert_flow_matches(payload, flow.fingerprint)
    return flow, model, cfg, basis, payload


def room_lattice(
    bounds: Sequence[float], resolution: int, inset: float = 0.05
) -> np.ndarray:
    """Uniform 3-D lattice inside the room bounding box (x0,x1,y0,y1,z0,z1)."""
    xs = np.linspace(
        float(bounds[0]) + inset, float(bounds[1]) - inset, int(resolution)
    )
    ys = np.linspace(
        float(bounds[2]) + inset, float(bounds[3]) - inset, int(resolution)
    )
    zs = np.linspace(
        float(bounds[4]) + inset, float(bounds[5]) - inset, int(resolution)
    )
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.stack([gx, gy, gz], axis=-1).reshape(-1, 3).astype(np.float64)


@torch.no_grad()
def predict_room_horizon(
    sensor_readings: dict[str, dict[str, float]],
    window_velocities_ms: Sequence[float],
    outdoor: dict[str, float],
    people_schedule: Sequence[int],
    query_coords_m: np.ndarray,
    module_a: ModuleAReconstructor,
    flow: FrozenFlowBackbone,
    scalar_model: torch.nn.Module,
    basis: InitialFieldBasis,
    window_areas_m2: np.ndarray,
    device: str = "cpu",
) -> list[dict[str, object]]:
    """Chain 5-minute steps; each step's t=300 s field seeds the next step's t=0.

    The flow backbone's ``theta_room`` is re-derived from the current anchor-mean
    temperature at every step.
    """
    dtype = next(scalar_model.parameters()).dtype
    dev = torch.device(device)
    centre = np.asarray(basis.centre, dtype=np.float64)
    l_ref = float(basis.l_ref)
    mu = np.clip(
        np.asarray(window_velocities_ms, dtype=np.float64) / flow.scales.u_max,
        0.0,
        1.0,
    )
    if mu.shape != (6,):
        raise ValueError(f"expected 6 window velocities, got {mu.shape[0]}")
    theta_in = (float(outdoor["temp_c"]) - T_MIN_C) / DELTA_T_C
    coeffs = module_a.fit(sensor_readings)
    x_in_np = float(rh_to_xh2o_np(float(outdoor["temp_c"]), float(outdoor["rh_pct"])))
    x_tilde_q = torch.as_tensor(
        (query_coords_m - centre) / l_ref, dtype=dtype, device=dev
    )
    x_tilde_a = torch.as_tensor(
        (ANCHOR_COORDS_M - centre) / l_ref, dtype=dtype, device=dev
    )
    phi0_q = torch.as_tensor(
        module_a.evaluate(coeffs, query_coords_m), dtype=dtype, device=dev
    )
    phi0_a = torch.as_tensor(
        module_a.evaluate(coeffs, ANCHOR_COORDS_M), dtype=dtype, device=dev
    )
    areas = torch.as_tensor(window_areas_m2, dtype=dtype, device=dev)
    mu_t = (
        torch.as_tensor(mu, dtype=dtype, device=dev)
        .unsqueeze(0)
        .expand(query_coords_m.shape[0], -1)
    )
    phi_in = torch.as_tensor(
        [float(outdoor["co2_ppm"]), x_in_np, float(outdoor["temp_c"])],
        dtype=dtype,
        device=dev,
    )
    results: list[dict[str, object]] = []
    for step_index, n_people in enumerate(people_schedule):
        n_tensor = torch.tensor([float(n_people)], dtype=dtype, device=dev)
        c_amb = torch.tensor([float(outdoor["co2_ppm"])], dtype=dtype, device=dev)
        t_in = torch.tensor([float(outdoor["temp_c"])], dtype=dtype, device=dev)
        x_in_t = torch.tensor([x_in_np], dtype=dtype, device=dev)
        mus_t = torch.as_tensor(mu, dtype=dtype, device=dev).reshape(1, 6)
        cond = build_conditioning_vectors(
            n_tensor,
            mus_t,
            c_amb,
            t_in,
            x_in_t,
            phi0_a.unsqueeze(0),
            areas,
        )[0]
        delta_vent = prior_delta_vent(
            phi_in, torch.as_tensor(coeffs, dtype=dtype, device=dev)
        )
        theta_room = (float(phi0_a[:, 2].mean()) - T_MIN_C) / DELTA_T_C
        n_q = query_coords_m.shape[0]
        tau_one_q = torch.ones((n_q, 1), dtype=dtype, device=dev)
        pred_q, _, _, _ = scalar_field_with_prior(
            scalar_model,
            x_tilde_q,
            tau_one_q,
            cond.unsqueeze(0).expand(n_q, -1),
            phi0_q,
            delta_vent,
            mu_t,
            torch.full((n_q, 1), theta_in, dtype=dtype, device=dev),
            torch.full((n_q, 1), theta_room, dtype=dtype, device=dev),
            deriv_order=0,
        )
        n_a = ANCHOR_COORDS_M.shape[0]
        mu_t_a = (
            torch.as_tensor(mu, dtype=dtype, device=dev).unsqueeze(0).expand(n_a, -1)
        )
        tau_one_a = torch.ones((n_a, 1), dtype=dtype, device=dev)
        next_phi0_a, _, _, _ = scalar_field_with_prior(
            scalar_model,
            x_tilde_a,
            tau_one_a,
            cond.unsqueeze(0).expand(n_a, -1),
            phi0_a,
            delta_vent,
            mu_t_a,
            torch.full((n_a, 1), theta_in, dtype=dtype, device=dev),
            torch.full((n_a, 1), theta_room, dtype=dtype, device=dev),
            deriv_order=0,
        )
        u_flow, _, _ = flow.query(
            x_tilde_q,
            mu_t,
            torch.full((query_coords_m.shape[0], 1), theta_in, dtype=dtype, device=dev),
            torch.full(
                (query_coords_m.shape[0], 1), theta_room, dtype=dtype, device=dev
            ),
        )
        rh = xh2o_to_rh(pred_q[:, 2:3], pred_q[:, 1:2])
        results.append(
            {
                "time_s": float((step_index + 1) * 300.0),
                "coords_m": query_coords_m,
                "co2_dry_ppm": pred_q[:, 0].cpu().numpy(),
                "co2_wet_ppm": co2_wet_from_dry(pred_q[:, 0], pred_q[:, 1])
                .cpu()
                .numpy(),
                "x_h2o": pred_q[:, 1].cpu().numpy(),
                "temp_c": pred_q[:, 2].cpu().numpy(),
                "rh_pct": rh[:, 0].cpu().numpy(),
                "velocity_ms": u_flow.cpu().numpy(),
            }
        )
        phi0_q = pred_q
        phi0_a = next_phi0_a
    return results


def write_outputs(
    results: list[dict[str, object]],
    sensor_coords_m: np.ndarray,
    output_dir: Path,
    manifest: dict[str, object],
    room_mean_points: int,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = ["time_s,point,co2_dry_ppm,co2_wet_ppm,temp_c,rh_pct,x_h2o"]
    arrays: dict[str, np.ndarray] = {}
    for step in results:
        coords = np.asarray(step["coords_m"], dtype=np.float64)
        pred = np.stack(
            [
                step["co2_dry_ppm"],
                step["co2_wet_ppm"],
                step["temp_c"],
                step["rh_pct"],
                step["x_h2o"],
            ],
            axis=1,
        )
        for name, point in zip(SENSOR_NAMES, sensor_coords_m):
            nearest = int(np.argmin(np.linalg.norm(coords - np.asarray(point), axis=1)))
            row = pred[nearest]
            lines.append(
                f"{step['time_s']:.0f},{name},{row[0]:.4f},{row[1]:.4f},{row[2]:.4f},"
                f"{row[3]:.4f},{row[4]:.6f}"
            )
        mean = pred[: int(room_mean_points)].mean(axis=0)
        lines.append(
            f"{step['time_s']:.0f},room_mean,{mean[0]:.4f},{mean[1]:.4f},"
            f"{mean[2]:.4f},{mean[3]:.4f},{mean[4]:.6f}"
        )
        step_name = f"t{int(step['time_s'])}"
        arrays[f"{step_name}_coords_m"] = np.asarray(coords, dtype=np.float32)
        arrays[f"{step_name}_velocity_ms"] = np.asarray(
            step["velocity_ms"], dtype=np.float32
        )
        arrays[f"{step_name}_temperature_c"] = np.asarray(
            step["temp_c"], dtype=np.float32
        )
        arrays[f"{step_name}_co2_dry_ppm"] = np.asarray(
            step["co2_dry_ppm"], dtype=np.float32
        )
        arrays[f"{step_name}_co2_wet_ppm"] = np.asarray(
            step["co2_wet_ppm"], dtype=np.float32
        )
        arrays[f"{step_name}_rh_pct"] = np.asarray(step["rh_pct"], dtype=np.float32)
    (output_dir / "predictions.csv").write_text("\n".join(lines) + "\n")
    np.savez_compressed(output_dir / "fields.npz", **arrays)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str)
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow-checkpoint", type=Path, required=True)
    parser.add_argument("--scalars-checkpoint", type=Path, required=True)
    parser.add_argument("--sensors-json", type=Path, required=True)
    parser.add_argument("--window-velocities", type=float, nargs=6, required=True)
    parser.add_argument("--outdoor-co2", type=float, default=420.0)
    parser.add_argument("--outdoor-temp", type=float, default=16.0)
    parser.add_argument("--outdoor-rh", type=float, default=50.0)
    parser.add_argument("--people", default="0")
    parser.add_argument("--resolution", type=int, default=24)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args(argv)
    flow, model, cfg, basis, payload = load_pair(
        args.flow_checkpoint, args.scalars_checkpoint, device=args.device
    )
    readings = json.loads(args.sensors_json.read_text())
    missing = [name for name in SENSOR_NAMES if name not in readings]
    if missing:
        raise SystemExit(f"sensors json is missing: {missing}")
    people = [int(part) for part in str(args.people).split(",") if part.strip()]
    if not people:
        raise SystemExit("--people needs at least one headcount")
    geometry = load_geometry(cfg.geometry_dir)
    module_a = ModuleAReconstructor(basis)
    lattice = room_lattice(geometry.bounds, args.resolution)
    coords = np.vstack([lattice, SENSOR_COORDS_M])
    results = predict_room_horizon(
        readings,
        args.window_velocities,
        {
            "co2_ppm": args.outdoor_co2,
            "temp_c": args.outdoor_temp,
            "rh_pct": args.outdoor_rh,
        },
        people,
        coords,
        module_a,
        flow,
        model,
        basis,
        np.array([patch.area for patch in geometry.inlets]),
        device=args.device,
    )
    manifest = {
        "flow_checkpoint": str(args.flow_checkpoint),
        "scalars_checkpoint": str(args.scalars_checkpoint),
        "flow_sha256": flow.fingerprint,
        "scalars_arch": payload["model_arch"],
        "window_velocities_ms": args.window_velocities,
        "outdoor": {
            "co2_ppm": args.outdoor_co2,
            "temp_c": args.outdoor_temp,
            "rh_pct": args.outdoor_rh,
        },
        "people_schedule": people,
        "resolution": args.resolution,
        "data_free": True,
    }
    write_outputs(
        results,
        SENSOR_COORDS_M,
        args.output_dir,
        manifest,
        room_mean_points=len(lattice),
    )
    print(f"wrote {len(results)} steps to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
