# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Inference for the time-induced openings family (12), with a prediction series and the usual exports.

Family 12 changed the network, not the contract: 40 named columns in, 7 channels out, and the loader in
``inference/10_inference_openings_occupancy.py`` already dispatches on ``model_config["time_induced"]``.
There is therefore one loader, one feature assembly and one grid exporter in this repo, and this script
borrows them instead of forking 800 lines of subtle scaling and layout code. Everything that reads a
checkpoint comes from the sibling exporter; the new capability is ``--series``.

``--series out.csv`` writes what the training log and the twin's ``/predict/series`` return, but offline:

    time_s,point,co2_ppm,temperature_c,humidity_ratio

one row per point per time step, ``point`` being ``probe_0`` … ``probe_8`` plus ``room_mean`` (the
unweighted mean over a fixed interior lattice). Times run 0, 50, … ``t_max``, which is the cadence the
station network reports at. The four value columns are the same ones the audit and the measurements
comparison judge, so a series can be plotted against the measured CSV as it is.

``--occupants``, ``--checkpoint``, ``--resolution``, ``--slice`` and the VTU/PNG output are the
sibling's, unchanged: a window velocity of 0 is a CLOSED window, and the door outlet is derived from the
window inflow with the checkpoint's own ``door_discharge``, exactly as the trainer derives it, so the
scenario a reviewer types cannot contradict the physics the run was trained on.
"""

import argparse
import importlib.util
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from training.old_protocols.openings_inputs import probe_names  # noqa: E402

SERIES_STEP_SECONDS = 50.0
ROOM_MEAN_CELLS = 8


def load_exporter():
    """Load the 40-column exporter by path: its name starts with a digit, so it is not importable."""
    path = os.path.join(REPO_ROOT, "inference", "10_inference_openings_occupancy.py")
    spec = importlib.util.spec_from_file_location("inference_openings", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def opening_area(bounds: List[List[float]]) -> float:
    """Total opening area from the bodies' bounds, the same convention the audit uses."""
    return sum((b[1] - b[0]) * (b[5] - b[4]) for b in bounds)


def room_mean_lattice(bounds, cells: int) -> np.ndarray:
    """Cell centres of a ``cells**3`` lattice: a deterministic volume average, not a random subsample."""
    x_min, x_max, y_min, y_max, z_min, z_max = (float(value) for value in bounds)

    def axis(low: float, high: float) -> np.ndarray:
        return low + (np.arange(cells) + 0.5) * (high - low) / cells

    grid = np.stack(
        np.meshgrid(axis(x_min, x_max), axis(y_min, y_max), axis(z_min, z_max), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    return grid.astype(np.float32)


def series_points(metadata: Dict, probe_count: int) -> Tuple[List[str], np.ndarray]:
    """The nine probe positions plus the room mean, which no probe measures on its own."""
    probes = np.asarray(metadata["probe_positions"], dtype=np.float32)[:probe_count]
    if probes.shape[0] != probe_count:
        raise ValueError(
            f"the checkpoint declares {probe_count} probes but stores {probes.shape[0]} positions"
        )
    names = [f"probe_{index}" for index in range(probe_count)]
    bounds = [float(value) for value in metadata["bounds"]]
    lattice = room_mean_lattice(bounds, ROOM_MEAN_CELLS)
    return names + ["room_mean"], np.vstack([probes, lattice]).astype(np.float32)


def predict_series(exporter, model, metadata: Dict, layout: List[str], scaling, scenario: Dict,
                   times: np.ndarray, probe_count: int, device) -> List[Tuple[str, np.ndarray]]:
    """One (point, times) block per point: probes at their own row, the mean over the lattice rows."""
    names, points = series_points(metadata, probe_count)
    rows = [
        exporter.predict_in_batches(
            model,
            exporter.build_features(
                points, float(when), scenario["probes"], scenario["window_velocity"],
                scenario["door_velocity"], layout, scaling=scaling, people=scenario["people"],
            ),
            device,
        )
        for when in times
    ]
    stacked = np.stack(rows)  # (time, point, channel)
    blocks = [(name, stacked[:, index, :]) for index, name in enumerate(names[:-1])]
    blocks.append(("room_mean", stacked[:, probe_count:, :].mean(axis=1)))
    return blocks


def write_series(path: str, times: np.ndarray, blocks: List[Tuple[str, np.ndarray]]) -> None:
    """Long format: one row per point per time, in the columns the audits already speak."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("time_s,point,co2_ppm,temperature_c,humidity_ratio\n")
        for name, values in blocks:
            for when, row in zip(times, values):
                handle.write(
                    f"{float(when):.1f},{name},{float(row[4]):.3f},{float(row[5]):.4f},"
                    f"{float(row[6]):.6f}\n"
                )
    print(f"wrote {len(times) * len(blocks)} rows to {path}")


def main() -> None:
    exporter = load_exporter()
    parser = argparse.ArgumentParser(
        description="Inference for a time-induced openings PINN: a prediction series plus the exports."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to a trained checkpoint (.pth).")
    parser.add_argument(
        "--occupants", type=int, default=None,
        help="People in the room, 0-60. Required when the checkpoint takes n_people.",
    )
    parser.add_argument(
        "--window-velocities", type=float, nargs="+", default=None,
        help="One velocity per window in m/s; 0 means CLOSED.",
    )
    parser.add_argument(
        "--door-velocities", type=float, nargs="+", default=None,
        help="Outlet velocity per door (one value expands; derived from the windows when omitted).",
    )
    parser.add_argument("--probe-co2", type=float, nargs="+", default=None,
                        help="Probe CO2 in ppm: nine values or one for all nine.")
    parser.add_argument("--probe-temperature", type=float, nargs="+", default=None,
                        help="Probe temperature in degC: nine values or one for all nine.")
    parser.add_argument("--probe-humidity", type=float, nargs="+", default=None,
                        help="Probe relative humidity 0-100: nine values or one for all nine.")
    parser.add_argument("--time", type=float, default=300.0, help="Time of the exported snapshot (300).")
    parser.add_argument("--resolution", type=int, default=40, help="Grid resolution (40).")
    parser.add_argument("--slice", action="store_true", help="Also export a 2D PNG slice.")
    parser.add_argument("--slice-z", type=float, default=1.10, help="Height of the slice (1.10 m).")
    parser.add_argument("--series", type=str, default=None,
                        help="Also write the prediction series to this CSV path.")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: <checkpoint directory>/inference_series).")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args()

    device = exporter.select_device(args.device)
    model, metadata = exporter.load_model(args.checkpoint, device)
    layout = exporter.layout_of(metadata, int(model.in_features))

    num_windows = int(metadata.get("num_windows", 0))
    num_doors = int(metadata.get("num_doors", 0))
    probe_count = len(probe_names(layout, "co2"))
    if num_windows < 1 or num_doors < 1 or probe_count < 1:
        raise ValueError(
            f"checkpoint metadata looks incomplete: num_windows={num_windows}, "
            f"num_doors={num_doors}, probes={probe_count}"
        )
    family = str(metadata.get("model_family") or "unknown family")
    iteration = int(metadata.get("iteration") or 0)
    t_max = float(metadata.get("t_max", 300.0))
    if not 0.0 <= args.time <= t_max:
        raise ValueError(f"--time {args.time} is outside the checkpoint's horizon [0, {t_max}]")

    people = None
    if "n_people" in layout:
        if args.occupants is None:
            raise ValueError(
                "this checkpoint takes n_people: pass --occupants N (the trainer sampled "
                f"{metadata.get('n_people_range', [0, 60])})"
            )
        people = float(args.occupants)

    for values, count, name in (
        (args.window_velocities, num_windows, "window velocities"),
        (args.door_velocities, num_doors, "door velocities"),
        (args.probe_co2, probe_count, "probe CO2 values"),
        (args.probe_temperature, probe_count, "probe temperatures"),
        (args.probe_humidity, probe_count, "probe humidities"),
    ):
        exporter.validate_count(values, count, name)

    v_min = float(metadata.get("v_min", 0.0))
    v_max = float(metadata.get("v_max", 5.0))
    window_velocity = exporter._expand(args.window_velocities, num_windows, "window velocities", 1.0)
    if args.door_velocities is None:
        # The trainer's relation: the windows admit the air and the doors discharge it through their
        # effective area. Deriving it here means the default scenario is physical, not two guesses.
        discharge = float(metadata.get("door_discharge", 1.0))
        door_area = opening_area(metadata["door_bounds"])
        window_areas = np.array(
            [(b[1] - b[0]) * (b[5] - b[4]) for b in metadata["window_bounds"]], dtype=np.float32
        )
        door_flow = float((np.clip(window_velocity, v_min, v_max) * window_areas).sum())
        speed = door_flow / max(discharge * door_area, 1e-9)
        door_velocity = np.full(num_doors, min(speed, v_max), dtype=np.float32)
        print(f"doors derived from the windows: {float(door_velocity[0]):.3f} m/s each")
    else:
        door_velocity = exporter._expand(args.door_velocities, num_doors, "door velocities", 0.5)

    t_ambient = float(metadata.get("t_ambient", 21.0))
    probes = {
        "co2": exporter._expand(args.probe_co2, probe_count, "probe CO2 values", 700.0),
        "temperature": exporter._expand(args.probe_temperature, probe_count, "probe temperatures", t_ambient),
        "humidity": exporter._expand(args.probe_humidity, probe_count, "probe humidities", 45.0),
    }
    scenario = {
        "probes": probes,
        "window_velocity": np.asarray(window_velocity, dtype=np.float32),
        "door_velocity": np.asarray(door_velocity, dtype=np.float32),
        "people": people,
    }
    scaling = exporter.scaling_from(metadata, layout)
    bounds = exporter.bounds_from(metadata if "bounds" in metadata else {})
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)), "inference_series"
    )
    os.makedirs(output_dir, exist_ok=True)

    print(
        f"checkpoint: {family}, iteration {iteration}, {num_windows} windows, {num_doors} doors, "
        f"{probe_count} probes | people={people} | windows={np.round(window_velocity, 2).tolist()} "
        f"doors={np.round(door_velocity, 2).tolist()}"
    )

    if args.series:
        times = np.arange(0.0, t_max + 1e-6, SERIES_STEP_SECONDS)
        blocks = predict_series(
            exporter, model, metadata, layout, scaling, scenario, times, probe_count, device
        )
        write_series(args.series, times, blocks)

    exporter.export_snapshot(
        model=model,
        bounds=bounds,
        layout=layout,
        t_eval=args.time,
        probes=probes,
        window_velocity=window_velocity,
        door_velocity=door_velocity,
        device=device,
        output_vtu=os.path.join(output_dir, f"snapshot_t_{args.time:.1f}s.vtu"),
        resolution=args.resolution,
        scaling=scaling,
        people=people,
        iteration=iteration,
        family=family,
    )
    if args.slice:
        exporter.plot_2d_slice(
            model=model,
            bounds=bounds,
            layout=layout,
            t_eval=args.time,
            probes=probes,
            window_velocity=window_velocity,
            door_velocity=door_velocity,
            device=device,
            output_png=os.path.join(output_dir, f"slice_t_{args.time:.1f}s.png"),
            z_eval=args.slice_z,
            resolution=max(args.resolution, 80),
            scaling=scaling,
            people=people,
            iteration=iteration,
            family=family,
        )


if __name__ == "__main__":
    main()