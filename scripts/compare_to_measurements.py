#!/usr/bin/env python
"""Judge a checkpoint against the room's own measurements, not only against its own equations.

The audit answers "does this field solve the equations". This answers the other question: given the
state the sensors recorded, does the room's CO2 behave the way the room actually behaved? The measured
CO2 decays the sensors logged are the only ground truth there is, so a model that satisfies every PDE
gate while refusing to move is caught here and nowhere else.

Read-only. It reads the one-week CSV the station network wrote, cuts 300 s slices out of it at random
(stratified over the measured CO2 range, fixed seed), and compares the model's 300 s change against the
measured one. Nothing under `outputs/` is touched unless ``--json`` points there.

    .venv/bin/python scripts/compare_to_measurements.py outputs/.../model_checkpoint_20000.pth
    .venv/bin/python scripts/compare_to_measurements.py CKPT.pth --csv data/....csv --slices 20 --json /tmp/c.json

Conventions, each of which was a wrong answer first:

  G              (44.01 / 24.05) * 1e-6 = 1.83e-3 g m-3 ppm-1. Molar volume at 20 degC is 24.05 L/mol,
                 so 1 ppm = 1.83 mg/m3. (44.01 / 0.02405e-6 is 1.83e9, which is not a concentration.)
  inlet          the outdoor concentration, 420 ppm by default (`--outdoor-co2`): the level a decay
                 falls toward, and what an open window admits. The window sensors sit 70 cm inside the
                 glass, so they read room air until the opening is actually moving air; feeding that
                 back in as the inlet would leave the model nothing to decay toward and turn a 5 ppm
                 wobble into a time constant of seconds. A slice whose room is at or below the outdoor
                 level is skipped: it is not a decay.
  tau            k = -ln(max(C_end - C_out, eps) / (C0 - C_out)) / 300 s, inverted to tau = 1/k. tau is
                 the time constant; the half-life is tau * ln 2 and is not what this compares.
  probes         nine values in checkpoint order: probe_0 = station 9, window_1..6 = stations 1..6, and
                 the two door probes have no station, so they take the centre value.
  velocity       `pav1015v_velocity_m_s` is a magnitude; the layout owns the direction. abs(), clamped
                 into the checkpoint's [v_min, v_max]. The door speeds are derived from the window flow
                 with the checkpoint's own `door_discharge`, exactly as the trainer derives them.
  occupancy      N = (V dC/dt + Q (C - inlet)) / (S / G), with S = 0.010 g/s of CO2 per person,
                 V the checkpoint's room volume and Q = k * V; clipped to [0, 60] and rounded, because
                 the trainer samples integer counts.
  mapping        station k = window_k (k = 1..6), station 9 = probe_0, no station for either door.
  acceptance     0.5 < tau_model / tau_measured < 2.0. Outside it the exit status is 1.
"""

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from training.openings_inputs import probe_names  # noqa: E402

SLICE_SECONDS = 300.0
BIN_SECONDS = 60.0
# (44.01 g/mol) / (24.05 L/mol) = 1.83 g/m3 per 1000 ppm, i.e. per ppm: 1.83e-3 g m-3 ppm-1.
GRAMS_PER_PPM_M3 = (44.01 / 24.05) * 1e-6
CO2_SOURCE_G_S = 0.010
CENTRE_STATION = 9
WINDOW_STATIONS = (1, 2, 3, 4, 5, 6)
ACCEPTANCE = (0.5, 2.0)
# (seconds since the first sample, CO2 ppm, temperature degC, humidity %RH, speed m/s or None)
Sample = Tuple[float, float, float, float, Optional[float]]


def load_inference_module():
    """Load the 40-column exporter by path: its name starts with a digit, so it is not importable."""
    path = os.path.join(REPO_ROOT, "inference", "10_inference_openings_occupancy.py")
    spec = importlib.util.spec_from_file_location("inference_openings", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- measurements


def read_stations(path: str) -> Dict[int, List[Sample]]:
    """station_id -> [(seconds since the first sample, co2, temperature, humidity, speed)], sorted.

    Standard library only: the training venv has no pandas, and a 3.8 MB file of nine columns does not
    need one. A row with an empty CO2, temperature or humidity is skipped rather than imputed; the speed
    is optional because the centre station carries no anemometer, and a window with no reading is
    treated as shut.
    """
    samples: Dict[int, List[Sample]] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        raw: List[Tuple[datetime, int, float, float, float, Optional[float]]] = []
        for row in reader:
            try:
                when = datetime.fromisoformat(row["time"].strip())
                co2 = float(row["scd41_co2_ppm"])
                temperature = float(row["scd41_temperature_c"])
                humidity = float(row["scd41_humidity_pct"])
            except (KeyError, TypeError, ValueError):
                continue
            try:
                speed: Optional[float] = float(row["pav1015v_velocity_m_s"])
            except (KeyError, TypeError, ValueError):
                speed = None
            raw.append((when, int(row["station_id"]), co2, temperature, humidity, speed))
    if not raw:
        raise ValueError(f"no usable rows in {path}")
    start = min(entry[0] for entry in raw)
    for when, station, co2, temperature, humidity, speed in raw:
        samples.setdefault(station, []).append(
            ((when - start).total_seconds(), co2, temperature, humidity, speed)
        )
    for station in samples:
        samples[station].sort()
    return samples


def nearest(
    series: List[Sample], when: float, tolerance: float
) -> Optional[Sample]:
    """The sample closest to ``when`` within ``tolerance`` seconds, or None."""
    if not series:
        return None
    times = [entry[0] for entry in series]
    index = int(np.searchsorted(times, when))
    best = None
    for candidate in (index - 1, index):
        if 0 <= candidate < len(series):
            gap = abs(series[candidate][0] - when)
            if gap <= tolerance and (best is None or gap < best[0]):
                best = (gap, series[candidate])
    return None if best is None else best[1]


def state_at(
    samples: Dict[int, List[Sample]],
    stations: Tuple[int, ...],
    when: float,
    tolerance: float,
) -> Optional[Dict[int, Sample]]:
    """Every requested station's nearest sample, or None when one of them has none."""
    state = {}
    for station in stations:
        entry = nearest(samples.get(station, []), when, tolerance)
        if entry is None:
            return None
        state[station] = entry
    return state


def candidate_slices(
    samples: Dict[int, List[Sample]], tolerance: float, stations: Tuple[int, ...]
) -> List[float]:
    """Start times whose 300 s window every mapped station covers.

    Anchored on the sparsest station in ``stations``: iterating over the densest one would offer windows
    that the others cannot fill, and every one of those becomes a guess.
    """
    anchor = min(stations, key=lambda station: len(samples.get(station, [])))
    starts = []
    for entry in samples.get(anchor, []):
        when = entry[0]
        if state_at(samples, stations, when, tolerance) is None:
            continue
        if state_at(samples, stations, when + SLICE_SECONDS, tolerance) is None:
            continue
        starts.append(when)
    return starts


def decay_rate(start_co2: float, end_co2: float, inlet_co2: float) -> float:
    """k in 1/s from a 300 s window; <= 0 when the room is not decaying toward the inlet."""
    numerator = max(end_co2 - inlet_co2, 1e-9)
    denominator = max(start_co2 - inlet_co2, 1e-9)
    if start_co2 <= inlet_co2 or end_co2 > start_co2:
        return 0.0
    return -math.log(numerator / denominator) / SLICE_SECONDS


def occupancy_from(
    volume_m3: float, k: float, mean_co2: float, inlet_co2: float, start_co2: float, end_co2: float
) -> float:
    """People implied by the room's own CO2 budget, clipped to the trained count."""
    dcdt = (end_co2 - start_co2) / SLICE_SECONDS
    exchange = k * volume_m3 * (mean_co2 - inlet_co2)
    per_person = CO2_SOURCE_G_S / GRAMS_PER_PPM_M3
    return float(np.clip((volume_m3 * dcdt + exchange) / per_person, 0.0, 60.0))


# --------------------------------------------------------------------------- model side


def opening_area(bounds: List[List[float]]) -> float:
    """Total opening area from the bodies' bounds, the same convention equation_audit.py uses."""
    return sum((b[1] - b[0]) * (b[5] - b[4]) for b in bounds)


def model_state(
    metadata: Dict,
    layout: List[str],
    state: Dict[int, Sample],
    people: float,
    v_min: float,
    v_max: float,
    outdoor_co2: float,
) -> Dict[str, np.ndarray]:
    """The nine probe values and the opening speeds the checkpoint's layout wants, from one sample set.

    A window that is open admits *outdoor* air, so it carries the outdoor concentration rather than the
    station's own reading: the sensor sits 70 cm inside the glass, which is room air until the opening
    starts moving air, and feeding it room air would leave the model nothing to decay toward. A shut
    window keeps its reading, and it carries no flux, so the exchange term ignores it.
    """
    window_velocity = np.array(
        [np.clip(abs(state[k][4] or 0.0), v_min, v_max) for k in WINDOW_STATIONS], dtype=np.float32
    )
    window_co2 = [
        outdoor_co2 if speed > 0.0 else state[k][1]
        for k, speed in zip(WINDOW_STATIONS, window_velocity)
    ]
    # probe_0 is the room centre. Station 9 is the centre station when the CSV carries one; otherwise it
    # is the unweighted mean of the room's stations, which is exactly what the twin does for an unmapped
    # centre probe. The doors have no sensor at all, so they take the same value.
    centre = state.get(CENTRE_STATION)
    if centre is None:
        centre = (
            0.0,
            float(np.mean([state[k][1] for k in WINDOW_STATIONS])),
            float(np.mean([state[k][2] for k in WINDOW_STATIONS])),
            float(np.mean([state[k][3] for k in WINDOW_STATIONS])),
            None,
        )
    # probe order: probe_0 (centre), window_1..6 (stations 1..6), door_1..2 (no station -> centre value)
    probe_rows = {
        "co2": [centre[1], *window_co2, centre[1], centre[1]],
        "temperature": [centre[2], *(state[k][2] for k in WINDOW_STATIONS), centre[2], centre[2]],
        "humidity": [centre[3], *(state[k][3] for k in WINDOW_STATIONS), centre[3], centre[3]],
    }
    count = len(probe_names(layout, "co2"))
    probes = {
        key: np.array(values[:count], dtype=np.float32) for key, values in probe_rows.items()
    }
    # The doors carry what the windows admit, through their effective area: the trainer's own relation,
    # read off the checkpoint's bounds so both areas come from one convention and their ratio is right.
    discharge = float(metadata.get("door_discharge", 1.0))
    window_areas = np.array(
        [(b[1] - b[0]) * (b[5] - b[4]) for b in metadata["window_bounds"]], dtype=np.float32
    )
    door_area = opening_area(metadata["door_bounds"])
    door_count = int(metadata.get("num_doors", 2))
    door_speed = 0.0
    if door_area > 0.0 and discharge > 0.0 and len(window_areas) == len(window_velocity):
        door_speed = float((window_velocity * window_areas).sum() / (discharge * door_area))
    door_velocity = np.full(door_count, min(door_speed, v_max), dtype=np.float32)
    return {
        "probes": probes,
        "window_velocity": window_velocity,
        "door_velocity": door_velocity,
        "window_area": opening_area(metadata["window_bounds"]),
        "people": people,
    }


def predict_at_probes(
    half: Dict,
    metadata: Dict,
    layout: List[str],
    scaling,
    probe_positions: np.ndarray,
    scenario: Dict[str, np.ndarray],
    times: Tuple[float, ...],
    device: torch.device,
) -> np.ndarray:
    """CO2 at the nine probes at each requested time: shape (len(times), 9)."""
    rows = []
    for when in times:
        features = half["build_features"](
            probe_positions,
            float(when),
            scenario["probes"],
            scenario["window_velocity"],
            scenario["door_velocity"],
            layout,
            scaling=scaling,
            people=scenario["people"],
        )
        rows.append(half["predict_in_batches"](half["model"], features, device)[:, 4])
    return np.stack(rows)


# --------------------------------------------------------------------------- main


def stratified(starts: List[float], scores: List[float], count: int, seed: int) -> List[int]:
    """Indices into ``starts``: one per stratum of the CO2 score, so the slices span the measured range.

    Picking uniformly at random from a week of mostly-quiet air would spend every slice at 500 ppm, and
    a decay event - the only state that measures a ventilation rate - would almost never be drawn.
    """
    order = sorted(range(len(starts)), key=lambda index: scores[index])
    if count >= len(order):
        return order
    generator = np.random.default_rng(seed)
    picked = []
    for stratum in np.array_split(np.array(order), count):
        if len(stratum) == 0:
            continue
        picked.append(int(generator.choice(stratum)))
    return picked


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare a checkpoint's 300 s CO2 change against the room.")
    parser.add_argument("checkpoint", help="path to a model_*.pth written by an openings trainer")
    parser.add_argument(
        "--csv",
        default=None,
        help="measured CSV (default: the newest data/sensor_data_room1_*.csv in the repo)",
    )
    parser.add_argument("--slices", type=int, default=40, help="how many 300 s windows to judge (40)")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed, fixed so runs compare (0)")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=90.0,
        help="seconds a station's sample may be from a slice edge (90)",
    )
    parser.add_argument(
        "--outdoor-co2",
        type=float,
        default=420.0,
        help="outdoor CO2 in ppm: the level a decay falls toward, and what an open window admits (420)",
    )
    parser.add_argument("--json", type=str, default=None, help="also write the summary to this path")
    parser.add_argument("--device", type=str, default="cpu", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args()

    half = load_inference_module()
    device = half.select_device(args.device)
    model, metadata = half.load_model(args.checkpoint, device)
    layout = half.layout_of(metadata, int(model.in_features))
    scaling = half.scaling_from(metadata, layout)
    probe_positions = np.asarray(metadata["probe_positions"], dtype=np.float32)
    volume = float(metadata["room_volume_m3"])
    v_min = float(metadata.get("v_min", 0.0))
    v_max = float(metadata.get("v_max", 5.0))
    half = {
        "model": model,
        "build_features": half.build_features,
        "predict_in_batches": half.predict_in_batches,
        "select_device": half.select_device,
    }

    path = args.csv
    if path is None:
        folder = os.path.join(REPO_ROOT, "data")
        candidates = (
            sorted(
                name
                for name in os.listdir(folder)
                if name.startswith("sensor_data_room1_") and name.endswith(".csv")
            )
            if os.path.isdir(folder)
            else []
        )
        if not candidates:
            raise FileNotFoundError("no data/sensor_data_room1_*.csv: pass --csv")
        path = os.path.join(folder, candidates[-1])
    print(f"measurements: {path}")
    samples = read_stations(path)
    missing = [station for station in WINDOW_STATIONS if station not in samples]
    if missing:
        raise ValueError(f"the CSV has no window station(s) {missing}; the probes cannot be filled")
    has_centre = CENTRE_STATION in samples
    # The window stations bound the room level and are the six that report all week. The centre station
    # is used when the window carries a sample, not required: it exists for the last day only, and
    # demanding it would throw away every ventilation event in the rest of the record.
    stations = WINDOW_STATIONS
    print(
        f"stations {sorted(stations)}"
        + (
            f" plus centre {CENTRE_STATION} where it reports"
            if has_centre
            else " (no centre station: probe_0 takes the mean)"
        )
    )

    starts = candidate_slices(samples, args.tolerance, stations)
    if not starts:
        raise ValueError(
            f"no 300 s window covers every station within +/-{args.tolerance:g} s; raise --tolerance"
        )
    scores = []
    for when in starts:
        state = state_at(samples, stations, when, args.tolerance)
        assert state is not None  # candidate_slices already required it
        scores.append(float(np.mean([state[station][1] for station in stations])))
    chosen = [starts[index] for index in stratified(starts, scores, args.slices, args.seed)]

    decays: List[float] = []
    model_decays: List[float] = []
    errors: List[float] = []
    counts: List[float] = []
    offsets: List[float] = []
    skipped_near_inlet = 0
    skipped_flat = 0
    print(
        f"{len(starts)} candidate windows; judging {len(chosen)} "
        f"(seed {args.seed}, slices of {SLICE_SECONDS:.0f} s)"
    )
    header = (
        f"{'t0':>9} {'C0':>6} {'Cend':>6} {'Cout':>6} {'k_meas':>9} {'tau_meas':>9} "
        f"{'k_model':>9} {'tau_model':>9} {'ratio':>6} {'N':>4} {'mae':>6}"
    )
    print(header)
    for when in chosen:
        start = state_at(samples, stations, when, args.tolerance)
        end = state_at(samples, stations, when + SLICE_SECONDS, args.tolerance)
        if start is None or end is None:
            continue
        # The centre station joins the window when it has a sample; otherwise probe_0 takes the mean.
        if has_centre:
            for state, moment in ((start, when), (end, when + SLICE_SECONDS)):
                centred = nearest(samples[CENTRE_STATION], moment, args.tolerance)
                if centred is not None:
                    state[CENTRE_STATION] = centred
        c0 = float(np.mean([start[station][1] for station in stations]))
        c_end = float(np.mean([end[station][1] for station in stations]))
        if c0 <= args.outdoor_co2 + 1.0:
            skipped_near_inlet += 1
            continue
        k_measured = decay_rate(c0, c_end, args.outdoor_co2)
        if k_measured <= 0.0:
            skipped_flat += 1
            continue
        offsets.append(
            max(
                abs(start[station][0] - when) for station in stations
            )
        )
        mean_co2 = 0.5 * (c0 + c_end)
        people = occupancy_from(volume, k_measured, mean_co2, args.outdoor_co2, c0, c_end)
        scenario = model_state(
            metadata, layout, start, round(float(people)), v_min, v_max, args.outdoor_co2
        )
        predicted = predict_at_probes(
            half, metadata, layout, scaling, probe_positions, scenario, (0.0, SLICE_SECONDS), device
        )
        model_c0 = float(np.mean(predicted[0]))
        model_end = float(np.mean(predicted[1]))
        k_model = decay_rate(model_c0, model_end, args.outdoor_co2)
        decays.append(k_measured)
        model_decays.append(k_model)
        # The room mean is a data term in the trainer; the nine probes are what is measured per station.
        # mae compares the mapped stations only: probe_0 and windows 1..6, no door probe has a sensor.
        if CENTRE_STATION in start:
            measured_end = np.array([start[CENTRE_STATION][1], *(end[k][1] for k in WINDOW_STATIONS)])
            errors.append(float(np.mean(np.abs(predicted[1][:7] - measured_end))))
        else:
            measured_end = np.array([end[k][1] for k in WINDOW_STATIONS])
            errors.append(float(np.mean(np.abs(predicted[1][1:7] - measured_end))))
        counts.append(people)
        tau_measured = math.inf if k_measured <= 0 else 1.0 / k_measured
        tau_model = math.inf if k_model <= 0 else 1.0 / k_model
        ratio = tau_model / tau_measured if math.isfinite(tau_model) else math.inf
        print(
            f"{when:9.0f} {c0:6.0f} {c_end:6.0f} {args.outdoor_co2:6.0f} {k_measured:9.2e} {tau_measured:9.0f} "
            f"{k_model:9.2e} {tau_model:9.0f} {ratio:6.2f} {people:4.0f} {errors[-1]:6.1f}"
        )

    if not decays:
        print(
            f"no usable slice: {skipped_flat} windows did not decay toward the inlet "
            f"(the only state that measures a ventilation rate) and {skipped_near_inlet} had the room "
            "at or below the outdoor level"
        )
        return 2

    tau_measured_median = 1.0 / float(np.median(decays))
    finite_model = [k for k in model_decays if k > 0.0]
    tau_model_median = 1.0 / float(np.median(finite_model)) if finite_model else math.inf
    ratio = tau_model_median / tau_measured_median if math.isfinite(tau_model_median) else math.inf
    passed = bool(ACCEPTANCE[0] < ratio < ACCEPTANCE[1])
    summary = {
        "checkpoint": args.checkpoint,
        "csv": path,
        "slices": len(decays),
        "skipped_flat": skipped_flat,
        "skipped_near_inlet": skipped_near_inlet,
        "outdoor_co2": args.outdoor_co2,
        "k_measured_median": float(np.median(decays)),
        "tau_measured_median_s": tau_measured_median,
        "k_model_median": float(np.median(finite_model)) if finite_model else 0.0,
        "tau_model_median_s": tau_model_median,
        "ratio": ratio,
        "co2_mae_ppm": float(np.mean(errors)),
        "occupancy_mean": float(np.mean(counts)),
        "sample_offset_s": float(np.max(offsets)) if offsets else 0.0,
        "acceptance": list(ACCEPTANCE),
        "passed": passed,
    }
    print(
        f"\n{len(decays)} slices | tau_measured {tau_measured_median:.0f} s, "
        f"tau_model {tau_model_median:.0f} s, ratio {ratio:.2f} "
        f"(accepted {ACCEPTANCE[0]:g}-{ACCEPTANCE[1]:g}) | co2 mae {summary['co2_mae_ppm']:.1f} ppm "
        f"| occupancy mean {summary['occupancy_mean']:.1f} | worst sample offset "
        f"{summary['sample_offset_s']:.0f} s"
    )
    print("PASS" if passed else "FAIL: the model does not decay like the room it was trained on")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print(f"wrote {args.json}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())