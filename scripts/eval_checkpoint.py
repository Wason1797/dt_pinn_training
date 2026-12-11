"""Evaluate a checkpoint's field and prove it responds to its inputs.

The loss curve cannot tell a real field from a constant one - the 2026-11-29 run read as healthy for
39 000 iterations while returning 1843 ppm everywhere. This evaluates two scenarios that must differ
(every window shut versus three open) on a grid inside the checkpoint's own bounds, and prints:

  * per-output min / p50 / max / sd, which must sit inside the trained ranges;
  * the mean absolute change between the scenarios, which must not be zero;
  * mean speed on each room face versus the interior, which is the wall residual in physical units -
    a no-slip face reads quieter than the room, except where windows or doors are cut into it.

    python scripts/eval_checkpoint.py outputs/2026-11-29/parametric_openings_tanh_L6_W512/model_checkpoint_24000.pth
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Sequence

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import importlib.util

import numpy as np
import torch

from training.old_protocols import family_exporters  # noqa: E402


def _load_inference_module():
    """Load the openings inference script by path.

    Its file name starts with a digit, so ``import inference.08_inference_openings`` is not a valid
    statement and ``inference`` is not a package either. Loading the file directly keeps one copy of
    the feature assembly: this script must feed the network the same vector the exporter does.
    """
    path = os.path.join(REPO_ROOT, "inference", "08_inference_openings.py")
    spec = importlib.util.spec_from_file_location("inference_openings", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the openings inference script at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_inference = _load_inference_module()
_exporter = _inference
build_features = _inference.build_features
load_model = _inference.load_model
predict_in_batches = _inference.predict_in_batches
scaling_from = _inference.scaling_from


def input_layout(metadata: Dict, model: torch.nn.Module) -> List[str]:
    """The input columns, from the exporter that serves this checkpoint.

    A decoupled file has three 22-column layouts and no top-level ``input_layout``: its exporter answers
    with the union it expects, which is what ``build_features`` then consumes. The older exporters have
    no ``layout_of`` and their checkpoints carry the key directly.
    """
    resolve = getattr(_exporter, "layout_of", None)
    if callable(resolve):
        return [str(name) for name in resolve(metadata, int(model.in_features))]
    return [str(name) for name in metadata["input_layout"]]


def bind_exporter(checkpoint: str) -> None:
    """Point the names above at the exporter this checkpoint's family is served by.

    08 stays the fallback: it is the exporter this script was written against, and a checkpoint that
    declares no family predates the registry. A family that does declare one must be read by its own
    exporter - a decoupled file holds three networks, and 08 would rebuild one network out of it.
    """
    global build_features, load_model, predict_in_batches, scaling_from, _exporter
    module = family_exporters.load_inference_module(
        checkpoint, default="08_inference_openings.py"
    )
    _exporter = module
    if module is _inference:
        return
    build_features = module.build_features
    load_model = module.load_model
    predict_in_batches = module.predict_in_batches
    scaling_from = module.scaling_from


def build_grid(bounds: Sequence[float], resolution: int) -> np.ndarray:
    xmin, xmax, ymin, ymax, zmin, zmax = (float(value) for value in bounds)
    gx, gy, gz = np.mgrid[
        xmin : xmax : complex(0, resolution),
        ymin : ymax : complex(0, resolution),
        zmin : zmax : complex(0, resolution),
    ]
    return np.vstack((gx.flatten(), gy.flatten(), gz.flatten())).T.astype(np.float32)


@dataclass(frozen=True)
class Scenario:
    """One boundary-condition set: probe readings, opening velocities and a label to print."""

    label: str
    description: str
    probes: Dict[str, np.ndarray]
    windows: np.ndarray
    doors: np.ndarray


def scenario(
    label: str,
    probes: int,
    windows: int,
    doors: int,
    co2: float,
    temperature: float,
    humidity: float,
    open_windows: bool,
    door_velocity: float,
) -> Scenario:
    """One set of boundary values: closed means exactly 0 m/s, never a small number."""
    window_velocity = [0.0] * windows
    opened = {0, windows // 2, windows - 1} if open_windows else set()
    for index in opened:
        window_velocity[index] = 1.2
    description = (
        f"{probes} probes at {co2:.0f} ppm, {temperature:.0f} C, {humidity:.0f} %RH; "
        + (
            "windows open at 1.2 m/s (indices "
            + ", ".join(str(i) for i in sorted(opened))
            + ")"
            if opened
            else "every window shut"
        )
        + f"; doors {door_velocity:g} m/s"
    )
    return Scenario(
        label=label,
        description=description,
        probes={
            "co2": np.full(probes, co2, dtype=np.float32),
            "temperature": np.full(probes, temperature, dtype=np.float32),
            "humidity": np.full(probes, humidity, dtype=np.float32),
        },
        windows=np.array(window_velocity, dtype=np.float32),
        doors=np.full(doors, door_velocity, dtype=np.float32),
    )


def face_speeds(
    points: np.ndarray, speed: np.ndarray, bounds: Sequence[float], band: float
) -> Dict[str, float]:
    """Mean speed in a band at each room face, and in the interior."""
    xmin, xmax, ymin, ymax, zmin, zmax = (float(value) for value in bounds)
    faces = {
        "x-min": points[:, 0] <= xmin + band,
        "x-max": points[:, 0] >= xmax - band,
        "y-min": points[:, 1] <= ymin + band,
        "y-max": points[:, 1] >= ymax - band,
        "z-min": points[:, 2] <= zmin + band,
        "z-max": points[:, 2] >= zmax - band,
    }
    result = {
        name: float(speed[mask].mean()) for name, mask in faces.items() if mask.any()
    }
    result["interior"] = float(
        speed[~np.logical_or.reduce(list(faces.values()))].mean()
    )
    return result


def describe(
    label: str, values: np.ndarray, channels: List[str]
) -> Dict[str, Dict[str, float]]:
    stats: Dict[str, Dict[str, float]] = {}
    print(f"\n  {label}")
    for index, channel in enumerate(channels):
        column = values[:, index]
        stats[channel] = {
            "min": float(column.min()),
            "p50": float(np.median(column)),
            "max": float(column.max()),
            "sd": float(column.std()),
        }
        print(
            f"    {channel:<16} min {column.min():>+11.4g}  p50 {np.median(column):>+11.4g}  "
            f"max {column.max():>+11.4g}  sd {column.std():>9.3g}"
        )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "checkpoint", help="path to a model_*.pth written by the openings trainer"
    )
    parser.add_argument(
        "--resolution", type=int, default=16, help="grid cells per axis (16)"
    )
    parser.add_argument(
        "--time", type=float, default=None, help="evaluation time in seconds (t_max)"
    )
    parser.add_argument(
        "--stuffy-co2", type=float, default=2000.0, help="ppm for the shut scenario"
    )
    parser.add_argument(
        "--flushed-co2", type=float, default=420.0, help="ppm for the open scenario"
    )
    parser.add_argument(
        "--face-band", type=float, default=0.25, help="face band in metres (0.25)"
    )
    parser.add_argument(
        "--occupants",
        type=float,
        default=None,
        help="people in the room, for a checkpoint that takes n_people (30 when it does)",
    )
    parser.add_argument(
        "--json", action="store_true", help="also print the results as JSON"
    )
    args = parser.parse_args()
    bind_exporter(args.checkpoint)

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, metadata = load_model(args.checkpoint, device)
    layout = input_layout(metadata, model)
    channels = [str(name) for name in metadata["output_layout"]]
    bounds = [float(value) for value in metadata["bounds"]]
    t_eval = float(args.time if args.time is not None else metadata.get("t_max", 300.0))
    probes = len(metadata["probe_positions"])
    windows = int(metadata.get("num_windows", 6))
    doors = int(metadata.get("num_doors", 2))
    scaling = scaling_from(metadata, layout)
    # Only an occupancy checkpoint names n_people; default it to the case of interest and say so.
    occupants = args.occupants if args.occupants is not None else 30.0
    if "n_people" not in layout:
        occupants = None

    print(
        f"{args.checkpoint}\n"
        f"  iteration {metadata.get('iteration')} | {len(layout)} inputs -> {len(channels)} outputs "
        f"| grid {args.resolution}^3 at t={t_eval:g} s | device {device}"
        + ("" if occupants is None else f" | {occupants:g} people")
    )

    points = build_grid(bounds, args.resolution)
    plans = [
        scenario(
            "stuffy (windows shut)",
            probes,
            windows,
            doors,
            args.stuffy_co2,
            27.0,
            60.0,
            False,
            0.5,
        ),
        scenario(
            "flushed (three windows open)",
            probes,
            windows,
            doors,
            args.flushed_co2,
            21.0,
            45.0,
            True,
            0.5,
        ),
    ]

    fields: List[np.ndarray] = []
    results: Dict[str, object] = {
        "checkpoint": args.checkpoint,
        "iteration": metadata.get("iteration"),
        "occupants": occupants,
    }
    for plan in plans:
        print(f"\n  {plan.label}: {plan.description}")
        features = build_features(
            points,
            t_eval,
            plan.probes,
            plan.windows,
            plan.doors,
            layout,
            scaling=scaling,
            people=occupants,
        )
        field = predict_in_batches(model, features, device)
        fields.append(field)
        results[plan.label] = describe(plan.label, field, channels)

    print("\n  input response (open minus shut, same grid points)")
    response: Dict[str, Dict[str, float]] = {}
    for index, channel in enumerate(channels):
        delta = np.abs(fields[1][:, index] - fields[0][:, index])
        response[channel] = {"mean": float(delta.mean()), "max": float(delta.max())}
        print(
            f"    {channel:<16} mean |delta| {delta.mean():>11.4g}   max {delta.max():>11.4g}"
        )
    results["response"] = response

    speed_index = channels.index("u") if "u" in channels else None
    if speed_index is not None:
        print(
            "\n  mean |v| by region (m/s) - a no-slip face reads quieter than the interior"
        )
        tables = []
        for plan, field in zip(plans, fields):
            speed = np.linalg.norm(field[:, speed_index : speed_index + 3], axis=1)
            tables.append(face_speeds(points, speed, bounds, args.face_band))
        print(f"    {'region':<10}{'shut':>9}{'open':>9}")
        for name in list(tables[0].keys()):
            print(f"    {name:<10}{tables[0][name]:>9.4f}{tables[1][name]:>9.4f}")
        results["faces"] = {"stuffy": tables[0], "flushed": tables[1]}

    if args.json:
        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
