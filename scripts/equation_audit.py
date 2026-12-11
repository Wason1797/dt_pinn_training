#!/usr/bin/env python
"""Audit a room PINN checkpoint: the equations, the boundaries, and the scalar budgets.

Read-only. Answers, in this order: are the equations satisfied to a physical tolerance, is the flow
consistent with the walls and openings, and do the scalars follow their budgets and the sensors.

Every threshold is relative to the field's own scales (mean speed U, room length L, the field's own
p50-p95 spreads), so a slow field is judged against the transport it actually carries.

    python scripts/equation_audit.py CHECKPOINT.pth --people 0 --window 0 --door 0.5
    python scripts/equation_audit.py CHECKPOINT.pth --people 40 --window 0 --door 0.5 --json a.json

The residual equation is evaluated with the ventilation and source terms at zero (a shut, empty room),
because the per-point ventilation field and the zone normaliser belong to the trainer: zeroing them
leaves the pure PDE, which is what "is the equation satisfied" means.
"""

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from training.old_protocols.openings_inputs import probe_names  # noqa: E402
from training.old_protocols.openings_physics import compute_mass_balance_residuals  # noqa: E402
from training.old_protocols.openings_sources import people_sources  # noqa: E402

AIR_DENSITY = 1.2


#: The exporter each family is served by - shared with compare_to_measurements and eval_checkpoint, so
#: the script that grades a checkpoint and the script that serves it cannot disagree either.
from training.old_protocols.family_exporters import (  # noqa: E402
    family_of,
    load_inference_module,
)


def central_difference(evaluate, pts: np.ndarray, axis: int, h: float) -> np.ndarray:
    """d(evaluate)/d(x_axis) by a central difference; ``evaluate`` maps (n, 3) points to (n, k)."""
    forward = pts.copy()
    forward[:, axis] += h
    backward = pts.copy()
    backward[:, axis] -= h
    return (evaluate(forward) - evaluate(backward)) / (2.0 * h)


def divergence_fd(evaluate, pts: np.ndarray, h: float) -> np.ndarray:
    """div(u) from finite differences, as an independent check of the autograd residual."""
    return sum(central_difference(evaluate, pts, axis, h)[:, axis] for axis in range(3))


def self_test() -> List[Tuple[str, bool, str]]:
    """Prove the derivative block measures what it claims, on fields with known derivatives."""

    def uniform(pts):
        return np.stack(
            [np.ones(len(pts)), np.zeros(len(pts)), np.zeros(len(pts))], axis=1
        )

    def linear_u(pts):
        return np.stack(
            [0.3 * pts[:, 0], np.zeros(len(pts)), np.zeros(len(pts))], axis=1
        )

    def linear_c(pts):
        return np.stack([0.5 * pts[:, 0]], axis=1)

    pts = np.random.default_rng(0).uniform(
        [0.0, 0.0, 0.0], [16.0, 9.0, 3.0], size=(500, 3)
    )
    uniform_div = float(np.mean(divergence_fd(uniform, pts, 1e-3)))
    linear_div = float(np.mean(divergence_fd(linear_u, pts, 1e-3)))
    linear_grad = float(np.mean(central_difference(linear_c, pts, 0, 1e-3)))
    return [
        (
            "self-test: a uniform flow has zero divergence",
            abs(uniform_div) < 1e-6,
            f"{uniform_div:.2e}",
        ),
        (
            "self-test: u = 0.3x has divergence 0.3",
            abs(linear_div - 0.3) < 1e-4,
            f"{linear_div:.4f}",
        ),
        (
            "self-test: d(0.5x)/dx = 0.5",
            abs(linear_grad - 0.5) < 1e-4,
            f"{linear_grad:.4f}",
        ),
    ]


class RoomField:
    """The served function, plus the differentiable form the residual functions need."""

    def __init__(
        self,
        checkpoint: str,
        device: torch.device,
        nu: float,
        diffusivity: float,
        inference: str | None = None,
    ) -> None:
        self.inf = load_inference_module(checkpoint, inference)
        # The audit differentiates the served field, so it needs a module that can build ONE scaled
        # feature vector and run it with autograd. Family 13's exporter takes a dict of per-stage
        # tensors and wraps its forward in no_grad, so it cannot serve this path: the differentiable
        # per-stage adapter is still open (plan T7.3). Say so, instead of failing mid-run on a missing
        # attribute.
        needed = (
            "load_model",
            "layout_of",
            "scaling_from",
            "build_features",
            "predict_in_batches",
        )
        missing = [name for name in needed if not hasattr(self.inf, name)]
        if missing:
            raise SystemExit(
                f"{checkpoint}: the {family_of(checkpoint) or 'unnamed'} exporter has no audit "
                f"API (missing {missing}). A decoupled checkpoint needs a differentiable per-stage "
                f"adapter; see the plan's T7.3."
            )
        self.model, self.metadata = self.inf.load_model(checkpoint, device)
        self.layout = self.inf.layout_of(self.metadata, int(self.model.in_features))
        self.scaling = self.inf.scaling_from(self.metadata, self.layout)
        self.device = device
        self.nu = nu
        self.diffusivity = diffusivity
        self.num_windows = int(self.metadata["num_windows"])
        self.num_doors = int(self.metadata["num_doors"])

    # ---- scenarios -------------------------------------------------------------------------
    def scenario(
        self,
        co2: float,
        temperature: float,
        humidity: float,
        window: float,
        door: float,
        people: float | None,
    ) -> Dict:
        """Every probe reads the same value and every opening the same speed."""
        return {
            "probes": {
                "co2": np.full(9, co2, np.float32),
                "temperature": np.full(9, temperature, np.float32),
                "humidity": np.full(9, humidity, np.float32),
            },
            "windows": np.full(self.num_windows, window, np.float32),
            "doors": np.full(self.num_doors, door, np.float32),
            "people": None if people is None else float(people),
        }

    @property
    def takes_people(self) -> bool:
        return "n_people" in self.layout

    # ---- points ----------------------------------------------------------------------------
    def grid(self, resolution: int) -> np.ndarray:
        xmin, xmax, ymin, ymax, zmin, zmax = (float(v) for v in self.metadata["bounds"])
        gx, gy, gz = np.mgrid[
            xmin : xmax : complex(0, resolution),
            ymin : ymax : complex(0, resolution),
            zmin : zmax : complex(0, resolution),
        ]
        return np.vstack((gx.flatten(), gy.flatten(), gz.flatten())).T.astype(
            np.float32
        )

    # ---- evaluation ------------------------------------------------------------------------
    def at(self, pts: np.ndarray, t: float, scenario: Dict) -> np.ndarray:
        """Seven channels, through the exporter's own numpy assembly."""
        features = self.inf.build_features(
            np.asarray(pts, dtype=np.float32),
            float(t),
            scenario["probes"],
            scenario["windows"],
            scenario["doors"],
            self.layout,
            scaling=self.scaling,
            people=scenario["people"],
        )
        return self.inf.predict_in_batches(self.model, features, self.device)

    def features_torch(self, pts: np.ndarray, t: float, scenario: Dict):
        """The same vector as ``build_features``, differentiable, plus the coordinate leaves."""
        coords = torch.tensor(
            np.asarray(pts, dtype=np.float32), dtype=torch.float32, device=self.device
        ).requires_grad_(True)
        time = torch.full(
            (coords.shape[0], 1), float(t), dtype=torch.float32, device=self.device
        ).requires_grad_(True)
        columns = {
            "x": coords[:, 0:1],
            "y": coords[:, 1:2],
            "z": coords[:, 2:3],
            "t": time,
        }
        n = coords.shape[0]
        # An exporter that derives probe blocks (family 13 turns %RH into the humidity ratio at each
        # probe's own temperature) does it here too, so both assemblies build the same vector.
        probes = scenario["probes"]
        derive = getattr(self.inf, "probes_for", None)
        if derive is not None:
            probes = derive(probes, self.metadata)
        for quantity, values in probes.items():
            for name, value in zip(probe_names(list(self.layout), quantity), values):
                columns[name] = torch.full(
                    (n, 1), float(value), dtype=torch.float32, device=self.device
                )
        for k, value in enumerate(scenario["windows"], start=1):
            columns[f"window_{k}_velocity"] = torch.full(
                (n, 1), float(value), dtype=torch.float32, device=self.device
            )
        for k, value in enumerate(scenario["doors"], start=1):
            columns[f"door_{k}_velocity"] = torch.full(
                (n, 1), float(value), dtype=torch.float32, device=self.device
            )
        if "n_people" in self.layout:
            if scenario["people"] is None:
                raise ValueError("this checkpoint takes n_people: pass --people")
            columns["n_people"] = torch.full(
                (n, 1),
                float(scenario["people"]),
                dtype=torch.float32,
                device=self.device,
            )
        features = torch.cat([columns[name] for name in self.layout], dim=1)
        scale = torch.as_tensor(
            self.scaling[0], dtype=torch.float32, device=self.device
        )
        offset = torch.as_tensor(
            self.scaling[1], dtype=torch.float32, device=self.device
        )
        return coords, time, features * scale + offset

    def residuals(
        self, pts: np.ndarray, t: float, scenario: Dict
    ) -> Dict[str, torch.Tensor]:
        """The equations on this field, with the ventilation and source terms at zero.

        Zero is deliberate: the per-point ventilation field and the zone normaliser belong to the
        trainer, so a shut, empty room makes every non-PDE term vanish and the residuals are the law.
        """
        coords, time, features = self.features_torch(pts, t, scenario)
        out = self.model(features)
        return compute_mass_balance_residuals(
            coords=coords,
            t=time,
            out=out,
            nu=self.nu,
            rho=1.0,
            D=self.diffusivity,
            humidity_diffusivity=float(
                self.metadata.get("humidity_diffusivity", self.diffusivity)
            ),
            ventilation=torch.zeros_like(time),
            outdoor_ratio=torch.zeros_like(time),
            moisture_generation_kg_s=0.0,
            condensation_kg_s=0.0,
            room_volume_m3=float(self.metadata["room_volume_m3"]),
            humidity_ref=float(self.metadata.get("humidity_ref_kg_per_kg", 0.007)),
            beta=float(self.metadata.get("beta", 0.0334)),
            t_ambient=float(self.metadata.get("t_ambient", 21.0)),
            alpha=float(self.metadata.get("t_alpha", 0.005)),
            t_ref=float(self.metadata.get("t_ref_scale", 5.0)),
            c_ref=float(self.metadata.get("c_ref", 1000.0)),
        )

    def residual_means(
        self, pts: np.ndarray, t: float, scenario: Dict, chunk: int = 2048
    ) -> Dict[str, float]:
        """The reduced residual norms, one block of points at a time.

        Differentiating the field twice through the network builds a second-order graph, and building it
        for a whole 24^3 grid at once is one of the largest allocations this project makes - on unified
        memory it competes with a running trainer for the same physical RAM. Every quantity here is a
        mean, so chunking changes the peak and nothing else.
        """
        sums = {
            "continuity": 0.0,
            "transport": 0.0,
            "energy": 0.0,
            "humidity": 0.0,
            "momentum_x": 0.0,
            "momentum_y": 0.0,
            "momentum_z": 0.0,
        }
        count = 0
        for start in range(0, len(pts), max(chunk, 1)):
            block = np.asarray(pts[start : start + chunk], dtype=np.float32)
            res = self.residuals(block, t, scenario)
            with torch.no_grad():
                sums["continuity"] += float(res["continuity"].abs().sum())
                for axis in "xyz":
                    sums[f"momentum_{axis}"] += float(
                        res[f"momentum_{axis}"].pow(2).sum()
                    )
                sums["transport"] += float(res["transport"].abs().sum())
                sums["energy"] += float(res["energy"].abs().sum())
                sums["humidity"] += float(res["humidity"].abs().sum())
            count += len(block)
            del res
        n = float(max(count, 1))
        return {
            "continuity": sums["continuity"] / n,
            "momentum": [math.sqrt(sums[f"momentum_{axis}"] / n) for axis in "xyz"],
            "transport": sums["transport"] / n,
            "energy": sums["energy"] / n,
            "humidity": sums["humidity"] / n,
        }

    def check_same_vector(self, scenario: Dict, t: float = 300.0) -> float:
        """The largest gap between the numpy and the torch assembly; must be ~0."""
        pts = self.grid(6)
        torch_features = self.features_torch(pts, t, scenario)[2].detach().cpu().numpy()
        numpy_features = self.inf.build_features(
            pts,
            t,
            scenario["probes"],
            scenario["windows"],
            scenario["doors"],
            self.layout,
            scaling=self.scaling,
            people=scenario["people"],
        )
        return float(np.max(np.abs(torch_features - numpy_features)))


def equation_report(
    field: RoomField,
    scenario: Dict,
    t: float,
    resolution: int,
    h: float = 2e-3,
    chunk: int = 2048,
) -> Dict:
    """Each equation's residual in its physical unit, divided by the field's own transport scale."""
    pts = field.grid(resolution)
    out = field.at(pts, t, scenario)
    speed = np.linalg.norm(out[:, 0:3], axis=1)
    mean_speed = float(np.mean(speed))
    length = float(field.metadata["bounds"][1]) - float(field.metadata["bounds"][0])

    res = field.residual_means(pts, t, scenario, chunk=chunk)
    continuity = res["continuity"]
    momentum = res["momentum"]
    transport = res["transport"] * float(field.metadata.get("c_ref", 1000.0))
    energy = res["energy"] * float(field.metadata.get("t_ref_scale", 5.0))
    humidity = res["humidity"] * float(
        field.metadata.get("humidity_ref_kg_per_kg", 0.007)
    )
    divergence = float(
        np.mean(
            np.abs(divergence_fd(lambda p: field.at(p, t, scenario)[:, 0:3], pts, h))
        )
    )

    def spread(channel: int) -> float:
        values = out[:, channel]
        return float(np.percentile(values, 95) - np.percentile(values, 5)) or 1.0

    return {
        "mean_speed": mean_speed,
        "length": length,
        "nu": field.nu,
        "diffusivity": field.diffusivity,
        "continuity": continuity,
        "continuity_scale": mean_speed / length,
        "divergence_fd": divergence,
        "momentum": momentum,
        "momentum_scale": mean_speed**2 / length,
        "transport_ppm_s": transport,
        "transport_scale": mean_speed * spread(4) / length,
        "energy_k_s": energy,
        "energy_scale": mean_speed * spread(5) / length,
        "humidity_kg_kg_s": humidity,
        "humidity_scale": mean_speed * spread(6) / length,
    }


def _opening_axis(bounds: List[float]) -> int:
    """The thin axis of an opening box is its normal."""
    extents = [bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]]
    return int(np.argmin(extents))


def opening_report(field: RoomField, scenario: Dict, t: float) -> Dict:
    """Inward speed at the window and door planes against what the scenario asked for.

    Both kinds of opening sit on y-faces and both flows run along -y in this model, so ``-v_y`` is the
    inward speed for both.
    """
    rows = {}
    offsets = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [-0.1, 0.0, 0.0],
            [0.0, 0.0, 0.1],
            [0.0, 0.0, -0.1],
        ],
        dtype=np.float32,
    )
    for key, centers, velocities in (
        ("window", field.metadata["window_centers"], scenario["windows"]),
        ("door", field.metadata["door_centers"], scenario["doors"]),
    ):
        speeds = []
        for center in centers:
            out = field.at(np.array(center, dtype=np.float32) + offsets, t, scenario)
            speeds.append(float(np.mean(-out[:, 1])))
        rows[key] = {
            "measured": float(np.mean(speeds)),
            "asked": float(np.mean(velocities)),
            "per_opening": speeds,
        }
    return rows


def wall_report(
    field: RoomField, scenario: Dict, t: float, resolution: int = 20
) -> Dict:
    """Normal and tangential speed on the six room faces, with the opening footprints removed."""
    bounds = [float(v) for v in field.metadata["bounds"]]
    faces = {}
    for axis in range(3):
        for side, value in ((0, bounds[2 * axis]), (1, bounds[2 * axis + 1])):
            planes = [
                np.linspace(bounds[0], bounds[1], resolution),
                np.linspace(bounds[2], bounds[3], resolution),
                np.linspace(bounds[4], bounds[5], resolution),
            ]
            planes[axis] = np.array([value])
            gx, gy, gz = np.meshgrid(*planes, indexing="ij")
            pts = np.vstack((gx.flatten(), gy.flatten(), gz.flatten())).T.astype(
                np.float32
            )
            kept = ~_inside_any_opening(pts, field.metadata)
            points_all, pts = pts, pts[kept]
            if len(pts) == 0:
                continue
            velocity = field.at(pts, t, scenario)[:, 0:3]
            plane_area = float(
                np.prod(
                    [bounds[2 * i + 1] - bounds[2 * i] for i in range(3) if i != axis]
                )
            )
            faces[f"{'xyz'[axis]}-{'min' if side == 0 else 'max'}"] = {
                "normal": float(np.mean(np.abs(velocity[:, axis]))),
                "tangential": float(
                    np.mean(np.linalg.norm(np.delete(velocity, axis, axis=1), axis=1))
                ),
                # The signed mean is the face's net flux driver, and its area is the wall portion:
                # the plane minus the opening footprints the sample rejected.
                "signed": float(np.mean(velocity[:, axis])),
                "area": plane_area * float(len(pts)) / float(len(points_all)),
            }
    interior = field.at(field.grid(20), t, scenario)[:, 0:3]
    return {
        "faces": faces,
        "interior_speed": float(np.mean(np.linalg.norm(interior, axis=1))),
    }


def _inside_any_opening(
    pts: np.ndarray,
    metadata: Dict,
    margin: float = 0.05,
    reveal_margin_m: float = 0.30,
) -> np.ndarray:
    """Points of a bounding plane that belong to an opening rather than to the wall.

    The lateral margin is small: a point 5 cm beside a frame is wall. The margin along the
    opening's normal is a reveal, because the opening bodies sit inside the room's bounding box
    (``Windows.stl`` spans y 8.836-9.0071 against a bound of 9.1552), so the wall plane crosses the
    opening's mouth. A point there is the opening, not a wall that leaks its inflow.
    """
    inside = np.zeros(len(pts), dtype=bool)
    for bounds in list(metadata.get("window_bounds") or []) + list(
        metadata.get("door_bounds") or []
    ):
        axis = _opening_axis(bounds)
        low = np.array([bounds[0], bounds[2], bounds[4]], dtype=np.float32) - margin
        high = np.array([bounds[1], bounds[3], bounds[5]], dtype=np.float32) + margin
        low[axis] -= reveal_margin_m
        high[axis] += reveal_margin_m
        inside |= np.all((pts >= low) & (pts <= high), axis=1)
    return inside


def variance_explained(
    values: np.ndarray, pts: np.ndarray, axis: int, bins: int = 24
) -> float:
    """1 - (variance left once the field is replaced by its mean per bin of one coordinate).

    1.0 means the field is a pure function of that coordinate (vertical sheets).
    """
    edges = np.linspace(pts[:, axis].min(), pts[:, axis].max(), bins + 1)
    index = np.clip(np.digitize(pts[:, axis], edges) - 1, 0, bins - 1)
    means = np.array(
        [
            values[index == k].mean() if np.any(index == k) else values.mean()
            for k in range(bins)
        ]
    )
    total = float(np.sum((values - values.mean()) ** 2))
    residual = float(np.sum((values - means[index]) ** 2))
    return 1.0 - residual / total if total > 0 else 0.0


def opening_area(bounds: List[List[float]]) -> float:
    """Total area of a kind of opening, from each body's bounds rectangle.

    One convention for the box model and for ``--balanced``: both ask "how much air does this pair of
    speeds move", and two different area formulas in one file is how a scenario that looks balanced
    ends up unbalanced.
    """
    return sum((b[1] - b[0]) * (b[5] - b[4]) for b in bounds)


def box_model(metadata: Dict, scenario: Dict) -> Dict[str, float]:
    """The rates and the time constant of a well-mixed room: independent of the network's field."""
    volume = float(metadata["room_volume_m3"])
    window_area = opening_area(metadata["window_bounds"])
    door_area = opening_area(metadata["door_bounds"])
    # Flow is speed x area summed over the openings. Every opening of a kind carries the same speed in
    # this scenario, so the mean speed times the total area is that sum (a sum of speeds times the
    # total area would double-count two doors at 0.5 m/s as one door at 1.0 m/s).
    flow = (
        float(np.mean(scenario["windows"])) * window_area
        + float(np.mean(scenario["doors"])) * door_area
    )
    rates = people_sources(torch.tensor([float(scenario["people"] or 0.0)]), volume)
    return {
        "air_changes": flow / volume,
        "flow": flow,
        "source_co2": float(rates.co2_ppm_s),
        "source_temperature": float(rates.temperature_k_s),
        "source_humidity": float(rates.moisture_kg_s) / (AIR_DENSITY * volume),
        # What an open window admits, per the trainer: the ambient concentration, not the station
        # reading 70 cm inside the glass. The box model decays toward it, and S3 is judged against that.
        "inlet_co2": float(metadata.get("ambient_co2_ppm", 420.0)),
        "inlet_temperature": float(np.mean(scenario["probes"]["temperature"])),
    }


def box_curves(
    budget: Dict, start: Dict[str, float], times: np.ndarray
) -> Dict[str, np.ndarray]:
    """The box-model trajectory from the model's own t = 0 means, so the IC error stays separate."""
    k = budget["air_changes"]
    decay = np.exp(-k * times) if k > 0 else np.ones_like(times)
    co2_equilibrium = (
        budget["inlet_co2"] + budget["source_co2"] / k if k > 0 else start["co2"]
    )
    t_equilibrium = (
        budget["inlet_temperature"] + budget["source_temperature"] / k
        if k > 0
        else start["temperature"]
    )
    return {
        "co2": co2_equilibrium + (start["co2"] - co2_equilibrium) * decay,
        "temperature": t_equilibrium + (start["temperature"] - t_equilibrium) * decay,
        "humidity": start["humidity"] + budget["source_humidity"] * times,
    }


def scalar_report(
    field: RoomField, scenario: Dict, t_max: float, resolution: int
) -> Dict:
    """Interior means over time, the probe values at t=0, and the box model to compare against."""
    times = np.linspace(0.0, t_max, 5)
    pts = field.grid(resolution)
    means = {"co2": [], "temperature": [], "humidity": []}
    for t in times:
        out = field.at(pts, t, scenario)
        means["co2"].append(float(np.mean(out[:, 4])))
        means["temperature"].append(float(np.mean(out[:, 5])))
        means["humidity"].append(float(np.mean(out[:, 6])))
    probes = np.array(field.metadata["probe_positions"], dtype=np.float32)
    at_probes = field.at(probes, 0.0, scenario)
    budget = box_model(field.metadata, scenario)
    start = {key: means[key][0] for key in means}
    return {
        "times": times,
        "means": {k: np.array(v) for k, v in means.items()},
        "at_probes_t0": at_probes,
        "budget": budget,
        "box": box_curves(budget, start, times),
    }


def gate(name: str, ok: bool, detail: str, results: List[Dict]) -> None:
    results.append({"gate": name, "ok": bool(ok), "detail": detail})
    # GOOD/BAD, not PASS/FAIL: this is a physical verdict on a field, not a test suite result, and the
    # operator reads the verdict first and the numbers second.
    print(f"{'GOOD' if ok else 'BAD '} {name} | {detail}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit a room PINN checkpoint for physicality."
    )
    parser.add_argument(
        "checkpoint", help="path to a model_*.pth written by an openings trainer"
    )
    parser.add_argument("--people", type=int, default=0, help="occupant count (0)")
    parser.add_argument(
        "--window", type=float, default=0.0, help="window speed in m/s, 0 = shut (0)"
    )
    parser.add_argument(
        "--door", type=float, default=0.5, help="door outlet speed in m/s (0.5)"
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Derive the window speed from the door speed so the scenario satisfies continuity "
        "(window flow == door flow). A room is incompressible; --window 0 --door 0.5 asks for "
        "outflow with no inflow, which no field can satisfy.",
    )
    parser.add_argument(
        "--co2", type=float, default=700.0, help="probe CO2 in ppm (700)"
    )
    parser.add_argument(
        "--temperature", type=float, default=21.0, help="probe temperature in degC (21)"
    )
    parser.add_argument(
        "--humidity",
        type=float,
        default=45.0,
        help="probe relative humidity, 0-100 (45)",
    )
    parser.add_argument(
        "--time", type=float, default=300.0, help="evaluation time in seconds (300)"
    )
    parser.add_argument(
        "--resolution", type=int, default=24, help="grid cells per axis (24)"
    )
    parser.add_argument(
        "--nu",
        type=float,
        default=0.01,
        help="kinematic viscosity from the config (0.01)",
    )
    parser.add_argument(
        "--diffusivity",
        type=float,
        default=0.005,
        help="CO2 diffusivity from the config (0.005)",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=2048,
        help="points per residual block; bounds the second-order graph's peak memory (2048)",
    )
    parser.add_argument(
        "--json", type=str, default=None, help="also write the numbers to this path"
    )
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"]
    )
    parser.add_argument(
        "--inference",
        type=str,
        default=None,
        help="exporter file in inference/ to load instead of the one the checkpoint's model_family "
        "selects (default: by family; 13_inference_decoupled.py for a decoupled checkpoint)",
    )
    args = parser.parse_args()

    # One exporter for the whole run: the checkpoint's family decides it, `--inference` can override it.
    exporter = load_inference_module(args.checkpoint, args.inference)
    device = exporter.select_device(args.device)
    field = RoomField(
        args.checkpoint,
        device,
        nu=args.nu,
        diffusivity=args.diffusivity,
        inference=args.inference,
    )
    window_speed = args.window
    if args.balanced:
        window_area = opening_area(field.metadata["window_bounds"])
        door_area = opening_area(field.metadata["door_bounds"])
        if window_area <= 0.0:
            raise ValueError(
                "the checkpoint's window bounds carry no area; cannot balance"
            )
        # The trainer's relation: a door passes discharge x its geometric area, because the air loses
        # momentum crossing the room, so the window flux it must carry is discharge * A_door * v_door.
        # A checkpoint trained before the tie has no coefficient: 1.0 is then the loss-free reading.
        discharge = float(field.metadata.get("door_discharge", 1.0))
        door_flow = args.door * discharge * door_area
        window_speed = door_flow / window_area
        print(
            f"--balanced: {args.door:.3f} m/s through {door_area:.2f} m2 of door at a discharge of "
            f"{discharge:g} = {door_flow:.2f} m3/s, so {window_speed:.3f} m/s through "
            f"{window_area:.2f} m2 of window"
        )
    print(
        f"scenario: people={args.people}, windows={window_speed:.3f} m/s, doors={args.door:.3f} m/s, "
        f"probes={args.co2:.0f} ppm, t={args.time:.0f} s"
        + ("" if args.balanced else " (unbalanced speeds: the opening flows differ)")
    )
    scenario = field.scenario(
        args.co2,
        args.temperature,
        args.humidity,
        window_speed,
        args.door,
        float(args.people) if field.takes_people else None,
    )

    results: List[Dict] = []
    eq = equation_report(field, scenario, args.time, args.resolution, chunk=args.chunk)
    gate(
        "A1 continuity",
        eq["continuity"] <= 0.10 * eq["continuity_scale"],
        f"mean|div u| {eq['continuity']:.2e} 1/s = {eq['continuity'] / eq['continuity_scale']:.2f} x U/L"
        f" (finite-difference check {eq['divergence_fd']:.2e})",
        results,
    )
    worst = max(eq["momentum"]) / eq["momentum_scale"]
    gate("A2 momentum", worst <= 0.25, f"worst component {worst:.2f} x U^2/L", results)
    gate(
        "A3 CO2 transport",
        eq["transport_ppm_s"] <= 0.10 * eq["transport_scale"],
        f"{eq['transport_ppm_s']:.2f} ppm/s = "
        f"{eq['transport_ppm_s'] / eq['transport_scale']:.2f} x U dc/L",
        results,
    )
    gate(
        "A4 energy",
        eq["energy_k_s"] <= 0.25 * eq["energy_scale"],
        f"{eq['energy_k_s']:.2e} K/s = {eq['energy_k_s'] / eq['energy_scale']:.2f} x U dT/L",
        results,
    )
    gate(
        "A5 humidity",
        eq["humidity_kg_kg_s"] <= 0.25 * eq["humidity_scale"],
        f"{eq['humidity_kg_kg_s']:.2e} kg/kg/s = "
        f"{eq['humidity_kg_kg_s'] / eq['humidity_scale']:.2f} x U dW/L",
        results,
    )

    openings = opening_report(field, scenario, args.time)
    for key, name in (("window", "V3 window inlet"), ("door", "V4 door outlet")):
        row = openings[key]
        ok = row["asked"] == 0.0 or abs(row["measured"] - row["asked"]) <= 0.10 * abs(
            row["asked"]
        )
        gate(
            name,
            ok,
            f"measured {row['measured']:.3f} m/s, asked {row['asked']:.3f}",
            results,
        )

    walls = wall_report(field, scenario, args.time)
    interior = walls["interior_speed"]
    normal = max(row["normal"] for row in walls["faces"].values())
    tangential = max(row["tangential"] for row in walls["faces"].values())
    gate(
        "V1 no penetration",
        normal <= 0.05 * interior,
        f"worst face {normal:.3f} m/s = {normal / interior:.2f} x interior ({interior:.3f})",
        results,
    )
    gate(
        "V2 no slip",
        tangential <= 0.30 * interior,
        f"worst face {tangential:.3f} m/s = {tangential / interior:.2f} x interior",
        results,
    )

    # V6 is the mass balance the user's fix targets: the wall portions of the six faces must carry no
    # net flow. Air created here is what the advective transport turned into the scalar drift.
    net_flux = sum(row["signed"] * row["area"] for row in walls["faces"].values())
    opening_flow = box_model(field.metadata, scenario)["flow"]
    balance_note = (
        ""
        if args.balanced
        else " (scenario unbalanced: the openings do not carry the same flow, so a non-zero net flux "
        "is expected)"
    )
    gate(
        "V6 wall flux balance",
        abs(net_flux) <= 0.10 * max(opening_flow, 1e-9),
        f"net {net_flux:+.2f} m3/s through the envelope; the openings carry {opening_flow:.2f} m3/s"
        + balance_note,
        results,
    )

    pts = field.grid(args.resolution)
    out = field.at(pts, args.time, scenario)
    explained = max(
        variance_explained(out[:, 4], pts, 0),
        variance_explained(np.linalg.norm(out[:, 0:3], axis=1), pts, 0),
    )
    gate(
        "V5 not a function of x",
        explained <= 0.70,
        f"x explains {explained:.2f} of the variance",
        results,
    )

    scalar = scalar_report(field, scenario, args.time, args.resolution)
    # V7 is the defect this family exists to fix: a field that does not move is an exact solution of the
    # transport equation, so every equation gate can look acceptable while the room is frozen. It only
    # means something where air actually moves or somebody is breathing: an empty, shut room at 300 s is
    # supposed to be flat, and demanding motion there would reward a model that invents it - and a sealed
    # room with nobody in it must not change any of the three scalars at all. The drift is read from the
    # same means S3/S5/S6 use, so the reported numbers agree with theirs.
    moves_air = window_speed > 0.0 or args.door > 0.0
    breathes = bool(field.takes_people and args.people > 0)
    out_early = field.at(pts, 0.0, scenario)
    moved = float(np.mean(np.abs(out[:, 4] - out_early[:, 4])))
    explained_early = variance_explained(out_early[:, 4], pts, 0)
    drift = abs(float(scalar["means"]["co2"][-1] - scalar["means"]["co2"][0]))
    drift_t = abs(
        float(scalar["means"]["temperature"][-1] - scalar["means"]["temperature"][0])
    )
    drift_w = abs(
        float(scalar["means"]["humidity"][-1] - scalar["means"]["humidity"][0])
    )
    if moves_air or breathes:
        gate(
            "V7 the field evolves in time",
            moved >= 50.0,
            f"mean |c({args.time:.0f}) - c(0)| {moved:.1f} ppm; x explains {explained_early:.2f} at "
            f"t=0, {explained:.2f} at the end",
            results,
        )
    else:
        gate(
            "V7 the field is still with no air and no people",
            bool(drift < 5.0 and drift_t < 0.05 and drift_w < 5e-5),
            f"CO2 {drift:.1f} ppm (< 5), T {drift_t:.3f} K (< 0.05), W {drift_w:.2e} kg/kg (< 5e-5) "
            f"over {args.time:.0f} s, every opening shut and nobody in the room",
            results,
        )
    # The probes are the checkpoint's own initial condition, not the air coming in the window. This
    # family stores a derived range and draws the nine probes across it, so the field is checked
    # against that range and the room mean against its midpoint; a checkpoint that stores measured
    # values per probe is checked against those. Comparing to the inlet is a different question, and
    # asking it under the name "probe mean" was the bug this replaces.
    probes = np.asarray(field.metadata.get("probe_co2_ppm") or [], dtype=float)
    at_probes = np.asarray(scalar["at_probes_t0"][:, 4], dtype=float)
    if probes.size == 2:
        probe_lo, probe_hi = float(probes.min()), float(probes.max())
        probe_mid = 0.5 * (probe_lo + probe_hi)
        inside = bool(np.all(at_probes >= probe_lo) and np.all(at_probes <= probe_hi))
        gate(
            "S1 probe IC inside the probe range",
            inside,
            f"field at the nine probes {at_probes.min():.0f}-{at_probes.max():.0f} ppm, spread "
            f"{at_probes.max() - at_probes.min():.1f} ppm, range {probe_lo:.0f}-{probe_hi:.0f}",
            results,
        )
    elif probes.size:
        probe_mid = float(probes.mean())
        worst_probe = float(
            np.max(np.abs(at_probes - probes)) / max(float(np.min(np.abs(probes))), 1.0)
        )
        gate(
            "S1 probe IC",
            worst_probe <= 0.05,
            f"worst probe off by {worst_probe * 100:.1f} %",
            results,
        )
    else:
        probe_mid = float(args.co2)
    bulk = scalar["means"]["co2"][0]
    gate(
        "S2 bulk equals the probe mean",
        abs(bulk - probe_mid) <= 0.10 * max(probe_mid, 1.0),
        f"interior mean {bulk:.0f} ppm vs the probe mean {probe_mid:.0f} ppm "
        f"(inlet air {args.co2:.0f})",
        results,
    )
    # A flat box makes a fraction of the span meaningless: dividing a 0.4 K drift by a 0.00 K span
    # printed 9178 %, and dividing by 1.0 printed 0 % for a humidity that was 2 % off. When the box
    # predicts no change, the gate is the absolute drift against a physical tolerance instead.
    absolute = {"co2": 100.0, "temperature": 0.5, "humidity": 5e-4}
    digits_by_key = {"co2": 1, "temperature": 2, "humidity": 5}
    for key, name, threshold in (
        ("co2", "S3 CO2 budget", 0.20),
        ("temperature", "S5 temperature budget", 0.30),
        ("humidity", "S6 humidity budget", 0.30),
    ):
        measured, expected = scalar["means"][key], scalar["box"][key]
        span = float(np.max(expected) - np.min(expected))
        drift = float(np.max(np.abs(measured - expected)))
        tolerance = absolute[key]
        digits = digits_by_key[key]
        # A span smaller than the tolerance is not a span: the box predicts a change nobody cares
        # about, so the gate is the drift against the tolerance. Anything larger is judged as the
        # fraction of the span the well-mixed model predicts, which is what the scalar has to follow.
        if span <= tolerance:
            ok = drift <= tolerance
            measure = (
                f"box span {span:.{digits}f} below the tolerance {tolerance:.{digits}f}, "
                f"so the drift itself {drift:.{digits}f}"
            )
        else:
            ok = drift / span <= threshold
            measure = (
                f"max deviation {drift / span * 100:.0f} % of a {span:.{digits}f} span"
            )
        gate(
            name,
            ok,
            f"{measure}; measured {np.round(measured, digits).tolist()} vs "
            f"box {np.round(expected, digits).tolist()}",
            results,
        )

    if field.takes_people and args.people > 0:
        empty = field.scenario(
            args.co2, args.temperature, args.humidity, window_speed, args.door, 0.0
        )
        empty_scalar = scalar_report(field, empty, args.time, args.resolution)
        measured = scalar["means"]["co2"][-1] - empty_scalar["means"]["co2"][-1]
        budget = scalar["budget"]
        k = budget["air_changes"]
        expected = (
            budget["source_co2"] / k * (1.0 - np.exp(-k * args.time))
            if k > 0
            else float("inf")
        )
        ok = expected > 0 and abs(measured - expected) <= 0.30 * expected
        gate(
            "S4 people response",
            ok,
            f"measured {measured:+.2f} ppm, box model {expected:+.2f} ppm at t={args.time:.0f} s",
            results,
        )

    # S7: a sealed room with people must gain exactly what they emit - no more (a source the model
    # invents) and no less (a sink nobody asked for). The rates are the repo's own (opening_sources),
    # and the bands are the plan's: +-15 % of the analytic rise.
    if field.takes_people and args.people > 0:
        volume = float(field.metadata["room_volume_m3"])
        rates = people_sources(torch.tensor([float(args.people)]), volume)
        expected_c = float(rates.co2_ppm_s) * args.time
        expected_t = float(rates.temperature_k_s) * args.time
        expected_w = float(rates.moisture_kg_s) / (AIR_DENSITY * volume) * args.time
        sealed = field.scenario(
            args.co2, args.temperature, args.humidity, 0.0, 0.0, float(args.people)
        )
        sealed_scalar = scalar_report(field, sealed, args.time, args.resolution)
        got_c = float(
            sealed_scalar["means"]["co2"][-1] - sealed_scalar["means"]["co2"][0]
        )
        got_t = float(
            sealed_scalar["means"]["temperature"][-1]
            - sealed_scalar["means"]["temperature"][0]
        )
        got_w = float(
            sealed_scalar["means"]["humidity"][-1]
            - sealed_scalar["means"]["humidity"][0]
        )
        inside = (
            abs(got_c - expected_c) <= 0.15 * expected_c
            and abs(got_t - expected_t) <= 0.15 * expected_t
            and abs(got_w - expected_w) <= 0.15 * expected_w
        )
        gate(
            "S7 sealed accumulation",
            inside,
            f"CO2 {got_c:+.1f} of {expected_c:+.1f} ppm, T {got_t:+.3f} of {expected_t:+.3f} K, "
            f"W {got_w:+.2e} of {expected_w:+.2e} kg/kg at {args.time:.0f} s",
            results,
        )

    # S8: with a concentration above the inlet's and clean air outside, the room's mean must decay at the
    # air-change rate its own openings carry - k_eff / (Q/V) in [0.6, 1.4]. Below it the scalar is
    # stagnant (the flow does not flush it); above it the room is ventilated twice (a Dirichlet inlet AND
    # the room-scale exchange), which is exactly the double count the closure switch prevents. The fit
    # starts at 60 s so the initial-condition transient is not the answer.
    supply = float(np.mean(scenario["windows"])) * opening_area(
        field.metadata["window_bounds"]
    )
    volume = float(field.metadata["room_volume_m3"])
    k_supply = supply / volume if volume > 0.0 else 0.0
    if k_supply > 0.0:
        fit_times = np.linspace(0.2 * args.time, args.time, 9)
        fit_pts = field.grid(args.resolution)
        means = np.array(
            [
                float(np.mean(field.at(fit_pts, float(when), scenario)[:, 4]))
                for when in fit_times
            ]
        )
        inlet_co2 = float(field.metadata.get("ambient_co2_ppm", 420.0))
        excess = means - inlet_co2
        keep = excess > 1.0
        if int(keep.sum()) >= 3:
            k_eff = -float(np.polyfit(fit_times[keep], np.log(excess[keep]), 1)[0])
            gate(
                "S8 decay time constant",
                0.6 <= k_eff / k_supply <= 1.4,
                f"k_eff {k_eff:.4e} 1/s over {fit_times[0]:.0f}-{fit_times[-1]:.0f} s against the "
                f"supply's {k_supply:.4e} 1/s, ratio {k_eff / k_supply:.2f} (want 0.6-1.4)",
                results,
            )
        else:
            gate(
                "S8 decay time constant",
                False,
                f"the room's mean never fell below {inlet_co2 + 1:.0f} ppm in "
                f"{args.time:.0f} s: {np.round(means, 1).tolist()}",
                results,
            )

    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "checkpoint": args.checkpoint,
                    "scenario": {
                        "people": args.people,
                        "window": window_speed,
                        "door": args.door,
                        "balanced": bool(args.balanced),
                        "co2": args.co2,
                        "time": args.time,
                    },
                    "equations": eq,
                    "velocity": {
                        "interior_speed": interior,
                        "x_variance_explained": explained,
                    },
                    "walls": walls,
                    "openings": openings,
                    "means": {
                        "times": scalar["times"].tolist(),
                        **{k: v.tolist() for k, v in scalar["means"].items()},
                        "box": {k: v.tolist() for k, v in scalar["box"].items()},
                    },
                    "gates": results,
                },
                handle,
                indent=2,
            )
        print(f"wrote {args.json}")

    failed = [row["gate"] for row in results if not row["ok"]]
    passed = len(results) - len(failed)
    if failed:
        print(
            f"\nBAD  {passed}/{len(results)} gates passed. Failed: {', '.join(failed)}."
        )
        print(
            "     Flow gates fail when the field is not the air (V1-V6, A1, A2); scalar gates fail "
            "when what it carries is wrong (S3, S5-S8). Fix the flow first - the numbers are above."
        )
        return 1
    print(
        f"\nGOOD all {len(results)} gates passed: the equations, the walls and the openings are inside "
        f"their tolerances, and CO2, temperature and humidity follow their budgets at this scenario."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
