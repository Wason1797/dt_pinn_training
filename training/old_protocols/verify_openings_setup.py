# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Verify the openings model's geometry, probes, units, layout and residual scaling.

Run from the repo root:  .venv/bin/python training/verify_openings_setup.py
Prints one PASS/FAIL line per check and exits non-zero on the first failure.
"""

import sys
from pathlib import Path
from typing import Tuple

import pyvista as pv

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GEOM = REPO_ROOT / "geometries"

# Run as a script, `sys.path[0]` is this directory, so `training.…` would need the repo root on the
# path. uv installs the dependencies but not the project (there is no build backend), so do it here
# rather than requiring PYTHONPATH or a `-m` invocation.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

WINDOW_COUNT = 6
DOOR_COUNT = 2
PROBE_COUNT = 9


def check(label: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"PASS  {label}{f' ({detail})' if detail else ''}")
        return
    print(f"FAIL  {label}{f' ({detail})' if detail else ''}")
    sys.exit(1)


def room_bounds() -> Tuple[float, float, float, float, float, float]:
    x_min, x_max, y_min, y_max, z_min, z_max = (
        float(value) for value in pv.read(str(GEOM / "RoomVolume.stl")).bounds
    )
    return (x_min, x_max, y_min, y_max, z_min, z_max)


def selected_bodies():
    """The six kept window bodies and the two door bodies, read once per check."""
    from training.old_protocols.geometry_utils import select_windows, split_doors

    windows = select_windows(pv.read(str(GEOM / "Windows.stl")), drop_from_ends=1)
    doors = split_doors(pv.read(str(GEOM / "Doors.stl")))
    return windows, doors


def check_geometry() -> None:
    windows_pv = pv.read(str(GEOM / "Windows.stl"))
    all_windows = sorted(windows_pv.split_bodies(), key=lambda body: body.center[0])
    windows, doors = selected_bodies()

    check("STL still has 8 window bodies (not re-exported)", len(all_windows) == 8, str(len(all_windows)))
    check("six windows selected", len(windows) == WINDOW_COUNT, str(len(windows)))
    check("door count", len(doors) == DOOR_COUNT, str(len(doors)))
    check(
        "the two extremes are the ones ignored",
        [round(body.center[0], 2) for body in windows] == [4.41, 5.10, 7.79, 9.81, 10.50, 13.20],
        str([round(body.center[0], 2) for body in windows]),
    )
    check(
        "selected windows keep their X ranges",
        [(round(b.bounds[0], 2), round(b.bounds[1], 2)) for b in windows]
        == [(4.11, 4.72), (4.79, 5.40), (7.49, 8.10), (9.50, 10.11), (10.19, 10.80), (12.89, 13.50)],
    )


def check_probes() -> None:
    from training.old_protocols.openings_physics import resolve_probe_positions

    windows, doors = selected_bodies()
    probes = resolve_probe_positions(room_bounds(), windows, doors)

    check("probe count", len(probes) == PROBE_COUNT, str(len(probes)))
    check(
        "all probes are 33 cm below the roof",
        all(abs(point[2] - 2.8011) < 1e-3 for point in probes),
        f"z = {probes[0][2]:.4f}",
    )
    check(
        "probe 0 is the room centre",
        (round(probes[0][0], 2), round(probes[0][1], 2)) == (7.79, 4.57),
        f"({probes[0][0]:.2f}, {probes[0][1]:.2f})",
    )
    check(
        "window probes sit 70 cm inside the window plane",
        all(abs(point[1] - 8.136) < 1e-3 for point in probes[1:7]),
        f"y = {probes[1][1]:.3f}",
    )
    check(
        "window probes keep the window X centres",
        [round(point[0], 2) for point in probes[1:7]] == [4.41, 5.10, 7.79, 9.81, 10.50, 13.20],
        str([round(point[0], 2) for point in probes[1:7]]),
    )
    check(
        "door probes sit 70 cm inside the door plane",
        all(abs(point[1] - 0.7946) < 1e-3 for point in probes[7:9]),
        f"y = {probes[7][1]:.4f}",
    )


def check_explicit_probes() -> None:
    """An explicit list must be used verbatim, and a bad one must raise."""
    from training.old_protocols.openings_physics import resolve_probe_positions

    windows, doors = selected_bodies()
    bounds = room_bounds()
    derived = resolve_probe_positions(bounds, windows, doors)
    explicit = [[point[0], point[1], point[2]] for point in derived]
    # Move the centre probe 5 cm and confirm the list is taken as given, not re-derived.
    explicit[0][2] = derived[0][2] - 0.05

    resolved = resolve_probe_positions(bounds, windows, doors, explicit=explicit)
    check(
        "explicit probes win verbatim",
        resolved[0][2] == derived[0][2] - 0.05,
        f"z = {resolved[0][2]:.4f}",
    )
    check("explicit probes keep the order", resolved[1:] == derived[1:])

    try:
        resolve_probe_positions(bounds, windows, doors, explicit=explicit[:5])
    except ValueError as exc:
        check("a short explicit list raises", "9 positions" in str(exc), str(exc)[:40])
    else:
        check("a short explicit list raises", False)

    outside = [list(point) for point in derived]
    outside[3] = [outside[3][0], 99.0, outside[3][2]]
    try:
        resolve_probe_positions(bounds, windows, doors, explicit=outside)
    except ValueError as exc:
        check("an out-of-room position raises", "outside the room" in str(exc), str(exc)[:40])
    else:
        check("an out-of-room position raises", False)


def check_physics() -> None:
    import torch

    from training.old_protocols.openings_physics import (
        G_PER_M3_PER_PPM,
        inlet_ramp,
        opening_target,
        ppm_to_g_per_m3,
        ratio_to_relative_humidity,
        relative_humidity_to_ratio,
        saturation_vapour_pressure_pa,
    )

    check("ppm->g/m3 constant", 1.75e-3 < G_PER_M3_PER_PPM < 1.90e-3, f"{G_PER_M3_PER_PPM:.4e}")
    check(
        "420 ppm ~ 0.77 g/m3",
        abs(ppm_to_g_per_m3(420.0) - 0.769) < 0.01,
        f"{ppm_to_g_per_m3(420.0):.3f}",
    )

    # Magnus-Tetens: 2.34 kPa at 20 degC is the textbook saturation pressure over water.
    check(
        "saturation vapour pressure at 20 degC",
        abs(saturation_vapour_pressure_pa(20.0) - 2339.0) < 12.0,
        f"{saturation_vapour_pressure_pa(20.0):.0f} Pa",
    )
    # 45 % RH at 21 degC is a humidity ratio of ~6.9 g/kg, the value the room sits at.
    ratio = relative_humidity_to_ratio(45.0, 21.0)
    check("45 % RH at 21 degC is ~0.0069 kg/kg", abs(ratio - 0.00693) < 5e-5, f"{ratio:.5f} kg/kg")
    # The occupancy family trains with no inlet spin-up: an open opening is at its measured speed at
    # t = 0, so the twin's first frame carries the flow instead of starting from still air.
    t = torch.tensor([[0.0], [1.0], [10.0]])
    no_ramp = inlet_ramp(t, 0.0)
    check(
        "no inlet ramp: factor is 1 at every t",
        bool(torch.all(no_ramp == 1.0)),
        f"{no_ramp.flatten().tolist()}",
    )
    ramp = inlet_ramp(t, 2.0)
    check(
        "the ramp alone starts at 0: inlet_ramp(2 s) is 0, 0.905, 1.0",
        float(ramp[0]) == 0.0 and float(ramp[2]) > 0.99,
        f"{[round(float(value), 3) for value in ramp.flatten()]}",
    )

    # An open opening starts at the floor, never at exactly zero, and a closed one stays exactly zero.
    speeds = torch.tensor([[0.0], [0.001], [1.0], [5.0]])
    zeros = torch.zeros(4, 1)
    at_zero = opening_target(speeds, zeros, 0.05, 0.001)
    check(
        "an open opening starts at the floor, not at zero",
        all(abs(float(value) - 0.001) < 1e-9 for value in at_zero[1:]),
        f"{[round(float(value), 6) for value in at_zero.flatten()]}",
    )
    check(
        "a closed opening stays exactly zero at every t",
        bool(
            torch.all(
                opening_target(
                    torch.zeros(4, 1),
                    torch.tensor([[0.0], [1.0], [50.0], [300.0]]),
                    0.05,
                    0.001,
                )
                == 0.0
            )
        ),
        "0.0 at t = 0, 1, 50 and 300 s",
    )
    reached = opening_target(torch.ones(1, 1), torch.tensor([[0.05]]), 0.05, 0.001)
    check(
        "an open opening is at its speed 50 ms later",
        float(reached[0]) > 0.99,
        f"{float(reached[0]):.4f} m/s of a 1 m/s window",
    )

    # The shipped config must ramp in milliseconds and start open openings at the floor.
    from pathlib import Path as _Path

    import yaml as _yaml

    for config_name in (
        "config_openings_occupancy.yaml",
        "config_openings_ventilation.yaml",
    ):
        config_path = _Path(__file__).resolve().parent / config_name
        physics_config = _yaml.safe_load(config_path.read_text())["physics"]
        tau = float(physics_config["tau_ramp"])
        floor = float(physics_config["inlet_floor"])
        check(
            f"{config_name} ramps in milliseconds from the floor",
            0.0 < tau <= 0.1 and floor == 0.001,
            f"tau_ramp={tau} s, inlet_floor={floor} m/s",
        )

    check(
        "RH -> W -> RH round-trips",
        abs(ratio_to_relative_humidity(ratio, 21.0) - 45.0) < 1e-6,
        f"{ratio_to_relative_humidity(ratio, 21.0):.6f} %",
    )


def check_layout() -> None:
    from training.old_protocols.openings_inputs import build_input_layout, build_output_layout, probe_names

    layout = build_input_layout(num_windows=6, num_doors=2)
    check("layout width", len(layout) == 39, str(len(layout)))
    check("layout prefix", layout[:4] == ["x", "y", "z", "t"], str(layout[:4]))
    check(
        "35 measured columns and nothing else",
        len(layout) - 4 == 35,
        f"{len(layout) - 4} measurement columns",
    )

    wide = build_input_layout(num_windows=6, num_doors=2, with_occupants=True)
    check("the occupancy layout is 40 columns", len(wide) == 40, str(len(wide)))
    check("n_people is the last column", wide[-1] == "n_people", wide[-1])
    check(
        "the occupancy layout is the base layout plus one column",
        wide[:-1] == layout,
        str(wide[-2:]),
    )

    co2_probes = probe_names(layout, "co2")
    temperature_probes = probe_names(layout, "temperature")
    humidity_probes = probe_names(layout, "humidity")
    check(
        "nine probes per quantity, centre first",
        co2_probes[0] == "probe_0_co2"
        and co2_probes[1:7] == [f"window_{i}_co2" for i in range(1, 7)]
        and co2_probes[7:9] == ["door_1_co2", "door_2_co2"],
        str(co2_probes),
    )
    check(
        "temperature and humidity share that order",
        temperature_probes == [name.replace("_co2", "_temperature") for name in co2_probes]
        and humidity_probes == [name.replace("_co2", "_humidity") for name in co2_probes],
        str(humidity_probes[:3]),
    )
    check(
        "one measurement, one column: no separate inlet/probe pair",
        not any("probe_window" in name or "probe_door" in name or "inlet" in name for name in layout),
        str([name for name in layout if "inlet" in name or "probe_window" in name]),
    )
    check(
        "each window carries velocity, co2, temperature and humidity",
        layout[4:28]
        == [f"window_{i}_{q}" for q in ("velocity", "co2", "temperature", "humidity") for i in range(1, 7)],
        str(layout[4:10]),
    )
    check(
        "each door carries velocity, co2, temperature and humidity",
        layout[28:36]
        == [f"door_{i}_{q}" for q in ("velocity", "co2", "temperature", "humidity") for i in range(1, 3)],
        str(layout[28:36]),
    )
    check(
        "the centre probe closes the layout",
        layout[36:] == ["probe_0_co2", "probe_0_temperature", "probe_0_humidity"],
        str(layout[36:]),
    )
    check(
        "no opening state anywhere",
        not any(name.endswith("_open") for name in layout),
        str([name for name in layout if name.endswith("_open")]),
    )
    check(
        "output layout: velocity, CO2, temperature, humidity ratio, no occupancy",
        build_output_layout()
        == ["u", "v", "w", "p", "co2_ppm", "temperature_c", "humidity_ratio"],
        str(build_output_layout()),
    )
    try:
        probe_names(layout, "pressure")
    except ValueError:
        check("an unknown probe quantity raises", True)
    else:
        check("an unknown probe quantity raises", False)


def check_residual_magnitude() -> None:
    """Every equation must be non-zero on a synthetic field and scaled to O(1)."""
    import torch

    from training.old_protocols.openings_physics import compute_mass_balance_residuals

    coords = torch.rand(256, 3, dtype=torch.float32) * torch.tensor([15.5, 9.1, 3.1])
    coords.requires_grad_(True)
    t = (torch.rand(256, 1, dtype=torch.float32) * 300.0).requires_grad_(True)

    x, y, z = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]
    # Every channel must depend on t, or autograd refuses the d/dt term: a real network output
    # always does. The 0.0 * t terms keep a channel constant in time but still graph-linked.
    # The flow field is deliberately not divergence-free (u has a y-dependence, v an x-dependence and
    # w a z-dependence): a divergence-free test field would make the continuity residual identically
    # zero and hide exactly the kind of unwired term this check is for.
    temperature = 21.0 + 4.0 * torch.sin(x / 4.0) + 0.05 * t
    # The humidity channel is a ratio (kg/kg), not percent: ~7 g/kg with a 1 g/kg spatial swing.
    humidity = 0.007 + 0.001 * torch.cos(y / 3.0) + 0.00001 * t
    out = torch.cat(
        [
            0.5 * torch.sin(y) + 0.2 * z + 0.0 * t,
            -0.8 + 0.3 * torch.sin(x) + 0.0 * t,
            0.1 * torch.cos(z) + 0.0 * t,
            0.7 * torch.sin(x / 2.0) * torch.cos(z / 3.0) + 0.0 * t,
            800.0 + 200.0 * torch.sin(x / 3.0) * torch.cos(y / 2.0) + 0.5 * t,
            temperature,
            humidity,
        ],
        dim=1,
    )

    ventilation = torch.full((256, 1), 0.002, dtype=torch.float32)
    outdoor_ratio = torch.full((256, 1), 0.008, dtype=torch.float32)

    def residuals_for(
        field: "torch.Tensor",
        ventilation_rate: "torch.Tensor" = ventilation,
        scalar_exchange: bool = False,
    ):
        return compute_mass_balance_residuals(
            coords=coords,
            t=t,
            out=field,
            nu=0.01,
            rho=1.0,
            D=0.005,
            humidity_diffusivity=0.005,
            ventilation=ventilation_rate,
            outdoor_ratio=outdoor_ratio,
            moisture_generation_kg_s=0.0,
            condensation_kg_s=0.0,
            room_volume_m3=445.0,
            humidity_ref=0.002,
            beta=0.0334,
            t_ambient=21.0,
            alpha=0.005,
            t_ref=5.0,
            c_ref=1000.0,
            scalar_exchange=scalar_exchange,
        )

    residuals = residuals_for(out)
    check("residuals are finite", all(bool(torch.isfinite(v).all()) for v in residuals.values()))
    check(
        "the equation set is continuity, three momenta, dispersion, energy and humidity",
        set(residuals)
        == {
            "continuity",
            "momentum_x",
            "momentum_y",
            "momentum_z",
            "transport",
            "energy",
            "humidity",
        },
        str(sorted(residuals)),
    )
    check(
        "no occupancy channel is served",
        out.shape[1] == 7,
        f"{out.shape[1]} channels",
    )
    # A residual that is identically zero means the term is not wired in - the failure that let the
    # first run "converge" with a constant field and an identically zero physics loss.
    magnitudes = {
        name: float(torch.max(torch.abs(value)).detach()) for name, value in residuals.items()
    }
    check(
        "no residual is identically zero",
        all(magnitude > 1e-6 for magnitude in magnitudes.values()),
        str({name: f"{value:.2e}" for name, value in magnitudes.items()}),
    )
    worst = max(magnitudes.values())
    check(
        "residuals are O(1) after non-dimensionalising",
        worst < 50.0,
        f"max |res| = {worst:.2f}",
    )

    # Buoyancy must actually enter the vertical momentum: holding T at ambient has to change it.
    isothermal = torch.cat([out[:, :5], torch.full_like(temperature, 21.0), out[:, 6:]], dim=1)
    delta = float(
        torch.max(torch.abs(residuals["momentum_z"] - residuals_for(isothermal)["momentum_z"])).detach()
    )
    check(
        "a temperature anomaly changes momentum_z (Boussinesq)",
        delta > 1e-3,
        f"max |delta| = {delta:.4f}",
    )

    # The scalar equations must react to their own field, not to a shared one.
    varied = torch.cat([out[:, :6], torch.full_like(humidity, 45.0)], dim=1)
    humidity_delta = float(
        torch.max(torch.abs(residuals["humidity"] - residuals_for(varied)["humidity"])).detach()
    )
    check(
        "flattening humidity changes the humidity residual",
        humidity_delta > 1e-6,
        f"max |delta| = {humidity_delta:.2e}",
    )

    # The three scalars exchange with the room's air at one switch: with it on, the air-change rate
    # must move the humidity balance; with it off (the default, and what every pre-existing checkpoint
    # keeps) it must not touch any of them. The second half is the contract that stopped CO2 exchanging
    # while its vapour did not.
    faster = torch.full((256, 1), 0.05, dtype=torch.float32)
    vented = residuals_for(out, ventilation_rate=faster, scalar_exchange=True)
    vent_delta = float(torch.max(torch.abs(vented["humidity"] - residuals["humidity"])).detach())
    check(
        "with scalar_exchange on, a ten-fold higher air-change rate changes the humidity residual",
        vent_delta > 1e-3,
        f"max |delta| = {vent_delta:.3f}",
    )
    gated_off = residuals_for(out, ventilation_rate=faster, scalar_exchange=False)
    quiet = {
        name: float(torch.max(torch.abs(gated_off[name] - residuals[name])).detach())
        for name in ("transport", "energy", "humidity")
    }
    check(
        "with scalar_exchange off, the air-change rate touches no scalar",
        all(delta < 1e-12 for delta in quiet.values()),
        str({name: f"{delta:.1e}" for name, delta in quiet.items()}),
    )


def check_feature_scaling() -> None:
    """Scaling must map every feature into [-1, 1] and keep the activation out of saturation."""
    import torch
    from physicsnemo.models.mlp.fully_connected import FullyConnected

    from training.old_protocols.openings_inputs import build_input_layout, build_output_layout
    from training.old_protocols.openings_physics import feature_scaling

    layout = build_input_layout(num_windows=6, num_doors=2)
    scale, offset = feature_scaling(
        layout,
        room_bounds(),
        t_max=300.0,
        probe_co2_ppm=(388.0, 3759.0),
        probe_temperature_c=(15.9, 30.6),
        probe_humidity_pct=(15.4, 63.9),
        velocity=(0.0, 5.0),
    )
    check("one scale per feature", len(scale) == len(layout) == len(offset), str(len(scale)))

    # The occupancy layout adds n_people, which needs its own range and otherwise must fail loudly.
    wide = build_input_layout(num_windows=6, num_doors=2, with_occupants=True)
    wide_scale, wide_offset = feature_scaling(
        wide,
        room_bounds(),
        t_max=300.0,
        probe_co2_ppm=(388.0, 3759.0),
        probe_temperature_c=(15.9, 30.6),
        probe_humidity_pct=(15.4, 63.9),
        velocity=(0.0, 5.0),
        max_people=60.0,
    )
    people_index = wide.index("n_people")
    check(
        "0 people maps to -1",
        abs(0.0 * wide_scale[people_index] + wide_offset[people_index] + 1.0) < 1e-9,
    )
    check(
        "60 people maps to +1",
        abs(60.0 * wide_scale[people_index] + wide_offset[people_index] - 1.0) < 1e-9,
    )
    try:
        feature_scaling(
            wide,
            room_bounds(),
            t_max=300.0,
            probe_co2_ppm=(388.0, 3759.0),
            probe_temperature_c=(15.9, 30.6),
            probe_humidity_pct=(15.4, 63.9),
            velocity=(0.0, 5.0),
        )
    except ValueError:
        check("a layout with n_people and no range fails", True)
    else:
        check("a layout with n_people and no range fails", False, "no ValueError")

    x_min, x_max, y_min, y_max, z_min, z_max = room_bounds()
    high = {
        "x": x_max,
        "y": y_max,
        "z": z_max,
        "t": 300.0,
        "co2": 3759.0,
        "temperature": 30.6,
        "humidity": 63.9,
        "velocity": 5.0,
    }
    low = {
        "x": x_min,
        "y": y_min,
        "z": z_min,
        "t": 0.0,
        "co2": 388.0,
        "temperature": 15.9,
        "humidity": 15.4,
        "velocity": 0.0,
    }

    def kind(name: str) -> str:
        if name in ("x", "y", "z", "t"):
            return name
        return name.rsplit("_", 1)[-1]

    upper = [high[kind(name)] * s + o for name, s, o in zip(layout, scale, offset)]
    lower = [low[kind(name)] * s + o for name, s, o in zip(layout, scale, offset)]
    check(
        "each feature range maps to [-1, 1]",
        all(abs(value - 1.0) < 1e-6 for value in upper)
        and all(abs(value + 1.0) < 1e-6 for value in lower),
        f"first feature: {lower[0]:.3f} .. {upper[0]:.3f}",
    )

    torch.manual_seed(7)
    model = FullyConnected(
        in_features=len(layout),
        out_features=len(build_output_layout()),
        num_layers=6,
        layer_size=512,
        activation_fn="tanh",
        skip_connections=False,
        weight_norm=False,
    )
    features = torch.rand(512, len(layout)) * 2.0 - 1.0
    with torch.no_grad():
        hidden = features
        activations = []
        for layer in model.layers:
            hidden = layer(hidden)
            activations.append(float(hidden.abs().mean()))
    check(
        "hidden activations stay out of tanh saturation",
        max(activations) < 0.9,
        "mean |activation| per layer: " + ", ".join(f"{value:.2f}" for value in activations),
    )


def check_people_sources() -> None:
    """A count must become the three rates, and the residual must react to each of them."""
    import torch

    from training.old_protocols.openings_physics import compute_mass_balance_residuals
    from training.old_protocols.openings_sources import gaussian_source_shape, people_sources, zone_source

    x_min, x_max, y_min, y_max, z_min, z_max = room_bounds()
    volume = (x_max - x_min) * (y_max - y_min) * (z_max - z_min)
    check("the room volume is 444.8 m3", abs(volume - 444.8) < 1.0, f"{volume:.1f}")

    counts = torch.tensor([[0.0], [5.0], [30.0], [60.0]])
    rates = people_sources(counts, 444.8)
    check(
        "CO2 per person is 0.0123 ppm/s in this room",
        abs(float(rates.co2_ppm_s[1]) / 5.0 - 0.01228) < 1e-4,
        f"{float(rates.co2_ppm_s[1]) / 5.0:.5f} ppm/s",
    )
    check(
        "heat per person is 1.4e-4 K/s in this room",
        abs(float(rates.temperature_k_s[1]) / 5.0 - 1.398e-4) < 2e-6,
        f"{float(rates.temperature_k_s[1]) / 5.0:.2e} K/s",
    )
    check(
        "thirty people add 111 ppm in 300 s",
        abs(float(rates.co2_ppm_s[2]) * 300.0 - 110.6) < 1.0,
        f"{float(rates.co2_ppm_s[2]) * 300.0:.1f} ppm",
    )
    check("no people means no source", float(rates.co2_ppm_s[0]) == 0.0)

    centre = (7.79, 4.57, 1.10)
    grid = torch.stack(
        torch.meshgrid(
            torch.linspace(x_min + 0.01, x_max - 0.01, 40),
            torch.linspace(y_min + 0.01, y_max - 0.01, 30),
            torch.linspace(z_min + 0.01, z_max - 0.01, 20),
            indexing="ij",
        ),
        dim=-1,
    ).reshape(-1, 3)
    normaliser = float(gaussian_source_shape(grid, centre, 2.5).mean())
    check("the zone shape has a positive mean", normaliser > 0.0, f"{normaliser:.3e}")
    field = zone_source(
        grid, centre, 2.5, rates.co2_ppm_s[2].expand(grid.shape[0], 1), normaliser
    )
    check(
        "the field averages to the rate",
        abs(float(field.mean()) - float(rates.co2_ppm_s[2])) < 0.01 * float(rates.co2_ppm_s[2]),
        f"{float(field.mean()):.4f} ppm/s",
    )

    coords = torch.rand(64, 3, dtype=torch.float32) * torch.tensor([15.5, 9.1, 3.1])
    coords.requires_grad_(True)
    t = (torch.rand(64, 1, dtype=torch.float32) * 300.0).requires_grad_(True)
    out = torch.cat(
        [
            0.2 * torch.sin(coords[:, 1:2]) + 0.0 * t,
            -0.4 + 0.0 * t,
            0.1 * torch.cos(coords[:, 2:3]) + 0.0 * t,
            0.0 * t,
            800.0 + 100.0 * torch.sin(coords[:, 0:1] / 3.0) + 0.5 * t,
            21.0 + 0.2 * torch.sin(coords[:, 0:1] / 4.0) + 0.0 * t,
            0.007 + 0.0 * t,
        ],
        dim=1,
    )
    shared = dict(
        coords=coords,
        t=t,
        out=out,
        nu=0.01,
        rho=1.0,
        D=0.005,
        humidity_diffusivity=0.005,
        ventilation=torch.zeros(64, 1),
        outdoor_ratio=torch.zeros(64, 1),
        moisture_generation_kg_s=0.0,
        condensation_kg_s=0.0,
        room_volume_m3=444.8,
        humidity_ref=0.002,
        beta=0.0334,
        t_ambient=21.0,
        alpha=0.005,
        t_ref=5.0,
        c_ref=1000.0,
    )
    base = compute_mass_balance_residuals(**shared)
    co2_driven = compute_mass_balance_residuals(
        **shared,
        co2_source_ppm_s=zone_source(
            coords, centre, 2.5, rates.co2_ppm_s[2], normaliser
        ),
    )
    temperature_driven = compute_mass_balance_residuals(
        **shared,
        temperature_source_k_s=zone_source(
            coords, centre, 2.5, rates.temperature_k_s[2], normaliser
        ),
    )
    moisture_driven = compute_mass_balance_residuals(
        **{**shared, "moisture_generation_kg_s": rates.moisture_kg_s[2]}
    )
    check(
        "a CO2 source changes the transport residual",
        float(torch.max(torch.abs(co2_driven["transport"] - base["transport"])).detach()) > 1e-4,
    )
    check(
        "a temperature source changes the energy residual",
        float(torch.max(torch.abs(temperature_driven["energy"] - base["energy"])).detach()) > 1e-5,
    )
    check(
        "moisture generation changes the humidity residual",
        float(torch.max(torch.abs(moisture_driven["humidity"] - base["humidity"])).detach()) > 1e-5,
    )


def check_window_sampling() -> None:
    """The draws must hit their stated probabilities, and the reweighting must favour rare states."""
    import torch

    from training.old_protocols.openings_sampling import WindowHistogram, WindowSampling

    sampler = WindowSampling(
        num_windows=6,
        closed_probability=0.4,
        hot_threshold=25,
        hot_all_closed_probability=0.5,
        bucket_width=10,
        fine_tune_cap=10.0,
    )
    torch.manual_seed(0)
    draw = 20000

    cool = sampler.draw(torch.full((draw, 1), 10.0))
    rate = float((sampler.open_windows(cool) == 0).float().mean())
    check(
        "a small room has every window shut at 0.4**6",
        abs(rate - 0.4**6) < 0.002,
        f"{rate:.4f} vs {0.4**6:.4f}",
    )

    hot = sampler.draw(torch.full((draw, 1), 30.0))
    hot_rate = float((sampler.open_windows(hot) == 0).float().mean())
    expected = 0.5 + 0.5 * 0.4**6
    check(
        "a full room is shut more often",
        abs(hot_rate - expected) < 0.02,
        f"{hot_rate:.3f} vs {expected:.3f}",
    )

    histogram = WindowHistogram(bucket_width=10)
    histogram.counts[(2, 0)] = 1000  # 20-29 people, every window shut
    histogram.counts[(2, 6)] = 1  # 20-29 people, every window open
    weights = histogram.weights(num_states=7, cap=10.0)
    ratio = float(weights[2, 6]) / float(weights[2, 0])
    check("the rare state weighs more", ratio > 5.0, f"{ratio:.2f}x")
    check("the weight ratio is capped at fine_tune_cap", ratio <= 10.0 * 1.0001, f"{ratio:.2f}x")

    weighted = sampler.draw(torch.full((draw, 1), 25.0), weights=weights)
    weighted_rate = float((sampler.open_windows(weighted) == 6).float().mean())
    base_rate = 0.6**6
    check(
        "the reweighted draw picks the rare state more often",
        weighted_rate > 2.0 * base_rate,
        f"{weighted_rate:.3f} vs {base_rate:.3f}",
    )
    counts = sampler.open_windows(weighted)
    check("every state stays between 0 and 6", int(counts.min()) >= 0 and int(counts.max()) <= 6)

    path = Path("/tmp/sampling_histogram_check.csv")
    if path.exists():
        path.unlink()
    histogram.write_csv(str(path), iteration=1000, stage="base")
    back = WindowHistogram.read_csv(str(path), stage="base")
    check("the histogram round-trips", back.counts == histogram.counts, str(len(back.counts)))


def main() -> None:
    check_geometry()
    check_probes()
    check_explicit_probes()
    check_physics()
    check_layout()
    check_residual_magnitude()
    check_people_sources()
    check_window_sampling()
    check_feature_scaling()
    print("\nAll openings-model setup checks passed.")


if __name__ == "__main__":
    main()
