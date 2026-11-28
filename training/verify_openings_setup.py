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

REPO_ROOT = Path(__file__).resolve().parent.parent
GEOM = REPO_ROOT / "geometries"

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
    from training.geometry_utils import select_windows, split_doors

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
    from training.openings_physics import resolve_probe_positions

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
    from training.openings_physics import resolve_probe_positions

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
    from training.openings_physics import (
        G_PER_M3_PER_PPM,
        ppm_to_g_per_m3,
        source_coefficient,
    )

    check("ppm->g/m3 constant", 1.75e-3 < G_PER_M3_PER_PPM < 1.90e-3, f"{G_PER_M3_PER_PPM:.4e}")
    check(
        "420 ppm ~ 0.77 g/m3",
        abs(ppm_to_g_per_m3(420.0) - 0.769) < 0.01,
        f"{ppm_to_g_per_m3(420.0):.3f}",
    )
    # S = N * kappa with N in people/m3: 0.23 people/m3 must give ~1.26 ppm/s, the same peak the
    # multi-window model gets from 20 people in a sigma = 2.5 m breathing zone.
    kappa = source_coefficient(0.010)
    check(
        "source coefficient",
        abs(0.23 * kappa - 1.26) < 0.02,
        f"0.23 * {kappa:.2f} = {0.23 * kappa:.3f} ppm/s",
    )


def check_layout() -> None:
    from training.openings_inputs import build_input_layout, build_output_layout, probe_names

    layout = build_input_layout(num_windows=6, num_doors=2)
    check("layout width", len(layout) == 27, str(len(layout)))
    check("layout prefix", layout[:4] == ["x", "y", "z", "t"], str(layout[:4]))
    check("central probe first", layout[4] == "probe_0_co2", str(layout[4]))
    check(
        "window probe columns",
        layout[5:11] == [f"probe_window_{i}_co2" for i in range(1, 7)],
        str(layout[5:11]),
    )
    check(
        "door probe columns",
        layout[11:13] == ["probe_door_1_co2", "probe_door_2_co2"],
        str(layout[11:13]),
    )
    check(
        "window columns are velocity + inlet concentration",
        layout[13:17]
        == ["window_1_velocity", "window_1_inlet_co2", "window_2_velocity", "window_2_inlet_co2"],
        str(layout[13:17]),
    )
    check(
        "no opening state anywhere",
        not any(name.endswith("_open") for name in layout),
        str([name for name in layout if name.endswith("_open")]),
    )
    check(
        "doors carry velocity only",
        layout[-2:] == ["door_1_velocity", "door_2_velocity"],
        str(layout[-2:]),
    )
    check(
        "probe_names keeps the order",
        probe_names(layout)
        == ["probe_0_co2"]
        + [f"probe_window_{i}_co2" for i in range(1, 7)]
        + ["probe_door_1_co2", "probe_door_2_co2"],
    )
    check(
        "output layout",
        build_output_layout() == ["u", "v", "w", "p", "co2_ppm", "occupancy"],
        str(build_output_layout()),
    )


def check_residual_magnitude() -> None:
    import torch

    from training.openings_physics import compute_mass_balance_residuals

    coords = torch.rand(256, 3, dtype=torch.float32) * torch.tensor([15.5, 9.1, 3.1])
    coords.requires_grad_(True)
    t = (torch.rand(256, 1, dtype=torch.float32) * 300.0).requires_grad_(True)

    x, y = coords[:, 0:1], coords[:, 1:2]
    # Every channel must depend on t, or autograd refuses the d/dt term: a real network output
    # always does. The 0.0 * t terms keep the flow channels constant in time but still graph-linked.
    out = torch.cat(
        [
            torch.sin(y) * 0.5 + 0.0 * t,
            -torch.ones_like(x) * 0.8 + 0.0 * t,
            0.0 * t,
            0.0 * t,
            800.0 + 200.0 * torch.sin(x / 3.0) * torch.cos(y / 2.0) + 0.5 * t,
            torch.full_like(x, 0.2) + 0.0 * t,
        ],
        dim=1,
    )

    residuals = compute_mass_balance_residuals(
        coords=coords,
        t=t,
        out=out,
        nu=0.01,
        rho=1.0,
        D=0.005,
        source_kappa=5.46,
        c_ref=1000.0,
    )
    check("residuals are finite", all(bool(torch.isfinite(v).all()) for v in residuals.values()))
    worst = max(float(torch.max(torch.abs(value)).detach()) for value in residuals.values())
    check(
        "transport residual is O(1) after c_ref scaling",
        worst < 50.0,
        f"max |res| = {worst:.2f}",
    )


def main() -> None:
    check_geometry()
    check_probes()
    check_explicit_probes()
    check_physics()
    check_layout()
    check_residual_magnitude()
    print("\nAll openings-model setup checks passed.")


if __name__ == "__main__":
    main()
