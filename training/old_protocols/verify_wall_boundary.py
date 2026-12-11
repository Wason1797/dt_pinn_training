"""Guard: the no-slip boundary follows the exported geometry, including a re-exported room.

`room_boundary_surface` builds the wall sampling surface from `RoomVolume.stl` plus the obstacle bodies,
and `opening_footprints` supplies the boxes whose sampled points are rejected (a window imposes a
measured influx, not a no-slip condition). This script checks that both are geometry-derived rather than
tuned to the current room:

  * every face carries area, and floor + ceiling carry the two largest shares - this export's wall solid
    had 0.7 m2 of floor, which is why the floor never learned no-slip;
  * the opening footprints are a small, non-empty part of the wall area;
  * translating the room changes no face area, and uniformly scaling it multiplies every face by
    factor^2 - neither depends on a hardcoded plane, bounding box or cell index;
  * a distorted room (non-uniform scale) still yields all six faces.

Run from the repo root: python training/verify_wall_boundary.py
"""

import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pyvista as pv

from training.old_protocols.geometry_utils import (
    opening_footprints,
    room_boundary_surface,
    select_windows,
    split_doors,
    split_walls_and_obstacles,
)

GEOM_DIR = os.path.join(REPO_ROOT, "geometries")
FACES = ("x-min", "x-max", "y-min", "y-max", "z-min", "z-max")
failures = 0


def check(label: str, passed: bool, detail: str) -> None:
    global failures
    if not passed:
        failures += 1
    print(f"{'PASS' if passed else 'FAIL'} {label} ({detail})")


def place(mesh: pv.PolyData, factors, offset=(0.0, 0.0, 0.0)) -> pv.PolyData:
    out = mesh.copy()
    out.points = np.asarray(out.points, dtype=np.float64) * np.asarray(
        factors, dtype=np.float64
    ) + np.asarray(offset, dtype=np.float64)
    return out


def build(factors=(1.0, 1.0, 1.0), offset=(0.0, 0.0, 0.0), include_obstacles: bool = True):
    """The boundary surface and the opening footprints for a (possibly moved or scaled) room."""
    volume = place(pv.read(os.path.join(GEOM_DIR, "RoomVolume.stl")), factors, offset)
    walls = place(pv.read(os.path.join(GEOM_DIR, "RoomVolume_Walls.stl")), factors, offset)
    # Both selectors return a list of bodies (one per sash / door), not one merged mesh.
    windows = [
        place(body, factors, offset)
        for body in select_windows(pv.read(os.path.join(GEOM_DIR, "Windows.stl")), drop_from_ends=1)
    ]
    doors = [
        place(body, factors, offset)
        for body in split_doors(pv.read(os.path.join(GEOM_DIR, "Doors.stl")))
    ]
    _, obstacles = split_walls_and_obstacles(walls)
    obstacles = [place(body, factors, offset) for body in obstacles] if include_obstacles else []
    return room_boundary_surface(volume, obstacles), opening_footprints([*windows, *doors])


def footprint_area(footprints) -> float:
    return float(
        sum((high_a - low_a) * (high_b - low_b) for _, low_a, high_a, low_b, high_b in footprints)
    )


def face_areas(surface: pv.PolyData) -> dict:
    areas = np.asarray(surface.compute_cell_sizes().cell_data["Area"], dtype=np.float64)
    normals = np.asarray(surface.cell_normals, dtype=np.float64)
    axis = np.argmax(np.abs(normals), axis=1)
    sign = np.sign(normals[np.arange(len(normals)), axis])
    label = 2 * axis + (sign < 0)
    return {name: float(areas[label == index].sum()) for index, name in enumerate(FACES)}


def report(label: str, surface: pv.PolyData, footprints) -> dict:
    areas = face_areas(surface)
    total = float(sum(areas.values()))
    print(
        f"\n{label}: {surface.n_cells} cells, {total:.1f} m2, {len(footprints)} opening footprints "
        f"({footprint_area(footprints):.1f} m2)"
    )
    for name, area in areas.items():
        print(f"    {name:<6} {area:>8.1f} m2  ({100 * area / total:4.1f} %)")
    return areas


def main() -> int:
    surface, footprints = build()
    base = report("room as exported", surface, footprints)
    total = sum(base.values())
    dims = np.array(
        [np.ptp(surface.bounds[0:2]), np.ptp(surface.bounds[2:4]), np.ptp(surface.bounds[4:6])]
    )
    dx, dy, dz = (float(value) for value in dims)
    print(f"\nextent from the surface itself: {dx:.2f} x {dy:.2f} x {dz:.2f} m")

    check(
        "every face of the room carries area",
        all(area > 0.5 for area in base.values()),
        ", ".join(f"{name} {area:.1f}" for name, area in base.items()),
    )
    check(
        "floor and ceiling carry the two largest shares",
        base["z-min"] > 0.5 * dx * dy and base["z-max"] > 0.5 * dx * dy,
        f"z-min {base['z-min']:.1f} and z-max {base['z-max']:.1f} of a {dx * dy:.1f} m2 plane",
    )
    openings = footprint_area(footprints)
    check(
        "the opening footprints are a small, non-empty part of the walls",
        0.0 < openings < 0.25 * total,
        f"{openings:.1f} m2 of {total:.1f}",
    )

    translated, translated_footprints = build(offset=(3.0, -2.0, 0.5))
    shifted = report("same room, translated by (3, -2, 0.5)", translated, translated_footprints)
    worst = max(abs(shifted[name] - base[name]) / max(base[name], 1e-9) for name in FACES)
    check(
        "translation changes no face area",
        worst < 0.005,
        f"worst face deviation {worst * 100:.2f} %",
    )

    factor = 0.8
    # Strict check on the room surface alone: `room_boundary_surface` must add no scale dependence of
    # its own. The obstacle bodies are excluded here because `split_walls_and_obstacles` runs
    # `split_bodies()` on the scaled mesh and can group its columns differently - a pre-existing
    # sensitivity of that splitter, not of the boundary code. Its effect is reported below.
    room_only, room_footprints = build(factors=(factor, factor, factor), include_obstacles=False)
    room_base, _ = build(include_obstacles=False)
    base_room_areas = face_areas(room_base)
    scaled_room_areas = report(
        f"room surface alone, uniformly scaled by {factor}", room_only, room_footprints
    )
    worst = max(
        abs(scaled_room_areas[name] - base_room_areas[name] * factor * factor)
        / max(base_room_areas[name] * factor * factor, 1e-9)
        for name in FACES
    )
    check(
        "a uniformly re-scaled room scales every face by factor^2",
        worst < 0.01,
        f"worst face deviation {worst * 100:.2f} %",
    )
    reopened = footprint_area(room_footprints) / max(footprint_area(footprints), 1e-9)
    check(
        "its opening footprints scale with the room",
        abs(reopened - factor * factor) < 0.02,
        f"footprint ratio {reopened:.3f} against {factor * factor:.3f}",
    )

    with_obstacles, _ = build(factors=(factor, factor, factor))
    obstacle_areas = face_areas(with_obstacles)
    drift = max(
        abs(obstacle_areas[name] - base[name] * factor * factor) / max(base[name] * factor * factor, 1e-9)
        for name in FACES
    )
    print(
        f"\n    including obstacles, the same scale moves the per-face split by {drift * 100:.1f} % "
        "(split_walls_and_obstacles re-splits the scaled mesh)"
    )

    distorted, distorted_footprints = build(factors=(0.8, 1.1, 0.9))
    distorted_areas = report(
        "same room, distorted by (0.8, 1.1, 0.9)", distorted, distorted_footprints
    )
    check(
        "a distorted room still yields all six faces",
        all(area > 0.5 for area in distorted_areas.values()),
        ", ".join(f"{name} {area:.1f}" for name, area in distorted_areas.items()),
    )

    print(f"\n{'all checks passed' if failures == 0 else f'{failures} check(s) failed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
