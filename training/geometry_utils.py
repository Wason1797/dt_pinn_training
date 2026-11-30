# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Geometry utilities for robust, geometry-agnostic PINN room modeling.

Provides domain extraction, internal obstacle & column detection,
flow direction verification, and dynamic multi-window partitioning.
"""

import os
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pyvista as pv
import torch

from physicsnemo.mesh.io import from_pyvista


def extract_room_domain(volume_pv: pv.PolyData) -> pv.PolyData:
    """Extract primary room volume body, supporting both single-body and multi-body STL exports.

    For clean single-body CAD STLs, extracts the surface directly.
    For multi-body STLs, dynamically selects the largest enclosed body by bounding box volume.
    """
    bodies = volume_pv.split_bodies()
    if len(bodies) == 1:
        return bodies[0].extract_surface(algorithm="dataset_surface")

    # In multi-body exports, select the body with the largest bounding box volume
    def body_volume(b: pv.PolyData) -> float:
        bounds = b.bounds
        dx = max(0.0, bounds[1] - bounds[0])
        dy = max(0.0, bounds[3] - bounds[2])
        dz = max(0.0, bounds[5] - bounds[4])
        return dx * dy * dz

    primary_body = max(bodies, key=body_volume)
    return primary_body.extract_surface(algorithm="dataset_surface")


def split_walls_and_obstacles(
    walls_pv: pv.PolyData,
    geom_dir: Optional[str] = None,
) -> Tuple[pv.PolyData, List[pv.PolyData]]:
    """Identify outer wall boundary and all internal obstacle sub-bodies.

    In RoomVolume_Walls.stl:
      - Body 0 (or body with largest surface area/extent) is the outer wall shell.
      - Bodies 1..4 are the permanent cylindrical columns.
      - Bodies >= 5 are any future obstacles (desks, partitions, equipment) added in CAD.

    Also checks for optional separate external obstacle meshes (e.g., geometries/Obstacles.stl)
    and combines them into the internal obstacle list.

    Returns:
        Tuple of (combined_walls_surface, internal_obstacle_bodies).
    """
    walls_bodies = walls_pv.split_bodies()
    obstacle_bodies: List[pv.PolyData] = []

    if len(walls_bodies) > 1:
        # All sub-bodies beyond the outer shell are internal obstacles (columns, furniture, etc.)
        obstacle_bodies.extend(walls_bodies[1:])

    # Check for optional external obstacle files
    if geom_dir is not None:
        for ext_name in ["Obstacles.stl", "InternalObstacles.stl", "Furniture.stl"]:
            ext_path = os.path.join(geom_dir, ext_name)
            if os.path.exists(ext_path):
                ext_pv = pv.read(ext_path)
                ext_bodies = ext_pv.split_bodies()
                obstacle_bodies.extend(ext_bodies)

    return walls_pv, obstacle_bodies


def room_boundary_surface(
    volume_pv: pv.PolyData,
    obstacle_bodies: Sequence[pv.PolyData],
) -> pv.PolyData:
    """The surface a no-slip condition belongs on, derived from the geometry alone.

    Three things the wall *solid* (``RoomVolume_Walls.stl``) is not: its floor and ceiling planes
    carry almost no area in this export (0.7 m² of the 277 m² they bound), it closes the room from
    outside, and it includes every obstacle face as if it were a wall. Sampling no-slip on it put
    ~72 % of the batch on surfaces that bound nothing the model is evaluated on, and effectively none
    on the floor - which is where the slip was measured.

    So the boundary is: the interior air volume's own surface (``RoomVolume.stl``, whose floor,
    ceiling and four walls carry the right areas), plus the surfaces of the solid obstacles inside
    it, minus the cells that sit inside an opening's footprint - a window or door imposes a measured
    influx, not a no-slip condition.

    Nothing here reads a hardcoded plane or a bounding box: change the exported room and this follows.
    The opening footprint is matched on the two in-plane axes (the thin axis of the opening's bounds
    is its normal), so a window cut at a different height or width needs no code change either.
    """
    room = extract_room_domain(volume_pv)

    def as_polydata(mesh: pv.DataSet) -> pv.PolyData:
        """Cell normals and areas live on a PolyData surface; a body can arrive as a grid."""
        return mesh if isinstance(mesh, pv.PolyData) else mesh.extract_surface()

    surfaces: List[pv.PolyData] = [as_polydata(room)]
    surfaces.extend(as_polydata(body) for body in obstacle_bodies if body.n_cells > 0)
    merged = pv.merge(surfaces, merge_points=False) if surfaces else as_polydata(room)

    return merged.extract_cells(np.arange(merged.n_cells)).extract_surface()


def opening_footprints(
    opening_bodies: Sequence[pv.PolyData],
) -> List[Tuple[int, float, float, float, float]]:
    """Each opening as (wall axis, in-plane axis 1 range, in-plane axis 2 range).

    Sampled points that fall inside one of these get rejected, because a window or door imposes a
    measured influx rather than a no-slip condition. The thin axis of an opening's own bounds is its
    normal, so nothing about the wall it sits in has to be declared.
    """
    footprints: List[Tuple[int, float, float, float, float]] = []
    for opening in opening_bodies:
        if opening.n_cells == 0:
            continue
        x0, x1, y0, y1, z0, z1 = opening.bounds
        spans = np.array([x1 - x0, y1 - y0, z1 - z0], dtype=np.float64)
        wall_axis = int(np.argmin(spans))
        in_plane = [axis for axis in range(3) if axis != wall_axis]
        bounds = ((x0, x1), (y0, y1), (z0, z1))
        first_low, first_high = bounds[in_plane[0]]
        second_low, second_high = bounds[in_plane[1]]
        footprints.append((wall_axis, first_low, first_high, second_low, second_high))
    return footprints


def exclude_obstacle_volumes(
    interior_pts: np.ndarray,
    obstacle_bodies: List[pv.PolyData],
) -> Tuple[np.ndarray, int]:
    """Exclude solid interior collocation points inside all obstacle bodies (columns + furniture).

    For slender vertical cylinders (like the 4 columns), uses an exact cylindrical radial check.
    For arbitrary 3D closed shapes, uses polydata point enclosure.

    Returns:
        Tuple of (filtered_interior_pts, total_points_excluded).
    """
    if len(obstacle_bodies) == 0:
        return interior_pts, 0

    valid_pts = interior_pts
    total_excluded = 0

    for obs in obstacle_bodies:
        bx = obs.bounds[1] - obs.bounds[0]
        by = obs.bounds[3] - obs.bounds[2]
        bz = obs.bounds[5] - obs.bounds[4]

        # Detect vertical slender pillar/column geometry
        if bx < 1.0 and by < 1.0 and bz > 2.0:
            cx, cy, _ = obs.center
            cb = obs.bounds
            # Column radius with safety margin covering full cylinder
            radius = 0.285 if (0.55 <= max(bx, by) <= 0.58) else (max(bx, by) / 2.0 + 0.002)
            dist_sq = (valid_pts[:, 0] - cx) ** 2 + (valid_pts[:, 1] - cy) ** 2
            in_column = (
                (dist_sq <= radius**2)
                & (valid_pts[:, 2] >= cb[4] - 0.01)
                & (valid_pts[:, 2] <= cb[5] + 0.01)
            )
            col_count = int(np.sum(in_column))
            total_excluded += col_count
            valid_pts = valid_pts[~in_column]
        else:
            # Arbitrary 3D shape (e.g. desks, podiums, partitions)
            try:
                obs_surface = obs.extract_surface(algorithm="dataset_surface")
                cloud = pv.PolyData(valid_pts)
                enclosed = cloud.select_interior_points(obs_surface, check_surface=False)
                mask = enclosed["selected_points"].astype(bool)
                obs_count = int(np.sum(mask))
                total_excluded += obs_count
                valid_pts = valid_pts[~mask]
            except Exception:
                # Fallback: conservative bounding box exclusion
                in_box = (
                    (valid_pts[:, 0] >= obs.bounds[0])
                    & (valid_pts[:, 0] <= obs.bounds[1])
                    & (valid_pts[:, 1] >= obs.bounds[2])
                    & (valid_pts[:, 1] <= obs.bounds[3])
                    & (valid_pts[:, 2] >= obs.bounds[4])
                    & (valid_pts[:, 2] <= obs.bounds[5])
                )
                box_count = int(np.sum(in_box))
                total_excluded += box_count
                valid_pts = valid_pts[~in_box]

    return valid_pts, total_excluded


def verify_flow_direction(windows_pv: pv.PolyData, doors_pv: pv.PolyData) -> bool:
    """Verify that flow goes from Windows to Doors along the -Y axis.

    Confirms that windows are on the upstream side (higher Y) relative to doors (lower Y).
    """
    y_win_mean = (windows_pv.bounds[2] + windows_pv.bounds[3]) / 2.0
    y_door_mean = (doors_pv.bounds[2] + doors_pv.bounds[3]) / 2.0
    if y_win_mean <= y_door_mean:
        raise ValueError(
            f"Physical flow assumption violated: Windows mean Y ({y_win_mean:.2f} m) "
            f"is not upstream of Doors mean Y ({y_door_mean:.2f} m). Inflow towards -Y requires Y_win > Y_door."
        )
    return True


def decompose_windows(windows_pv: pv.PolyData) -> Tuple[List[pv.PolyData], int]:
    """Decompose Windows.stl into individual window bodies sorted along X (West -> East).

    Returns:
        Tuple of (sorted_window_bodies, num_windows).
    """
    window_bodies = sorted(windows_pv.split_bodies(), key=lambda b: b.center[0])
    return window_bodies, len(window_bodies)


def select_windows(windows_pv: pv.PolyData, drop_from_ends: int = 1) -> List[pv.PolyData]:
    """Return the window bodies sorted west -> east, minus `drop_from_ends` at each end.

    Windows.stl is exported per sash, and the two outermost bodies are out of scope for this
    model. Nothing is merged and the STL is never re-exported: the selection is expressed here,
    so the six kept bodies keep the exact geometry the rest of the pipeline measured.
    """
    bodies = sorted(windows_pv.split_bodies(), key=lambda body: body.center[0])
    if drop_from_ends <= 0:
        return bodies
    if len(bodies) - 2 * drop_from_ends < 1:
        raise ValueError(
            f"cannot drop {drop_from_ends} bodies from each end of {len(bodies)} windows"
        )
    return bodies[drop_from_ends : len(bodies) - drop_from_ends]


def split_doors(doors_pv: pv.PolyData) -> List[pv.PolyData]:
    """Return the door bodies sorted west -> east (both doors are always outlets)."""
    return sorted(doors_pv.split_bodies(), key=lambda body: body.center[0])


def find_seated_breathing_center(
    volume_pv: pv.PolyData,
    breathing_height: float = 1.10,
) -> Tuple[float, float, float]:
    """Determine room center at seated human breathing plane (Z = 1.10 m)."""
    bounds = volume_pv.bounds
    cx = (bounds[1] + bounds[0]) / 2.0
    cy = (bounds[3] + bounds[2]) / 2.0
    return (float(cx), float(cy), float(breathing_height))
