"""Data-free impulsive-start potential flow on the fluid voxel lattice.

At t = 0+ an incompressible flow with a prescribed inlet normal velocity and a uniform-pressure
(traction-free) outlet is the potential flow.  Unsteady Bernoulli with a uniform outlet pressure
gives phi = const on the door planes (Dirichlet 0, the gauge), du/dn = 0 on the walls and the
closed panes and the prescribed profile on each open window.  The problem is linear, so the field
for any mu is the superposition of one basis field per window driven at mu_k = 1.

    phi_k:  div grad phi_k = 0              inside the fluid voxels
            d phi_k / d n_out = -v_n,k      on window k (v_n,k = speed_tilde * frame taper)
            d phi_k / d n_out = 0           on walls and the other windows
            phi_k = 0                       on the door planes

The solver is a 7-point finite-volume Laplacian with ghost values (ghost = phi_i + h*g, g = u.n_out)
and conjugate gradients.  Do not change the door condition to Neumann: a uniform outlet pressure is
what fixes phi there at the impulsive start.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg

DIRECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (2, 1),
    (2, -1),
)
APERTURE_REACH_CELLS = (
    1.5  # a boundary face is "on the plane" within this many cells along the axis
)


@dataclass(frozen=True)
class ApertureSpec:
    """One opening on the fluid boundary: which faces belong to it and what BC they carry."""

    kind: str  # "window" (Neumann inflow profile) | "door" (Dirichlet phi = 0)
    axis: int
    side: float  # +1 on the high-coordinate face of ``axis``, -1 on the low one
    plane: float  # coordinate along ``axis`` where the fluid meets the opening
    aperture_low: Tuple[float, float, float]
    aperture_high: Tuple[float, float, float]
    speed_tilde: float = 0.0  # U_max / U_ref with mu_k = 1 (windows only)
    delta_frame: float = 0.05  # m, the same taper width the window residual uses


@dataclass(frozen=True)
class FaceTables:
    window_g: Dict[
        Tuple[int, int], np.ndarray
    ]  # (axis, step) -> (n_windows, nx, ny, nz) u.n_out
    door: Dict[Tuple[int, int], np.ndarray]  # (axis, step) -> (nx, ny, nz) bool
    faces_per_window: List[int]
    areas_per_window: List[float]


def _shifted(array: np.ndarray, axis: int, step: int, fill) -> np.ndarray:
    """Neighbour values along ``axis``: out[i] = array[i + step], ``fill`` off the grid."""
    out = np.full_like(array, fill)
    source = [slice(None)] * array.ndim
    target = [slice(None)] * array.ndim
    if step > 0:
        source[axis] = slice(1, None)
        target[axis] = slice(0, -1)
    else:
        source[axis] = slice(0, -1)
        target[axis] = slice(1, None)
    out[tuple(target)] = array[tuple(source)]
    return out


def aperture_profile(points: np.ndarray, spec: ApertureSpec) -> np.ndarray:
    """tanh(d_edge / delta_frame) on the aperture: the same taper as the trainer's frame_weight."""
    distances = []
    for axis in range(3):
        if axis == spec.axis:
            continue
        distances.append(
            np.minimum(
                points[:, axis] - spec.aperture_low[axis],
                spec.aperture_high[axis] - points[:, axis],
            )
        )
    edge = np.stack(distances, axis=1).min(axis=1).clip(min=0.0)
    return np.tanh(edge / float(spec.delta_frame))


def boundary_faces(
    fluid: np.ndarray,
    origin: Sequence[float],
    spacing: Sequence[float],
    spec: ApertureSpec,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Faces of the fluid set on ``spec``: (node mask (nx, ny, nz), taper weights, face centres m)."""
    h = np.asarray(spacing, dtype=np.float64)
    origin_array = np.asarray(origin, dtype=np.float64)
    coords = [origin_array[a] + np.arange(fluid.shape[a]) * h[a] for a in range(3)]
    grids = np.meshgrid(*coords, indexing="ij")
    step = int(round(spec.side))
    neighbour = _shifted(fluid, spec.axis, step, False)
    face_coordinate = grids[spec.axis] + 0.5 * step * h[spec.axis]
    ok = fluid & ~neighbour
    ok &= np.abs(face_coordinate - spec.plane) <= APERTURE_REACH_CELLS * h[spec.axis]
    for axis in range(3):
        if axis == spec.axis:
            continue
        ok &= (grids[axis] >= spec.aperture_low[axis]) & (
            grids[axis] <= spec.aperture_high[axis]
        )
    nodes = np.argwhere(ok)
    if len(nodes) == 0:
        return ok, np.zeros(0), np.zeros((0, 3))
    centres = np.stack([origin_array[a] + nodes[:, a] * h[a] for a in range(3)], axis=1)
    centres[:, spec.axis] += 0.5 * step * h[spec.axis]
    if spec.kind == "window":
        weights = aperture_profile(centres, spec)
    else:
        weights = np.ones(len(nodes))
    return ok, weights, centres


def build_face_tables(
    fluid: np.ndarray,
    origin: Sequence[float],
    spacing: Sequence[float],
    windows: Sequence[ApertureSpec],
    doors: Sequence[ApertureSpec],
) -> FaceTables:
    """Classify the boundary faces once: the inflow profile per window, dirichlet flags per door."""
    h = np.asarray(spacing, dtype=np.float64)
    shape = fluid.shape
    window_g: Dict[Tuple[int, int], np.ndarray] = {}
    door: Dict[Tuple[int, int], np.ndarray] = {}
    faces_per_window: List[int] = []
    areas_per_window: List[float] = []
    claimed = np.zeros(shape, dtype=bool)
    for index, spec in enumerate(windows):
        mask, weights, _ = boundary_faces(fluid, origin, spacing, spec)
        if not mask.any():
            raise ValueError(
                f"window {index} ({spec.kind} at {spec.plane}) matched no boundary face"
            )
        if (mask & claimed).any():
            raise ValueError(
                f"window {index} overlaps another opening's boundary faces"
            )
        claimed |= mask
        key = (spec.axis, int(round(spec.side)))
        table = window_g.setdefault(key, np.zeros((len(windows), *shape)))
        table[index][mask] = -spec.speed_tilde * weights
        faces_per_window.append(int(mask.sum()))
        other = [a for a in range(3) if a != spec.axis]
        areas_per_window.append(float(np.prod(h[other]) * mask.sum()))
    for spec in doors:
        mask, _, _ = boundary_faces(fluid, origin, spacing, spec)
        if not mask.any():
            raise ValueError(f"door at {spec.plane} matched no boundary face")
        if (mask & claimed).any():
            raise ValueError("a door face overlaps a window face")
        claimed |= mask
        key = (spec.axis, int(round(spec.side)))
        # both doors sit on the same wall (axis 1, side -1 in this room), so masks sharing a
        # direction are unioned; they must not share a face
        previous = door.get(key)
        if previous is not None and (previous & mask).any():
            raise ValueError("two doors overlap on the same boundary")
        door[key] = mask if previous is None else previous | mask
    return FaceTables(
        window_g=window_g,
        door=door,
        faces_per_window=faces_per_window,
        areas_per_window=areas_per_window,
    )


def solve_potential_phi(
    fluid: np.ndarray,
    origin: Sequence[float],
    spacing: Sequence[float],
    windows: Sequence[ApertureSpec],
    doors: Sequence[ApertureSpec],
) -> np.ndarray:
    """(n_windows, nx, ny, nz) float64 potential for each window driven at mu_k = 1 (dimensionless)."""
    if fluid.dtype != np.bool_:
        raise TypeError("fluid must be a boolean (nx, ny, nz) mask")
    tables = build_face_tables(fluid, origin, spacing, windows, doors)
    h = np.asarray(spacing, dtype=np.float64)
    shape = fluid.shape
    count = int(fluid.sum())
    index = -np.ones(shape, dtype=np.int64)
    index[fluid] = np.arange(count)
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    vals: List[np.ndarray] = []
    diag = np.zeros(shape, dtype=np.float64)
    rhs = np.zeros((len(windows), *shape), dtype=np.float64)
    for axis, step in DIRECTIONS:
        weight = 1.0 / (h[axis] ** 2)
        neighbour = _shifted(index, axis, step, -1)
        has_neighbour = neighbour >= 0
        door_here = tables.door.get((axis, step), np.zeros(shape, dtype=bool))
        diag += np.where(has_neighbour | door_here, weight, 0.0)
        rows.append(index[fluid & has_neighbour])
        cols.append(neighbour[fluid & has_neighbour])
        vals.append(np.full(int((fluid & has_neighbour).sum()), -weight))
        window_here = tables.window_g.get((axis, step))
        if window_here is not None:
            rhs += window_here / h[axis]
    rows.append(np.arange(count, dtype=np.int64))
    cols.append(np.arange(count, dtype=np.int64))
    vals.append(diag[fluid])
    matrix = csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(count, count),
    )
    solution = np.zeros((len(windows), *shape), dtype=np.float64)
    for k in range(len(windows)):
        solved, info = cg(matrix, rhs[k][fluid], rtol=1e-10, atol=0.0, maxiter=20_000)
        if info != 0:
            raise RuntimeError(
                f"conjugate gradients did not converge for window {k} (info={info})"
            )
        solution[k][fluid] = solved
    return solution


def potential_basis_from_phi(
    phi: np.ndarray,
    fluid: np.ndarray,
    origin: Sequence[float],
    spacing: Sequence[float],
    windows: Sequence[ApertureSpec],
    doors: Sequence[ApertureSpec],
) -> np.ndarray:
    """(n_windows, nx, ny, nz, 3) float32 basis u_tilde^(k) = grad phi_k, zero off-fluid.

    ``phi_k`` is already the dimensionless potential (``solve_potential_phi`` stores it scaled by
    1 / U_ref), so its finite-difference gradient is the dimensionless velocity basis directly.
    The ghost values are built per direction with ``_shifted`` instead of through one shared padded
    array: with a shared array the ``step = -1`` ghost write overwrote the ``step = +1`` ghost of a
    1-voxel-thick solid wall with fluid on both sides (measured 2.99e-2 error on a synthetic
    1-voxel pillar; the room's walls and pillars are multi-voxel thick, but the fix is free).
    """
    tables = build_face_tables(fluid, origin, spacing, windows, doors)
    h = np.asarray(spacing, dtype=np.float64)
    shape = fluid.shape
    basis = np.zeros((phi.shape[0], *shape, 3), dtype=np.float32)
    for k in range(phi.shape[0]):
        for axis in range(3):
            side_values: Dict[int, np.ndarray] = {}
            for step in (1, -1):
                key = (axis, step)
                neighbour = _shifted(fluid, axis, step, False)
                boundary = fluid & ~neighbour
                # ghost cell on a boundary face: phi_i + h * (u . n_out); doors are phi = 0
                ghost = phi[k].copy()
                window_here = tables.window_g.get(key)
                if window_here is not None:
                    ghost = ghost + h[axis] * window_here[k]
                door_here = tables.door.get(key)
                if door_here is not None:
                    ghost = np.where(door_here, 0.0, ghost)
                neighbour_phi = _shifted(phi[k], axis, step, 0.0)
                side_values[step] = np.where(
                    neighbour, neighbour_phi, np.where(boundary, ghost, 0.0)
                )
            derivative = (side_values[1] - side_values[-1]) / (2.0 * h[axis])
            basis[k, ..., axis] = np.where(fluid, derivative, 0.0).astype(np.float32)
    return basis


def solve_potential_basis(
    fluid: np.ndarray,
    origin: Sequence[float],
    spacing: Sequence[float],
    windows: Sequence[ApertureSpec],
    doors: Sequence[ApertureSpec],
) -> np.ndarray:
    """(n_windows, nx, ny, nz, 3) float32: one solve and gradient per window, at mu_k = 1."""
    phi = solve_potential_phi(fluid, origin, spacing, windows, doors)
    return potential_basis_from_phi(phi, fluid, origin, spacing, windows, doors)
