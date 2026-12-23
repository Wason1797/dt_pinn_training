"""Tests for training/potential_flow.py on a synthetic box lattice (no geometry, no outputs/)."""

from __future__ import annotations

import numpy as np
import pytest

from training.potential_flow import (
    ApertureSpec,
    boundary_faces,
    potential_basis_from_phi,
    solve_potential_phi,
)


def _box(
    nx: int = 24, ny: int = 10, nz: int = 10, h: float = 0.02
) -> tuple[np.ndarray, tuple, tuple]:
    """A solid fluid box (fluid nodes 1..n-2 on every axis): apertures on the two x faces."""
    fluid = np.zeros((nx, ny, nz), dtype=bool)
    fluid[1:-1, 1:-1, 1:-1] = True
    return fluid, (0.0, 0.0, 0.0), (h, h, h)


def _x_face_spec(
    fluid: np.ndarray,
    origin,
    spacing,
    *,
    kind: str,
    side: float,
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    speed_tilde: float = 0.0,
    delta_frame: float = 0.005,
) -> ApertureSpec:
    """One aperture on the +x (side +1) or -x (side -1) face of the box, metres."""
    nx = fluid.shape[0]
    h = spacing[0]
    x_high = origin[0] + (nx - 1) * h
    x_low = origin[0] + h
    plane = x_high if side > 0 else x_low
    return ApertureSpec(
        kind=kind,
        axis=0,
        side=side,
        plane=plane,
        aperture_low=(0.0, y_range[0], z_range[0]),
        aperture_high=(x_high, y_range[1], z_range[1]),
        speed_tilde=speed_tilde,
        delta_frame=delta_frame,  # 5 mm << h: the taper is ~1 inside the aperture
    )


def _specs(fluid: np.ndarray, origin, spacing, speed_tilde: float = 0.4):
    window = _x_face_spec(
        fluid,
        origin,
        spacing,
        kind="window",
        side=1.0,
        y_range=(0.06, 0.12),
        z_range=(0.06, 0.12),
        speed_tilde=speed_tilde,
    )
    door = _x_face_spec(
        fluid,
        origin,
        spacing,
        kind="door",
        side=-1.0,
        y_range=(0.02, 0.16),
        z_range=(0.02, 0.16),
    )
    return window, door


def test_boundary_faces_land_inside_the_aperture_and_do_not_overlap():
    fluid, origin, spacing = _box()
    window, door = _specs(fluid, origin, spacing)
    win_mask, win_weights, win_centres = boundary_faces(fluid, origin, spacing, window)
    door_mask, _, _ = boundary_faces(fluid, origin, spacing, door)
    assert (
        win_mask.sum() == 16
    )  # 4 x 4 nodes inside the 0.06..0.12 m rectangle, h = 0.02 m
    assert door_mask.sum() > 0
    assert not (win_mask & door_mask).any()
    assert np.allclose(win_centres[:, 0], window.plane - 0.5 * spacing[0], atol=1e-9)
    assert np.all(win_centres[:, 1] >= window.aperture_low[1] - 1e-9)
    assert np.all(win_centres[:, 1] <= window.aperture_high[1] + 1e-9)
    # face nodes sit on the aperture boundary (edge = 0 -> weight 0); only the 2 x 2 interior nodes
    # carry the full taper here
    assert int((win_weights > 0.9).sum()) == 4
    assert np.all((win_weights >= 0.0) & (win_weights <= 1.0))


def test_a_zero_drive_window_returns_a_zero_field():
    fluid, origin, spacing = _box()
    window, door = _specs(fluid, origin, spacing, speed_tilde=0.0)
    phi = solve_potential_phi(fluid, origin, spacing, [window], [door])
    assert np.count_nonzero(phi) == 0


def test_the_discrete_laplace_residual_vanishes_at_every_fluid_node():
    fluid, origin, spacing = _box()
    window, door = _specs(fluid, origin, spacing)
    phi = solve_potential_phi(fluid, origin, spacing, [window], [door])
    h = spacing[0]
    residual = np.zeros_like(phi[0])
    for axis in range(3):
        shifted_plus = np.roll(phi[0], -1, axis=axis)
        shifted_minus = np.roll(phi[0], 1, axis=axis)
        residual += (shifted_plus - phi[0]) - (phi[0] - shifted_minus)
    interior = np.zeros_like(fluid)
    interior[2:-2, 2:-2, 2:-2] = fluid[2:-2, 2:-2, 2:-2]
    assert np.abs(residual[interior]).max() <= 1e-9 * max(1.0, np.abs(phi).max()) / h**2


def _full_face_specs(fluid: np.ndarray, origin, spacing, speed_tilde: float = 0.4):
    """Window on the whole +x face and door on the whole -x face: a 1-D test problem."""
    window = _x_face_spec(
        fluid,
        origin,
        spacing,
        kind="window",
        side=1.0,
        y_range=(0.0, 0.18),
        z_range=(0.0, 0.18),
        speed_tilde=speed_tilde,
    )
    door = _x_face_spec(
        fluid,
        origin,
        spacing,
        kind="door",
        side=-1.0,
        y_range=(0.0, 0.18),
        z_range=(0.0, 0.18),
    )
    return window, door


def test_the_gradient_basis_is_curl_free_and_satisfies_the_window_speed():
    fluid, origin, spacing = _box()
    window, door = _full_face_specs(fluid, origin, spacing)
    phi = solve_potential_phi(fluid, origin, spacing, [window], [door])
    basis = potential_basis_from_phi(phi, fluid, origin, spacing, [window], [door])
    assert basis.shape == (1, *fluid.shape, 3)
    u = basis[0].astype(np.float64)
    interior = np.zeros_like(fluid)
    interior[3:-3, 3:-3, 3:-3] = True
    h = spacing[0]
    curl_x = (np.roll(u[..., 2], -1, 1) - np.roll(u[..., 2], 1, 1)) / (2 * h) - (
        np.roll(u[..., 1], -1, 2) - np.roll(u[..., 1], 1, 2)
    ) / (2 * h)
    scale = max(1e-9, float(np.abs(u[interior]).max()) / h)
    assert np.abs(curl_x[interior]).max() <= 1e-6 * scale
    # the window is on the +x face and air enters the room (flow toward -x), so u_x < 0 there and
    # its magnitude is the prescribed speed (delta_frame 5 mm << the 0.02 m lattice -> taper ~1)
    window_mask, _, _ = boundary_faces(fluid, origin, spacing, window)
    speed_on_faces = u[..., 0][window_mask]
    assert float(-speed_on_faces.mean()) == pytest.approx(window.speed_tilde, rel=0.05)
    # and the flow exits through the door on the -x face still moving toward -x: the outward normal
    # there is (-1, 0, 0), so positive outward flux means u_x < 0, at the same speed (1-D problem)
    door_mask, _, _ = boundary_faces(fluid, origin, spacing, door)
    assert float(u[..., 0][door_mask].mean()) == pytest.approx(
        -window.speed_tilde, rel=0.05
    )


def test_solving_two_windows_equals_the_sum_of_two_single_solves():
    fluid, origin, spacing = _box()
    window_a, door = _specs(fluid, origin, spacing, speed_tilde=0.4)
    window_b = _x_face_spec(
        fluid,
        origin,
        spacing,
        kind="window",
        side=1.0,
        y_range=(0.02, 0.04),
        z_range=(0.02, 0.04),
        speed_tilde=0.2,
    )  # disjoint rectangle: 2 x 2 faces at the +y/+z corner, no shared faces with window_a
    phi_both = solve_potential_phi(fluid, origin, spacing, [window_a, window_b], [door])
    phi_a = solve_potential_phi(fluid, origin, spacing, [window_a], [door])
    phi_b = solve_potential_phi(fluid, origin, spacing, [window_b], [door])
    assert np.allclose(phi_both[0] + phi_both[1], phi_a[0] + phi_b[0], atol=1e-6)


def test_a_one_voxel_wall_does_not_let_one_side_overwrite_the_others_ghost_cell():
    # a solid slab one voxel thick at x = 4: nodes x = 3 and x = 5 both put a ghost cell at x = 4
    # (a shared padded array made the -1 write overwrite the +1 ghost). With phi = x and a no-flow
    # ghost the central difference is 0.5 on both sides; the old version read 1.5 at x = 3.
    fluid = np.ones((9, 3, 3), dtype=bool)
    fluid[4, :, :] = False
    h = 0.1
    x = np.arange(9) * h
    phi = np.broadcast_to(x[None, :, None, None], (1, 9, 3, 3)).astype(np.float64)
    basis = potential_basis_from_phi(phi, fluid, (0.0, 0.0, 0.0), (h, h, h), [], [])
    assert basis[0, 3, 1, 1, 0] == pytest.approx(0.5, rel=1e-5)
    assert basis[0, 5, 1, 1, 0] == pytest.approx(0.5, rel=1e-5)
    assert float(np.abs(basis[0, :, :, :, 1:]).max()) == 0.0
    assert np.count_nonzero(basis[0, 4]) == 0
