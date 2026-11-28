# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Physics and geometry contracts of the openings model.

Two things live here:

* where the nine CO2 probes are (`resolve_probe_positions`), because the network learns the initial
  field *at those points* and a wrong position silently corrupts a run, and
* the residuals the trainer minimises, with CO2 in ppm and occupancy predicted rather than supplied.

The occupancy field ``N`` is in people/m3 and enters the mass balance through
``S = N * kappa``: mass balance is what infers the head count, so no occupant count is an input.
"""

from typing import Dict, List, Tuple

import pyvista as pv
import torch

# CO2 at 20 degC, 1 atm: 44.01 g/mol over a 0.02405 m^3/mol molar volume -> 1 ppm is ~1.83 mg/m^3.
CO2_MOLAR_MASS_G_PER_MOL = 44.01
CO2_MOLAR_VOLUME_M3_PER_MOL = 0.02405
G_PER_M3_PER_PPM = CO2_MOLAR_MASS_G_PER_MOL / CO2_MOLAR_VOLUME_M3_PER_MOL * 1e-6


def ppm_to_g_per_m3(ppm: float) -> float:
    return ppm * G_PER_M3_PER_PPM


def g_per_m3_to_ppm(g_per_m3: float) -> float:
    return g_per_m3 / G_PER_M3_PER_PPM


def source_coefficient(emission_g_per_s: float) -> float:
    """ppm/s produced by one person per cubic metre of room.

    The source is ``S = N(x) * kappa`` with the *predicted* occupancy field ``N`` in people/m3, so a
    person emitting ``emission_g_per_s`` contributes ``emission_g_per_s / 1.83e-3`` ppm/s per m3 they
    occupy. No Gaussian shape is hardcoded: the breathing-zone profile is part of what the network
    predicts, and mass balance is what infers the head count.
    """
    return emission_g_per_s / G_PER_M3_PER_PPM


def resolve_probe_positions(
    bounds: Tuple[float, float, float, float, float, float],
    window_bodies: List[pv.PolyData],
    door_bodies: List[pv.PolyData],
    explicit: List[List[float]] | None = None,
    drop_from_roof: float = 0.33,
    standoff: float = 0.70,
) -> Tuple[Tuple[float, float, float], ...]:
    """The nine probe points, in the checkpoint's `probe_0`, `probe_window_1..6`, `probe_door_1..2` order.

    Order is part of the model's contract, so an explicit list must already be in that order: central
    probe first, then the windows west -> east, then the doors west -> east.

    `explicit` (nine ``[x, y, z]`` in metres) wins when given: a measured sensor position must not
    require a code change. Otherwise the positions are derived from the geometry, with windows on
    the +Y wall (`standoff` towards -Y from the window's inner face), doors on the -Y wall
    (`standoff` towards +Y from the door's inner face) and everything `drop_from_roof` below the
    ceiling. An out-of-room or wrongly sized list raises rather than being quietly accepted: the
    network learns the field where the probes were, so a bad position silently corrupts a run.
    """
    if explicit is not None:
        if len(explicit) != 9:
            raise ValueError(f"probes.explicit needs 9 positions, got {len(explicit)}")
        positions: List[Tuple[float, float, float]] = []
        for index, entry in enumerate(explicit):
            if len(entry) != 3:
                raise ValueError(f"probes.explicit[{index}] needs 3 coordinates, got {len(entry)}")
            x, y, z = (float(value) for value in entry)
            if not (
                bounds[0] <= x <= bounds[1]
                and bounds[2] <= y <= bounds[3]
                and bounds[4] <= z <= bounds[5]
            ):
                raise ValueError(f"probes.explicit[{index}] = {entry} is outside the room bounds")
            positions.append((x, y, z))
        return tuple(positions)

    x_min, x_max, y_min, y_max, _, z_max = bounds
    z = z_max - drop_from_roof
    centre = ((x_min + x_max) / 2.0, (y_min + y_max) / 2.0, z)
    window_y = min(body.bounds[2] for body in window_bodies) - standoff
    door_y = max(body.bounds[3] for body in door_bodies) + standoff
    windows = tuple((float(body.center[0]), window_y, z) for body in window_bodies)
    doors = tuple((float(body.center[0]), door_y, z) for body in door_bodies)
    return (centre, *windows, *doors)


def compute_mass_balance_residuals(
    coords: torch.Tensor,
    t: torch.Tensor,
    out: torch.Tensor,
    nu: float,
    rho: float,
    D: float,
    source_kappa: float,
    c_ref: float = 1000.0,
) -> Dict[str, torch.Tensor]:
    """Continuity, momentum and CO2 mass-balance residuals via autodiff.

    ``out`` has six channels: u, v, w, p, c (ppm), N (people/m3). The CO2 source is
    ``N * source_kappa``, so occupancy is an unknown the mass balance solves for rather than an
    input. ``c_ref`` non-dimensionalises the transport residual so it is comparable to the
    momentum residuals (ppm-scale terms would otherwise dominate the loss by ~10^6).
    """
    u = out[:, 0:1]
    v = out[:, 1:2]
    w = out[:, 2:3]
    p = out[:, 3:4]
    c = out[:, 4:5]
    occupancy = out[:, 5:6]
    ones = torch.ones_like(u)

    # 1. Temporal derivatives
    u_t = torch.autograd.grad(u, t, grad_outputs=ones, create_graph=True)[0]
    v_t = torch.autograd.grad(v, t, grad_outputs=ones, create_graph=True)[0]
    w_t = torch.autograd.grad(w, t, grad_outputs=ones, create_graph=True)[0]
    c_t = torch.autograd.grad(c, t, grad_outputs=ones, create_graph=True)[0]

    # 2. First spatial derivatives
    grad_u = torch.autograd.grad(u, coords, grad_outputs=ones, create_graph=True)[0]
    grad_v = torch.autograd.grad(v, coords, grad_outputs=ones, create_graph=True)[0]
    grad_w = torch.autograd.grad(w, coords, grad_outputs=ones, create_graph=True)[0]
    grad_p = torch.autograd.grad(p, coords, grad_outputs=ones, create_graph=True)[0]
    grad_c = torch.autograd.grad(c, coords, grad_outputs=ones, create_graph=True)[0]

    u_x, u_y, u_z = grad_u[:, 0:1], grad_u[:, 1:2], grad_u[:, 2:3]
    v_x, v_y, v_z = grad_v[:, 0:1], grad_v[:, 1:2], grad_v[:, 2:3]
    w_x, w_y, w_z = grad_w[:, 0:1], grad_w[:, 1:2], grad_w[:, 2:3]
    p_x, p_y, p_z = grad_p[:, 0:1], grad_p[:, 1:2], grad_p[:, 2:3]
    c_x, c_y, c_z = grad_c[:, 0:1], grad_c[:, 1:2], grad_c[:, 2:3]

    # 3. Second spatial derivatives (Laplacians)
    u_xx = torch.autograd.grad(u_x, coords, grad_outputs=ones, create_graph=True)[0][:, 0:1]
    u_yy = torch.autograd.grad(u_y, coords, grad_outputs=ones, create_graph=True)[0][:, 1:2]
    u_zz = torch.autograd.grad(u_z, coords, grad_outputs=ones, create_graph=True)[0][:, 2:3]
    laplace_u = u_xx + u_yy + u_zz

    v_xx = torch.autograd.grad(v_x, coords, grad_outputs=ones, create_graph=True)[0][:, 0:1]
    v_yy = torch.autograd.grad(v_y, coords, grad_outputs=ones, create_graph=True)[0][:, 1:2]
    v_zz = torch.autograd.grad(v_z, coords, grad_outputs=ones, create_graph=True)[0][:, 2:3]
    laplace_v = v_xx + v_yy + v_zz

    w_xx = torch.autograd.grad(w_x, coords, grad_outputs=ones, create_graph=True)[0][:, 0:1]
    w_yy = torch.autograd.grad(w_y, coords, grad_outputs=ones, create_graph=True)[0][:, 1:2]
    w_zz = torch.autograd.grad(w_z, coords, grad_outputs=ones, create_graph=True)[0][:, 2:3]
    laplace_w = w_xx + w_yy + w_zz

    c_xx = torch.autograd.grad(c_x, coords, grad_outputs=ones, create_graph=True)[0][:, 0:1]
    c_yy = torch.autograd.grad(c_y, coords, grad_outputs=ones, create_graph=True)[0][:, 1:2]
    c_zz = torch.autograd.grad(c_z, coords, grad_outputs=ones, create_graph=True)[0][:, 2:3]
    laplace_c = c_xx + c_yy + c_zz

    # 4. Flow residuals
    res_continuity = u_x + v_y + w_z
    res_mom_x = u_t + u * u_x + v * u_y + w * u_z + (1.0 / rho) * p_x - nu * laplace_u
    res_mom_y = v_t + u * v_x + v * v_y + w * v_z + (1.0 / rho) * p_y - nu * laplace_v
    res_mom_z = w_t + u * w_x + v * w_y + w * w_z + (1.0 / rho) * p_z - nu * laplace_w

    # 5. CO2 mass balance, conservation form: dc/dt + div(u c) - D lap(c) - N kappa = 0
    flux_u, flux_v, flux_w = u * c, v * c, w * c
    div_flux_u = torch.autograd.grad(flux_u, coords, grad_outputs=ones, create_graph=True)[0][:, 0:1]
    div_flux_v = torch.autograd.grad(flux_v, coords, grad_outputs=ones, create_graph=True)[0][:, 1:2]
    div_flux_w = torch.autograd.grad(flux_w, coords, grad_outputs=ones, create_graph=True)[0][:, 2:3]
    div_flux = div_flux_u + div_flux_v + div_flux_w

    source = occupancy * source_kappa
    res_transport = (c_t + div_flux - D * laplace_c - source) / c_ref

    return {
        "continuity": res_continuity,
        "momentum_x": res_mom_x,
        "momentum_y": res_mom_y,
        "momentum_z": res_mom_z,
        "transport": res_transport,
    }


def occupancy_penalty(out: torch.Tensor) -> torch.Tensor:
    """People are never negative: penalise N below zero instead of clipping it.

    Clipping would make the gradient zero wherever the model is wrong about a negative occupancy,
    which is exactly where it needs correcting.
    """
    return torch.mean(torch.relu(-out[:, 5:6]) ** 2)


def window_boundary_residuals(
    out: torch.Tensor,
    coords: torch.Tensor,
    velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    inlet_co2: torch.Tensor,
    gate_velocity: float = 0.1,
    c_ref: float = 1000.0,
) -> Dict[str, torch.Tensor]:
    """Window residuals for both states, as one smooth expression with no state flag.

    A closed window is `velocity = 0`, which the ramp-up term already turns into a wall:

    * inflow - normal velocity is `-velocity * tanh(3t/tau)`, CO2 is the measured inlet value
    * closed - the same target is exactly 0 and the opening admits no air

    `gate = velocity / (velocity + gate_velocity)` scales the CO2 condition, because a wall does
    not admit outside air while a window open a crack still does: 0 exactly at zero velocity, 0.5
    at `gate_velocity`, ~0.9 at 1 m/s. Windows are Y-normal here (y ~ 8.84), so the normal
    derivative is `d/dy`.
    """
    c = out[:, 4:5]
    grad_c = torch.autograd.grad(c, coords, grad_outputs=torch.ones_like(c), create_graph=True)[0]
    dc_dy = grad_c[:, 1:2]
    gate = velocity / (velocity + gate_velocity)

    return {
        "tangential": torch.mean(out[:, 0:1] ** 2) + torch.mean(out[:, 2:3] ** 2),
        "normal": torch.mean((out[:, 1:2] + target_velocity) ** 2),
        "inlet_co2": torch.mean(gate * ((c - inlet_co2) / c_ref) ** 2),
        "sealed_co2": torch.mean((1.0 - gate) * (dc_dy / c_ref) ** 2),
    }


def door_boundary_residuals(
    out: torch.Tensor,
    target_velocity: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Door residuals: doors are always outlets, so there is no open/closed switch.

    Flow leaves along -Y at the measured magnitude and relative pressure is zero, so the door does
    not push back on the domain. There is deliberately **no concentration term**: the door's CO2
    reading is already probe_door_k_co2, and imposing it here as well would both count one
    measurement twice and over-constrain an outflow boundary. Whatever concentration reaches the
    door leaves with the flow.
    """
    return {
        "tangential": torch.mean(out[:, 0:1] ** 2) + torch.mean(out[:, 2:3] ** 2),
        "normal": torch.mean((out[:, 1:2] + target_velocity) ** 2),
        "outlet_pressure": torch.mean((out[:, 3:4] / 100.0) ** 2),
    }
