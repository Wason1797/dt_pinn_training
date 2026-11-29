# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Physics and geometry contracts of the openings model.

Three things live here:

* where the nine probes are (`resolve_probe_positions`), because the network learns the initial
  field *at those points* and a wrong position silently corrupts a run,
* the per-feature scaling that keeps the network's inputs inside ``[-1, 1]`` (`feature_scaling`),
  and
* the residuals the trainer minimises (`compute_mass_balance_residuals`), with CO2 in ppm and both
  occupancy and temperature predicted rather than supplied.

The equation set follows ``AIQ_21_3D_CUDA-Copy1(1).ipynb`` (``IndoorThermalMultiphysics3D``):

    continuity:   u_x + v_y + w_z = 0
    momentum_x:   u_t + u u_x + v u_y + w u_z + p_x / rho - nu lap(u) = 0
    momentum_y:   v_t + u v_x + v v_y + w v_z + p_y / rho - nu lap(v) = 0
    momentum_z:   w_t + u w_x + v w_y + w w_z + p_z / rho - nu lap(w) - beta (T - T_ambient) = 0
    dispersion:   c_t + u c_x + v c_y + w c_z - D lap(c) - S = 0,      S = N * kappa
    energy:       T_t + u T_x + v T_y + w T_z - alpha lap(T) = 0

i.e. advection-diffusion for each scalar (not the conservative ``div(u c)`` form), and a Boussinesq
buoyancy term that acts on the vertical momentum only, linearised about ``T_ambient``.

Two scalings keep the loss comparable across terms: the concentration residual divides by ``c_ref``
(ppm-scale terms would otherwise dominate by ~1e6) and the energy residual by ``t_ref`` (a
temperature scale in kelvin).

The occupancy field ``N`` is in people/m3 and enters the mass balance through ``S = N * kappa``:
mass balance is what infers the head count, so no occupant count is an input.
"""

from typing import Dict, List, Sequence, Tuple

import pyvista as pv
import torch

# CO2 at 20 degC, 1 atm: 44.01 g/mol over a 0.02405 m^3/mol molar volume -> 1 ppm is ~1.83 mg/m^3.
CO2_MOLAR_MASS_G_PER_MOL = 44.01
CO2_MOLAR_VOLUME_M3_PER_MOL = 0.02405
G_PER_M3_PER_PPM = CO2_MOLAR_MASS_G_PER_MOL / CO2_MOLAR_VOLUME_M3_PER_MOL * 1e-6

# Channel order of `build_output_layout()`: u, v, w, p, co2_ppm, occupancy, temperature_c.
OCCUPANCY_CHANNEL = 5
TEMPERATURE_CHANNEL = 6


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


def feature_scaling(
    layout: Sequence[str],
    bounds: Tuple[float, float, float, float, float, float],
    t_max: float,
    probe_co2_ppm: Tuple[float, float],
    probe_temperature_c: Tuple[float, float],
    window_co2_ppm: Tuple[float, float],
    velocity: Tuple[float, float],
) -> Tuple[List[float], List[float]]:
    """Per-feature ``(scale, offset)`` so that ``feature * scale + offset`` lands in ``[-1, 1]``.

    Without this the network sees raw metres, seconds, ppm and kelvin as separate inputs of wildly
    different size (t up to 300, CO2 up to 4000) and every tanh layer saturates at initialisation:
    the first run collapsed to a constant field with an identically zero physics residual, because a
    saturated network has no gradient left to learn with. Scaling the *features* — not the
    residuals — is what keeps the optimiser alive, and because the scale is a constant the autograd
    derivatives the physics needs stay the physical ones.

    The pairs are returned as plain floats so the trainer can both build a tensor from them and
    write them into the checkpoint, where the serving side applies the identical transform.
    """
    ranges: Dict[str, Tuple[float, float]] = {
        "x": (float(bounds[0]), float(bounds[1])),
        "y": (float(bounds[2]), float(bounds[3])),
        "z": (float(bounds[4]), float(bounds[5])),
        "t": (0.0, float(t_max)),
    }

    scales: List[float] = []
    offsets: List[float] = []
    for name in layout:
        if name in ranges:
            low, high = ranges[name]
        elif name.endswith("_temperature"):
            low, high = probe_temperature_c
        elif name.endswith("_inlet_co2"):
            low, high = window_co2_ppm
        elif name.endswith("_co2"):
            low, high = probe_co2_ppm
        elif name.endswith("_velocity"):
            low, high = velocity
        else:
            raise ValueError(f"no scaling range for feature {name!r}")
        half = (high - low) / 2.0
        if half <= 0.0:
            raise ValueError(f"feature {name!r} has an empty range [{low}, {high}]")
        mid = (high + low) / 2.0
        scales.append(1.0 / half)
        offsets.append(-mid / half)
    return scales, offsets


def _grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        outputs, inputs, grad_outputs=torch.ones_like(outputs), create_graph=True
    )[0]


def _laplacian(outputs: torch.Tensor, coords: torch.Tensor, ones: torch.Tensor) -> torch.Tensor:
    """``d2/dx2 + d2/dy2 + d2/dz2`` of ``outputs``, differentiated in the raw coordinates."""
    total = torch.zeros_like(outputs)
    for axis in range(3):
        first = torch.autograd.grad(
            outputs, coords, grad_outputs=ones, create_graph=True
        )[0][:, axis : axis + 1]
        second = torch.autograd.grad(
            first, coords, grad_outputs=ones, create_graph=True
        )[0][:, axis : axis + 1]
        total = total + second
    return total


def compute_mass_balance_residuals(
    coords: torch.Tensor,
    t: torch.Tensor,
    out: torch.Tensor,
    nu: float,
    rho: float,
    D: float,
    source_kappa: float,
    beta: float,
    t_ambient: float,
    alpha: float,
    t_ref: float,
    c_ref: float = 1000.0,
) -> Dict[str, torch.Tensor]:
    """Continuity, momentum (with Boussinesq buoyancy), CO2 dispersion and energy residuals.

    ``out`` has seven channels: u, v, w, p, c (ppm), N (people/m3), T (degC). The CO2 source is
    ``N * source_kappa``, so occupancy is an unknown the mass balance solves for rather than an
    input. ``c_ref`` non-dimensionalises the transport residual and ``t_ref`` the energy residual so
    both are comparable to the momentum residuals.

    ``coords`` and ``t`` must be the leaves the features were built from: the scaling applied inside
    the feature vector is a constant, so differentiating here yields the physical derivatives, while
    a tensor that is merely *built from* those coordinates (e.g. a ``torch.cat`` of per-opening
    batches) breaks the graph.
    """
    u = out[:, 0:1]
    v = out[:, 1:2]
    w = out[:, 2:3]
    p = out[:, 3:4]
    c = out[:, 4:5]
    occupancy = out[:, OCCUPANCY_CHANNEL : OCCUPANCY_CHANNEL + 1]
    temperature = out[:, TEMPERATURE_CHANNEL : TEMPERATURE_CHANNEL + 1]
    ones = torch.ones_like(u)

    # 1. Temporal derivatives
    u_t = _grad(u, t)
    v_t = _grad(v, t)
    w_t = _grad(w, t)
    c_t = _grad(c, t)
    temperature_t = _grad(temperature, t)

    # 2. First spatial derivatives
    grad_u = _grad(u, coords)
    grad_v = _grad(v, coords)
    grad_w = _grad(w, coords)
    grad_p = _grad(p, coords)
    grad_c = _grad(c, coords)
    grad_temperature = _grad(temperature, coords)

    u_x, u_y, u_z = grad_u[:, 0:1], grad_u[:, 1:2], grad_u[:, 2:3]
    v_x, v_y, v_z = grad_v[:, 0:1], grad_v[:, 1:2], grad_v[:, 2:3]
    w_x, w_y, w_z = grad_w[:, 0:1], grad_w[:, 1:2], grad_w[:, 2:3]
    p_x, p_y, p_z = grad_p[:, 0:1], grad_p[:, 1:2], grad_p[:, 2:3]
    c_x, c_y, c_z = grad_c[:, 0:1], grad_c[:, 1:2], grad_c[:, 2:3]
    temperature_x = grad_temperature[:, 0:1]
    temperature_y = grad_temperature[:, 1:2]
    temperature_z = grad_temperature[:, 2:3]

    # 3. Second spatial derivatives (Laplacians)
    laplace_u = _laplacian(u, coords, ones)
    laplace_v = _laplacian(v, coords, ones)
    laplace_w = _laplacian(w, coords, ones)
    laplace_c = _laplacian(c, coords, ones)
    laplace_temperature = _laplacian(temperature, coords, ones)

    # 4. Flow residuals. Buoyancy acts on the vertical component only, linearised about T_ambient:
    #    warmer-than-ambient air accelerates upwards, colder air downwards.
    res_continuity = u_x + v_y + w_z
    res_mom_x = u_t + u * u_x + v * u_y + w * u_z + (1.0 / rho) * p_x - nu * laplace_u
    res_mom_y = v_t + u * v_x + v * v_y + w * v_z + (1.0 / rho) * p_y - nu * laplace_v
    res_mom_z = (
        w_t
        + u * w_x
        + v * w_y
        + w * w_z
        + (1.0 / rho) * p_z
        - nu * laplace_w
        - beta * (temperature - t_ambient)
    )

    # 5. CO2 dispersion, advective form: Dc/Dt - D lap(c) - N kappa = 0
    source = occupancy * source_kappa
    res_transport = (c_t + u * c_x + v * c_y + w * c_z - D * laplace_c - source) / c_ref

    # 6. Energy: DT/Dt - alpha lap(T) = 0, non-dimensionalised by a temperature scale
    res_energy = (
        temperature_t
        + u * temperature_x
        + v * temperature_y
        + w * temperature_z
        - alpha * laplace_temperature
    ) / t_ref

    return {
        "continuity": res_continuity,
        "momentum_x": res_mom_x,
        "momentum_y": res_mom_y,
        "momentum_z": res_mom_z,
        "transport": res_transport,
        "energy": res_energy,
    }


def occupancy_penalty(out: torch.Tensor) -> torch.Tensor:
    """People are never negative: penalise N below zero instead of clipping it.

    Clipping would make the gradient zero wherever the model is wrong about a negative occupancy,
    which is exactly where it needs correcting.
    """
    occupancy = out[:, OCCUPANCY_CHANNEL : OCCUPANCY_CHANNEL + 1]
    return torch.mean(torch.relu(-occupancy) ** 2)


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
