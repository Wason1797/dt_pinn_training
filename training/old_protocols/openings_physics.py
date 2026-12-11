# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Physics and geometry contracts of the openings model.

Three things live here:

* where the nine probes are (`resolve_probe_positions`), because the network learns the initial
  field *at those points* and a wrong position silently corrupts a run,
* the per-feature scaling that keeps the network's inputs inside ``[-1, 1]`` (`feature_scaling`), and
* the residuals the trainer minimises (`compute_mass_balance_residuals`).

The equation set follows ``AIQ_21_3D_CUDA-Copy1(1).ipynb`` (``IndoorThermalMultiphysics3D``), minus
the occupant source:

    continuity:   u_x + v_y + w_z = 0
    momentum_x:   u_t + u u_x + v u_y + w u_z + p_x / rho - nu lap(u) = 0
    momentum_y:   v_t + u v_x + v v_y + w v_z + p_y / rho - nu lap(v) = 0
    momentum_z:   w_t + u w_x + v w_y + w w_z + p_z / rho - nu lap(w) - beta (T - T_ambient) = 0
    dispersion:   c_t + u c_x + v c_y + w c_z - D lap(c) = 0
    energy:       T_t + u T_x + v T_y + w T_z - alpha lap(T) = 0
    humidity:     W_t + u W_x + v W_y + w W_z - D_h lap(W)
                    = m_gen/(rho V) + (Q/V)(W_out - W) - m_cond/(rho V)

i.e. advection-diffusion for CO2 and heat (not the conservative ``div(u c)`` form) and a Boussinesq
buoyancy term that acts on the vertical momentum only, linearised about ``T_ambient``. There is no
source term: occupancy is not predicted, so it cannot supply one, and a scalar with no source simply
transports and diffuses from what the probes measured at ``t = 0``.

Humidity is carried as the **humidity ratio** ``W`` in kg of water per kg of dry air, not as relative
humidity, because ``W`` obeys linear conservation of mass while RH also depends on temperature and
pressure. The mass balance is the room's moisture balance: generation ``m_gen``, ventilation pulling
the room toward the supply air with the air-change rate ``Q/V`` (Q comes from the measured window
through-flow and V from the room), and condensation ``m_cond``. Relative humidity is what the sensors
report and what the twin displays, so `relative_humidity_to_ratio` and `ratio_to_relative_humidity`
convert between the two with the Magnus-Tetens saturation curve: the probe readings are converted
into W for the initial condition, and the serving side converts the predicted W back into RH using
the predicted temperature.

Three scalings keep the loss comparable across terms: the concentration residual divides by ``c_ref``
(ppm-scale terms would otherwise dominate by ~1e6), the energy residual by ``t_ref`` (kelvin) and the
humidity residual by ``humidity_ref`` (kg/kg).
"""

import math
from typing import Dict, List, Sequence, Tuple

import pyvista as pv
import torch

# CO2 at 20 degC, 1 atm: 44.01 g/mol over a 0.02405 m^3/mol molar volume -> 1 ppm is ~1.83 mg/m^3.
CO2_MOLAR_MASS_G_PER_MOL = 44.01
CO2_MOLAR_VOLUME_M3_PER_MOL = 0.02405
G_PER_M3_PER_PPM = CO2_MOLAR_MASS_G_PER_MOL / CO2_MOLAR_VOLUME_M3_PER_MOL * 1e-6

# Channel order of `build_output_layout()`: u, v, w, p, co2_ppm, temperature_c, humidity_ratio.
TEMPERATURE_CHANNEL = 5
HUMIDITY_CHANNEL = 6


def ppm_to_g_per_m3(ppm: float) -> float:
    return ppm * G_PER_M3_PER_PPM


def g_per_m3_to_ppm(g_per_m3: float) -> float:
    return g_per_m3 / G_PER_M3_PER_PPM


def saturation_vapour_pressure_pa(temperature_c: float) -> float:
    """Magnus-Tetens saturation vapour pressure over water, in Pa."""
    return 610.94 * math.exp(17.625 * temperature_c / (temperature_c + 243.04))


def relative_humidity_to_ratio(
    rh_pct: float, temperature_c: float, pressure_pa: float = 101325.0
) -> float:
    """kg of water per kg of dry air, from percent RH at a temperature and pressure."""
    vapour = (rh_pct / 100.0) * saturation_vapour_pressure_pa(temperature_c)
    pressure = max(pressure_pa - vapour, 1.0)
    return 0.62198 * vapour / pressure


def ratio_to_relative_humidity(
    ratio: float, temperature_c: float, pressure_pa: float = 101325.0
) -> float:
    """Percent RH from a humidity ratio; the inverse of :func:`relative_humidity_to_ratio`."""
    saturation = saturation_vapour_pressure_pa(temperature_c)
    return 100.0 * pressure_pa * max(ratio, 0.0) / (saturation * (0.62198 + max(ratio, 0.0)))


def relative_humidity_to_ratio_torch(
    rh_pct: torch.Tensor, temperature_c: torch.Tensor, pressure_pa: float
) -> torch.Tensor:
    """Tensor form of :func:`relative_humidity_to_ratio`, for the trainer's initial condition."""
    vapour = (rh_pct / 100.0) * (
        610.94 * torch.exp(17.625 * temperature_c / (temperature_c + 243.04))
    )
    return 0.62198 * vapour / torch.clamp(pressure_pa - vapour, min=1.0)


def resolve_probe_positions(
    bounds: Tuple[float, float, float, float, float, float],
    window_bodies: List[pv.PolyData],
    door_bodies: List[pv.PolyData],
    explicit: List[List[float]] | None = None,
    drop_from_roof: float = 0.33,
    standoff: float = 0.70,
) -> Tuple[Tuple[float, float, float], ...]:
    """The nine probe points, in the checkpoint's `probe_0`, window 1..6, door 1..2 order.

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
    probe_co2_ppm: Tuple[float, float] | None = None,
    probe_temperature_c: Tuple[float, float] | None = None,
    probe_humidity_pct: Tuple[float, float] | None = None,
    velocity: Tuple[float, float] = (0.0, 5.0),
    max_people: float = 0.0,
    probe_humidity_ratio: Tuple[float, float] | None = None,
) -> Tuple[List[float], List[float]]:
    """Per-feature ``(scale, offset)`` so that ``feature * scale + offset`` lands in ``[-1, 1]``.

    Without this the network sees raw metres, seconds, ppm and percent as separate inputs of wildly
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
        # Present only for the occupancy model; the empty range makes a layout that names the column
        # without passing `max_people` fail below instead of dividing by zero.
        "n_people": (0.0, float(max_people)),
    }

    # A layout need not name every quantity - family 13's stage 1 sees no concentration - so a range a
    # layout does not ask for is never required. A name whose range is missing raises by name instead.
    by_suffix: Dict[str, Tuple[float, float] | None] = {
        "_humidity_ratio": probe_humidity_ratio,
        "_humidity": probe_humidity_pct,
        "_temperature": probe_temperature_c,
        "_co2": probe_co2_ppm,
        "_velocity": velocity,
    }
    scales: List[float] = []
    offsets: List[float] = []
    for name in layout:
        if name in ranges:
            low, high = ranges[name]
        else:
            bounds_for_name = next(
                (value for suffix, value in by_suffix.items() if name.endswith(suffix)),
                None,
            )
            if bounds_for_name is None:
                raise ValueError(
                    f"no scaling range for feature {name!r} (the layout passes no range for it)"
                )
            low, high = bounds_for_name
        half = (high - low) / 2.0
        if half <= 0.0:
            raise ValueError(f"feature {name!r} has an empty range [{low}, {high}]")
        mid = (high + low) / 2.0
        scales.append(1.0 / half)
        offsets.append(-mid / half)
    return scales, offsets


def output_scaling(
    output_layout: Sequence[str],
    probe_co2_ppm: Tuple[float, float] | None = None,
    probe_temperature_c: Tuple[float, float] | None = None,
    probe_humidity_ratio: Tuple[float, float] | None = None,
    velocity_scale: float = 1.0,
    pressure_scale: float = 10.0,
) -> Tuple[List[float], List[float]]:
    """Per-output ``(scale, offset)`` so that ``raw * scale + offset`` is the physical channel.

    The mirror of :func:`feature_scaling`, for the same reason: one linear head emitting 0.0 for a
    1 204 ppm room and 21.2 degC at once spends the first iterations learning two constants. The scalars
    use their own measured range as ``(half, mid)`` - ``(c_ref, ambient)`` cannot express 1 983 ppm,
    because a raw output of 1 would land on 1 420.

    ``velocity_scale`` and ``pressure_scale`` are conditioning knobs, not bounds: the head is linear and
    may exceed them.

    The three scalar ranges are optional because a family need not emit every channel: family 13's stage
    1 asks for five and passes only the temperature range. Requiring all three would force that trainer
    to read ``probe_co2_ppm`` from a config that deliberately does not carry it, and a struct
    ``DictConfig`` raises ``ConfigAttributeError`` on a missing key.
    """
    table: Dict[str, Tuple[float, float]] = {
        "u": (velocity_scale, 0.0),
        "v": (velocity_scale, 0.0),
        "w": (velocity_scale, 0.0),
        "p": (pressure_scale, 0.0),
    }
    for name, bounds in (
        ("co2_ppm", probe_co2_ppm),
        ("temperature_c", probe_temperature_c),
        ("humidity_ratio", probe_humidity_ratio),
    ):
        if bounds is not None:
            half = (bounds[1] - bounds[0]) / 2.0
            table[name] = (half, (bounds[1] + bounds[0]) / 2.0)
    scales: List[float] = []
    offsets: List[float] = []
    for name in output_layout:
        if name not in table:
            raise ValueError(
                f"output {name!r} needs a range the caller did not pass "
                f"(gave: {sorted(table)})"
            )
        scale, offset = table[name]
        if float(scale) <= 0.0:
            raise ValueError(f"output {name!r} has an empty scale {scale}")
        scales.append(float(scale))
        offsets.append(float(offset))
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
    humidity_diffusivity: float,
    ventilation: torch.Tensor,
    outdoor_ratio: torch.Tensor,
    moisture_generation_kg_s: torch.Tensor | float,
    condensation_kg_s: float,
    room_volume_m3: float,
    humidity_ref: float,
    beta: float,
    t_ambient: float,
    alpha: float,
    t_ref: float,
    c_ref: float = 1000.0,
    co2_source_ppm_s: torch.Tensor | float = 0.0,
    co2_exchange: torch.Tensor | float | None = None,
    temperature_source_k_s: torch.Tensor | float = 0.0,
    energy_exchange: torch.Tensor | None = None,
    scalar_exchange: bool = False,
) -> Dict[str, torch.Tensor]:
    """Continuity, momentum (with Boussinesq buoyancy), CO2 dispersion, energy and humidity.

    ``out`` has seven channels: u, v, w, p, c (ppm), T (degC), W (kg/kg). ``c_ref``, ``t_ref`` and
    ``humidity_ref`` non-dimensionalise the three scalar residuals so they are comparable to the
    momentum residuals instead of dominating (or vanishing under) them.

    ``ventilation`` is the air-change rate ``Q/V`` (1/s) at each point and ``outdoor_ratio`` the
    humidity ratio of the air entering there, both derived from the sampled window through-flow: the
    balance is per point, not a room average, so an open window ventilates locally. ``humidity_ref``
    (kg/kg) makes the residual comparable to the others instead of ~1e-3.

    ``coords`` and ``t`` must be the leaves the features were built from: the scaling applied inside
    the feature vector is a constant, so differentiating here yields the physical derivatives, while
    a tensor that is merely *built from* those coordinates (e.g. a ``torch.cat`` of per-opening
    batches) breaks the graph.

    ``energy_exchange`` is the temperature of the air entering at each point, in degC. When it is
    given, the energy balance carries the same ventilation term as the moisture balance,
    ``(Q/V)(T_in - T)``. The default ``None`` adds nothing, which is what families 08-10 require.

    The three scalars are carried in the **advective** form, ``u.grad(phi)``. The conservative form,
    ``div(u phi) = u.grad(phi) + phi div(u)``, was tried and removed: it adds a term proportional to the
    continuity *residual*, so wherever the flow is not exactly divergence free the optimiser can lower
    the transport residual by raising ``phi`` - the equation then carries what reads as a source. One
    caller, one form: there is no switch.

    ``scalar_exchange`` turns the room-scale exchange of all three scalars on or off together. It is one
    flag because the three balances answer one question - does this room exchange air at ``Q/V`` or not -
    and a family that let CO2 exchange while its vapour did not was the bug this closes.
    """
    u = out[:, 0:1]
    v = out[:, 1:2]
    w = out[:, 2:3]
    p = out[:, 3:4]
    c = out[:, 4:5]
    temperature = out[:, TEMPERATURE_CHANNEL : TEMPERATURE_CHANNEL + 1]
    humidity = out[:, HUMIDITY_CHANNEL : HUMIDITY_CHANNEL + 1]
    ones = torch.ones_like(u)

    # 1. Temporal derivatives
    u_t = _grad(u, t)
    v_t = _grad(v, t)
    w_t = _grad(w, t)
    c_t = _grad(c, t)
    temperature_t = _grad(temperature, t)
    humidity_t = _grad(humidity, t)

    # 2. First spatial derivatives
    grad_u = _grad(u, coords)
    grad_v = _grad(v, coords)
    grad_w = _grad(w, coords)
    grad_p = _grad(p, coords)
    grad_c = _grad(c, coords)
    grad_temperature = _grad(temperature, coords)
    grad_humidity = _grad(humidity, coords)

    u_x, u_y, u_z = grad_u[:, 0:1], grad_u[:, 1:2], grad_u[:, 2:3]
    v_x, v_y, v_z = grad_v[:, 0:1], grad_v[:, 1:2], grad_v[:, 2:3]
    w_x, w_y, w_z = grad_w[:, 0:1], grad_w[:, 1:2], grad_w[:, 2:3]
    p_x, p_y, p_z = grad_p[:, 0:1], grad_p[:, 1:2], grad_p[:, 2:3]
    c_x, c_y, c_z = grad_c[:, 0:1], grad_c[:, 1:2], grad_c[:, 2:3]
    temperature_x = grad_temperature[:, 0:1]
    temperature_y = grad_temperature[:, 1:2]
    temperature_z = grad_temperature[:, 2:3]
    humidity_x = grad_humidity[:, 0:1]
    humidity_y = grad_humidity[:, 1:2]
    humidity_z = grad_humidity[:, 2:3]

    # 3. Second spatial derivatives (Laplacians)
    laplace_u = _laplacian(u, coords, ones)
    laplace_v = _laplacian(v, coords, ones)
    laplace_w = _laplacian(w, coords, ones)
    laplace_c = _laplacian(c, coords, ones)
    laplace_temperature = _laplacian(temperature, coords, ones)
    laplace_humidity = _laplacian(humidity, coords, ones)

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

    # 5. CO2 dispersion. `co2_source_ppm_s` is what the people exhale at each point, in ppm/s; it is
    #    zero by default, which reproduces the sourceless equation exactly.
    #
    #    `scalar_exchange` adds the room-scale exchange with the inlet air, `(Q/V)(c_in - c)`: the same
    #    term the energy balance carries for heat (`energy_exchange`) and the moisture balance carries
    #    for vapour. Without it a scalar can only move if the resolved velocity carries it, so in a
    #    barely moving field it is static by construction - which is what CO2 did, 2067 -> 2072 ppm
    #    over 300 s while the box model decays to 1003 ppm. Default off so that every checkpoint
    #    trained before this existed keeps its semantics bit for bit.
    exchange_co2 = (
        ventilation * (co2_exchange - c)
        if (scalar_exchange and co2_exchange is not None)
        else 0.0
    )
    res_transport = (
        c_t
        + u * c_x
        + v * c_y
        + w * c_z
        - D * laplace_c
        - co2_source_ppm_s
        - exchange_co2
    ) / c_ref

    # 6. Energy: DT/Dt - alpha lap(T) = source + (Q/V)(T_in - T).
    #    The exchange term is the room-scale heat loss at the measured air-change rate. It is the
    #    same term the humidity balance already carries, and it is exactly zero when Q is zero, so a
    #    sealed room neither gains nor loses heat by ventilation.
    exchange = (
        torch.zeros_like(temperature)
        if energy_exchange is None
        else ventilation * (energy_exchange - temperature)
    )
    res_energy = (
        temperature_t
        + u * temperature_x
        + v * temperature_y
        + w * temperature_z
        - alpha * laplace_temperature
        - temperature_source_k_s
        - exchange
    ) / t_ref

    # 7. Humidity ratio balance (kg/kg), the room's moisture mass balance:
    #    dW/dt + u.grad(W) - D_h lap(W) = m_gen/(rho V) + (Q/V)(W_out - W) - m_cond/(rho V)
    transport_h = (
        humidity_t
        + u * humidity_x
        + v * humidity_y
        + w * humidity_z
        - humidity_diffusivity * laplace_humidity
    )
    generation = moisture_generation_kg_s / (rho * room_volume_m3)
    removal = condensation_kg_s / (rho * room_volume_m3)
    # Gated by the same flag as CO2 and energy: the three balances agree about whether the room
    # exchanges air, or none of them do.
    exchange_h = (
        ventilation * (outdoor_ratio - humidity) if scalar_exchange else 0.0
    )
    res_humidity = (transport_h - generation - exchange_h + removal) / humidity_ref

    return {
        "continuity": res_continuity,
        "momentum_x": res_mom_x,
        "momentum_y": res_mom_y,
        "momentum_z": res_mom_z,
        "transport": res_transport,
        "energy": res_energy,
        "humidity": res_humidity,
    }


def wall_velocity_residuals(out: torch.Tensor, normals: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Split the wall velocity into the component crossing the surface and the one sliding along it.

    ``mean(u^2 + v^2 + w^2)`` cannot tell a face the flow passes through from one it slides along, and
    the two failures need different answers: penetration is a physical impossibility on a solid wall,
    slip is a truncated boundary layer. Measured on the 2026-11-29 checkpoint at iteration 25 000, the
    floor's excess was almost entirely tangential (0.18 m/s along it against 0.07 across it) while the
    normal component already matched the room interior - a single penalty was spending its budget on
    the half that was nearly satisfied. ``normal^2 + |tangential|^2`` reconstructs the old sum exactly,
    so equal weights on the two keep the previous behaviour.

    ``normals`` is (n, 3), one unit outward (or inward) normal per point; the split is invariant to the
    sign, so the surface orientation does not have to be consistent.
    """
    velocity = out[:, 0:3]
    normal_speed = torch.sum(velocity * normals, dim=1, keepdim=True)
    tangential = velocity - normal_speed * normals
    return {"normal": normal_speed, "tangential": tangential}


def wall_scalar_flux(
    phi: torch.Tensor,
    coords: torch.Tensor,
    normals: torch.Tensor,
    ref_scale: float,
) -> torch.Tensor:
    """``mean((grad(phi) . n / ref_scale)^2)``: zero normal flux for one scalar, at the given wall points.

    ``normals`` is (n, 3), one unit normal per point, and the term is invariant to its sign. Family 13's
    stage 2 calls this with its one-channel field; :func:`wall_scalar_flux_residuals` calls it once per
    channel of the seven-channel field.

    Without this nothing in the objective objects to a scalar diffusing through a wall, whatever the
    transport form: a field can then create its own CO2 at a solid surface and the equations stay quiet.
    """
    grad_phi = _grad(phi, coords)
    normal_flux = torch.sum(grad_phi * normals, dim=1, keepdim=True)
    return torch.mean((normal_flux / ref_scale) ** 2)


def wall_scalar_flux_residuals(
    out: torch.Tensor,
    coords: torch.Tensor,
    normals: torch.Tensor,
    c_ref: float = 1000.0,
    t_ref: float = 5.0,
    humidity_ref: float = 0.002,
    channels: Tuple[str, ...] = ("co2", "temperature", "humidity"),
) -> Dict[str, torch.Tensor]:
    """One residual per scalar: ``grad(phi) . n = 0`` on a solid wall.

    A wall is impermeable, and no wall U-value is measured, so it is treated as adiabatic too. The
    residual is non-dimensionalised by the same reference its own balance uses, so the three terms are
    comparable and read 1.0 where a 100 %-scale gradient crosses the wall.
    """
    mapping = {
        "co2": (4, c_ref),
        "temperature": (TEMPERATURE_CHANNEL, t_ref),
        "humidity": (HUMIDITY_CHANNEL, humidity_ref),
    }
    residuals: Dict[str, torch.Tensor] = {}
    for name in channels:
        index, reference = mapping[name]
        residuals[f"wall_flux_{name}"] = wall_scalar_flux(
            out[:, index : index + 1], coords, normals, reference
        )
    return residuals


"""Speed an open opening starts at, in m/s. Not zero: see :func:`opening_target`."""
INLET_FLOOR_M = 1e-3


def opening_target(
    velocity: torch.Tensor,
    t: torch.Tensor,
    tau_ramp: float,
    floor: float = INLET_FLOOR_M,
) -> torch.Tensor:
    """The speed an opening's boundary carries at time ``t``.

    An open opening starts at ``floor`` - 1 mm/s, never exactly zero - and reaches its measured speed
    after the ramp, which is milliseconds by default. Starting at exactly zero made the trainer's
    first frame a still room and left the switch-on as a point where the target has no gradient; a
    floor that small is invisible to the field but keeps the expression smooth.

    A closed opening stays exactly 0 whatever the floor is, because ``floor`` is a *cap* on the start
    value: ``min(velocity, floor)`` is 0 for a closed window, so a sealed room remains sealed and a
    closed window is still a no-slip wall.
    """
    cap = max(0.0, floor)
    start = torch.minimum(velocity, torch.full_like(velocity, cap))
    return start + (velocity - start) * inlet_ramp(t, tau_ramp)


def inlet_ramp(t: torch.Tensor, tau_ramp: float) -> torch.Tensor:
    """The factor an opening's measured speed is multiplied by at time ``t``.

    A positive ``tau_ramp`` ramps the inlet in over that time constant (`tanh(3t/tau)`), which is what
    the 08 and 09 families were trained with: at t = 0 every opening is shut, so the first frame of a
    served timeline is a still room that fills in. Zero or less means no ramp - an open opening is at
    its measured speed from t = 0, and the twin's first frame already carries the flow.

    A closed opening is exactly 0 either way, because the factor multiplies the measured speed.
    """
    if tau_ramp <= 0.0:
        return torch.ones_like(t)
    return torch.tanh(3.0 * t / tau_ramp)


def window_scalar_residuals(
    phi: torch.Tensor,
    coords: torch.Tensor,
    velocity: torch.Tensor,
    inlet_phi: torch.Tensor | None,
    ref_scale: float,
    gate_velocity: float = 0.1,
    normal_axis: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(inlet, sealed)`` for one scalar on a window plane, gated by the window's own speed.

    ``gate = velocity / (velocity + gate_velocity)`` picks the state: an open window imposes
    ``inlet_phi``, a shut one imposes zero normal diffusive flux. ``inlet_phi=None`` drops the inlet term
    - an exact zero, so a loss sum is unchanged - which is what a family that closes the room through
    the room-scale exchange passes. Windows are Y-normal here (y ~ 8.84-9.01), so the normal derivative
    is ``d/dy``.

    One scalar, not a seven-channel row: family 13's stage 2 has a one-channel network per scalar, and
    :func:`window_boundary_residuals` is this function three times over.
    """
    grad_phi = _grad(phi, coords)
    d_phi = grad_phi[:, normal_axis : normal_axis + 1]
    gate = velocity / (velocity + gate_velocity)
    zero = torch.zeros((), device=phi.device)
    inlet = (
        zero
        if inlet_phi is None
        else torch.mean(gate * ((phi - inlet_phi) / ref_scale) ** 2)
    )
    sealed = torch.mean((1.0 - gate) * (d_phi / ref_scale) ** 2)
    return inlet, sealed


def window_boundary_residuals(
    out: torch.Tensor,
    coords: torch.Tensor,
    velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    inlet_co2: torch.Tensor | None = None,
    gate_velocity: float = 0.1,
    c_ref: float = 1000.0,
    inlet_temperature: torch.Tensor | None = None,
    t_ref: float = 5.0,
    inlet_humidity: torch.Tensor | None = None,
    humidity_ref: float = 0.002,
) -> Dict[str, torch.Tensor]:
    """Window residuals for both states, as one smooth expression with no state flag.

    Air enters through a window: the measured speed points from the glass into the room, i.e. along
    -Y, which is what ``out[:, 1:2] + target_velocity`` enforces. A closed window is `velocity = 0`,
    and the same expression then pins the wall exactly:

    * inflow - normal velocity is `-velocity * inlet_ramp(t)`, and each scalar is the measured value at
      that probe. ``inlet_ramp`` is 1 everywhere unless the family asks for a spin-up (`tau_ramp > 0`):
      an open opening admits its measured speed from t = 0.
    * closed - the same targets are exactly 0 and the opening admits no air

    Every inlet value is optional and defaults to None, which contributes zero: a family that closes the
    room through the room-scale exchange (``physics.scalar_closure: exchange``) passes none of them, and
    a family that carries the scalars on the resolved flow passes all three. Passing an inlet *and*
    turning the exchange on would ventilate the room at twice its air-change rate - the decay gate S8
    measures exactly that.

    ``inlet_co2`` is the ambient concentration (``physics.ambient_co2_ppm``), not the window's own probe:
    that sensor stands 70 cm inside the glass and reports the room. ``inlet_temperature`` and
    ``inlet_humidity`` are the window probe's own readings, because nothing measures the outdoor air
    there. Each is non-dimensionalised by its own reference.
    """
    inlet_c, sealed_c = window_scalar_residuals(
        out[:, 4:5], coords, velocity, inlet_co2, c_ref, gate_velocity
    )
    inlet_t, sealed_t = window_scalar_residuals(
        out[:, TEMPERATURE_CHANNEL : TEMPERATURE_CHANNEL + 1],
        coords,
        velocity,
        inlet_temperature,
        t_ref,
        gate_velocity,
    )
    inlet_w, sealed_w = window_scalar_residuals(
        out[:, HUMIDITY_CHANNEL : HUMIDITY_CHANNEL + 1],
        coords,
        velocity,
        inlet_humidity,
        humidity_ref,
        gate_velocity,
    )
    return {
        "tangential": torch.mean(out[:, 0:1] ** 2) + torch.mean(out[:, 2:3] ** 2),
        "normal": torch.mean((out[:, 1:2] + target_velocity) ** 2),
        "inlet_co2": inlet_c,
        "inlet_temperature": inlet_t,
        "inlet_humidity": inlet_w,
        "sealed_co2": sealed_c,
        "sealed_temperature": sealed_t,
        "sealed_humidity": sealed_w,
    }


def door_boundary_residuals(
    out: torch.Tensor,
    target_velocity: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Door residuals: doors are always outlets, so there is no open/closed switch.

    Air leaves through a door along -Y at the measured speed, and relative pressure is zero, so the
    door does not push back on the domain. There is deliberately **no concentration term**: an
    outlet needs no imposed value — whatever reaches the door leaves with the flow, and pinning the
    probe's reading there would over-constrain the boundary.
    """
    return {
        "tangential": torch.mean(out[:, 0:1] ** 2) + torch.mean(out[:, 2:3] ** 2),
        "normal": torch.mean((out[:, 1:2] + target_velocity) ** 2),
        "outlet_pressure": torch.mean((out[:, 3:4] / 100.0) ** 2),
    }


def compute_flow_thermal_residuals(
    coords: torch.Tensor,
    t: torch.Tensor,
    out: torch.Tensor,
    nu: float,
    rho: float,
    beta: float,
    t_ambient: float,
    alpha: float,
    t_ref: float,
    ventilation: torch.Tensor,
    temperature_source_k_s: torch.Tensor | float = 0.0,
    energy_exchange: torch.Tensor | float | None = None,
) -> Dict[str, torch.Tensor]:
    """Stage 1 of family 13: continuity, momentum (Boussinesq) and advective energy.

    ``out`` has five channels: u, v, w, p, T. The concentrations are not here at all - that is the point
    of the split - but temperature is a *solved* field, not a passive scalar: it keeps its full balance,
    including the room-scale exchange ``(Q/V)(T_in - T)``, and its own wall and window conditions. A
    stage that solves energy and gives it no boundary leaves T free to drift and to leak through walls.

    ``ventilation`` is the air-change rate ``Q/V`` (1/s) per point and ``energy_exchange`` the
    temperature of the air entering there. ``None`` adds nothing: that is the ``advective`` closure,
    where the window imposes ``T_in`` through :func:`window_scalar_residuals` instead.
    """
    u, v, w, p, T = out[:, 0:1], out[:, 1:2], out[:, 2:3], out[:, 3:4], out[:, 4:5]
    ones = torch.ones_like(u)
    u_t, v_t, w_t, T_t = _grad(u, t), _grad(v, t), _grad(w, t), _grad(T, t)
    gu, gv, gw, gp, gT = (
        _grad(u, coords),
        _grad(v, coords),
        _grad(w, coords),
        _grad(p, coords),
        _grad(T, coords),
    )
    res_continuity = gu[:, 0:1] + gv[:, 1:2] + gw[:, 2:3]
    res_mom_x = (
        u_t
        + u * gu[:, 0:1]
        + v * gu[:, 1:2]
        + w * gu[:, 2:3]
        + (1.0 / rho) * gp[:, 0:1]
        - nu * _laplacian(u, coords, ones)
    )
    res_mom_y = (
        v_t
        + u * gv[:, 0:1]
        + v * gv[:, 1:2]
        + w * gv[:, 2:3]
        + (1.0 / rho) * gp[:, 1:2]
        - nu * _laplacian(v, coords, ones)
    )
    res_mom_z = (
        w_t
        + u * gw[:, 0:1]
        + v * gw[:, 1:2]
        + w * gw[:, 2:3]
        + (1.0 / rho) * gp[:, 2:3]
        - nu * _laplacian(w, coords, ones)
        - beta * (T - t_ambient)
    )
    exchange = (
        torch.zeros_like(T)
        if energy_exchange is None
        else ventilation * (energy_exchange - T)
    )
    res_energy = (
        T_t
        + u * gT[:, 0:1]
        + v * gT[:, 1:2]
        + w * gT[:, 2:3]
        - alpha * _laplacian(T, coords, ones)
        - temperature_source_k_s
        - exchange
    ) / t_ref
    return {
        "continuity": res_continuity,
        "momentum_x": res_mom_x,
        "momentum_y": res_mom_y,
        "momentum_z": res_mom_z,
        "energy": res_energy,
    }


def compute_passive_scalar_residual(
    coords: torch.Tensor,
    t: torch.Tensor,
    phi: torch.Tensor,
    velocity_uvw: torch.Tensor,
    diffusivity: float,
    source: torch.Tensor | float,
    ref_scale: float,
    sink: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """Stage 2 of family 13: advection-diffusion of one scalar in a frozen flow.

    ``velocity_uvw`` is (n, 3) and must be detached (``torch.no_grad()`` at the query): the flow is a
    boundary condition of this stage, not a parameter to differentiate. ``phi`` must still carry its own
    graph, and ``coords``/``t`` must be the leaves its features were built from.

    ``sink`` is subtracted like ``source``, so it lands on the *right-hand side* of
    ``phi_t + u.grad(phi) - D lap(phi) = source + sink``. The room-scale exchange therefore passes
    ``sink = (Q/V)(phi_in - phi)`` - toward the inlet - and ``0.0`` reproduces the pure equation exactly.
    ``ref_scale`` non-dimensionalises the residual (``c_ref`` for CO2, ``humidity_ref`` for vapour).
    """
    ones = torch.ones_like(phi)
    g_phi = _grad(phi, coords)
    u, v, w = velocity_uvw[:, 0:1], velocity_uvw[:, 1:2], velocity_uvw[:, 2:3]
    return (
        _grad(phi, t)
        + u * g_phi[:, 0:1]
        + v * g_phi[:, 1:2]
        + w * g_phi[:, 2:3]
        - diffusivity * _laplacian(phi, coords, ones)
        - source
        - sink
    ) / ref_scale
