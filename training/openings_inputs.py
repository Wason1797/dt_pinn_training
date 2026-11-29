# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""The openings model's input and output contracts.

The ordered names are written into every checkpoint as `input_layout` / `output_layout`, and the
inference client (digital_twin/model/pinn_model.py in dt_monitoring_server) rebuilds its vectors by
looking names up, so the two repos cannot disagree about a column index.
"""

from typing import List

# Nine probes: room centre first, then the six windows west -> east, then the two doors. Each probe
# carries two measured quantities, so the layout names both and `probe_names` selects by quantity.
PROBE_COUNT = 9

PROBE_QUANTITIES = ("co2", "temperature")


def build_input_layout(num_windows: int, num_doors: int) -> List[str]:
    """Return the ordered feature names for the openings model.

    The names say what each column is, so nothing has to be remembered by index:

    * ``probe_0_co2`` / ``probe_0_temperature`` - the central probe
    * ``probe_window_k_co2`` / ``probe_window_k_temperature`` - the reading at that window's probe
    * ``probe_door_k_co2`` / ``probe_door_k_temperature`` - the reading at that door's probe
    * ``window_k_inlet_co2`` - the outside air entering window k (a boundary value, not a probe)
    * ``window_k_velocity`` / ``door_k_velocity`` - 0 m/s means closed / no through-flow

    A closed window is a zero velocity, not a flag: one continuous column carries both the state and
    the magnitude, and the CO2 inlet condition is gated by that same velocity in the loss.

    Temperature is both a probe reading and a predicted field: the momentum equation carries a
    Boussinesq buoyancy term ``-beta * (T - T_ambient)``, so the network needs to know how warm each
    probe is at ``t = 0`` for the temperature field to start from the measurement rather than from
    the ambient reference.
    """
    layout: List[str] = ["x", "y", "z", "t"]
    layout += ["probe_0_co2"]
    layout += [f"probe_window_{index}_co2" for index in range(1, num_windows + 1)]
    layout += [f"probe_door_{index}_co2" for index in range(1, num_doors + 1)]
    layout += ["probe_0_temperature"]
    layout += [f"probe_window_{index}_temperature" for index in range(1, num_windows + 1)]
    layout += [f"probe_door_{index}_temperature" for index in range(1, num_doors + 1)]
    for index in range(1, num_windows + 1):
        layout += [f"window_{index}_velocity", f"window_{index}_inlet_co2"]
    # Doors are always outlets and their CO2 is already probe_door_k_co2, so velocity is all they carry.
    for index in range(1, num_doors + 1):
        layout += [f"door_{index}_velocity"]
    return layout


def probe_names(layout: List[str], quantity: str = "co2") -> List[str]:
    """The probe columns of a declared layout for one quantity, in order: centre, windows, doors.

    The trainer and the inference client both use this instead of index arithmetic, so the probe
    order lives only in `build_input_layout`. Selecting by suffix keeps the two quantities apart:
    a probe reports a concentration and a temperature, and zipping one against the other would pair
    a CO2 value with a temperature without raising.
    """
    if quantity not in PROBE_QUANTITIES:
        raise ValueError(f"unknown probe quantity {quantity!r}, expected one of {PROBE_QUANTITIES}")
    suffix = f"_{quantity}"
    return [name for name in layout if name.startswith("probe_") and name.endswith(suffix)]


def build_output_layout() -> List[str]:
    """Return the ordered output names: occupancy and temperature are predicted, not supplied."""
    return ["u", "v", "w", "p", "co2_ppm", "occupancy", "temperature_c"]
