# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""The openings model's input and output contracts.

The ordered names are written into every checkpoint as `input_layout` / `output_layout`, and the
inference client (digital_twin/model/pinn_model.py in dt_monitoring_server) rebuilds its vectors by
looking names up, so the two repos cannot disagree about a column index.
"""

from typing import List

# Nine CO2 probes: room centre first, then the six windows west -> east, then the two doors.
PROBE_COUNT = 9


def build_input_layout(num_windows: int, num_doors: int) -> List[str]:
    """Return the ordered feature names for the openings model.

    The names say what each column is, so nothing has to be remembered by index:

    * ``probe_0_co2`` - the central probe
    * ``probe_window_k_co2`` / ``probe_door_k_co2`` - the measured concentration at that opening's probe
    * ``window_k_inlet_co2`` - the outside air entering window k (a boundary value, not a probe)
    * ``window_k_velocity`` / ``door_k_velocity`` - 0 m/s means closed / no through-flow

    A closed window is a zero velocity, not a flag: one continuous column carries both the state and
    the magnitude, and the CO2 inlet condition is gated by that same velocity in the loss.
    """
    layout: List[str] = ["x", "y", "z", "t", "probe_0_co2"]
    layout += [f"probe_window_{index}_co2" for index in range(1, num_windows + 1)]
    layout += [f"probe_door_{index}_co2" for index in range(1, num_doors + 1)]
    for index in range(1, num_windows + 1):
        layout += [f"window_{index}_velocity", f"window_{index}_inlet_co2"]
    # Doors are always outlets and their CO2 is already probe_door_k_co2, so velocity is all they carry.
    for index in range(1, num_doors + 1):
        layout += [f"door_{index}_velocity"]
    return layout


def probe_names(layout: List[str]) -> List[str]:
    """The probe columns of a declared layout, in order: centre, windows, doors.

    The trainer and the inference client both use this instead of index arithmetic, so the probe
    order lives only in `build_input_layout`.
    """
    return [name for name in layout if name.startswith("probe_")]


def build_output_layout() -> List[str]:
    """Return the ordered output names: occupancy is predicted, not supplied."""
    return ["u", "v", "w", "p", "co2_ppm", "occupancy"]
