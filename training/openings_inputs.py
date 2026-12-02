# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""The openings model's input and output contracts.

The ordered names are written into every checkpoint as `input_layout` / `output_layout`, and the
inference client (digital_twin/model/pinn_model.py in dt_monitoring_server) rebuilds its vectors by
looking names up, so the two repos cannot disagree about a column index.

One measurement, one column. A window probe sits 70 cm inside the glass, so its reading *is* the
concentration at that opening: there is no separate "probe" and "inlet" pair any more (that reported
one sensor twice and doubled the CO2 block). Each opening carries one column per measured quantity,
and only the centre probe — which belongs to no opening — carries columns of its own.
"""

from typing import List

# Nine probe positions: room centre first, then the six windows west -> east, then the two doors.
PROBE_COUNT = 9

# The measurements every probe reports. The centre probe is the only one without an opening, so it
# has no velocity column.
PROBE_QUANTITIES = ("co2", "temperature", "humidity")


def build_input_layout(
    num_windows: int, num_doors: int, with_occupants: bool = False
) -> List[str]:
    """Return the ordered feature names for the openings model.

    ``with_occupants`` appends ``n_people`` as the last column: the count the model is asked about,
    0-60. It is last so a 39-column checkpoint's names stay a prefix of a 40-column one, and a diff of
    the two layouts stays readable.

    ``x, y, z, t`` plus 35 measured columns:

    * ``window_k_velocity`` — 0 m/s means closed; otherwise the speed of the air entering the room
      through window k (it flows from the window inwards, i.e. along -Y)
    * ``window_k_co2`` / ``window_k_temperature`` / ``window_k_humidity`` — that window's probe, used
      both as the inlet condition and as the initial value at ``t = 0``
    * ``door_k_velocity`` — the speed leaving through door k (doors are always outlets, along -Y)
    * ``door_k_humidity`` / ``door_k_temperature`` / ``door_k_co2`` — that door's probe
    * ``probe_0_co2`` / ``probe_0_temperature`` / ``probe_0_humidity`` — the centre probe

    A closed window is a zero velocity, not a flag: one continuous column carries both the state and
    the magnitude, and the CO2 inlet condition is gated by that same velocity in the loss.
    """
    layout: List[str] = ["x", "y", "z", "t"]
    for quantity in PROBE_QUANTITIES:
        if quantity == "co2":
            layout += [f"window_{index}_velocity" for index in range(1, num_windows + 1)]
        layout += [f"window_{index}_{quantity}" for index in range(1, num_windows + 1)]
    for quantity in PROBE_QUANTITIES:
        if quantity == "co2":
            layout += [f"door_{index}_velocity" for index in range(1, num_doors + 1)]
        layout += [f"door_{index}_{quantity}" for index in range(1, num_doors + 1)]
    layout += [f"probe_0_{quantity}" for quantity in PROBE_QUANTITIES]
    if with_occupants:
        layout.append("n_people")
    return layout


def probe_names(layout: List[str], quantity: str = "co2") -> List[str]:
    """The probe columns of one quantity, in probe order: centre, windows, doors.

    The centre probe comes first because that is the order of the checkpoint's `probe_positions`,
    and the trainer pairs the two lists by position. The layout itself groups by opening, so this
    cannot just walk the layout: it selects each family in turn.

    The trainer and the inference client both use this instead of index arithmetic, so the probe
    order lives only here. Selecting by quantity keeps the sensors apart: zipping a concentration
    against a temperature would pair two different readings without raising.
    """
    if quantity not in PROBE_QUANTITIES:
        raise ValueError(f"unknown probe quantity {quantity!r}, expected one of {PROBE_QUANTITIES}")
    suffix = f"_{quantity}"
    windows = [name for name in layout if name.startswith("window_") and name.endswith(suffix)]
    doors = [name for name in layout if name.startswith("door_") and name.endswith(suffix)]
    centre = [name for name in layout if name.startswith("probe_0_") and name.endswith(suffix)]
    return [*centre, *windows, *doors]


def opening_columns(layout: List[str], kind: str, quantity: str) -> List[str]:
    """The window (or door) columns of one quantity, in opening order — e.g. all velocities."""
    return [name for name in layout if name.startswith(f"{kind}_") and name.endswith(f"_{quantity}")]


def build_output_layout() -> List[str]:
    """Return the ordered output names.

    ``p`` stays: the incompressible momentum equation means nothing without a pressure gradient, so
    it is the one field that is not a measurement the twin displays. Occupancy is deliberately gone,
    together with the source term it drove.

    ``humidity_ratio`` is kg of water per kg of dry air, not percent RH: that is the quantity the
    moisture balance is linear in, and the serving side turns it back into RH with the predicted
    temperature.
    """
    return ["u", "v", "w", "p", "co2_ppm", "temperature_c", "humidity_ratio"]
