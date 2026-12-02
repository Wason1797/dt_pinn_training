"""What the people in the room add, in the units the equations use.

Three quantities come from one count: the CO2 that the lungs produce, the sensible heat that warms the
air, and the water vapour that humidifies it. Every rate is a room average; `zone_source` puts the first
two where the people sit and renormalises, so the average is preserved whatever the walls truncate.
"""

from dataclasses import dataclass
from typing import Tuple

import torch

# Light activity (seated work): 0.010 g/s of CO2 (18 L/h), about 75 W of sensible heat and 2.44e-5 kg/s
# of water vapour for each person. ASHRAE 55 puts light office work at 1.2 met; the latent value is what
# 55 W at 2.45 MJ/kg of vaporisation gives.
PEOPLE_CO2_G_S = 0.010
PEOPLE_SENSIBLE_W = 75.0
PEOPLE_LATENT_KG_S = 2.44e-5

AIR_DENSITY_KG_M3 = 1.2
AIR_HEAT_CAPACITY_J_KG_K = 1005.0

# 1 ppm of CO2 is 1.83e-3 g/m3 (44.01 g/mol over a 0.02405 m3/mol at 20 degC, 1 atm).
G_PER_M3_PER_PPM = 44.01 / 0.02405 * 1e-6


@dataclass(frozen=True, slots=True)
class PeopleRates:
    """The three volume-averaged rates of one case, in the units of their equations."""

    co2_ppm_s: torch.Tensor
    temperature_k_s: torch.Tensor
    moisture_kg_s: torch.Tensor


def people_sources(occupants: torch.Tensor, room_volume_m3: float) -> PeopleRates:
    """Turn a count per case into CO2 (ppm/s), sensible heat (K/s) and vapour (kg/s).

    The CO2 rate is ``N * 0.010 g/s`` divided by the mass of CO2 that one ppm represents in this volume,
    the heat rate is ``N * 75 W`` divided by the heat capacity of the room's air, and the vapour rate is
    ``N * 2.44e-5 kg/s`` directly. Each rate has the shape of ``occupants``, so one batch can contain a
    different count in every case.
    """
    if room_volume_m3 <= 0.0:
        raise ValueError(f"the room volume must be positive, got {room_volume_m3}")
    count = torch.as_tensor(occupants, dtype=torch.float32)
    if bool((count < 0).any()):
        raise ValueError("a negative number of people cannot add CO2")
    return PeopleRates(
        co2_ppm_s=count * PEOPLE_CO2_G_S / (room_volume_m3 * G_PER_M3_PER_PPM),
        temperature_k_s=count
        * PEOPLE_SENSIBLE_W
        / (AIR_DENSITY_KG_M3 * AIR_HEAT_CAPACITY_J_KG_K * room_volume_m3),
        moisture_kg_s=count * PEOPLE_LATENT_KG_S,
    )


def gaussian_source_shape(
    coords: torch.Tensor, center: Tuple[float, float, float], sigma_m: float
) -> torch.Tensor:
    """``exp(-r^2 / sigma^2)`` at each point: the shape of the seated zone, not normalised."""
    if sigma_m <= 0.0:
        raise ValueError(f"the zone width must be positive, got {sigma_m}")
    x0, y0, z0 = center
    distance_sq = (
        (coords[:, 0:1] - x0) ** 2 + (coords[:, 1:2] - y0) ** 2 + (coords[:, 2:3] - z0) ** 2
    )
    return torch.exp(-distance_sq / (sigma_m**2))


def zone_source(
    coords: torch.Tensor,
    center: Tuple[float, float, float],
    sigma_m: float,
    rate: torch.Tensor,
    normaliser: float,
) -> torch.Tensor:
    """The rate distributed over the seated zone, in the unit of ``rate`` for each unit of volume.

    ``normaliser`` is the mean of :func:`gaussian_source_shape` over the room, computed once by the
    trainer. Dividing by it makes the volume average of the result equal to ``rate``, so the configured
    number keeps its meaning however the room's walls truncate the Gaussian.
    """
    if normaliser <= 0.0:
        raise ValueError(f"the zone normaliser must be positive, got {normaliser}")
    return gaussian_source_shape(coords, center, sigma_m) / normaliser * rate
