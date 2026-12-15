"""Float64 checks for the thermal RANS trainer: scales, energy residual, buoyancy, boundaries."""

import math

import numpy as np
import torch

from training.train_rans_temperature import (
    GEOMETRY_DIR,
    FourierMLP,
    Scales,
    load_geometry,
    reference_scales,
)

DTYPE = torch.float64


def test_reference_scales_carries_the_thermal_constants_and_ri0():
    geometry = load_geometry(GEOMETRY_DIR)
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    assert scales.t_min == 10.0
    assert scales.t_span == 30.0
    assert scales.pr_laminar == 0.71
    assert scales.pr_turbulent == 0.85
    expected = 9.81 * (1.0 / 298.15) * 30.0 * scales.l_ref / (scales.u_ref**2)
    assert math.isclose(scales.ri_0, expected, rel_tol=1e-12)
    assert abs(scales.ri_0 - 0.0488) < 5e-4
