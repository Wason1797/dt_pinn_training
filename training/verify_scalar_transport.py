"""Check the scalar transport of the ventilated families: no manufactured CO2, no leak at a wall.

Run from the repository root:  python training/verify_scalar_transport.py
"""

import importlib.util
import inspect
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.openings_inputs import build_output_layout  # noqa: E402
from training.openings_physics import (  # noqa: E402
    compute_mass_balance_residuals,
    compute_passive_scalar_residual,
    output_scaling,
    wall_scalar_flux,
    wall_scalar_flux_residuals,
    window_boundary_residuals,
)

failures = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global failures
    verdict = "PASS" if condition else "FAIL"
    print(f"{verdict} {label}" + (f" ({detail})" if detail else ""))
    if not condition:
        failures += 1


torch.manual_seed(0)
coords = torch.rand(32, 3, requires_grad=True) * 2.0
t = torch.rand(32, 1, requires_grad=True)
x, y, z = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]

# Every channel keeps a live graph in the leaves: a *linear* field (u = x) still differentiates once, but
# its second derivative has no graph left and `_laplacian` raises. The zeros are deliberate and must be
# written as `0.0 * (x ** 2)`, never `torch.full_like`, which detaches the tensor.
constant = 1000.0 + 0.0 * (x**2 + y**2 + z**2) + 0.0 * (t**2)
live = 0.0 * (x**2 + y**2 + z**2) + 0.0 * (t**2)
layered = torch.cat(
    [
        0.1 * x + live,
        0.1 * y + live,
        0.1 * z + live,
        0.0 * x + live,
        constant,
        25.0 + live,
        0.010 + live,
    ],
    dim=1,
)
divergent = torch.cat([0.05 * x, 0.05 * y, torch.zeros_like(x)], dim=1)  # div u = 0.10 1/s

res = compute_passive_scalar_residual(coords, t, constant, divergent, 0.005, 0.0, 1000.0)
check(
    "a constant scalar has no residual however the flow diverges",
    float(res.abs().max().detach()) == 0.0,
    f"max|res| {float(res.abs().max().detach()):.3e}, div u = 0.10 1/s",
)

phi = x**2 + 0.0 * (y**2 + z**2) + 0.0 * (t**2)
carried = compute_passive_scalar_residual(
    coords,
    t,
    phi,
    torch.cat([torch.full_like(x, 5.0), torch.zeros_like(x), torch.zeros_like(x)], dim=1),
    0.005,
    0.0,
    1000.0,
)
expected = (5.0 * 2.0 * x - 0.005 * 2.0) / 1000.0
check(
    "a passive scalar is carried at the velocity and diffused at D",
    float((carried - expected).abs().max().detach()) < 1e-9,
    "phi = x^2, u = 5 m/s, D = 0.005",
)

normals = torch.zeros(32, 3)
normals[:, 1] = 1.0
through = torch.cat(
    [0 * x, 0 * x, 0 * x, 0 * x, 500.0 * y, 21.0 + 0.0 * (x**2), 0.007 + 0.0 * (x**2)], dim=1
)
along = torch.cat(
    [0 * x, 0 * x, 0 * x, 0 * x, 1000.0 + 500.0 * x, 21.0 + 2.0 * x, 0.007 + 0.001 * x], dim=1
)
wall_through = wall_scalar_flux_residuals(through, coords, normals)
wall_along = wall_scalar_flux_residuals(along, coords, normals)
check(
    "a scalar gradient across a wall is penalised",
    abs(float(wall_through["wall_flux_co2"].detach()) - 0.25) < 1e-6,
    f"dc/dy 500 ppm/m with c_ref 1000 -> {float(wall_through['wall_flux_co2'].detach()):.4f}",
)
check(
    "a scalar gradient along a wall is free",
    all(float(value.detach()) == 0.0 for value in wall_along.values()),
)
wall_single = wall_scalar_flux(500.0 * y, coords, normals, 1000.0)
check(
    "the single-channel wall flux is the seven-channel term",
    abs(float(wall_single.detach()) - float(wall_through["wall_flux_co2"].detach())) < 1e-9,
    f"{float(wall_single.detach()):.4f}",
)

shut = window_boundary_residuals(
    torch.cat(
        [torch.zeros(32, 4), 1000.0 + 500.0 * y, 25.0 + 2.0 * y, 0.010 + 0.001 * y], dim=1
    ),
    coords,
    torch.zeros(32, 1),
    torch.zeros(32, 1),
    inlet_co2=None,
    inlet_temperature=None,
    inlet_humidity=None,
)
check("a shut window imposes no inlet value", float(shut["inlet_co2"].detach()) == 0.0)
check(
    "a shut window admits no scalar across it",
    float(shut["sealed_co2"].detach()) > 0.0
    and float(shut["sealed_temperature"].detach()) > 0.0
    and float(shut["sealed_humidity"].detach()) > 0.0,
)

params = list(inspect.signature(compute_mass_balance_residuals).parameters)
check(
    "the transport residual has one form, not a switch",
    "scalar_form" not in params,
    "scalar_form is still a parameter" if "scalar_form" in params else "",
)

with_exchange = compute_mass_balance_residuals(
    coords=coords,
    t=t,
    out=layered,
    nu=0.01,
    rho=1.2,
    D=0.005,
    humidity_diffusivity=0.005,
    ventilation=torch.full((32, 1), 0.05),
    outdoor_ratio=torch.full((32, 1), 0.004),
    moisture_generation_kg_s=0.0,
    condensation_kg_s=0.0,
    room_volume_m3=444.8,
    humidity_ref=0.002,
    beta=0.0334,
    t_ambient=21.0,
    alpha=0.005,
    t_ref=5.0,
    c_ref=1000.0,
    scalar_exchange=False,
)["humidity"]
without_exchange = compute_mass_balance_residuals(
    coords=coords,
    t=t,
    out=layered,
    nu=0.01,
    rho=1.2,
    D=0.005,
    humidity_diffusivity=0.005,
    ventilation=torch.zeros((32, 1)),
    outdoor_ratio=torch.zeros((32, 1)),
    moisture_generation_kg_s=0.0,
    condensation_kg_s=0.0,
    room_volume_m3=444.8,
    humidity_ref=0.002,
    beta=0.0334,
    t_ambient=21.0,
    alpha=0.005,
    t_ref=5.0,
    c_ref=1000.0,
    scalar_exchange=False,
)["humidity"]
check(
    "the humidity balance honours scalar_exchange",
    torch.allclose(with_exchange, without_exchange),
    "the exchange term is applied while the flag is off"
    if not torch.allclose(with_exchange, without_exchange)
    else "",
)

scales, offsets = output_scaling(
    build_output_layout(), (425.0, 1983.0), (17.0, 25.4), (0.00333, 0.01125)
)
check(
    "the output table is the half-range and the mid of the measured ranges",
    abs(scales[4] - 779.0) < 1e-6
    and abs(offsets[4] - 1204.0) < 1e-6
    and abs(scales[6] - 0.00396) < 1e-6
    and abs(offsets[6] - 0.00729) < 1e-6,
    f"co2 {scales[4]:g}/{offsets[4]:g}, W {scales[6]:g}/{offsets[6]:g}",
)
flow_only = output_scaling(
    ["u", "v", "w", "p", "temperature_c"], probe_temperature_c=(17.0, 25.4)
)
expected_flow = [1.0, 1.0, 1.0, 10.0, 4.2, 0.0, 0.0, 0.0, 0.0, 21.2]
check(
    "a family that emits no concentration needs no concentration range",
    len(flow_only[0]) == 5
    and all(
        abs(got - want) < 1e-9
        for got, want in zip(flow_only[0] + flow_only[1], expected_flow)
    ),
    f"{flow_only[0]}",
)

spec = importlib.util.spec_from_file_location(
    "inference_openings",
    os.path.join(REPO_ROOT, "inference", "10_inference_openings_occupancy.py"),
)
assert spec is not None and spec.loader is not None
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)
transform = exporter._OutputTransform(
    torch.nn.Identity(),
    np.array([1.0, 1.0, 1.0, 10.0, 779.0, 4.2, 0.00396], dtype=np.float32),
    np.array([0.0, 0.0, 0.0, 0.0, 1204.0, 21.2, 0.00729], dtype=np.float32),
)
applied = transform(torch.zeros(1, 7))
check(
    "the exporter turns a raw head output into the physical channel",
    abs(float(applied[0, 4].detach()) - 1204.0) < 1e-3
    and abs(float(applied[0, 1].detach())) < 1e-9,
    f"co2 {float(applied[0, 4].detach()):.1f} ppm from a raw 0.0",
)

print(f"\n{failures} failure(s)")
raise SystemExit(1 if failures else 0)
