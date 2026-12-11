"""Check the ventilation physics and the sealed sampler of family 11.

Run from the repository root:  python training/verify_openings_ventilation.py
"""

import os
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.old_protocols.openings_physics import (  # noqa: E402
    compute_mass_balance_residuals,
    window_boundary_residuals,
)
from training.old_protocols.openings_sampling import SealedHistogram, SealedSampling  # noqa: E402

failures = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global failures
    verdict = "PASS" if condition else "FAIL"
    print(f"{verdict} {label}" + (f" ({detail})" if detail else ""))
    if not condition:
        failures += 1


coords_e = torch.randn(32, 3, requires_grad=True) * 0.1
t_e = torch.rand(32, 1, requires_grad=True)
# Every channel depends on both leaves, so every derivative the residual takes is part of the graph.
# The squares keep the second derivatives non-zero.
out_e = torch.cat(
    [0.5 * coords_e[:, index : index + 1] ** 2 + 0.1 * t_e**2 for index in range(3)]
    + [
        0.3 * coords_e[:, 0:1] ** 2 + 0.1 * t_e**2,
        0.4 * coords_e[:, 1:2] ** 2 + 0.2 * t_e**2,
        0.2 * coords_e[:, 2:3] ** 2 + 0.3 * t_e**2,
        0.1 * coords_e[:, 0:1] ** 2 + 0.1 * t_e**2,
    ],
    dim=1,
)


def energy_residual(**overrides: object) -> torch.Tensor:
    args: dict = dict(
        coords=coords_e,
        t=t_e,
        out=out_e,
        nu=0.01,
        rho=1.0,
        D=0.005,
        humidity_diffusivity=0.005,
        ventilation=torch.full((32, 1), 0.05),
        outdoor_ratio=torch.full((32, 1), 0.01),
        moisture_generation_kg_s=0.0,
        condensation_kg_s=0.0,
        room_volume_m3=400.0,
        humidity_ref=0.002,
        beta=0.0334,
        t_ambient=21.0,
        alpha=0.005,
        t_ref=5.0,
        c_ref=1000.0,
    )
    args.update(overrides)
    return compute_mass_balance_residuals(**args)["energy"]


still = {"ventilation": torch.zeros(32, 1)}
check(
    "no heat exchange while the room has no air change",
    torch.allclose(
        energy_residual(**still),
        energy_residual(**still, energy_exchange=torch.full((32, 1), 30.0)),
    ),
)
check(
    "the exchange changes the energy residual when air flows",
    not torch.allclose(
        energy_residual(), energy_residual(energy_exchange=torch.full((32, 1), 30.0))
    ),
)
check(
    "the energy residual stays finite",
    bool(
        torch.isfinite(
            energy_residual(energy_exchange=torch.full((32, 1), 30.0))
        ).all()
    ),
)

coords = torch.randn(16, 3, requires_grad=True)
out = torch.cat(
    [
        torch.zeros(16, 4),
        2.0 * coords[:, 0:1],
        torch.full((16, 1), 20.0),
        torch.zeros(16, 1),
    ],
    dim=1,
)
open_window = window_boundary_residuals(
    out,
    coords,
    torch.full((16, 1), 1.0),
    torch.full((16, 1), 1.0),
    torch.full((16, 1), 800.0),
    inlet_temperature=torch.full((16, 1), 30.0),
    t_ref=5.0,
)
shut_window = window_boundary_residuals(
    out,
    coords,
    torch.zeros((16, 1)),
    torch.zeros((16, 1)),
    torch.full((16, 1), 800.0),
    inlet_temperature=torch.full((16, 1), 30.0),
    t_ref=5.0,
)
check(
    "an open window at a different temperature is penalised",
    float(open_window["inlet_temperature"].detach()) > 0.0,
)
check(
    "a shut window imposes no temperature",
    float(shut_window["inlet_temperature"].detach()) == 0.0,
)

people = torch.randint(0, 60, (20000, 1)).to(torch.float32)
sampler = SealedSampling(probability=0.1, bucket_width=10)
sealed = sampler.draw(people)
check(
    "the sealed rate matches its probability",
    abs(float(sealed.mean()) - 0.1) < 0.01,
    f"{float(sealed.mean()):.3f}",
)

histogram = SealedHistogram(bucket_width=10)
histogram.record(people, sealed)
weights = histogram.weights(cap=10.0)
check("the inverse frequency favours the sealed case", bool((weights.argmax(dim=1) == 1).all()))

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "sealed_histogram.csv")
    histogram.write_csv(path, iteration=100, stage="base")
    restored = SealedHistogram.read_csv(path, stage="base")
    check("the histogram round-trips through the CSV", restored.counts == histogram.counts)

print(f"\n{failures} failure(s)")
raise SystemExit(1 if failures else 0)
