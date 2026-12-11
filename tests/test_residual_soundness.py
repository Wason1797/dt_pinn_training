"""The residual identities the trainers rely on. Fails if a sign, a normalisation or a wiring is wrong."""

import math

import torch

from training.old_protocols.openings_physics import (
    G_PER_M3_PER_PPM,
    compute_mass_balance_residuals,
    ratio_to_relative_humidity,
    relative_humidity_to_ratio,
)


def _leaves(n, seed=0):
    gen = torch.Generator().manual_seed(seed)
    coords = torch.rand((n, 3), generator=gen, requires_grad=True) * 4.0 + 1.0
    t = torch.rand((n, 1), generator=gen, requires_grad=True) * 100.0
    return coords, t


def _flat(value, x, y, z, t):
    """A constant that still depends on every leaf, so a residual can differentiate it.

    ``torch.zeros(...)`` has no ``grad_fn``, so ``_grad`` and ``_laplacian`` on it raise
    "element 0 of tensors does not require grad"; a constant built from ``x**2 + y**2 + z**2 + t**2``
    has the same value and a graph to both leaves. Every constant channel needs this, including the
    velocities, which the residual differentiates with respect to ``t``.
    """
    return torch.full_like(x, float(value)) + 0.0 * (x**2 + y**2 + z**2 + t**2)


def test_continuity_and_momentum_match_a_manufactured_field():
    coords, t = _leaves(128)
    x, y, z = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]
    # A field whose divergence is not zero: 2x + 3y^2 + 4z^3.
    u = x**2 + 0.5 * t
    v = y**3 - 0.2 * t
    w = z**4 + 0.1 * t
    p = 2.0 * x + 3.0 * y - 4.0 * z
    c = 500.0 + 10.0 * x * y + 2.0 * t
    temperature = 20.0 + 0.5 * y * z - 0.01 * t
    humidity = 0.008 + 1e-4 * x * z + 1e-6 * t
    out = torch.cat([u, v, w, p, c, temperature, humidity], dim=1)

    nu, rho, beta, t_amb = 1.5e-5, 1.2, 0.033, 20.0
    residuals = compute_mass_balance_residuals(
        coords=coords,
        t=t,
        out=out,
        nu=nu,
        rho=rho,
        D=0.05,
        humidity_diffusivity=0.05,
        ventilation=torch.full((128, 1), 0.01),
        outdoor_ratio=torch.full((128, 1), 0.006),
        moisture_generation_kg_s=0.0,
        condensation_kg_s=0.0,
        room_volume_m3=400.0,
        humidity_ref=0.002,
        beta=beta,
        t_ambient=t_amb,
        alpha=2.0e-5,
        t_ref=5.0,
        c_ref=1000.0,
        co2_source_ppm_s=0.5,
        co2_exchange=420.0,
        scalar_exchange=True,
    )

    expected_continuity = 2.0 * x + 3.0 * y**2 + 4.0 * z**3
    assert residuals["continuity"].abs().mean().item() > 1.0  # not a vacuous zero
    assert torch.allclose(residuals["continuity"], expected_continuity, atol=1e-4)

    expected_mx = 0.5 + u * 2.0 * x + (2.0 / rho) - nu * 2.0
    assert torch.allclose(residuals["momentum_x"], expected_mx, atol=1e-4)

    expected_mz = (
        0.1
        + w * 4.0 * z**3
        + (-4.0 / rho)
        - nu * 12.0 * z**2
        - beta * (temperature - t_amb)
    )
    assert torch.allclose(residuals["momentum_z"], expected_mz, atol=1e-4)


def test_transport_is_advective_and_the_exchange_is_the_whole_decay():
    """A straight line cannot balance a first-order decay for more than one instant."""
    coords, t = _leaves(64, seed=1)
    x, y, z = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]
    # The exact solution: c_t = -10 e^{-0.01 t} and (Q/V)(c_in - c) = -10 e^{-0.01 t} for every t.
    c = 500.0 + 1000.0 * torch.exp(-0.01 * t) + 0.0 * (x**2 + y**2 + z**2)
    out = torch.cat(
        [
            _flat(0.0, x, y, z, t),
            _flat(0.0, x, y, z, t),
            _flat(0.0, x, y, z, t),
            _flat(0.0, x, y, z, t),
            c,
            _flat(20.0, x, y, z, t),
            _flat(0.008, x, y, z, t),
        ],
        dim=1,
    )
    kwargs = {
        "coords": coords,
        "t": t,
        "out": out,
        "nu": 1.5e-5,
        "rho": 1.2,
        "D": 0.05,
        "humidity_diffusivity": 0.05,
        "ventilation": torch.full((64, 1), 0.01),
        "outdoor_ratio": torch.full((64, 1), 0.008),
        "moisture_generation_kg_s": 0.0,
        "condensation_kg_s": 0.0,
        "room_volume_m3": 400.0,
        "humidity_ref": 0.002,
        "beta": 0.033,
        "t_ambient": 20.0,
        "alpha": 2e-5,
        "t_ref": 5.0,
        "c_ref": 1000.0,
        "co2_source_ppm_s": 0.0,
        "co2_exchange": 500.0,
    }
    on = compute_mass_balance_residuals(**kwargs, scalar_exchange=True)["transport"]
    assert on.abs().max().item() < 1e-6, "the exchange must carry the decay sign"

    off = compute_mass_balance_residuals(**kwargs, scalar_exchange=False)["transport"]
    assert torch.allclose(off.abs(), 10.0 * torch.exp(-0.01 * t) / 1000.0, atol=1e-9)


def test_energy_and_humidity_carry_their_own_signs_and_sources():
    """Review 2.1: the three scalars answer one question, but their terms differ; check each."""
    coords, t = _leaves(32, seed=2)
    x, y, z = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]
    temperature = _flat(21.0, x, y, z, t)  # T_t = 0
    humidity = _flat(0.0075, x, y, z, t)  # W_t = 0
    out = torch.cat(
        [
            _flat(0.0, x, y, z, t),
            _flat(0.0, x, y, z, t),
            _flat(0.0, x, y, z, t),
            _flat(0.0, x, y, z, t),
            _flat(500.0, x, y, z, t),
            temperature,
            humidity,
        ],
        dim=1,
    )
    vent = torch.full((32, 1), 0.02)
    base = {
        "coords": coords,
        "t": t,
        "out": out,
        "nu": 1.5e-5,
        "rho": 1.2,
        "D": 0.05,
        "humidity_diffusivity": 0.05,
        "ventilation": vent,
        "outdoor_ratio": torch.full((32, 1), 0.006),
        "condensation_kg_s": 0.0,
        "room_volume_m3": 400.0,
        "humidity_ref": 0.002,
        "beta": 0.033,
        "t_ambient": 20.0,
        "alpha": 2e-5,
        "t_ref": 5.0,
        "c_ref": 1000.0,
    }
    # Energy: T_in = 25 C and no source -> residual = -(Q/V)(T_in - T)/T_ref = -(0.02*4)/5 = -0.016
    energy = compute_mass_balance_residuals(
        **base,
        moisture_generation_kg_s=0.0,
        temperature_source_k_s=0.0,
        energy_exchange=torch.full((32, 1), 25.0),
        scalar_exchange=True,
    )["energy"]
    assert torch.allclose(energy, torch.full_like(energy, -0.016), atol=1e-6)

    # Humidity: 2.44e-5 kg/s into 1.2 kg/m3 * 400 m3, plus (Q/V)(W_out - W) both positive here.
    humidity_res = compute_mass_balance_residuals(
        **base, moisture_generation_kg_s=2.44e-5, scalar_exchange=True
    )["humidity"]
    expected = (-(2.44e-5 / (1.2 * 400.0)) - 0.02 * (0.006 - 0.0075)) / 0.002
    assert torch.allclose(
        humidity_res, torch.full_like(humidity_res, expected), atol=1e-6
    )


def test_constants_and_psychrometrics():
    assert math.isclose(G_PER_M3_PER_PPM, (44.01 / 0.02405) * 1e-6, rel_tol=1e-6)
    for rh in (20.0, 50.0, 85.0):
        for temp in (17.0, 25.0):
            ratio = relative_humidity_to_ratio(rh, temp)
            assert math.isclose(
                ratio_to_relative_humidity(ratio, temp), rh, rel_tol=1e-5
            )
