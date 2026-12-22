"""Float64 checks for the thermal RANS trainer: scales, energy residual, buoyancy, boundaries."""

import math

import numpy as np
import pytest
import torch

from training.train_rans_temperature import (
    DOOR_GRAD_SCALE,
    GEOMETRY_DIR,
    Field,
    FourierMLP,
    Scales,
    _effective_diffusivity,
    _effective_viscosity,
    door_residual,
    eddy_viscosity,
    energy_residual,
    evaluate,
    global_time_s,
    jacobian,
    laplacian_from_jacobian,
    load_airflow_into_thermal,
    load_geometry,
    momentum_residual,
    rans_parameter_count,
    reference_scales,
    window_thermal_residual,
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


def test_network_accepts_twelve_inputs_and_emits_five_outputs():
    torch.manual_seed(0)
    net = FourierMLP()
    assert net.in_features == 12
    assert net.out_features == 5
    assert net.frequencies.shape == (3, net.n_f)
    assert net.encoded_width == 2 * net.n_f + 7
    features = torch.rand(7, 12)
    out = net(features)
    assert out.shape == (7, 5)
    encoded = net.encode(features)
    assert torch.allclose(encoded[:, -7:], features[:, 3:10])
    changed = features.clone()
    changed[:, 10:] = torch.rand(7, 2)
    assert torch.equal(net.encode(changed), encoded)
    assert rans_parameter_count(net) == 486_217


def test_v6_mixing_head_obeys_maximum_principle_isothermal_and_closed_room():
    torch.manual_seed(1)
    net = FourierMLP(n_f=8, width=16, layers=2)
    params = dict(net.named_parameters())
    bias = params["temperature.4.bias"].detach()
    assert torch.allclose(bias, torch.full_like(bias, -3.0))
    assert torch.count_nonzero(params["temperature.4.weight"]) == 0
    with torch.no_grad():
        params["temperature.4.weight"].normal_(0.0, 1.0)
        params["temperature.4.bias"].normal_(0.0, 1.0)
    features = torch.rand(512, 12)
    features[:, 4:10] = 0.5
    theta = net(features)[:, 4]
    low = torch.minimum(features[:, 10], features[:, 11])
    high = torch.maximum(features[:, 10], features[:, 11])
    assert torch.all(theta >= low - 1e-6)
    assert torch.all(theta <= high + 1e-6)
    iso = features.clone()
    iso[:, 10] = iso[:, 11]
    assert torch.allclose(net(iso)[:, 4], iso[:, 11], atol=1e-6)
    closed = features.clone()
    closed[:, 4:10] = 0.0
    assert torch.allclose(net(closed)[:, 4], closed[:, 11], atol=1e-6)


def test_airflow_encode_ignores_the_theta_columns():
    net = FourierMLP(n_f=8, width=16, layers=2)
    features = torch.rand(4, 12)
    changed = features.clone()
    changed[:, 10:] = torch.rand(4, 2)
    assert net.encoded_width == 2 * net.n_f + 7
    assert torch.equal(net.encode(features), net.encode(changed))


def test_airflow_adapter_copies_v3_weights_and_leaves_thermal_branches_fresh():
    from training.rans_train import FourierMLP as OldFourierMLP

    torch.manual_seed(2)
    old = OldFourierMLP(n_f=8, width=16, layers=2)
    new = FourierMLP(n_f=8, width=16, layers=2)
    old_state = {key: value.clone() for key, value in old.state_dict().items()}
    before_temperature = {
        key: value.clone()
        for key, value in new.state_dict().items()
        if key.startswith("temperature")
    }
    load_airflow_into_thermal(new, old_state)
    state = new.state_dict()
    old_width = 2 * old.n_f + 7
    assert tuple(state["first.weight"].shape) == tuple(old_state["first.weight"].shape)
    assert torch.allclose(
        state["first.weight"][:, :old_width], old_state["first.weight"]
    )
    for key, tensor in old_state.items():
        if key == "first.weight":
            continue
        if key in state and state[key].shape == tensor.shape:
            assert torch.allclose(state[key], tensor), key
    for key, value in before_temperature.items():
        assert torch.equal(state[key], value), f"{key} must stay at its fresh init"


def test_forward_fields_matches_forward_outputs():
    torch.manual_seed(0)
    net = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    features = torch.rand(16, 12, dtype=DTYPE)
    uvw, pressure, theta = net.forward_fields(features)
    combined = net(features)
    assert torch.equal(torch.cat([uvw, pressure, theta], dim=-1), combined)


def test_buoyancy_branch_is_zero_at_init_and_gated_by_temperature_contrast():
    torch.manual_seed(4)
    net = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    params = dict(net.named_parameters())
    assert torch.count_nonzero(params["buoyancy_vel.4.weight"]) == 0
    assert torch.count_nonzero(params["buoyancy_vel.4.bias"]) == 0
    features = torch.rand(64, 12, dtype=DTYPE)
    features[:, 4:10] = 0.3
    iso_cold = features.clone()
    iso_cold[:, 10] = 0.2
    iso_cold[:, 11] = 0.2
    iso_hot = features.clone()
    iso_hot[:, 10] = 0.8
    iso_hot[:, 11] = 0.8
    noniso = features.clone()
    noniso[:, 10] = 0.2
    noniso[:, 11] = 0.8
    with torch.no_grad():
        assert torch.allclose(net(iso_cold)[:, :3], net(iso_hot)[:, :3], atol=1e-12)
        assert torch.allclose(net(iso_cold)[:, :3], net(noniso)[:, :3], atol=1e-12)
        params["buoyancy_vel.4.weight"].normal_(0.0, 1.0)
        params["buoyancy_vel.4.bias"].normal_(0.0, 1.0)
        assert torch.allclose(net(iso_cold)[:, :3], net(iso_hot)[:, :3], atol=1e-12)
        assert not torch.allclose(net(iso_cold)[:, :3], net(noniso)[:, :3], atol=1e-6)


def _scales_simple() -> Scales:
    return Scales(
        centre=np.zeros(3),
        l_ref=1.0,
        u_ref=1.0,
        re_0=2.0e6,
        u_max=1.0,
        window_edges=(0.0, 15.0, 75.0, 300.0),
        d_tau=(24.26, 97.03, 363.87),
        h_room=3.0,
        delta_wall=0.12,
        delta_frame=0.05,
        t_min=10.0,
        t_span=30.0,
        ri_0=0.0488,
        pr_laminar=0.71,
        pr_turbulent=0.85,
    )


class _FlatMask(torch.nn.Module):
    delta_wall = 0.12

    def wall_distance(self, coords: torch.Tensor) -> torch.Tensor:
        return torch.ones(coords.shape[0], 1, dtype=coords.dtype, device=coords.device)


def test_evaluate_computes_thermal_derivatives_and_theta_is_unmasked():
    torch.manual_seed(5)
    model = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    scales = _scales_simple()
    features = torch.rand(6, 12, dtype=DTYPE)
    features[:, 4:10] = 0.0
    features[:, 10] = 0.2
    features[:, 11] = 0.7
    field = evaluate(
        model,
        _FlatMask(),
        features,
        scales,
        transient=True,
        need_jacobian=True,
        need_laplacian=True,
    )
    assert field.theta.shape == (6, 1)
    assert field.theta_room.shape == (6, 1)
    assert torch.allclose(field.theta_room, features[:, 11:12])
    assert torch.allclose(field.uvw, torch.zeros_like(field.uvw))
    assert field.grad_theta is not None and field.grad_theta.shape == (6, 3)
    assert field.lap_theta is not None and field.lap_theta.shape == (6, 1)
    assert field.dtheta_dtau is not None and field.dtheta_dtau.shape == (6, 1)
    for tensor in (field.theta, field.grad_theta, field.lap_theta, field.dtheta_dtau):
        assert torch.isfinite(tensor).all()
    linked = torch.cat([field.coords, features[:, 3:4], features[:, 4:]], dim=-1)
    assert torch.allclose(field.theta, model(linked)[:, 4:5])


def test_effective_thermal_diffusivity_reuses_eddy_viscosity_and_floor():
    scales = _scales_simple()
    field = Field(
        coords=torch.zeros(4, 3, dtype=DTYPE),
        uvw=torch.ones(4, 3, dtype=DTYPE),
        pressure=torch.zeros(4, 1, dtype=DTYPE),
        theta=torch.zeros(4, 1, dtype=DTYPE),
        theta_room=torch.zeros(4, 1, dtype=DTYPE),
        jacobian=None,
        laplacian=None,
        mask=torch.ones(4, 1, dtype=DTYPE),
        wall_distance=torch.full((4, 1), 1.0, dtype=DTYPE),
        grad_theta=None,
        lap_theta=None,
    )
    alpha = _effective_diffusivity(field, scales, nu_floor=0.0)
    turbulence = eddy_viscosity(
        field.uvw, field.wall_distance, scales.h_room, scales.l_ref
    )
    expected = (
        1.0 / scales.re_0
    ) / scales.pr_laminar + turbulence / scales.pr_turbulent
    assert torch.allclose(alpha, expected, rtol=1e-12, atol=1e-15)
    floored = _effective_diffusivity(field, scales, nu_floor=1e-3)
    expected_floored = 1e-3 / scales.pr_laminar + turbulence / scales.pr_turbulent
    assert torch.allclose(floored, expected_floored, rtol=1e-12, atol=1e-15)


def test_buoyancy_only_changes_the_z_momentum_component():
    points = torch.rand(12, 3, dtype=DTYPE) * 2.0 - 1.0
    x = points.detach().clone().requires_grad_(True)
    uvw = torch.stack(
        [
            torch.sin(x[:, 1]) * torch.cos(x[:, 2]),
            torch.zeros(x.shape[0], dtype=DTYPE),
            torch.zeros(x.shape[0], dtype=DTYPE),
        ],
        dim=1,
    )
    pressure = 0.5 * x[:, 0:1]
    nu_eff = 0.3 * torch.ones_like(pressure)
    jac = jacobian(uvw, x)
    lap = laplacian_from_jacobian(jac, x)
    theta = torch.full((12, 1), 0.8, dtype=DTYPE) + 0.0 * x[:, 0:1]
    theta_room = torch.full((12, 1), 0.3, dtype=DTYPE)
    base = momentum_residual(uvw, pressure, x, nu_eff, jac=jac, lap=lap)
    warm = momentum_residual(
        uvw,
        pressure,
        x,
        nu_eff,
        jac=jac,
        lap=lap,
        theta=theta,
        theta_room=theta_room,
        ri_0=0.0488,
    )
    assert torch.allclose(warm[:, :2], base[:, :2], atol=1e-13)
    expected_dz = -0.0488 * (theta - theta_room).reshape(-1)
    assert torch.allclose(warm[:, 2] - base[:, 2], expected_dz, atol=1e-13)
    assert float(base.abs().max()) > 1e-3


def test_energy_residual_matches_sympy_manufactured_solution():
    import sympy as sp

    xs, ys, zs, ts = sp.symbols("x y z t", real=True)
    u = sp.sin(sp.pi * xs) * sp.cos(sp.pi * ys)
    v = -sp.cos(sp.pi * xs) * sp.sin(sp.pi * ys)
    w = sp.Rational(1, 5) * sp.sin(sp.pi * zs)
    theta_s = (
        sp.Rational(2, 5)
        + sp.Rational(3, 10)
        * sp.cos(sp.pi * xs)
        * sp.sin(sp.pi * ys)
        * sp.cos(sp.pi * zs)
        + sp.Rational(1, 10) * ts
    )
    alpha_s = sp.Rational(2, 100) + sp.Rational(1, 100) * xs**2
    theta_room_s = sp.Rational(2, 5)
    dt_tau = 25.0
    divergence = sp.diff(u, xs) + sp.diff(v, ys) + sp.diff(w, zs)
    advection = (
        u * sp.diff(theta_s, xs) + v * sp.diff(theta_s, ys) + w * sp.diff(theta_s, zs)
    )
    diffusion = sum(sp.diff(alpha_s * sp.diff(theta_s, q), q) for q in (xs, ys, zs))
    exact = (
        sp.diff(theta_s, ts) / dt_tau
        + advection
        + sp.Rational(1, 2) * (theta_s - theta_room_s) * divergence
        - diffusion
    )
    residual_fn = sp.lambdify((xs, ys, zs, ts), exact, "numpy")
    pts = np.array(
        [
            [-0.31, 0.12, -0.44],
            [0.05, -0.27, 0.33],
            [0.44, 0.41, 0.09],
            [-0.18, -0.49, 0.27],
            [0.28, 0.33, -0.36],
            [-0.42, 0.22, 0.41],
        ],
        dtype=np.float64,
    )
    tau_value = 0.37
    x = torch.as_tensor(pts, dtype=DTYPE).requires_grad_(True)
    tau = torch.full((len(pts), 1), tau_value, dtype=DTYPE, requires_grad=True)
    x0, x1, x2 = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    uvw = torch.cat(
        [
            torch.sin(math.pi * x0) * torch.cos(math.pi * x1),
            -torch.cos(math.pi * x0) * torch.sin(math.pi * x1),
            0.2 * torch.sin(math.pi * x2),
        ],
        dim=1,
    )
    theta = (
        0.4
        + 0.3
        * torch.cos(math.pi * x0)
        * torch.sin(math.pi * x1)
        * torch.cos(math.pi * x2)
        + 0.1 * tau
    )
    alpha = 0.02 + 0.01 * x0**2
    jac = jacobian(uvw, x)
    grad_theta = torch.autograd.grad(
        theta.sum(), x, create_graph=True, retain_graph=True
    )[0]
    lap_theta = sum(
        torch.autograd.grad(
            grad_theta[:, j].sum(), x, create_graph=True, retain_graph=True
        )[0][:, j : j + 1]
        for j in range(3)
    )
    dtheta_dtau = torch.autograd.grad(
        theta.sum(), tau, create_graph=True, retain_graph=True
    )[0]
    residual = energy_residual(
        uvw,
        theta,
        torch.full_like(theta, 0.4),
        x,
        alpha,
        dt_tau=dt_tau,
        dtheta_dtau=dtheta_dtau,
        jac=jac,
        grad_theta=grad_theta,
        lap_theta=lap_theta,
    )
    expected = residual_fn(pts[:, 0], pts[:, 1], pts[:, 2], tau_value).reshape(-1, 1)
    assert np.max(np.abs(expected)) > 1e-3
    error = float((residual - torch.as_tensor(expected, dtype=DTYPE)).abs().max())
    assert error < 1e-10, error


def test_energy_residual_transient_term_uses_dt_tau_and_validates_pair():
    n = 5
    coords = torch.zeros(n, 3, dtype=DTYPE)
    uvw = torch.zeros(n, 3, dtype=DTYPE)
    theta = torch.full((n, 1), 0.5, dtype=DTYPE)
    theta_room = torch.full((n, 1), 0.5, dtype=DTYPE)
    alpha = torch.zeros(n, 1, dtype=DTYPE)
    ones = torch.ones(n, 3, dtype=DTYPE)
    grad_theta = torch.stack(
        [0.2 * ones[:, 0], torch.zeros(n, dtype=DTYPE), torch.zeros(n, dtype=DTYPE)],
        dim=1,
    )
    jac = torch.zeros(n, 3, 3, dtype=DTYPE)
    lap_theta = torch.zeros(n, 1, dtype=DTYPE)
    dtheta_dtau = torch.ones(n, 1, dtype=DTYPE)
    steady = energy_residual(
        uvw,
        theta,
        theta_room,
        coords,
        alpha,
        jac=jac,
        grad_theta=grad_theta,
        lap_theta=lap_theta,
    )
    assert torch.allclose(steady, torch.zeros_like(steady), atol=1e-13)
    transient = energy_residual(
        uvw,
        theta,
        theta_room,
        coords,
        alpha,
        dt_tau=24.26,
        dtheta_dtau=dtheta_dtau,
        jac=jac,
        grad_theta=grad_theta,
        lap_theta=lap_theta,
    )
    assert torch.allclose(
        transient, torch.full_like(transient, 1.0 / 24.26), atol=1e-13
    )
    try:
        energy_residual(
            uvw,
            theta,
            theta_room,
            coords,
            alpha,
            dt_tau=24.26,
            jac=jac,
            grad_theta=grad_theta,
            lap_theta=lap_theta,
        )
    except ValueError as error:
        assert "dtheta_dtau" in str(error)
    else:
        raise AssertionError("dt_tau without dtheta_dtau must raise")


def test_door_residual_appends_scaled_normal_temperature_gradient():
    n = 4
    pressure = torch.randn(n, 1, dtype=DTYPE)
    jac = torch.randn(n, 3, 3, dtype=DTYPE)
    grad_theta = torch.randn(n, 3, dtype=DTYPE)
    outward = torch.randn(n, 3, dtype=DTYPE)
    outward = outward / outward.norm(dim=1, keepdim=True)
    field = Field(
        coords=torch.zeros(n, 3, dtype=DTYPE),
        uvw=torch.zeros(n, 3, dtype=DTYPE),
        pressure=pressure,
        theta=torch.zeros(n, 1, dtype=DTYPE),
        theta_room=torch.zeros(n, 1, dtype=DTYPE),
        jacobian=jac,
        laplacian=None,
        mask=torch.ones(n, 1, dtype=DTYPE),
        wall_distance=torch.ones(n, 1, dtype=DTYPE),
        grad_theta=grad_theta,
        lap_theta=None,
    )
    residual = door_residual(field, outward)
    assert residual.shape == (n, 5)
    du_dn = (jac * outward.unsqueeze(1)).sum(dim=-1)
    dtheta_dn = (grad_theta * outward).sum(dim=-1, keepdim=True)
    assert torch.allclose(residual[:, 0:1], pressure)
    assert torch.allclose(residual[:, 1:4], DOOR_GRAD_SCALE * du_dn)
    assert torch.allclose(residual[:, 4:5], DOOR_GRAD_SCALE * dtheta_dn)


def test_window_thermal_residual_is_theta_room_when_shut_and_theta_in_when_open():
    theta = torch.tensor([[0.1], [0.9], [0.9], [0.9]], dtype=DTYPE)
    drive = torch.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=DTYPE)
    theta_in = torch.tensor([[0.9], [0.9], [0.9], [0.9]], dtype=DTYPE)
    theta_room = torch.tensor([[0.1], [0.1], [0.1], [0.1]], dtype=DTYPE)
    ramp = torch.tensor([[1.0], [1.0], [0.0], [0.0]], dtype=DTYPE)
    frame = torch.ones_like(theta)
    residual = window_thermal_residual(theta, drive, theta_in, theta_room, ramp, frame)
    assert torch.allclose(residual[0], torch.zeros(1, dtype=DTYPE), atol=1e-6)
    assert torch.allclose(residual[1], torch.zeros(1, dtype=DTYPE), atol=1e-6)
    assert torch.allclose(residual[2], torch.full((1,), 0.8, dtype=DTYPE), atol=1e-6)
    assert torch.allclose(residual[3], torch.full((1,), 0.8, dtype=DTYPE), atol=1e-6)
    edge = window_thermal_residual(
        torch.tensor([[0.9]], dtype=DTYPE),
        torch.tensor([[1.0]], dtype=DTYPE),
        torch.tensor([[0.9]], dtype=DTYPE),
        torch.tensor([[0.1]], dtype=DTYPE),
        torch.tensor([[1.0]], dtype=DTYPE),
        torch.tensor([[0.0]], dtype=DTYPE),
    )
    assert torch.allclose(edge, torch.full((1, 1), 0.8, dtype=DTYPE), atol=1e-6)


def test_v6_theta_head_starts_near_the_room_baseline_in_the_mixing_bounds():
    torch.manual_seed(3)
    net = FourierMLP(n_f=8, width=16, layers=2)
    features = torch.rand(64, 12)
    features[:, 3] = 1.0
    features[:, 4:10] = 0.5
    theta = net(features)[:, 4]
    mix0 = float(torch.sigmoid(torch.tensor(-3.0)))
    expected = features[:, 11] + (features[:, 10] - features[:, 11]) * mix0
    assert torch.allclose(theta, expected, atol=1e-5)
    iso = features.clone()
    iso[:, 10] = iso[:, 11]
    assert torch.allclose(net(iso)[:, 4], iso[:, 11], atol=1e-6)


def test_temperature_branch_reads_hidden_zero_and_the_parameter_columns():
    net = FourierMLP(n_f=8, width=16, layers=2)
    assert net.temperature[0].in_features == net.width + net.param_dims + 6
    assert net.temperature[0].in_features == 31


def test_temperature_branch_trains_even_with_a_dead_terminal_hidden_layer():
    torch.manual_seed(4)
    net = FourierMLP(n_f=8, width=16, layers=2)
    for name, parameter in net.named_parameters():
        if not name.startswith("temperature."):
            parameter.requires_grad_(False)
    with torch.no_grad():
        # Mimic the measured warm-start collapse: the layer the v4 head read is input-independent.
        net.hidden[-1].weight.zero_()
    features = torch.rand(256, 12)
    features[:, 3] = 1.0
    theta_in = features[:, 10:11]
    theta_room = features[:, 11:12]
    target = theta_room + 0.4 * (theta_in - theta_room)
    optimiser = torch.optim.Adam(net.temperature.parameters(), lr=5e-3)
    for _ in range(150):
        optimiser.zero_grad()
        theta = net(features)[:, 4:5]
        loss = ((theta - target) ** 2).mean()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        theta = net(features)[:, 4]
    rms = float(torch.sqrt(((theta - target[:, 0]) ** 2).mean()))
    assert rms < 0.05


def test_v7_thermal_pressure_is_isothermal_invariant_and_responds_to_contrast():
    torch.manual_seed(6)
    net = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    params = dict(net.named_parameters())
    with torch.no_grad():
        params["buoyancy_vel.4.weight"].normal_(0.0, 1.0)
        params["buoyancy_vel.4.bias"].normal_(0.0, 1.0)
    features = torch.rand(64, 12, dtype=DTYPE)
    features[:, 4:10] = 0.3
    iso_cold = features.clone()
    iso_cold[:, 10] = 0.2
    iso_cold[:, 11] = 0.2
    iso_hot = features.clone()
    iso_hot[:, 10] = 0.8
    iso_hot[:, 11] = 0.8
    noniso = features.clone()
    noniso[:, 10] = 0.2
    noniso[:, 11] = 0.8
    with torch.no_grad():
        p_cold = net(iso_cold)[:, 3:4]
        p_hot = net(iso_hot)[:, 3:4]
        p_non = net(noniso)[:, 3:4]
    assert torch.allclose(p_cold, p_hot, atol=1e-12)
    assert not torch.allclose(p_cold, p_non, atol=1e-6)


def test_v7_thermal_pressure_row_receives_a_gradient_from_the_momentum_residual():
    torch.manual_seed(7)
    net = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    net.train()
    scales = _scales_simple()
    n = 8
    features = torch.zeros(n, 12, dtype=DTYPE)
    features[:, :3] = 0.1 * torch.rand(n, 3, dtype=DTYPE)
    features[:, 3] = 1.0
    features[:, 4:10] = 0.08
    features[:, 10] = 0.0
    features[:, 11] = 0.5
    field = evaluate(
        net,
        _FlatMask(),
        features,
        scales,
        transient=False,
        need_jacobian=True,
        need_laplacian=True,
    )
    nu_eff = _effective_viscosity(field, scales, 0.0)
    residual = momentum_residual(
        field.uvw,
        field.pressure,
        field.coords,
        nu_eff,
        jac=field.jacobian,
        lap=field.laplacian,
        theta=field.theta,
        theta_room=field.theta_room,
        ri_0=scales.ri_0,
    )
    loss = residual.pow(2).mean()
    loss.backward()
    grad = net.buoyancy_vel[4].weight.grad
    assert grad is not None
    assert grad.shape[0] == 4
    assert torch.isfinite(grad[3]).all()
    assert float(grad[3].abs().max()) > 0.0


def test_v6_to_v7_warm_start_preserves_the_forward_outputs_exactly():
    from training.train_rans_temperature import load_v6_into_v7

    torch.manual_seed(8)
    base = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    with torch.no_grad():
        for name, parameter in base.named_parameters():
            if name.startswith("buoyancy_vel."):
                parameter.normal_(0.0, 1.0)
        # a v6 network is this one with a 3-row head: its thermal-pressure row is identically zero
        base.buoyancy_vel[-1].weight[3].zero_()
        base.buoyancy_vel[-1].bias[3].zero_()
    old_state = {key: value.clone() for key, value in base.state_dict().items()}
    old_state["buoyancy_vel.4.weight"] = old_state["buoyancy_vel.4.weight"][:3].clone()
    old_state["buoyancy_vel.4.bias"] = old_state["buoyancy_vel.4.bias"][:3].clone()

    torch.manual_seed(9)
    new = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    features = torch.rand(24, 12, dtype=DTYPE)
    features[:, 10] = 0.2
    features[:, 11] = 0.8
    load_v6_into_v7(new, old_state)
    state = new.state_dict()
    assert torch.count_nonzero(state["buoyancy_vel.4.weight"][3]) == 0
    assert float(state["buoyancy_vel.4.bias"][3]) == 0.0
    for key, tensor in old_state.items():
        if key.startswith("buoyancy_vel.4."):
            assert torch.allclose(state[key][:3], tensor), key
        else:
            assert torch.allclose(state[key], tensor), key
    with torch.no_grad():
        assert torch.allclose(base(features), new(features), atol=1e-10)


def test_v7_thermal_pressure_is_quiescent_when_all_windows_are_shut():
    torch.manual_seed(6)
    net = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    params = dict(net.named_parameters())
    with torch.no_grad():
        params["buoyancy_vel.4.weight"].normal_(0.0, 1.0)
        params["buoyancy_vel.4.bias"].normal_(0.0, 1.0)
    features = torch.rand(32, 12, dtype=DTYPE)
    features[:, 4:10] = 0.0
    iso = features.clone()
    iso[:, 10] = 0.2
    iso[:, 11] = 0.2
    cold_in = features.clone()
    cold_in[:, 10] = 0.2
    cold_in[:, 11] = 0.8
    with torch.no_grad():
        p_iso = net(iso)[:, 3:4]
        p_cold = net(cold_in)[:, 3:4]
    assert torch.allclose(p_iso, p_cold, atol=1e-12)


def test_v6_to_v7_warm_start_rejects_malformed_state_dicts():
    from training.train_rans_temperature import load_v6_into_v7

    def v6_state():
        net = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
        with torch.no_grad():
            for name, parameter in net.named_parameters():
                if name.startswith("buoyancy_vel."):
                    parameter.normal_(0.0, 1.0)
        state = {key: value.clone() for key, value in net.state_dict().items()}
        state["buoyancy_vel.4.weight"] = state["buoyancy_vel.4.weight"][:3].clone()
        state["buoyancy_vel.4.bias"] = state["buoyancy_vel.4.bias"][:3].clone()
        return state

    missing = v6_state()
    del missing["buoyancy_vel.2.weight"]
    with pytest.raises(ValueError, match="missing"):
        load_v6_into_v7(FourierMLP(n_f=8, width=16, layers=2).to(DTYPE), missing)

    extra = v6_state()
    extra["stray.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="unexpected"):
        load_v6_into_v7(FourierMLP(n_f=8, width=16, layers=2).to(DTYPE), extra)

    oversized = v6_state()
    oversized["buoyancy_vel.4.weight"] = torch.cat(
        [oversized["buoyancy_vel.4.weight"], torch.zeros(2, 128, dtype=DTYPE)], dim=0
    )
    with pytest.raises(ValueError, match="buoyancy_vel.4.weight"):
        load_v6_into_v7(FourierMLP(n_f=8, width=16, layers=2).to(DTYPE), oversized)

    narrow = v6_state()
    narrow["buoyancy_vel.4.bias"] = narrow["buoyancy_vel.4.bias"][:2].clone()
    with pytest.raises(ValueError, match="buoyancy_vel.4.bias"):
        load_v6_into_v7(FourierMLP(n_f=8, width=16, layers=2).to(DTYPE), narrow)


def test_evaluate_chains_du_dtau_to_the_global_time_derivative():
    torch.manual_seed(7)
    model = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    with torch.no_grad():
        # the temperature head is zero-initialised; give it a weight so mix depends on s too
        model.temperature[-1].weight.normal_(0.0, 1.0)
    scales = _scales_simple()
    s_value = 0.1  # t = 2.54 s: g_t = 0.988 and dg_t/ds > 0 (at s = 0.4 tanh saturates)
    base = torch.rand(5, 12, dtype=DTYPE)
    base[:, 3] = s_value
    base[:, 4:10] = 0.5
    base[:, 10] = 0.2
    base[:, 11] = 0.7
    features = base.clone()
    field = evaluate(
        model,
        _FlatMask(),
        features,
        scales,
        transient=True,
        need_jacobian=True,
        need_laplacian=False,
    )
    s_leaf = base[:, 3:4].clone().requires_grad_(True)
    relinked = torch.cat([base[:, :3], s_leaf, base[:, 4:]], dim=-1)
    pred = model(relinked)
    # evaluate applies ell = tanh(d / 0.12) = 1 - 1.2e-7 on the flat mask to the velocity only
    uvw = pred[:, :3] * field.mask.detach()
    theta = pred[:, 4:5]
    du_ds = torch.stack(
        [
            torch.autograd.grad(uvw[:, i].sum(), s_leaf, retain_graph=True)[0][:, 0]
            for i in range(3)
        ],
        dim=1,
    )
    dtheta_ds = torch.autograd.grad(theta.sum(), s_leaf, retain_graph=True)[0][:, 0:1]
    chain = float(
        (
            math.log(1 + 300.0 / 5.0)
            * (5.0 * scales.u_ref / scales.l_ref)
            * math.exp(s_value * math.log(1 + 300.0 / 5.0))
        )
        ** -1
    )
    assert torch.allclose(field.du_dtau, du_ds * chain, atol=1e-9)
    assert torch.allclose(field.dtheta_dtau, dtheta_ds * chain, atol=1e-9)
    assert float(field.dtheta_dtau.abs().max()) > 0.0


def test_the_ramp_zeroes_the_window_target_at_t0_and_reaches_one_by_five_seconds():
    from training.train_rans_temperature import startup_ramp_from_s

    for t, expected, tol in (
        (0.0, 0.0, 1e-12),
        (1.0, 0.7616, 1e-3),
        (3.0, 0.9951, 1e-3),
        (5.0, 1.0, 1e-4),
        (300.0, 1.0, 1e-4),
    ):
        s = torch.tensor([[float(global_time_s(np.array(t)))]], dtype=torch.float64)
        assert abs(float(startup_ramp_from_s(s)) - expected) < tol, t
