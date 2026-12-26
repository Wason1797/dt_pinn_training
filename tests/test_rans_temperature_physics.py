"""Float64 checks for the thermal RANS trainer: scales, energy residual, buoyancy, boundaries."""

import math

import numpy as np
import torch

from training.train_rans_temperature import (
    DOOR_GRAD_SCALE,
    GEOMETRY_DIR,
    TEMPERATURE_HEAD_BIAS_INIT,
    Field,
    FourierMLP,
    Scales,
    _effective_diffusivity,
    _effective_viscosity,
    door_residual,
    eddy_viscosity,
    energy_residual,
    evaluate,
    jacobian,
    laplacian_from_jacobian,
    load_geometry,
    momentum_residual,
    rans_parameter_count,
    reference_scales,
    thermal_mixing_fraction,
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


def test_network_accepts_eleven_inputs_and_emits_five_outputs():
    torch.manual_seed(0)
    net = FourierMLP()
    assert net.in_features == 11
    assert net.out_features == 5
    assert net.frequencies.shape == (3, net.n_f)
    assert net.encoded_width == 2 * net.n_f + 6
    features = torch.rand(7, 11)
    out = net(features)
    assert out.shape == (7, 5)
    encoded = net.encode(features)
    assert torch.allclose(encoded[:, -6:], features[:, 3:9])
    changed = features.clone()
    changed[:, 9:] = torch.rand(7, 2)
    assert torch.equal(net.encode(changed), encoded)
    assert rans_parameter_count(net) == 628_622


def test_v6_mixing_head_obeys_maximum_principle_isothermal_and_closed_room():
    torch.manual_seed(1)
    net = FourierMLP(n_f=8, width=16, layers=2)
    params = dict(net.named_parameters())
    bias = params["temperature.4.bias"].detach()
    assert torch.allclose(bias, torch.full_like(bias, TEMPERATURE_HEAD_BIAS_INIT))
    assert TEMPERATURE_HEAD_BIAS_INIT == -4.0
    assert torch.count_nonzero(params["temperature.4.weight"]) == 0
    with torch.no_grad():
        params["temperature.4.weight"].normal_(0.0, 1.0)
        params["temperature.4.bias"].normal_(0.0, 1.0)
    features = torch.rand(512, 11)
    features[:, 3:9] = 0.5
    theta = net(features)[:, 4]
    low = torch.minimum(features[:, 9], features[:, 10])
    high = torch.maximum(features[:, 9], features[:, 10])
    assert torch.all(theta >= low - 1e-6)
    assert torch.all(theta <= high + 1e-6)
    iso = features.clone()
    iso[:, 9] = iso[:, 10]
    assert torch.allclose(net(iso)[:, 4], iso[:, 10], atol=1e-6)
    closed = features.clone()
    closed[:, 3:9] = 0.0
    assert torch.allclose(net(closed)[:, 4], closed[:, 10], atol=1e-6)


def test_airflow_encode_ignores_the_theta_columns():
    net = FourierMLP(n_f=8, width=16, layers=2)
    features = torch.rand(4, 11)
    changed = features.clone()
    changed[:, 9:] = torch.rand(4, 2)
    assert net.encoded_width == 2 * net.n_f + 6
    assert torch.equal(net.encode(features), net.encode(changed))


def test_forward_fields_matches_forward_outputs():
    torch.manual_seed(0)
    net = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    features = torch.rand(16, 11, dtype=DTYPE)
    uvw, pressure, theta = net.forward_fields(features)
    combined = net(features)
    assert torch.equal(torch.cat([uvw, pressure, theta], dim=-1), combined)


def test_buoyancy_branch_is_zero_at_init_and_gated_by_temperature_contrast():
    torch.manual_seed(4)
    net = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    params = dict(net.named_parameters())
    assert torch.count_nonzero(params["buoyancy_vel.4.weight"]) == 0
    assert torch.count_nonzero(params["buoyancy_vel.4.bias"]) == 0
    features = torch.rand(64, 11, dtype=DTYPE)
    features[:, 3:9] = 0.3
    iso_cold = features.clone()
    iso_cold[:, 9] = 0.2
    iso_cold[:, 10] = 0.2
    iso_hot = features.clone()
    iso_hot[:, 9] = 0.8
    iso_hot[:, 10] = 0.8
    noniso = features.clone()
    noniso[:, 9] = 0.2
    noniso[:, 10] = 0.8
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


def test_evaluate_computes_thermal_derivatives_and_a_stub_mask_leaves_theta_alone():
    torch.manual_seed(5)
    model = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    scales = _scales_simple()
    features = torch.rand(6, 11, dtype=DTYPE)
    features[:, 3:9] = 0.0
    features[:, 9] = 0.2
    features[:, 10] = 0.7
    field = evaluate(
        model,
        _FlatMask(),
        features,
        scales,
        need_jacobian=True,
        need_laplacian=True,
    )
    assert field.theta.shape == (6, 1)
    assert field.theta_room.shape == (6, 1)
    assert torch.allclose(field.theta_room, features[:, 10:11])
    assert torch.allclose(field.uvw, torch.zeros_like(field.uvw))
    assert field.grad_theta is not None and field.grad_theta.shape == (6, 3)
    assert field.lap_theta is not None and field.lap_theta.shape == (6, 1)
    for tensor in (field.theta, field.grad_theta, field.lap_theta):
        assert torch.isfinite(tensor).all()
    linked = torch.cat([field.coords, features[:, 3:]], dim=-1)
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

    xs, ys, zs = sp.symbols("x y z", real=True)
    u = sp.sin(sp.pi * xs) * sp.cos(sp.pi * ys)
    v = -sp.cos(sp.pi * xs) * sp.sin(sp.pi * ys)
    w = sp.Rational(1, 5) * sp.sin(sp.pi * zs)
    theta_s = sp.Rational(2, 5) + sp.Rational(3, 10) * sp.cos(sp.pi * xs) * sp.sin(
        sp.pi * ys
    ) * sp.cos(sp.pi * zs)
    alpha_s = sp.Rational(2, 100) + sp.Rational(1, 100) * xs**2
    theta_room_s = sp.Rational(2, 5)
    divergence = sp.diff(u, xs) + sp.diff(v, ys) + sp.diff(w, zs)
    advection = (
        u * sp.diff(theta_s, xs) + v * sp.diff(theta_s, ys) + w * sp.diff(theta_s, zs)
    )
    diffusion = sum(sp.diff(alpha_s * sp.diff(theta_s, q), q) for q in (xs, ys, zs))
    exact = (
        advection
        + sp.Rational(1, 2) * (theta_s - theta_room_s) * divergence
        - diffusion
    )
    residual_fn = sp.lambdify((xs, ys, zs), exact, "numpy")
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
    x = torch.as_tensor(pts, dtype=DTYPE).requires_grad_(True)
    x0, x1, x2 = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    uvw = torch.cat(
        [
            torch.sin(math.pi * x0) * torch.cos(math.pi * x1),
            -torch.cos(math.pi * x0) * torch.sin(math.pi * x1),
            0.2 * torch.sin(math.pi * x2),
        ],
        dim=1,
    )
    theta = 0.4 + 0.3 * torch.cos(math.pi * x0) * torch.sin(math.pi * x1) * torch.cos(
        math.pi * x2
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
    residual = energy_residual(
        uvw,
        theta,
        torch.full_like(theta, 0.4),
        x,
        alpha,
        jac=jac,
        grad_theta=grad_theta,
        lap_theta=lap_theta,
    )
    expected = residual_fn(pts[:, 0], pts[:, 1], pts[:, 2]).reshape(-1, 1)
    assert np.max(np.abs(expected)) > 1e-3
    error = float((residual - torch.as_tensor(expected, dtype=DTYPE)).abs().max())
    assert error < 1e-10, error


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
    theta = torch.tensor([[0.1], [0.9], [0.5], [0.5]], dtype=DTYPE)
    drive = torch.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=DTYPE)
    theta_in = torch.tensor([[0.9], [0.9], [0.9], [0.9]], dtype=DTYPE)
    theta_room = torch.tensor([[0.1], [0.1], [0.1], [0.1]], dtype=DTYPE)
    frame = torch.ones_like(theta)
    residual = window_thermal_residual(theta, drive, theta_in, theta_room, frame)
    assert torch.allclose(residual[0], torch.zeros(1, dtype=DTYPE), atol=1e-6)
    assert torch.allclose(residual[1], torch.zeros(1, dtype=DTYPE), atol=1e-6)
    assert torch.allclose(residual[2], torch.full((1,), -0.4, dtype=DTYPE), atol=1e-6)
    assert torch.allclose(residual[3], torch.full((1,), 0.4, dtype=DTYPE), atol=1e-6)
    edge = window_thermal_residual(
        torch.tensor([[0.9]], dtype=DTYPE),
        torch.tensor([[1.0]], dtype=DTYPE),
        torch.tensor([[0.9]], dtype=DTYPE),
        torch.tensor([[0.1]], dtype=DTYPE),
        torch.tensor([[0.0]], dtype=DTYPE),
    )
    assert torch.allclose(edge, torch.full((1, 1), 0.8, dtype=DTYPE), atol=1e-6)


def test_v6_theta_head_starts_near_the_room_baseline_in_the_mixing_bounds():
    torch.manual_seed(3)
    net = FourierMLP(n_f=8, width=16, layers=2)
    features = torch.rand(64, 11)
    features[:, 3:9] = 0.5
    theta = net(features)[:, 4]
    mix0 = (
        1.0
        - (1.0 - float(torch.sigmoid(torch.tensor(TEMPERATURE_HEAD_BIAS_INIT)))) ** 6
    )
    expected = features[:, 10] + (features[:, 9] - features[:, 10]) * mix0
    assert torch.allclose(theta, expected, atol=1e-5)
    iso = features.clone()
    iso[:, 9] = iso[:, 10]
    assert torch.allclose(net(iso)[:, 4], iso[:, 10], atol=1e-6)


def test_temperature_head_reads_the_encoded_lift_and_the_parameter_columns():
    net = FourierMLP(n_f=8, width=16, layers=2)
    assert net.temperature[0].in_features == net.encoded_width + 2 + 6
    assert net.temperature[0].in_features == 30
    assert net.temperature[-1].out_features == 6
    assert net.buoyancy_vel[0].in_features == net.width + net.param_dims + 6 + 1


def test_temperature_head_trains_with_the_whole_trunk_dead():
    torch.manual_seed(4)
    net = FourierMLP(n_f=8, width=16, layers=2)
    for name, parameter in net.named_parameters():
        if not name.startswith("temperature."):
            parameter.requires_grad_(False)
    with torch.no_grad():
        for layer in (net.first, *net.hidden):
            layer.weight.zero_()
            layer.bias.zero_()
    features = torch.rand(256, 11)
    theta_in = features[:, 9:10]
    theta_room = features[:, 10:11]
    features[:, 3:9] = 0.5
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


def test_thermal_mixing_fraction_is_zero_on_a_shut_channel_and_bounded():
    torch.manual_seed(0)
    logits = torch.randn(64, 6)
    gate = torch.ones(64, 6)
    gate[:, 0] = 0.0  # window 1 shut
    q = torch.ones(64, 1)
    mix = thermal_mixing_fraction(logits, gate, q)
    assert mix.shape == (64, 1)
    assert torch.all(mix >= 0.0) and torch.all(mix <= 1.0)
    killed = logits.clone()
    killed[:, 0] = -1e9
    assert torch.allclose(mix, thermal_mixing_fraction(killed, gate, q), atol=1e-12)
    single = torch.zeros(8, 6)
    single[:, 3] = 0.5
    single_gate = torch.zeros(8, 6)
    single_gate[:, 3] = 1.0
    assert torch.allclose(
        thermal_mixing_fraction(single, single_gate, torch.ones(8, 1)),
        torch.sigmoid(torch.full((8, 1), 0.5)),
        atol=1e-12,
    )
    shut_row = thermal_mixing_fraction(logits, torch.zeros(64, 6), torch.zeros(64, 1))
    assert torch.equal(shut_row, torch.zeros(64, 1))


def test_v7_thermal_pressure_is_isothermal_invariant_and_responds_to_contrast():
    torch.manual_seed(6)
    net = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    params = dict(net.named_parameters())
    with torch.no_grad():
        params["buoyancy_vel.4.weight"].normal_(0.0, 1.0)
        params["buoyancy_vel.4.bias"].normal_(0.0, 1.0)
    features = torch.rand(64, 11, dtype=DTYPE)
    features[:, 3:9] = 0.3
    iso_cold = features.clone()
    iso_cold[:, 9] = 0.2
    iso_cold[:, 10] = 0.2
    iso_hot = features.clone()
    iso_hot[:, 9] = 0.8
    iso_hot[:, 10] = 0.8
    noniso = features.clone()
    noniso[:, 9] = 0.2
    noniso[:, 10] = 0.8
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
    features = torch.zeros(n, 11, dtype=DTYPE)
    features[:, :3] = 0.1 * torch.rand(n, 3, dtype=DTYPE)
    features[:, 3:9] = 0.08
    features[:, 9] = 0.0
    features[:, 10] = 0.5
    field = evaluate(
        net,
        _FlatMask(),
        features,
        scales,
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


def test_v7_thermal_pressure_is_quiescent_when_all_windows_are_shut():
    torch.manual_seed(6)
    net = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    params = dict(net.named_parameters())
    with torch.no_grad():
        params["buoyancy_vel.4.weight"].normal_(0.0, 1.0)
        params["buoyancy_vel.4.bias"].normal_(0.0, 1.0)
    features = torch.rand(32, 11, dtype=DTYPE)
    features[:, 3:9] = 0.0
    iso = features.clone()
    iso[:, 9] = 0.2
    iso[:, 10] = 0.2
    cold_in = features.clone()
    cold_in[:, 9] = 0.2
    cold_in[:, 10] = 0.8
    with torch.no_grad():
        p_iso = net(iso)[:, 3:4]
        p_cold = net(cold_in)[:, 3:4]
    assert torch.allclose(p_iso, p_cold, atol=1e-12)
