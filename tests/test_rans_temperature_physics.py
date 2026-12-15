"""Float64 checks for the thermal RANS trainer: scales, energy residual, buoyancy, boundaries."""

import math

import numpy as np
import torch

from training.train_rans_temperature import (
    GEOMETRY_DIR,
    Field,
    FourierMLP,
    Scales,
    _effective_diffusivity,
    eddy_viscosity,
    evaluate,
    load_geometry,
    load_v3_into_v4_thermal,
    physical_temperature,
    rans_parameter_count,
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


def test_network_accepts_twelve_inputs_and_emits_five_outputs():
    torch.manual_seed(0)
    net = FourierMLP()
    assert net.in_features == 12
    assert net.out_features == 5
    assert net.frequencies.shape == (3, net.n_f)
    assert net.encoded_width == 2 * net.n_f + 9
    features = torch.rand(7, 12)
    out = net(features)
    assert out.shape == (7, 5)
    assert torch.allclose(net.encode(features)[:, -9:], features[:, 3:])
    assert rans_parameter_count(net) == 399_813


def test_temperature_head_is_bounded_and_maps_to_8_5_41_5_celsius():
    torch.manual_seed(1)
    net = FourierMLP(n_f=8, width=16, layers=2)
    out = net(torch.rand(512, 12))
    theta = out[:, 4]
    assert float(theta.min()) >= -0.05 - 1e-6
    assert float(theta.max()) <= 1.05 + 1e-6
    scales = Scales(
        centre=np.zeros(3),
        l_ref=1.0,
        u_ref=1.0,
        re_0=1.0,
        u_max=1.0,
        window_edges=(0.0, 15.0, 75.0, 300.0),
        d_tau=(24.26, 97.03, 363.87),
    )
    celsius = physical_temperature(theta, scales)
    assert float(celsius.min()) >= 8.5 - 1e-5
    assert float(celsius.max()) <= 41.5 + 1e-5


def test_v3_adapter_copies_airflow_weights_and_zeroes_the_theta_columns():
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
    load_v3_into_v4_thermal(new, old_state)
    state = new.state_dict()
    old_width = 2 * old.n_f + 7
    assert torch.allclose(state["first.weight"][:, :old_width], old_state["first.weight"])
    assert torch.equal(
        state["first.weight"][:, old_width:],
        torch.zeros_like(state["first.weight"][:, old_width:]),
    )
    for key, tensor in old_state.items():
        if key == "first.weight":
            continue
        if key in state and state[key].shape == tensor.shape:
            assert torch.allclose(state[key], tensor), key
    for key, value in before_temperature.items():
        assert torch.equal(state[key], value), f"{key} must stay at its fresh init"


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
    expected = (1.0 / scales.re_0) / scales.pr_laminar + turbulence / scales.pr_turbulent
    assert torch.allclose(alpha, expected, rtol=1e-12, atol=1e-15)
    floored = _effective_diffusivity(field, scales, nu_floor=1e-3)
    expected_floored = 1e-3 / scales.pr_laminar + turbulence / scales.pr_turbulent
    assert torch.allclose(floored, expected_floored, rtol=1e-12, atol=1e-15)
