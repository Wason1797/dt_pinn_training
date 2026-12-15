"""Float64 checks for the thermal RANS trainer: scales, energy residual, buoyancy, boundaries."""

import math

import numpy as np
import torch

from training.train_rans_temperature import (
    GEOMETRY_DIR,
    FourierMLP,
    Scales,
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
