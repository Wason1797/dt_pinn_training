"""v11 steady network: 11 features, the v7 buoyancy/pressure ansatz, the v10 MS-RFF engine."""

from __future__ import annotations

import torch

from training.train_rans_temperature import (
    AIRFLOW_PARAM_DIMS,
    FEATURE_DIM,
    MODEL_ARCH,
    PARAM_DIM,
    FourierMLP,
    rans_parameter_count,
)

V12_TRAINABLE_PARAMETERS = 628_622
"""636 169 (v11) minus the 7 547 parameters the temperature head stops sharing with the trunk:
(v11 head 334x128+128 + 128x128+128 + 128+1 = 59 521) - (v12 head 270x128+128 + 128x128+128 +
128x6+6 = 51 974)."""


def test_the_v11_contract_is_eleven_features_and_no_time_column():
    assert MODEL_ARCH == "fourier_mlp_v12_steady_msrff"
    assert FEATURE_DIM == 11
    assert AIRFLOW_PARAM_DIMS == 6
    assert PARAM_DIM == 8
    assert FEATURE_DIM == 3 + AIRFLOW_PARAM_DIMS + 2


def test_the_default_v11_network_is_a_5x320_msrff_silu_trunk():
    net = FourierMLP()
    assert (net.layers, net.width, net.n_f) == (5, 320, 128)
    assert net.in_features == 11
    assert net.encoded_width == 2 * 128 + 6
    assert rans_parameter_count(net) == V12_TRAINABLE_PARAMETERS


def test_the_velocity_head_is_not_zero_initialised():
    """v9/v10 zeroed it because u_pot carried the base flow; v11 has no u_pot."""
    torch.manual_seed(0)
    net = FourierMLP()
    assert float(net.velocity.weight.detach().abs().sum()) > 0.0
    assert float(net.velocity.bias.detach().abs().sum()) > 0.0
    assert float(net.buoyancy_vel[-1].weight.detach().abs().sum()) == 0.0
    assert float(net.temperature[-1].weight.detach().abs().sum()) == 0.0


def test_a_shut_room_keeps_the_room_temperature_exactly():
    torch.manual_seed(0)
    net = FourierMLP(n_f=8, width=16, layers=2)
    features = torch.rand(5, 11)
    features[:, 3:9] = 0.0
    features[:, 9] = 0.1
    features[:, 10] = 0.6
    _, _, theta = net.forward_fields(features)
    assert torch.equal(theta, features[:, 10:11])


def test_an_isothermal_input_carries_no_buoyancy_branch():
    torch.manual_seed(0)
    net = FourierMLP(n_f=8, width=16, layers=2)
    with torch.no_grad():
        net.buoyancy_vel[-1].weight.normal_(0.0, 0.5)
        net.buoyancy_vel[-1].bias.normal_(0.0, 0.5)
    features = torch.rand(6, 11)
    features[:, 3:9] = 0.4
    features[:, 9] = 0.5
    features[:, 10] = 0.5
    uvw, pressure, _ = net.forward_fields(features)
    hidden = torch.nn.functional.silu(net.first(net.encode(features)))
    for linear in net.hidden:
        hidden = torch.nn.functional.silu(linear(hidden))
    assert torch.allclose(uvw, net.velocity(hidden))
    assert torch.allclose(pressure, net.pressure(hidden))
