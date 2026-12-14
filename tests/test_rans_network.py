"""The network: shapes, parameter budget, and the two design choices that are testable on their own."""

import torch
from torch.nn import functional as F

from training.rans_train import AdaptiveGELU, ModifiedFourierNet, rans_parameter_count


def test_adaptive_gelu_starts_as_gelu():
    module = AdaptiveGELU(4)
    x = torch.randn(4)
    assert torch.allclose(module(x), F.gelu(x), atol=1e-6)


def test_network_shapes_and_parameter_count():
    net = ModifiedFourierNet()
    out = net(torch.rand(7, 10))
    assert out.shape == (7, 4)
    n_parameters = sum(p.numel() for p in net.parameters())
    # measured 448 004 for 6x256 with the dual gates; the plan's 500k-900k was an estimate
    assert 400_000 < n_parameters < 500_000, n_parameters
    assert rans_parameter_count(net) == n_parameters


def test_the_parameter_columns_reach_the_network_unwrapped():
    """Feed mu through sin/cos and a trainable frequency above 0.25 wraps it: Q_win inverted at 4-5 m/s."""
    net = ModifiedFourierNet(n_f=8, width=16, layers=2)
    assert net.frequencies.shape == (3, net.n_f), "space only, not all ten columns"
    assert net.encoded_width == 2 * net.n_f + 7
    features = torch.rand(4, 10)
    encoded = net.encode(features)
    assert encoded.shape == (4, 2 * net.n_f + 7)
    assert torch.allclose(encoded[:, -7:], features[:, 3:]), (
        "tau and the six mu columns must arrive linearly"
    )
    assert net(features).shape == (4, 4)


def test_the_network_is_smooth_enough_to_differentiate_twice():
    """A second derivative through the gated path must exist and be finite, not NaN."""
    net = ModifiedFourierNet(n_f=8, width=16, layers=2).to(torch.float64)
    features = torch.rand(64, 10, dtype=torch.float64).requires_grad_(True)
    out = net(features)
    first = torch.autograd.grad(out[:, 0].sum(), features, create_graph=True)[0]
    second = torch.autograd.grad(first[:, 0].sum(), features, retain_graph=True)[0]
    assert torch.isfinite(second).all()
    assert float(second.abs().max()) > 0.0


def test_the_plain_fourier_mlp_has_one_matmul_per_layer_and_the_same_contract():
    """FourierMLP is ~4.8x cheaper per derivative pass: 1 matmul per layer instead of 4.

    ModifiedFourierNet had layers + 5 Linear modules (first, gate1, gate2, layers - 1 hidden,
    velocity, and a two-layer pressure head); FourierMLP has layers + 3. Measured 2026-12-14,
    6 400 points, 12 derivative passes on MPS: 1.032 s on the gated net against 0.206 s on a plain
    6x256 MLP.
    """
    from training.rans_train import FourierMLP

    net = FourierMLP(n_f=8, width=16, layers=2)
    assert net.frequencies.shape == (3, net.n_f)
    assert net.encoded_width == 2 * net.n_f + 7
    features = torch.rand(4, 10)
    encoded = net.encode(features)
    assert encoded.shape == (4, 2 * net.n_f + 7)
    assert torch.allclose(encoded[:, -7:], features[:, 3:]), (
        "tau and mu arrive linearly"
    )
    assert net(features).shape == (4, 4)
    assert not hasattr(net, "gate1") and not hasattr(net, "gates"), "no dual stream"

    linears = [m for m in net.modules() if isinstance(m, torch.nn.Linear)]
    assert len(linears) == net.layers + 3, linears
    activations = [m for m in net.modules() if isinstance(m, AdaptiveGELU)]
    assert len(activations) == net.layers, activations
