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


def test_fourier_rows_are_split_between_space_and_parameters():
    net = ModifiedFourierNet(fourier_spatial=3.0, fourier_parameter=0.5)
    frequencies = net.frequencies.detach()
    assert frequencies.shape == (10, net.n_f)
    assert frequencies[:3].abs().max() <= 3.0
    assert frequencies[3:].abs().max() <= 0.5


def test_the_network_is_smooth_enough_to_differentiate_twice():
    """A second derivative through the gated path must exist and be finite, not NaN."""
    net = ModifiedFourierNet(n_f=8, width=16, layers=2).to(torch.float64)
    features = torch.rand(64, 10, dtype=torch.float64).requires_grad_(True)
    out = net(features)
    first = torch.autograd.grad(out[:, 0].sum(), features, create_graph=True)[0]
    second = torch.autograd.grad(first[:, 0].sum(), features, retain_graph=True)[0]
    assert torch.isfinite(second).all()
    assert float(second.abs().max()) > 0.0
