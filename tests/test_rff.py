"""The Fourier backbone: the lift is frozen, seeded, and a drop-in for the plain MLP."""

import torch

from training.old_protocols.rff import (
    BACKBONES,
    AdaptiveGELU,
    RandomFourierEncoding,
    RFFMLP,
    backbone_meta,
    backbone_of,
    build_network,
)

BASE = {
    "in_features": 40,
    "out_features": 7,
    "num_layers": 2,
    "layer_size": 32,
    "activation": "tanh",
    "skip_connections": False,
    "weight_norm": False,
}


def test_the_projection_is_frozen_and_seeded():
    first = RandomFourierEncoding(40, num_features=16, scale=3.0, seed=7)
    second = RandomFourierEncoding(40, num_features=16, scale=3.0, seed=7)
    other = RandomFourierEncoding(40, num_features=16, scale=3.0, seed=8)
    basis = first.get_buffer("weight")
    assert not basis.requires_grad
    assert torch.equal(basis, second.get_buffer("weight"))
    assert not torch.equal(basis, other.get_buffer("weight"))
    assert "weight" in first.state_dict()


def test_the_encoding_doubles_the_width_and_stays_bounded():
    encoding = RandomFourierEncoding(40, num_features=16, scale=3.0, seed=0)
    out = encoding(torch.zeros(5, 40))
    assert out.shape == (5, 32)
    assert float(out.abs().max()) <= 1.0 + 1e-6


def test_adaptive_gelu_starts_as_gelu():
    layer = AdaptiveGELU(8)
    x = torch.linspace(-3.0, 3.0, 8).reshape(1, 8)
    assert torch.allclose(layer(x), torch.nn.functional.gelu(x), atol=1e-7)
    assert torch.equal(layer.slope, torch.ones(8))


def test_the_fourier_mlp_maps_the_same_columns_to_the_same_channels():
    model = build_network(
        {**BASE, "backbone": "rff", "rff_features": 24, "rff_scale": 2.0}
    )
    out = model(torch.randn(64, 40))
    assert out.shape == (64, 7)
    assert torch.isfinite(out).all()
    assert (model.in_features, model.out_features) == (40, 7)


def test_a_config_without_a_backbone_key_builds_the_plain_mlp():
    from physicsnemo.models.mlp.fully_connected import FullyConnected

    model = build_network(BASE)
    assert isinstance(model, FullyConnected)
    assert backbone_of(BASE) == "mlp"


def test_an_unknown_backbone_is_a_typo_not_a_fallback():
    try:
        build_network({**BASE, "backbone": "spectral"})
    except ValueError as error:
        assert "spectral" in str(error)
    else:
        raise AssertionError("an unknown backbone must raise")
    assert BACKBONES == ("mlp", "rff")


def test_the_metadata_only_records_the_lift_when_it_is_used():
    assert backbone_meta("mlp") == {"backbone": "mlp"}
    meta = backbone_meta("rff", rff_features=64, rff_scale=1.5, rff_seed=4)
    assert meta == {
        "backbone": "rff",
        "rff_features": 64,
        "rff_scale": 1.5,
        "rff_seed": 4,
    }
    assert isinstance(build_network({**BASE, **meta}), RFFMLP)


def test_a_gelu_stack_uses_the_adaptive_activation():
    model = build_network(
        {**BASE, "activation": "gelu", "backbone": "rff", "rff_features": 8}
    )
    assert any(isinstance(module, AdaptiveGELU) for module in model.modules())
    out = model(torch.randn(4, 40))
    assert out.shape == (4, 7)
