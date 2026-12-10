"""Random Fourier features as a backbone, chosen by ``model_config["backbone"]``.

A tanh MLP struggles with the high-frequency part of a ventilated room: the inlet jet, the shear layer
under a window and the plume over a seated person all live at scales the first hidden layers smooth out,
and a spectral bias toward smooth fields is exactly the failure the audit keeps finding ("the field is
smooth where the data is smooth"). Random Fourier features change what the first layer can represent:
the inputs are lifted by a frozen random projection into ``cos(2*pi*W x)`` and ``sin(2*pi*W x)``, so the
network starts from a basis whose frequencies are set, not learned, and the trainable stack only has to
choose among them.

Three properties are deliberate:

* **The projection is frozen and seeded.** A learnable ``W`` would let the optimiser shrink the
  frequencies back toward zero and re-enter the smooth regime it was chosen to escape; a seed makes a
  rebuild from ``model_config`` reproduce the same basis, which is what serving a checkpoint needs.
* **It is a backbone, not a family.** The contract does not change: the same ``(n, in_features)`` tensor
  goes in and the same ``(n, out_features)`` comes out, so ``input_layout``, the scaling pair, the audit
  and the twin keep working unchanged.
* **``backbone: "mlp"`` is bit-identical to today.** Every existing checkpoint carries no ``backbone``
  key and keeps loading through :func:`build_network` into a plain ``FullyConnected``.

``AdaptiveGELU`` is the second half of the construction: a GELU whose slope is one learnable scalar per
unit, initialised to 1, so at step 0 it is exactly GELU. Fourier features fix the frequencies; the slope
lets each unit decide how hard it clips its own band.
"""

from typing import Any, Dict, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from physicsnemo.models.mlp.fully_connected import FullyConnected
from physicsnemo.nn import get_activation

#: What ``model_config["backbone"]`` may say. Anything else is a typo, not a fallback.
BACKBONES = ("mlp", "rff")


def backbone_of(model_config: Mapping[str, Any]) -> str:
    """The backbone a config names, defaulting to the plain MLP every existing checkpoint carries."""
    name = str(model_config.get("backbone") or "mlp").strip().lower()
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}; choose from {BACKBONES}")
    return name


class RandomFourierEncoding(nn.Module):
    """``gamma(x) = [cos(2*pi*W x), sin(2*pi*W x)]`` with a frozen, seeded ``W``.

    ``scale`` is the standard deviation of ``W`` in units of 1 / (feature range): the trainer hands in
    features scaled to roughly ``[-1, 1]``, so ``scale = 3`` puts the useful band around three cycles per
    unit of the scaled input. Frequencies far above the sampling rate are wasted capacity, which is why
    this is a knob and not a guess inside the module.
    """

    def __init__(
        self,
        in_features: int,
        num_features: int = 128,
        scale: float = 3.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if in_features < 1 or num_features < 1:
            raise ValueError(
                f"rff features need a positive width, got in_features={in_features}, "
                f"num_features={num_features}"
            )
        generator = torch.Generator().manual_seed(int(seed))
        weight = torch.randn(in_features, num_features, generator=generator) * float(
            scale
        )
        # A buffer, not a parameter: `requires_grad` is False and `state_dict` carries it, so a
        # checkpoint restores the exact basis it trained with.
        self.register_buffer("weight", weight)
        self.in_features = in_features
        self.num_features = num_features
        self.scale = float(scale)
        self.seed = int(seed)

    @property
    def out_features(self) -> int:
        return 2 * self.num_features

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # `get_buffer` rather than `self.weight`: the attribute is a buffer, and a type checker reads
        # `nn.Module.__getattr__` as `Tensor | Module`.
        projected = features @ self.get_buffer("weight")
        return torch.cat([torch.cos(projected), torch.sin(projected)], dim=-1)


class AdaptiveGELU(nn.Module):
    """GELU with one learnable slope per unit, initialised to 1 (plain GELU at step 0)."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.slope = nn.Parameter(torch.ones(width))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.slope * hidden)


def _activation(name: str, width: int) -> nn.Module:
    if str(name).lower() == "gelu":
        return AdaptiveGELU(width)
    return get_activation(str(name))


class RFFMLP(nn.Module):
    """A frozen Fourier lift followed by ``num_layers`` hidden layers and a linear head.

    Same interface as ``FullyConnected``: ``(n, in_features) -> (n, out_features)``. ``in_features`` and
    ``out_features`` are attributes because the loaders and the bundle dispatch on them rather than on the
    class, so one module can stand in for the other.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_layers: int,
        layer_size: int,
        rff_features: int = 128,
        rff_scale: float = 3.0,
        rff_seed: int = 0,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be at least 1, got {num_layers}")
        self.encoder = RandomFourierEncoding(
            in_features, rff_features, rff_scale, rff_seed
        )
        self.in_features = in_features
        self.out_features = out_features
        self.num_layers = num_layers
        self.layer_size = layer_size
        self.activation = str(activation)

        sizes = [self.encoder.out_features] + [layer_size] * num_layers + [out_features]
        self.linears = nn.ModuleList(
            [
                nn.Linear(sizes[index], sizes[index + 1])
                for index in range(len(sizes) - 1)
            ]
        )
        self.activations = nn.ModuleList(
            [
                _activation(activation, sizes[index])
                for index in range(1, len(sizes) - 1)
            ]
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(features)
        for index, linear in enumerate(self.linears):
            hidden = linear(hidden)
            if index < len(self.activations):
                hidden = self.activations[index](hidden)
        return hidden


def build_network(model_config: Mapping[str, Any]) -> nn.Module:
    """The network a ``model_config`` block describes: a plain MLP, or the Fourier lift.

    This is the single rebuild path the trainers, the exporters, the audit and the twin share, so a
    checkpoint cannot be served by a different architecture than the one that wrote it.
    """
    name = backbone_of(model_config)
    if name == "mlp":
        return FullyConnected(
            in_features=int(model_config["in_features"]),
            out_features=int(model_config["out_features"]),
            num_layers=int(model_config["num_layers"]),
            layer_size=int(model_config["layer_size"]),
            activation_fn=str(model_config.get("activation", "tanh")),
            skip_connections=bool(model_config.get("skip_connections", False)),
            weight_norm=bool(model_config.get("weight_norm", False)),
        )
    return RFFMLP(
        in_features=int(model_config["in_features"]),
        out_features=int(model_config["out_features"]),
        num_layers=int(model_config["num_layers"]),
        layer_size=int(model_config["layer_size"]),
        rff_features=int(model_config.get("rff_features", 128)),
        rff_scale=float(model_config.get("rff_scale", 3.0)),
        rff_seed=int(model_config.get("rff_seed", 0)),
        activation=str(model_config.get("activation", "tanh")),
    )


def backbone_meta(
    backbone: str,
    rff_features: int = 128,
    rff_scale: float = 3.0,
    rff_seed: int = 0,
) -> Dict[str, Any]:
    """The keys a checkpoint records so :func:`build_network` can reproduce the module."""
    meta: Dict[str, Any] = {"backbone": backbone_of({"backbone": backbone})}
    if meta["backbone"] == "rff":
        meta.update(
            rff_features=int(rff_features),
            rff_scale=float(rff_scale),
            rff_seed=int(rff_seed),
        )
    return meta
