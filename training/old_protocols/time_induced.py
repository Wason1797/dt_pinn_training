"""A tanh MLP whose hidden features follow a learned function of time, over an unchanged interface.

The caller still hands in one tensor of `in_features` columns and gets `out_features` back. Column
`TIME_COLUMN` is the time: it is removed before the backbone and used only to build the modulation, so the
spatial network never receives it. That is the point of this module. If time can enter as an input, the
optimiser can carry all temporal behaviour through the plain path, leave the modulation at zero, and the
cheap frozen-field solution stays reachable.

The modulation follows the compact-code construction of TINN (arXiv:2601.20361, section 3.2): a small
embedding network turns time into a `code_dim` vector, and one affine lift per hidden layer turns that code
into a scale and a shift for that layer's units. Both lifts start at zero, so at step 0 this module is
bit-identical to the plain stack it wraps.

The lift is applied to feature gains rather than to the weight matrices on purpose: every point carries its
own time, so per-sample weights would be (n, out, in) floats - at 8 000 points and width 412 that is several
gigabytes per layer per forward. A gain on the features gives the same direct control of a layer's spatial
response that the paper argues an input-only shift cannot provide.
"""

from typing import Dict

import torch
from torch import nn

from training.old_protocols.rff import RandomFourierEncoding, backbone_of

#: Column of the caller's feature vector that carries time (x, y, z, t, ...).
TIME_COLUMN = 3


class TimeInducedMLP(nn.Module):
    """`u = f(x; theta(t))` with `h_k = h_k * (1 + s_k(t)) + b_k(t)` on every hidden layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_layers: int,
        layer_size: int,
        code_dim: int = 64,
        embedding_width: int = 32,
        activation: str = "tanh",
        rff_features: int | None = None,
        rff_scale: float = 3.0,
        rff_seed: int = 0,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be at least 1, got {num_layers}")
        if str(activation).lower() != "tanh":
            raise ValueError(
                f"TimeInducedMLP is defined for tanh, got {activation!r}: the step-0 equality with a "
                "plain MLP is only claimed and tested there"
            )
        if in_features <= TIME_COLUMN:
            raise ValueError(f"in_features must include the time column, got {in_features}")
        self.in_features = in_features
        self.out_features = out_features
        self.num_layers = num_layers
        self.layer_size = layer_size
        self.code_dim = code_dim
        self.embedding_width = embedding_width

        # The Fourier lift is optional and sits *inside* the backbone: the modulation still comes from
        # the time column, and the stack still receives one vector per point.
        self.encoder = (
            None
            if rff_features is None
            else RandomFourierEncoding(in_features - 1, int(rff_features), float(rff_scale), int(rff_seed))
        )
        encoder_width = in_features - 1 if self.encoder is None else self.encoder.out_features
        sizes = [encoder_width] + [layer_size] * num_layers + [out_features]
        self.linears = nn.ModuleList(
            [nn.Linear(sizes[index], sizes[index + 1]) for index in range(len(sizes) - 1)]
        )
        self.lift_scale = nn.ModuleList(
            [nn.Linear(code_dim, layer_size, bias=False) for _ in range(num_layers)]
        )
        self.lift_shift = nn.ModuleList(
            [nn.Linear(code_dim, layer_size, bias=False) for _ in range(num_layers)]
        )
        self.embedding = nn.Sequential(
            nn.Linear(1, embedding_width),
            nn.GELU(),
            nn.Linear(embedding_width, embedding_width),
            nn.GELU(),
            nn.Linear(embedding_width, code_dim),
        )
        for lift in list(self.lift_scale) + list(self.lift_shift):
            nn.init.zeros_(lift.weight)

    @staticmethod
    def spatial_columns(features: torch.Tensor) -> torch.Tensor:
        """The caller's tensor without the time column."""
        return torch.cat(
            [features[:, :TIME_COLUMN], features[:, TIME_COLUMN + 1 :]], dim=1
        )

    def code(self, features: torch.Tensor) -> torch.Tensor:
        """The compact time code, from the (already scaled) time column."""
        return torch.tanh(self.embedding(features[:, TIME_COLUMN : TIME_COLUMN + 1]))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        code_value = self.code(features)
        hidden = self.spatial_columns(features)
        if self.encoder is not None:
            hidden = self.encoder(hidden)
        for index, layer in enumerate(self.linears):
            hidden = layer(hidden)
            if index < len(self.linears) - 1:
                hidden = torch.tanh(hidden)
                hidden = hidden * (1.0 + self.lift_scale[index](code_value)) + self.lift_shift[index](
                    code_value
                )
        return hidden

    def plain_stack(self) -> nn.Module:
        """The wrapped MLP without modulation; the reference for the step-0 check."""
        stack = nn.Sequential()
        for index, layer in enumerate(self.linears):
            stack.add_module(f"linear_{index}", layer)
            if index < len(self.linears) - 1:
                stack.add_module(f"tanh_{index}", nn.Tanh())
        return stack


def time_induced_from_config(model_config: Dict) -> TimeInducedMLP:
    """Rebuild the module a checkpoint was trained with."""
    spec = model_config.get("time_induced")
    if not isinstance(spec, dict):
        raise ValueError("model_config carries no time_induced block; refusing to guess the module")
    if bool(model_config.get("skip_connections", False)) or bool(model_config.get("weight_norm", False)):
        raise ValueError("skip_connections and weight_norm are not defined for the time-induced module")
    backbone = backbone_of(model_config)
    return TimeInducedMLP(
        in_features=int(model_config["in_features"]),
        out_features=int(model_config["out_features"]),
        num_layers=int(model_config["num_layers"]),
        layer_size=int(model_config["layer_size"]),
        code_dim=int(spec.get("code_dim", 64)),
        embedding_width=int(spec.get("embedding_width", 32)),
        activation=str(model_config.get("activation", "tanh")),
        rff_features=int(model_config.get("rff_features", 128)) if backbone == "rff" else None,
        rff_scale=float(model_config.get("rff_scale", 3.0)),
        rff_seed=int(model_config.get("rff_seed", 0)),
    )
