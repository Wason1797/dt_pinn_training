"""Family 13's three networks as one ``nn.Module``, so a checkpoint stays one file.

The stage-1 network is frozen when stage 2 trains, but it is saved *with* the scalars: a bundle whose flow
weights lived in a second file would be two things to keep in step, and the twin loads one file per
``dt_models`` row. The state dict is prefixed by ``nn.ModuleDict`` (``stages.flow.…``, ``stages.co2.…``,
``stages.humidity.…``), so ``save_training_checkpoint`` and every existing loader work unchanged.

The twin ports this class (``digital_twin/model/decoupled.py``) instead of importing it: a checkpoint is
only servable if the module that rebuilds it is the one that trained it, and the two repos are siblings.
"""

from collections.abc import Mapping

import torch
from physicsnemo.models.mlp.fully_connected import FullyConnected
from torch import nn

#: The three stages, in the order the serving side reads them.
STAGES = ("flow", "co2", "humidity")

#: The served channel order, which no single network emits.
OUTPUT_LAYOUT = (
    "u",
    "v",
    "w",
    "p",
    "co2_ppm",
    "temperature_c",
    "humidity_ratio",
)


def _int(config: Mapping[str, object], key: str) -> int:
    value = config[key]
    if not isinstance(value, int):
        raise ValueError(f"stage config {key!r} must be an int, got {type(value).__name__}")
    return value


def _bool(config: Mapping[str, object], key: str) -> bool:
    value = config.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"stage config {key!r} must be a bool, got {type(value).__name__}")
    return value


def build_stage(config: Mapping[str, object]) -> FullyConnected:
    """One stage's network, from the ``model_config`` block the checkpoint carries."""
    return FullyConnected(
        in_features=_int(config, "in_features"),
        out_features=_int(config, "out_features"),
        num_layers=_int(config, "num_layers"),
        layer_size=_int(config, "layer_size"),
        activation_fn=str(config.get("activation", "tanh")),
        skip_connections=_bool(config, "skip_connections"),
        weight_norm=_bool(config, "weight_norm"),
    )


class DecoupledBundle(nn.Module):
    """``flow``: five channels. ``co2`` and ``humidity``: one channel each, on the frozen flow."""

    def __init__(self, configs: Mapping[str, Mapping[str, object]]) -> None:
        super().__init__()
        self.stages = nn.ModuleDict({name: build_stage(configs[name]) for name in STAGES})

    def forward_stage(self, name: str, features: torch.Tensor) -> torch.Tensor:
        """One stage's raw output; the caller applies that stage's own (scale, offset)."""
        if name not in self.stages:
            raise KeyError(f"unknown stage {name!r}; known stages: {STAGES}")
        network = self.stages[name]
        if not isinstance(network, FullyConnected):
            raise TypeError(f"stage {name!r} is not a FullyConnected")
        return network(features)
