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
from torch import nn

from training.old_protocols.rff import build_network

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


def build_stage(config: Mapping[str, object]) -> nn.Module:
    """One stage's network, from the ``model_config`` block the checkpoint carries.

    ``training.old_protocols.rff.build_network`` decides the shape: the plain MLP unless the block names a Fourier
    backbone, so each stage carries whatever it was trained as and one bundle can mix them.
    """
    return build_network(dict(config))


class DecoupledBundle(nn.Module):
    """``flow``: five channels. ``co2`` and ``humidity``: one channel each, on the frozen flow."""

    def __init__(self, configs: Mapping[str, Mapping[str, object]]) -> None:
        super().__init__()
        self.stages = nn.ModuleDict({name: build_stage(configs[name]) for name in STAGES})

    def forward_stage(self, name: str, features: torch.Tensor) -> torch.Tensor:
        """One stage's raw output; the caller applies that stage's own (scale, offset)."""
        if name not in self.stages:
            raise KeyError(f"unknown stage {name!r}; known stages: {STAGES}")
        return self.stages[name](features)
