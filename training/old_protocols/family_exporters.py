"""Which exporter serves which model family, and how to load one by path.

The family string a checkpoint declares (``model_family``) is the same string the twin's
``dt_models.model_type`` names, so this table and the twin's registry cannot disagree. A decoupled
checkpoint holds three networks with three input layouts and needs its own exporter: the 40-column one
would rebuild a single network out of the ``stages`` block and fail on the state dict.

The exporter files start with a digit, so they are loaded by path, never imported.
"""

import importlib.util
import os
from types import ModuleType

import torch

# The trainer modules in this package all anchor the repository this way: the package is imported from
# the repo root, so ``.parents[1]`` is the checkout, not the venv.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

#: family -> exporter file in ``inference/``
INFERENCE_BY_FAMILY = {
    "openings_occupancy": "10_inference_openings_occupancy.py",
    "openings_ventilation": "10_inference_openings_occupancy.py",
    "openings_ventilation_time_induced": "10_inference_openings_occupancy.py",
    "decoupled_openings": "13_inference_decoupled.py",
}
#: The exporter for a checkpoint that declares no family (everything written before the key existed).
DEFAULT_INFERENCE = "10_inference_openings_occupancy.py"


def family_of(checkpoint: str) -> str:
    """The ``model_family`` a checkpoint declares, or "" when it predates the key."""
    try:
        raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except (
        Exception
    ):  # a file this cannot read is the loader's error to report, not this one's
        return ""
    if not isinstance(raw, dict):
        return ""
    return str(raw.get("model_family") or "")


def load_inference_module(
    checkpoint: str | None = None,
    filename: str | None = None,
    default: str = DEFAULT_INFERENCE,
) -> ModuleType:
    """Load the family's exporter: by name, by the checkpoint's family, or the given default."""
    name = filename or INFERENCE_BY_FAMILY.get(
        family_of(checkpoint) if checkpoint else "", default
    )
    path = os.path.join(REPO_ROOT, "inference", name)
    spec = importlib.util.spec_from_file_location("inference_openings", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
