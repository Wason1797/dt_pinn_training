"""Pure metric functions of scripts/probe_v9_dynamics.py on synthetic fields."""

from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "probe_v9_dynamics.py"


@lru_cache(maxsize=1)
def _probe() -> ModuleType:
    spec = importlib.util.spec_from_file_location("probe_v9_dynamics", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["probe_v9_dynamics"] = module
    spec.loader.exec_module(module)
    return module


def test_shape_distance_is_zero_for_a_rescaled_field_and_exact_for_a_deformed_one():
    probe = _probe()
    rng = np.random.default_rng(0)
    reference = rng.normal(size=(50, 3))
    assert probe.shape_distance(0.4 * reference, reference) == pytest.approx(
        0.0, abs=1e-12
    )
    deformed = reference + 0.25 * rng.normal(size=(50, 3))
    unit_reference = reference / np.linalg.norm(reference)
    unit_deformed = deformed / np.linalg.norm(deformed)
    expected = np.linalg.norm(unit_deformed - unit_reference)
    assert probe.shape_distance(deformed, reference) == pytest.approx(
        expected, rel=1e-12
    )


def test_relative_distance_is_one_minus_the_amplitude_of_a_rank_one_field():
    probe = _probe()
    rng = np.random.default_rng(1)
    reference = rng.normal(size=(40, 3))
    for amplitude in (0.0, 0.4, 0.762, 1.0):
        assert probe.relative_distance(
            amplitude * reference, reference
        ) == pytest.approx(abs(1.0 - amplitude), abs=1e-12)


def test_curl_rms_of_a_shear_field_is_the_shear_rate():
    probe = _probe()
    jacobian = np.zeros((4, 3, 3))
    jacobian[:, 0, 1] = 2.0  # du/dy = 2 -> curl_z = -2
    assert probe.curl_rms(jacobian) == pytest.approx(2.0, rel=1e-12)
    assert probe.curl_rms(np.zeros((4, 3, 3))) == 0.0


def test_jet_decay_length_recovers_an_exponential():
    probe = _probe()
    offsets = np.asarray(probe.JET_DISTANCES_FROM_PLANE_M)
    speeds = 2.0 * np.exp(-offsets / 1.3)
    assert probe.jet_decay_length(
        offsets, speeds, probe.JET_FIT_DEPTH_M
    ) == pytest.approx(1.3, rel=1e-9)
