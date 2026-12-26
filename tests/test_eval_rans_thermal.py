"""Field-sweep evaluator checks (scripts/eval_rans_thermal.py, v11 steady)."""

import importlib.util
import json
from pathlib import Path

import numpy as np

from tests.scalars_support import smoke_room

REPO = Path(__file__).resolve().parents[1]


def _load_script(relative: str):
    path = REPO / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_result(**overrides):
    """The smallest result dict `build_checks` reads, with every gate at a passing value."""
    audit = {
        "A1_flux_ratio": 1.0,
        "A9_door_throughflow_ratio": 1.0,
        "A3_quiescent_max_speed": 0.0,
        "A4_divergence_ratio": 0.40,
        "A5_wall_slope": 0.35,
        "A7_jet_ratio_mean": 1.0,
        "A11_thermal_bounds_violation": 0.0,
        "A12_isothermal_theta_dev": 0.0,
        "A12_isothermal_drift": 0.0,
        "A13_buoyancy_delta_w_ms": 0.05,
        "A14_thermal_response": 0.20,
    }
    audit.update(overrides.pop("audit", {}))
    thermal = [
        {
            "label": label,
            "theta_rms_from_room": 0.05,
            "T_min_C": 16.0,
            "T_max_C": 28.0,
            "theta_max_abs_dev_from_room": 0.0,
        }
        for label, _, _ in _load_script("scripts/eval_rans_thermal.py").THERMAL_CASES
    ]
    airflow = [
        {
            "label": f"all_open_mu{mu}",
            "mu": [mu] * 6,
            "Q_imp_m3s": 1.0,
            "win_over_imp": 1.0,
            "door_over_win": 1.0,
            "max_shut_leak_ratio": 0.01,
            "shut_abs_ratio": 0.01,
            "shut_net_ratio": 0.0,
            "speed_mean_ms": mu,
            "wall_over_interior": 0.6,
            "per_window": {"window_1": {"delivery_ratio": 1.0}},
        }
        for mu in (0.1, 0.3, 0.6, 1.0)
    ]
    airflow.append(
        {
            "label": "single_window2_mu0.3",
            "mu": [0.0, 0.3, 0.0, 0.0, 0.0, 0.0],
            "Q_imp_m3s": 1.0,
            "win_over_imp": 1.0,
            "door_over_win": 0.96,
            "max_shut_leak_ratio": 0.01,
            "shut_abs_ratio": 0.01,
            "shut_net_ratio": 0.0,
            "speed_mean_ms": 0.2,
            "wall_over_interior": 0.6,
            "per_window": {
                "window_1": {"delivery_ratio": None},
                "window_2": {"delivery_ratio": 1.0},
            },
        }
    )
    result = {
        "audit_run_dir_numbers": audit,
        "thermal_cases": thermal,
        "airflow_cases": airflow,
        "window_bc_mu_sweep": [{"mu": 0.01, "rms_C": 0.2}, {"mu": 0.3, "rms_C": 5.0}],
    }
    result.update(overrides)
    return result


def test_physical_converts_the_dimensionless_field():
    script = _load_script("scripts/eval_rans_thermal.py")
    uvw = np.array([[0.1, 0.0, 0.0], [0.0, -0.2, 0.0]])
    theta = np.array([[0.2], [0.4]])
    velocity, temperature = script.physical(
        uvw, theta, u_ref=12.2, t_min=10.0, t_span=30.0
    )
    assert np.allclose(velocity, [[1.22, 0.0, 0.0], [0.0, -2.44, 0.0]])
    assert np.allclose(temperature, [16.0, 22.0])
    assert temperature.shape == (2,)


def test_build_checks_passes_a_clean_result():
    script = _load_script("scripts/eval_rans_thermal.py")
    checks = script.build_checks(_synthetic_result())
    failed = [
        entry["check"]
        for entry in checks
        if not entry["pass"] and not entry["structural"]
    ]
    assert failed == []
    structural = {entry["check"] for entry in checks if entry["structural"]}
    assert len(structural) == 3
    # the low-mu window gate must ignore the mu=0.3 entry that reads 5 C
    low_mu = next(
        entry for entry in checks if entry["check"] == "low-mu window aperture rms C"
    )
    assert low_mu["value"] == 0.2


def test_build_checks_flags_the_two_v10_family_failures():
    """A 7.3 % shut-window inflow and a 0.80 single-window door/win are the ft5 numbers."""
    script = _load_script("scripts/eval_rans_thermal.py")
    result = _synthetic_result(audit={"A4_divergence_ratio": 0.61})
    result["airflow_cases"][-1]["shut_abs_ratio"] = 0.0734
    result["airflow_cases"][-1]["door_over_win"] = 0.80
    checks = {entry["check"]: entry for entry in script.build_checks(result)}
    assert not checks["A4 divergence"]["pass"]
    assert not checks["total shut-window inflow ratio"]["pass"]
    assert not checks["single-window door/win"]["pass"]
    assert checks["shut-window leak ratio"]["pass"]


def test_build_checks_flags_a_faster_wall_band_and_a_non_monotone_sweep():
    script = _load_script("scripts/eval_rans_thermal.py")
    result = _synthetic_result()
    result["airflow_cases"][1]["speed_mean_ms"] = 0.05  # below the mu = 0.1 case
    result["airflow_cases"][2]["wall_over_interior"] = 1.2
    checks = {entry["check"]: entry for entry in script.build_checks(result)}
    assert not checks["airflow speed monotone in mu"]["pass"]
    assert not checks["wall band slower than interior (worst all-open case)"]["pass"]


def test_evaluate_writes_json_and_summary_on_a_smoke_checkpoint(tmp_path):
    import torch

    from training.train_rans_temperature import (
        MODEL_ARCH,
        FluidMask,
        FourierMLP,
        RunConfig,
        load_checkpoint,
        reference_scales,
        save_checkpoint,
    )

    script = _load_script("scripts/eval_rans_thermal.py")
    geometry, grids, fluid = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    torch.manual_seed(0)
    model = FourierMLP(n_f=4, width=8, layers=2)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    cfg = RunConfig(tag="fixture", grid_dims=(96, 64, 32))
    checkpoint = save_checkpoint(
        tmp_path / "model_final.pth", model, mask, cfg, scales, 1, 10, []
    )
    # the fixture is float32 while smoke_room's grids are float64: the trainer's loader owns
    # the dtype, so the checkpoint must round-trip through it before anything is scouted
    _, _, loaded_cfg, payload = load_checkpoint(checkpoint, device="cpu")
    assert payload["model_arch"] == MODEL_ARCH

    output = tmp_path / "eval"
    result = script.evaluate(
        checkpoint,
        output,
        device="cpu",
        interior_points=64,
        patch_points=16,
        aperture_points=8,
        wall_points=8,
        fd_points=4,
        audit_samples=32,
        scene=(geometry, grids, fluid),
    )
    data = json.loads((output / "model_final_eval.json").read_text())
    assert data["arch"] == payload["model_arch"]
    assert len(data["airflow_cases"]) == len(script.AIRFLOW_CASES)
    assert len(data["thermal_cases"]) == len(script.THERMAL_CASES)
    assert "audit_recomputed_numbers" in data
    assert {row["label"] for row in data["airflow_cases"]} == {
        label for label, _ in script.AIRFLOW_CASES
    }
    lines = (output / "summary.csv").read_text().strip().splitlines()
    assert len(lines) == 1 + len(script.AIRFLOW_CASES)
    assert lines[0].startswith("label,Q_imp_m3s")
    assert isinstance(result["all_passed"], bool)
    # an untrained network cannot pass the physics gates
    assert result["all_passed"] is False
