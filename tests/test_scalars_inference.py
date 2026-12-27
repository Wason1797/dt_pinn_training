"""Inference and evaluation script checks (both checkpoints supplied)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.scalars_support import smoke_room, tiny_flow_checkpoint
from training.train_rans_temperature import reference_scales
from training.train_scalars_pinn import (
    SENSOR_NAMES,
    ConditionedScalarsRFFMLP,
    FrozenFlowBackbone,
    InitialFieldBasis,
    ModuleAReconstructor,
    make_scalar_scales,
    parse_args,
    save_scalar_checkpoint,
)


def _load_script(relative: str):
    path = Path(__file__).resolve().parents[1] / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pair(tmp_path):
    geometry, _, _ = smoke_room()
    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 300.0))
    basis = InitialFieldBasis.from_geometry(geometry, scales)
    flow = FrozenFlowBackbone(flow_path, device="cpu")
    cfg = parse_args(["--flow-checkpoint", str(flow_path), "--smoke"])
    torch.manual_seed(0)
    model = ConditionedScalarsRFFMLP(n_rff=4, width=16, layers=2)
    scalar_path = save_scalar_checkpoint(
        tmp_path / "scalars_fixture.pth",
        model,
        cfg,
        basis,
        flow,
        make_scalar_scales(geometry, cfg),
        [],
        0,
        2,
    )
    return geometry, basis, flow, model, scalar_path, flow_path


def test_flow_fingerprint_guard_refuses_a_mismatch():
    script = _load_script("inference/14_inference_scalars.py")
    script.assert_flow_matches({"flow": {"sha256": "aaa"}}, "aaa")
    with pytest.raises(ValueError, match="mismatch"):
        script.assert_flow_matches({"flow": {"sha256": "aaa"}}, "bbb")


def test_predict_room_horizon_steps_and_outputs(tmp_path):
    script = _load_script("inference/14_inference_scalars.py")
    geometry, basis, flow, model, _, _ = _pair(tmp_path)
    readings = {
        name: {"co2_ppm": 520.0, "temp_c": 22.0, "rh_pct": 50.0}
        for name in SENSOR_NAMES
    }
    coords = script.room_lattice(geometry.bounds, 3)
    assert coords.shape == (27, 3)
    results = script.predict_room_horizon(
        readings,
        [0.5] * 6,
        {"co2_ppm": 420.0, "temp_c": 16.0, "rh_pct": 45.0},
        [0, 10],
        coords,
        ModuleAReconstructor(basis),
        flow,
        model,
        basis,
        np.array([patch.area for patch in geometry.inlets]),
        device="cpu",
    )
    assert len(results) == 2
    assert [step["time_s"] for step in results] == [300.0, 600.0]
    for step in results:
        assert step["co2_dry_ppm"].shape == (27,)
        assert step["velocity_ms"].shape == (27, 3)
        assert float(step["rh_pct"].min()) >= 0.0
        assert float(step["rh_pct"].max()) <= 100.0
        wet = step["co2_dry_ppm"] * (1.0 - step["x_h2o"])
        assert np.allclose(step["co2_wet_ppm"], wet, rtol=1e-4, atol=1e-3)


def test_inference_cli_writes_csv_npz_manifest(tmp_path):
    script = _load_script("inference/14_inference_scalars.py")
    _, _, _, _, scalar_path, flow_path = _pair(tmp_path)
    sensors = tmp_path / "sensors.json"
    sensors.write_text(
        json.dumps(
            {
                name: {"co2_ppm": 520.0, "temp_c": 22.0, "rh_pct": 50.0}
                for name in SENSOR_NAMES
            }
        )
    )
    out_dir = tmp_path / "rollout"
    code = script.main(
        [
            "--flow-checkpoint",
            str(flow_path),
            "--scalars-checkpoint",
            str(scalar_path),
            "--sensors-json",
            str(sensors),
            "--window-velocities",
            "0.5",
            "0.5",
            "0.5",
            "0.5",
            "0.5",
            "0.5",
            "--people",
            "0,10",
            "--resolution",
            "3",
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
        ]
    )
    assert code == 0
    assert (out_dir / "predictions.csv").exists()
    assert (out_dir / "fields.npz").exists()
    assert (out_dir / "manifest.json").exists()
    lines = (out_dir / "predictions.csv").read_text().strip().splitlines()
    assert lines[0] == "time_s,point,co2_dry_ppm,co2_wet_ppm,temp_c,rh_pct,x_h2o"
    assert len(lines) == 1 + 2 * (len(SENSOR_NAMES) + 1)
    with np.load(out_dir / "fields.npz") as arrays:
        assert "t300_co2_dry_ppm" in arrays
        assert "t600_velocity_ms" in arrays
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["people_schedule"] == [0, 10]
    assert manifest["data_free"] is True


def test_eval_scalars_script_writes_the_audit(tmp_path):
    script = _load_script("scripts/eval_scalars.py")
    _, _, _, _, scalar_path, flow_path = _pair(tmp_path)
    output = tmp_path / "eval_scalars.json"
    result = script.evaluate(flow_path, scalar_path, output, samples=16, device="cpu")
    assert output.exists()
    for key in (
        "S1_pass",
        "S2_pass",
        "S3_pass",
        "S4_pass",
        "S5_pass",
        "S6_pass",
        "all_passed",
    ):
        assert key in result, key
    assert isinstance(result["all_passed"], bool)
    assert script.flow_fingerprint_matches({"flow": {"sha256": "x"}}, "x")
    assert not script.flow_fingerprint_matches({"flow": {"sha256": "x"}}, "y")


def test_inference_applies_the_ventilation_prior(tmp_path):
    script = _load_script("inference/14_inference_scalars.py")
    geometry, basis, flow, model, _, _ = _pair(tmp_path)
    readings = {
        name: {"co2_ppm": 520.0, "temp_c": 22.0, "rh_pct": 50.0}
        for name in SENSOR_NAMES
    }
    coords = script.room_lattice(geometry.bounds, 3)
    outdoor = {"co2_ppm": 420.0, "temp_c": 16.0, "rh_pct": 45.0}
    areas = np.array([patch.area for patch in geometry.inlets])

    def rollout():
        return script.predict_room_horizon(
            readings,
            [0.5] * 6,
            outdoor,
            [0],
            coords,
            ModuleAReconstructor(basis),
            flow,
            model,
            basis,
            areas,
            device="cpu",
        )

    assert model.attach_flow_prior(flow.model, "fourier_mlp_v12_steady_msrff")
    with_prior = rollout()
    # the same weights with the prior switched off is exactly the 4-argument branch, so this
    # isolates the prior: if the rollout ignored it, the two runs would be identical.
    model.vent_prior.has_prior.fill_(False)
    without_prior = rollout()
    # the prior is a thermal mixing fraction: it moves temperature only
    assert not np.allclose(
        with_prior[0]["temp_c"], without_prior[0]["temp_c"], atol=1e-6
    )
    assert np.allclose(
        with_prior[0]["co2_dry_ppm"], without_prior[0]["co2_dry_ppm"], atol=1e-6
    )
    assert np.allclose(
        with_prior[0]["velocity_ms"], without_prior[0]["velocity_ms"], atol=1e-6
    )


def test_inference_temperature_matches_predict_at_points_with_prior(tmp_path):
    from dataclasses import replace

    from training.train_scalars_pinn import (
        ANCHOR_COORDS_M,
        audit_setup,
        evaluate_initial_field,
        predict_at_points,
    )

    script = _load_script("inference/14_inference_scalars.py")
    geometry, basis, flow, model, _, _ = _pair(tmp_path)
    readings = {
        name: {"co2_ppm": 520.0, "temp_c": 22.0, "rh_pct": 50.0}
        for name in SENSOR_NAMES
    }
    coords = script.room_lattice(geometry.bounds, 3)
    outdoor = {"co2_ppm": 420.0, "temp_c": 16.0, "rh_pct": 45.0}
    areas_np = np.array([patch.area for patch in geometry.inlets])
    areas_t = torch.as_tensor(areas_np, dtype=torch.float32)
    assert model.attach_flow_prior(flow.model, "fourier_mlp_v12_steady_msrff")
    step = script.predict_room_horizon(
        readings,
        [0.5] * 6,
        outdoor,
        [15],
        coords,
        ModuleAReconstructor(basis),
        flow,
        model,
        basis,
        areas_np,
        device="cpu",
    )[0]
    coeffs = torch.as_tensor(
        ModuleAReconstructor(basis).fit(readings), dtype=torch.float32
    )
    x_anchor = torch.as_tensor(
        (np.asarray(ANCHOR_COORDS_M) - np.asarray(basis.centre)) / basis.l_ref,
        dtype=torch.float32,
    )
    anchor_temp = float(evaluate_initial_field(x_anchor, coeffs, basis)[:, 2].mean())
    # predict_room_horizon takes window speeds in m/s and divides by flow.scales.u_max
    mus = np.clip(np.full(6, 0.5) / float(flow.scales.u_max), 0.0, 1.0)
    setup = replace(
        audit_setup(15, mus.tolist(), 420.0, 16.0, 45.0, anchor_temp),
        coefficients=coeffs.unsqueeze(0),
    )
    expected = predict_at_points(model, basis, setup, 0, coords, 1.0, areas_t)
    # both paths share prior_delta_vent and scalar_field_with_prior; what is left is the
    # float64 fit (inference) against the float32 cast of the same coefficients (measured
    # remainder: 8.9e-2 ppm, 5.9e-7 x, 2.7e-3 C). Before the shared helper the same harness
    # read 9.73 ppm / 6.4e-5 x / 0.100 C (inference subtracted the anchor mean of Phi_0 where
    # training subtracts coefficients[:, 0]).
    assert np.allclose(step["temp_c"], expected[:, 2], atol=2e-2)
    assert np.allclose(step["co2_dry_ppm"], expected[:, 0], atol=5e-1)
    assert np.allclose(step["x_h2o"], expected[:, 1], atol=1e-5)
