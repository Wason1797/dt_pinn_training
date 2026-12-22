"""Resume contract of the coupled-scalar trainer."""

from __future__ import annotations

import pytest
import torch

from tests.scalars_support import tiny_flow_checkpoint
from training.train_scalars_pinn import SCALAR_LOSS_KEYS, main


def _smoke_args(flow_path, tmp_path, *extra):
    return [
        "--flow-checkpoint",
        str(flow_path),
        "--device",
        "cpu",
        "--smoke",
        "--max-iters",
        "1",
        "--audit-every",
        "0",
        "--no-audit",
        "--no-terminal-images",
        "--output-root",
        str(tmp_path),
        *extra,
    ]


def _run_dir(tmp_path):
    runs = list(tmp_path.glob("*/scalars_pinn"))
    assert len(runs) == 1, runs
    return runs[0]


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def test_save_scalar_checkpoint_records_position_and_training_state(tmp_path):
    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    assert main(_smoke_args(flow_path, tmp_path)) == 0
    run_dir = _run_dir(tmp_path)
    payload = _load(run_dir / "model_latest.pth")
    assert payload["iteration"] == 2
    assert payload["stage_index"] == 2
    assert payload["stage_step"] == 1
    assert isinstance(payload["optimiser"], dict)
    assert payload["optimiser"]["state"]
    weights = payload["balancer_weights"]
    assert set(weights) == set(SCALAR_LOSS_KEYS)
    assert all(float(value) > 0.0 for value in weights.values())
    assert _load(run_dir / "model_final.pth")["stage_step"] == 1


def test_resume_continues_from_stage_step_and_appends_history(tmp_path):
    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    assert main(_smoke_args(flow_path, tmp_path)) == 0
    run_dir = _run_dir(tmp_path)
    lines = (run_dir / "loss_history.csv").read_text().strip().splitlines()
    assert len(lines) == 3  # header + one step per stage
    # Build the mid-run state: stage 1's single step is done, nothing of stage 2 yet.
    payload = _load(run_dir / "model_latest.pth")
    payload.update(iteration=1, stage_index=1, stage_step=1, history=[])
    mid = run_dir / "model_mid.pth"
    torch.save(payload, mid)
    (run_dir / "loss_history.csv").write_text("\n".join(lines[:2]) + "\n")

    code = main(
        _smoke_args(
            flow_path,
            tmp_path,
            "--resume",
            str(mid),
            "--run-date",
            run_dir.parent.name,
        )
    )
    assert code == 0
    rows = (run_dir / "loss_history.csv").read_text().strip().splitlines()
    assert rows[0] == lines[0]  # header not rewritten twice
    assert len(rows) == 3  # step 1 kept + stage-2 step appended
    assert rows[-1].split(",")[0] == "2"  # global step continues at 2
    final = _load(run_dir / "model_final.pth")
    assert final["iteration"] == 2
    assert final["stage_index"] == 2
    assert final["stage_step"] == 1


def test_resume_of_a_finished_checkpoint_runs_no_steps(tmp_path):
    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    assert main(_smoke_args(flow_path, tmp_path)) == 0
    run_dir = _run_dir(tmp_path)
    rows_before = (run_dir / "loss_history.csv").read_text().strip().splitlines()
    code = main(
        _smoke_args(
            flow_path,
            tmp_path,
            "--resume",
            str(run_dir / "model_final.pth"),
            "--run-date",
            run_dir.parent.name,
        )
    )
    assert code == 0
    assert (
        run_dir / "loss_history.csv"
    ).read_text().strip().splitlines() == rows_before


def test_resume_tolerates_a_checkpoint_without_training_state(tmp_path):
    """A pre-2026-12-22 file has no optimiser / balancer_weights / stage_step: warn, not raise."""
    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    assert main(_smoke_args(flow_path, tmp_path)) == 0
    run_dir = _run_dir(tmp_path)
    payload = _load(run_dir / "model_latest.pth")
    payload.pop("optimiser", None)
    payload.pop("balancer_weights", None)
    payload.pop("stage_step", None)
    payload.update(iteration=1, stage_index=2, history=[])
    old = run_dir / "model_old.pth"
    torch.save(payload, old)
    code = main(
        _smoke_args(
            flow_path,
            tmp_path,
            "--resume",
            str(old),
            "--run-date",
            run_dir.parent.name,
        )
    )
    assert code == 0


def test_resume_refuses_a_flow_fingerprint_mismatch(tmp_path):
    flow_path, _ = tiny_flow_checkpoint(tmp_path)
    assert main(_smoke_args(flow_path, tmp_path)) == 0
    run_dir = _run_dir(tmp_path)
    payload = _load(run_dir / "model_latest.pth")
    payload["flow"]["sha256"] = "0" * 64
    payload.update(iteration=1, stage_index=1, stage_step=1)
    bad = run_dir / "model_bad.pth"
    torch.save(payload, bad)
    with pytest.raises(ValueError, match="flow"):
        main(
            _smoke_args(
                flow_path,
                tmp_path,
                "--resume",
                str(bad),
                "--run-date",
                run_dir.parent.name,
            )
        )
