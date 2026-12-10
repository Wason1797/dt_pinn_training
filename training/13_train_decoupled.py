"""Run family 13 end to end: stage 1 (flow + heat), then stage 2 (CO2 and humidity) on its frozen flow.

One command, two trainings, one bundle. The two stages stay two files because they differentiate two
different graphs - stage 2's velocity is a detached boundary condition, not a parameter - and a single
optimiser cannot hold both. What this driver adds is the hand-off: stage 2 needs stage 1's ``model_final``
by path, so running them in order with the right path is the whole job.

    python training/13_train_decoupled.py                      # both stages, today's date
    python training/13_train_decoupled.py run_date=2026-12-11  # pin the session's directory
    python training/13_train_decoupled.py subdir=f13_adv       # <subdir>_flow and <subdir>_scalars
    python training/13_train_decoupled.py max_iters=2000       # any override, applied to BOTH stages

Flags:

    --stage1-only        train the flow and stop (prints the path stage 2 would need)
    --stage2-only        train the scalars against the stage-1 file this run would have produced
    --from PATH          skip stage 1 and use an existing checkpoint
    --dry-run            print the two commands without running them

Every ``key=value`` argument is passed to both trainers, so it must be a key both configs declare
(``max_iters``, ``points.*``, ``loss_weights.*``, ``arch.*`` …). Anything stage-specific goes through the
individual trainers, which this driver calls by the same paths.
"""

import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE1 = "training/13a_train_flow_thermal.py"
STAGE2 = "training/13b_train_passive_scalars.py"


@dataclass
class Plan:
    """What the driver was asked to do, resolved before anything is loaded."""

    stage1: bool = True
    stage2: bool = True
    from_path: str | None = None
    dry_run: bool = False
    run_date: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"))
    subdir: str = "f13"
    overrides: list[str] = field(default_factory=list)


def parse(argv: list[str]) -> Plan:
    """Split the command line into flags, the session's date and subdir, and the hydra overrides."""
    plan = Plan()
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--stage1-only":
            plan.stage2 = False
        elif token == "--stage2-only":
            plan.stage1 = False
        elif token == "--dry-run":
            plan.dry_run = True
        elif token == "--from":
            index += 1
            plan.from_path = argv[index]
            plan.stage1 = False
        elif token.startswith("--from="):
            plan.from_path = token.split("=", 1)[1]
            plan.stage1 = False
        elif token.startswith(("+run_date=", "run_date=")):
            plan.run_date = token.split("=", 1)[1]
        elif token.startswith(("subdir=", "+subdir=")):
            plan.subdir = token.split("=", 1)[1]
        elif token.startswith("-"):
            raise SystemExit(f"unknown flag {token!r}; see the module docstring")
        else:
            plan.overrides.append(token)
        index += 1
    return plan


def main(argv: list[str]) -> int:
    plan = parse(argv)
    flow_dir = REPO_ROOT / "outputs" / plan.run_date / f"{plan.subdir}_flow"
    scalar_dir = REPO_ROOT / "outputs" / plan.run_date / f"{plan.subdir}_scalars"
    flow_checkpoint = (
        Path(plan.from_path) if plan.from_path else flow_dir / "model_final.pth"
    )

    # `+run_date` because the key is created by the trainer, not declared in its YAML; `output_subdir`
    # and `flow_checkpoint` are declared, so they override without the prefix.
    stage1 = [
        sys.executable,
        STAGE1,
        f"+run_date={plan.run_date}",
        f"output_subdir={plan.subdir}_flow",
        *plan.overrides,
    ]
    stage2 = [
        sys.executable,
        STAGE2,
        f"+run_date={plan.run_date}",
        f"output_subdir={plan.subdir}_scalars",
        f"flow_checkpoint={flow_checkpoint}",
        *plan.overrides,
    ]

    print(f"family 13 | date {plan.run_date} | subdir {plan.subdir}")
    print(f"  stage 1 -> {flow_dir}")
    print(f"  stage 2 -> {scalar_dir}  (flow from {flow_checkpoint})")

    if plan.dry_run:
        for label, wanted, command in (
            ("stage 1", plan.stage1, stage1),
            ("stage 2", plan.stage2, stage2),
        ):
            if wanted:
                print(f"\n{label}:\n  PYTHONPATH= {' '.join(command)}")
        return 0

    # The children get a clean PYTHONPATH: this process may carry the caller's, which points at a
    # different interpreter and breaks their imports (`uv run` resolves the project's own venv).
    env = {**os.environ, "PYTHONPATH": ""}

    if plan.stage1:
        print("\n=== stage 1: flow and heat ===", flush=True)
        done = subprocess.run(stage1, cwd=REPO_ROOT, env=env, check=False)
        if done.returncode != 0:
            print(
                f"stage 1 failed (exit {done.returncode}); stage 2 not started.",
                file=sys.stderr,
            )
            return done.returncode
        if not flow_checkpoint.exists():
            print(
                f"stage 1 finished but {flow_checkpoint} is not there; check output_subdir/run_date.",
                file=sys.stderr,
            )
            return 1

    if plan.stage2:
        if not flow_checkpoint.exists():
            print(f"no stage-1 checkpoint at {flow_checkpoint}", file=sys.stderr)
            return 1
        print(
            f"\n=== stage 2: CO2 and humidity on {flow_checkpoint.name} ===", flush=True
        )
        done = subprocess.run(stage2, cwd=REPO_ROOT, env=env, check=False)
        if done.returncode != 0:
            print(f"stage 2 failed (exit {done.returncode}).", file=sys.stderr)
            return done.returncode
        print(f"\nbundle: {scalar_dir / 'model_final.pth'}")
        print(
            "upload it with model type `openings · decoupled scalars`, or grade it with\n"
            f"  PYTHONPATH= uv run python scripts/compare_to_measurements.py "
            f"{scalar_dir / 'model_final.pth'}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
