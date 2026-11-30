"""Audit a fine-tune against the checkpoint it came from: only the named layers may have moved.

A freeze that silently does nothing looks exactly like a working fine-tune in the loss log, and a
resume that quietly re-initialised a layer looks like a good learning rate. Both show up here as a
tensor that moved when it should not have, or one that did not when it should.

Prints `PASS label (detail)` lines and exits non-zero on any failure, like the repo's other verify
scripts.

    python scripts/verify_freeze.py SOURCE.pth FINE_TUNED.pth --allowed layers.3.,final_layer.
"""

import argparse
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch

failures = 0


def check(label: str, passed: bool, detail: str) -> None:
    global failures
    if not passed:
        failures += 1
    print(f"{'PASS' if passed else 'FAIL'} {label} ({detail})")


def load(path: str) -> dict:
    if not os.path.exists(path):
        raise SystemExit(f"checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", help="the checkpoint the fine-tune started from")
    parser.add_argument("fine_tuned", help="the checkpoint the fine-tune wrote")
    parser.add_argument(
        "--allowed",
        default="layers.3.",
        help="comma-separated name prefixes that were allowed to change (layers.3.,final_layer.)",
    )
    args = parser.parse_args()

    allowed = tuple(prefix.strip() for prefix in args.allowed.split(",") if prefix.strip())
    if not allowed:
        raise SystemExit("--allowed names no prefixes, so every tensor would be expected frozen")

    before = load(args.source)
    after = load(args.fine_tuned)
    state_before = before["model_state_dict"]
    state_after = after["model_state_dict"]

    print(
        f"source     {args.source}\n  iteration {before.get('iteration')}, lr {before.get('flat_lr')}\n"
        f"fine-tuned {args.fine_tuned}\n  iteration {after.get('iteration')}, lr {after.get('flat_lr')}"
    )

    check(
        "both checkpoints hold the same tensors",
        set(state_before) == set(state_after),
        f"{len(state_before)} vs {len(state_after)}",
    )
    check(
        "the fine-tune ran forward",
        int(after.get("iteration", 0)) > int(before.get("iteration", 0)),
        f"iteration {before.get('iteration')} -> {after.get('iteration')}",
    )

    moved_outside: list[str] = []
    moved_inside: list[str] = []
    largest_frozen_delta = 0.0
    for name, tensor in state_before.items():
        if name not in state_after:
            continue
        delta = float((tensor - state_after[name]).abs().max())
        if name.startswith(allowed):
            if delta > 0.0:
                moved_inside.append(f"{name} {delta:.3e}")
        elif delta > 0.0:
            moved_outside.append(f"{name} {delta:.3e}")
            largest_frozen_delta = max(largest_frozen_delta, delta)

    check(
        "frozen tensors are bit-identical",
        not moved_outside,
        (
            f"{len(state_before) - len(moved_inside)} tensors unchanged, largest frozen delta "
            f"{largest_frozen_delta:.1e}"
            if not moved_outside
            else f"{len(moved_outside)} moved outside {allowed}: " + "; ".join(moved_outside[:4])
        ),
    )
    check(
        "the named layers did move",
        bool(moved_inside),
        (
            f"{len(moved_inside)} tensors changed: " + "; ".join(moved_inside[:4])
            if moved_inside
            else f"nothing under {allowed} changed, so the fine-tune trained nothing"
        ),
    )

    print(f"\n{'all checks passed' if failures == 0 else f'{failures} check(s) failed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
