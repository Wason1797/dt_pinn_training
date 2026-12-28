"""Evaluate a coupled-scalar checkpoint against its airflow checkpoint.

Runs the S1-S6 data-free gates and prints/writes the numbers. Exit code 0 only if
every gate passes. A flow/scalar checkpoint mismatch (recorded sha256) is refused.

    .venv/bin/python scripts/eval_scalars.py \
      --flow-checkpoint outputs/<date>/rans_temperature/model_final.pth \
      --scalars-checkpoint outputs/<date>/scalars_pinn/model_final.pth
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from training.train_rans_temperature import (
    GEOMETRY_DIR,
    FluidMask,
    assert_patch_is_open,
    build_grids,
    fluid_seeds,
    fluid_voxels,
    load_geometry,
    load_grids,
)
from training.train_scalars_pinn import (
    FrozenFlowBackbone,
    audit_scalars_field,
    load_scalar_checkpoint,
)


def flow_fingerprint_matches(
    scalar_payload: Mapping[str, object], flow_fingerprint: str
) -> bool:
    """True when the scalar checkpoint recorded ``flow_fingerprint`` as its backbone."""
    flow_block = scalar_payload.get("flow", {})
    if not isinstance(flow_block, Mapping):
        return False
    return str(flow_block.get("sha256", "")) == flow_fingerprint


def resolve_geometry_dir(cfg) -> Path:
    """``cfg.geometry_dir`` when it exists on this host, else the repo ``GEOMETRY_DIR``.

    A checkpoint records the geometry path of the host that trained it; the STL geometry
    is identical across hosts, so a missing directory is not an error.
    """
    geometry_dir = Path(cfg.geometry_dir)
    return geometry_dir if geometry_dir.exists() else GEOMETRY_DIR


def load_audit_scene(cfg, checkpoint_path: Path, device: str):
    geometry = load_geometry(resolve_geometry_dir(cfg))
    cache = Path(checkpoint_path).parent / (
        f"distance_grids_v1_{cfg.grid_dims[0]}x{cfg.grid_dims[1]}x{cfg.grid_dims[2]}.npz"
    )
    if cache.exists():
        grids = load_grids(cache)
    else:
        grids = build_grids(
            geometry,
            dims=cfg.grid_dims,
            pad=cfg.grid_pad,
            smooth_voxels=cfg.grid_smooth_voxels,
        )
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    for patch in list(geometry.inlets) + list(geometry.doors):
        assert_patch_is_open(
            patch,
            FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows),
            0.12,
            spacing=max(grids.mask.spacing),
        )
    return geometry, grids, fluid


def evaluate(
    flow_checkpoint: Path,
    scalars_checkpoint: Path,
    output: Path,
    samples: int = 256,
    device: str = "cpu",
) -> dict[str, object]:
    """Run the audit and write ``output``; returns the audit dictionary."""
    flow = FrozenFlowBackbone(flow_checkpoint, device=device)
    model, cfg, basis, payload = load_scalar_checkpoint(
        scalars_checkpoint, device=device
    )
    if not flow_fingerprint_matches(payload, flow.fingerprint):
        raise ValueError(
            f"{scalars_checkpoint} was trained against flow checkpoint "
            f"{payload.get('flow', {}).get('sha256', 'unknown')!r}, but "
            f"{flow_checkpoint} has sha256 {flow.fingerprint!r}"
        )
    geometry, grids, fluid = load_audit_scene(cfg, scalars_checkpoint, device)
    areas = torch.tensor(
        [patch.area for patch in geometry.inlets],
        dtype=next(model.parameters()).dtype,
        device=next(model.parameters()).device,
    )
    result = audit_scalars_field(
        model, basis, flow, cfg, geometry, grids, fluid, areas, samples=samples
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=float))
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow-checkpoint", type=Path, required=True)
    parser.add_argument("--scalars-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("eval_scalars.json"))
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args(argv)
    result = evaluate(
        args.flow_checkpoint,
        args.scalars_checkpoint,
        args.output,
        samples=args.samples,
        device=args.device,
    )
    for key in sorted(result):
        print(f"{key}: {result[key]}")
    print("ALL_PASSED" if result["all_passed"] else "GATES_FAILED")
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
