"""Shared fixtures for the scalar-PINN tests (never reads outputs/)."""

from functools import lru_cache

import torch

from training.train_rans_temperature import (
    GEOMETRY_DIR,
    FluidMask,
    FourierMLP,
    RunConfig,
    build_grids,
    fluid_seeds,
    fluid_voxels,
    load_geometry,
    reference_scales,
    save_checkpoint,
)


@lru_cache(maxsize=1)
def smoke_room():
    geometry = load_geometry(GEOMETRY_DIR)
    grids = build_grids(geometry, dims=(96, 64, 32))
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    return geometry, grids, fluid


def tiny_flow_checkpoint(tmp_path):
    geometry, grids, _ = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2)
    # v9 zero-initialises the velocity head: give the fixture weights so the flow is not identically
    # zero at t > 0 (tau_tilde = 1 must differ from the rest state)
    with torch.no_grad():
        model.velocity.weight.normal_(0.0, 1.0)
        model.velocity.bias.normal_(0.0, 1.0)
    mask = FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows)
    path = save_checkpoint(
        tmp_path / "flow_fixture.pth",
        model,
        mask,
        RunConfig(tag="fixture"),
        scales,
        0,
        0,
        [],
    )
    return path, scales
