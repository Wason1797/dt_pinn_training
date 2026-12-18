"""Regression tests for the coupled scalar PINN fixes."""

from __future__ import annotations

import torch

from training.train_scalars_pinn import build_conditioning_vectors


def test_conditioning_blinds_outdoor_air_when_windows_are_shut():
    anchors = torch.zeros((2, 25, 3))
    anchors[..., 0] = 420.0
    anchors[..., 1] = 0.0115
    anchors[..., 2] = 20.0
    areas = torch.ones(6)
    mus_shut = torch.zeros((2, 6))
    cond = build_conditioning_vectors(
        n_people=torch.tensor([30.0, 30.0]),
        window_mus=mus_shut,
        c_amb_ppm=torch.tensor([420.0, 1200.0]),
        t_in_c=torch.tensor([16.0, 32.0]),
        x_in=torch.tensor([0.004, 0.020]),
        phi0_anchors_phys=anchors,
        window_areas_m2=areas,
    )
    assert torch.allclose(cond[0], cond[1], atol=1e-6)
