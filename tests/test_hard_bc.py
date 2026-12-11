import torch

from training.old_protocols.hard_bc import WallOpeningProjection, project_from_features

BOUNDS = (0.0, 10.0, -0.013, 9.1552, 0.0, 3.131)
# The real exports: Windows.stl spans y 8.836-9.0071 (recessed), Doors.stl -0.0033-0.0946.
WINDOWS = [[1.0, 2.0, 8.836, 9.0071, 1.0, 2.0]]
DOORS = [[4.0, 5.0, -0.0033, 0.0946, 0.0, 2.1]]


def _layer():
    return WallOpeningProjection(BOUNDS, WINDOWS, DOORS, layer_m=0.30)


def test_interior_is_untouched():
    """The interior lies outside every layer, so the velocity passes unchanged."""
    raw = torch.tensor([[0.7, -1.3, 0.2], [-2.0, 0.4, 0.9]])
    points = torch.tensor([[5.0, 4.5, 1.5], [7.0, 6.0, 2.0]])
    out = _layer()(
        points, raw, win_targets=torch.zeros((2, 1)), door_targets=torch.zeros((2, 1))
    )
    assert torch.allclose(out, raw, atol=1e-6)


def test_floor_has_no_normal_component_but_keeps_slip():
    layer = _layer()
    points = torch.tensor([[5.0, 4.5, 0.0]])
    raw = torch.tensor([[1.0, 1.0, -2.0]])
    out = layer(points, raw, torch.zeros((1, 1)), torch.zeros((1, 1)))
    assert abs(out[0, 2].item()) < 1e-6  # no penetration
    assert torch.allclose(
        out[0, :2], raw[0, :2]
    )  # tangential motion is not an envelope condition


def test_window_carries_its_signed_speed():
    layer = _layer()
    points = torch.tensor([[1.5, 9.0, 1.5]])  # inside the window thickness, y-max face
    raw = torch.tensor([[2.0, 0.0, 1.0]])
    out = layer(points, raw, torch.tensor([[1.5]]), torch.zeros((1, 1)))
    # The normal component carries the measured speed; the tangential components are unchanged.
    assert torch.allclose(out, torch.tensor([[2.0, -1.5, 1.0]]), atol=1e-6)


def test_door_on_the_other_face_carries_the_same_sign():
    layer = _layer()
    points = torch.tensor([[4.5, 0.0, 1.0]])
    out = layer(
        points,
        torch.tensor([[0.0, 0.0, 0.0]]),
        torch.zeros((1, 1)),
        torch.tensor([[0.75]]),
    )
    # The door exhausts along -Y: the sign follows the face the opening belongs to.
    assert abs(out[0, 1].item() + 0.75) < 1e-6


def test_the_wall_beside_a_window_does_not_admit_air():
    """The reveal beside a frame is solid wall: air crosses the envelope only through a footprint."""
    layer = _layer()  # window x in [1.0, 2.0], face y = 8.836
    beside = torch.tensor(
        [[0.9, 9.0, 1.5], [2.1, 9.0, 1.5]]
    )  # 10 cm outside each jamb, in the reveal
    raw = torch.tensor([[0.0, 5.0, 0.0], [0.0, 5.0, 0.0]])
    out = layer(beside, raw, torch.tensor([[1.5]]), torch.zeros((1, 1)))
    assert out[:, 1].abs().max().item() < 1e-6, "the reveal is not an opening"


def test_the_layer_refuses_to_reach_the_probes():
    import pytest

    with pytest.raises(ValueError, match="reaches the probe line"):
        WallOpeningProjection(BOUNDS, WINDOWS, DOORS, layer_m=1.0)


def test_project_from_features_keeps_a_five_channel_layout():
    """Family 13a's stage emits u, v, w, p and temperature: only the first three carry the condition."""
    layout = ["x", "y", "z", "t", "window_1_velocity", "door_1_velocity"]
    identity = torch.ones(6)
    no_offset = torch.zeros(6)
    features = torch.tensor([[5.0, 4.5, 0.0, 300.0, 1.5, 0.5]])
    out = torch.tensor([[1.0, 2.0, -3.0, 7.0, 21.5]])
    projected = project_from_features(
        out,
        features,
        layout,
        identity,
        no_offset,
        projection=_layer(),
        num_windows=1,
        num_doors=1,
        tau_ramp=0.05,
        inlet_floor=1e-3,
    )
    assert projected.shape == (1, 5)
    assert abs(float(projected[0, 2])) < 1e-6
    assert torch.allclose(projected[0, 3:], out[0, 3:])
