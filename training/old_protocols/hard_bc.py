# SPDX-License-Identifier: Apache-2.0
"""Boundary conditions on the room envelope.

The envelope is impermeable: the velocity component normal to a wall vanishes. An opening is
permeable over its own footprint and carries the speed its measurement asks for. Both conditions are
values of the velocity field rather than penalties, so they hold at every evaluation of the field.

Each face owns a layer of thickness ``layer_m`` measured into the room. The normal component is
removed inside that layer and the field is reproduced exactly beyond it, so the interior and the
tangential component stay free. The layer is thinner than the 0.70 m between a face and the probe
line, so the boundary condition and the measured initial condition at the probes agree.
"""

from collections.abc import Mapping, Sequence

import torch
from torch import nn

from training.old_protocols.openings_physics import opening_target

_FACES: tuple[tuple[int, float], ...] = (
    (0, -1.0),
    (0, 1.0),
    (1, -1.0),
    (1, 1.0),
    (2, -1.0),
    (2, 1.0),
)


def _unit(axis: int, like: torch.Tensor) -> torch.Tensor:
    """The unit vector of one coordinate axis, broadcastable against an (N, 3) field."""
    vector = torch.zeros(3, device=like.device, dtype=like.dtype)
    vector[axis] = 1.0
    return vector


class WallOpeningProjection(nn.Module):
    """Zero normal velocity on the six envelope faces and set each opening to its measured speed."""

    def __init__(
        self,
        bounds: Sequence[float],
        window_bounds: Sequence[Sequence[float]],
        door_bounds: Sequence[Sequence[float]],
        layer_m: float = 0.30,
        probe_standoff_m: float = 0.70,
    ) -> None:
        super().__init__()
        if layer_m <= 0.0:
            raise ValueError("layer_m must be positive")
        if layer_m >= float(probe_standoff_m):
            raise ValueError(
                f"layer_m={layer_m} m reaches the probe line ({probe_standoff_m} m from the glass): "
                "an opening speed would be imposed where the initial condition fixes u = v = w = 0"
            )
        self.register_buffer("bounds", torch.tensor(list(bounds), dtype=torch.float32))
        self.register_buffer(
            "win_bounds",
            torch.tensor([list(b) for b in window_bounds], dtype=torch.float32),
        )
        self.register_buffer(
            "door_bounds",
            torch.tensor([list(b) for b in door_bounds], dtype=torch.float32),
        )
        self.layer_m = float(layer_m)
        planes = [float(b) for b in bounds]
        # An opening recessed into its reveal meets the room air at its inner plane, so a face that
        # carries openings measures its layer from that plane. The reveal then behaves as solid wall.
        for box in list(window_bounds) + list(door_bounds):
            box_t = torch.tensor(list(box), dtype=torch.float32)
            axis = self._opening_axis(box_t)
            side = self._opening_side(box_t, axis)
            index = 2 * axis + (1 if side > 0 else 0)
            if side > 0:
                planes[index] = min(planes[index], float(box_t[2 * axis]))
            else:
                planes[index] = max(planes[index], float(box_t[2 * axis + 1]))
        self.register_buffer("face_planes", torch.tensor(planes, dtype=torch.float32))

    def _face_weight(
        self, coords: torch.Tensor, axis: int, side: float
    ) -> torch.Tensor:
        """Weight of one envelope face: 1 at the face plane, 0 at ``layer_m`` into the room. (N, 1)."""
        plane = self.face_planes[2 * axis + (1 if side > 0 else 0)]
        inward_distance = torch.clamp(
            side * (plane - coords[:, axis : axis + 1]), min=0.0
        )
        return torch.clamp(1.0 - inward_distance / self.layer_m, min=0.0) ** 2

    @staticmethod
    def _opening_axis(box: torch.Tensor) -> int:
        """Axis normal to the opening's plane: the one its bounding box has no extent along."""
        spans = torch.tensor(
            [box[1] - box[0], box[3] - box[2], box[5] - box[4]],
            device=box.device,
            dtype=box.dtype,
        )
        return int(torch.argmin(spans).item())

    def _opening_side(self, box: torch.Tensor, axis: int) -> float:
        """+1 on the high-coordinate face of ``axis``, -1 on the low-coordinate face.

        Located by the midpoint of the opening's extent along the normal, since an opening body spans
        the wall thickness.
        """
        box_mid = 0.5 * (box[2 * axis] + box[2 * axis + 1])
        room_mid = 0.5 * (self.bounds[2 * axis] + self.bounds[2 * axis + 1])
        return 1.0 if box_mid >= room_mid else -1.0

    def _patch_weight(
        self, coords: torch.Tensor, box: torch.Tensor, axis: int, side: float
    ) -> torch.Tensor:
        """Weight of one opening: 1 from its inner plane outward, 0 at ``layer_m`` into the room.

        The inner plane is where the opening body meets the room air, so a window recessed in its
        reveal carries its full speed across its whole thickness and the surface the window boundary
        condition samples lies inside the region of full weight. The footprint is sharp because the
        frame is solid and the opening is permeable; the room mean of the imposed speed is therefore
        the measured speed. Shape (N, 1).
        """
        plane = box[2 * axis] if side > 0 else box[2 * axis + 1]
        inward_distance = torch.clamp(
            side * (plane - coords[:, axis : axis + 1]), min=0.0
        )
        weight = torch.clamp(1.0 - inward_distance / self.layer_m, min=0.0) ** 2
        for other in range(3):
            if other == axis:
                continue
            inside = (coords[:, other : other + 1] >= box[2 * other]) & (
                coords[:, other : other + 1] <= box[2 * other + 1]
            )
            weight = weight * inside.to(weight.dtype)
        return weight

    def forward(
        self,
        coords: torch.Tensor,
        raw_uvw: torch.Tensor,
        win_targets: torch.Tensor,
        door_targets: torch.Tensor,
    ) -> torch.Tensor:
        """``coords`` (N, 3) metres; ``raw_uvw`` (N, 3) m/s; targets (N, N_win) and (N, N_door) m/s."""
        if raw_uvw.shape != coords.shape:
            raise ValueError(
                f"raw_uvw {tuple(raw_uvw.shape)} vs coords {tuple(coords.shape)}"
            )
        u = raw_uvw
        for axis, side in _FACES:
            weight = self._face_weight(coords, axis, side)
            u = u - weight * u[:, axis : axis + 1] * _unit(axis, u)

        for boxes, targets, flow_sign in (
            (self.win_bounds, win_targets, -1.0),  # a window admits air
            (self.door_bounds, door_targets, 1.0),  # a door exhausts it
        ):
            if boxes.numel() == 0:
                continue
            if targets.shape[1] != boxes.shape[0]:
                raise ValueError(
                    f"{targets.shape[1]} targets for {boxes.shape[0]} openings"
                )
            for index in range(boxes.shape[0]):
                box = boxes[index]
                axis = self._opening_axis(box)
                side = self._opening_side(box, axis)
                weight = self._patch_weight(coords, box, axis, side)
                # Speed along the inward normal is what the measurement reports; the face and the
                # opening's role give its sign.
                target = flow_sign * side * targets[:, index : index + 1]
                u = u - weight * (u[:, axis : axis + 1] - target) * _unit(axis, u)
        return u


def project_from_features(
    out: torch.Tensor,
    features: torch.Tensor,
    layout: Sequence[str],
    feature_scale: torch.Tensor,
    feature_offset: torch.Tensor,
    projection: WallOpeningProjection,
    num_windows: int,
    num_doors: int,
    tau_ramp: float,
    inlet_floor: float,
) -> torch.Tensor:
    """Apply the envelope conditions to a model output whose coordinates are normalised features.

    The feature transform is ``raw * scale + offset`` per layout name, so its inverse is
    ``(value - offset) / scale``. One function serves the trainer and every exporter, so the field a
    checkpoint describes is produced by one expression.
    """

    def _unscale(name: str) -> torch.Tensor:
        index = layout.index(name)
        return (features[:, index] - feature_offset[index]) / feature_scale[index]

    coords = torch.stack([_unscale(name) for name in ("x", "y", "z")], dim=1)
    win = torch.stack(
        [_unscale(f"window_{k + 1}_velocity") for k in range(num_windows)], dim=1
    )
    door = torch.stack(
        [_unscale(f"door_{k + 1}_velocity") for k in range(num_doors)], dim=1
    )
    time = _unscale("t").unsqueeze(1)
    win_targets = opening_target(win, time, tau_ramp, inlet_floor)
    door_targets = opening_target(door, time, tau_ramp, inlet_floor)
    return torch.cat(
        [projection(coords, out[:, 0:3], win_targets, door_targets), out[:, 3:]], dim=1
    )


class EnvelopeConditions(nn.Module):
    """A model together with the envelope conditions declared by the checkpoint that trained it.

    The conditions are part of the field the run learned, so they travel with the model: a checkpoint
    trained with them and served without them draws a field that crosses the walls the run closed.
    ``in_features`` and ``out_features`` are re-exposed because callers validate a checkpoint's layout
    against the network they rebuilt.
    """

    def __init__(
        self,
        network: nn.Module,
        projection: WallOpeningProjection,
        layout: Sequence[str],
        feature_scale: Sequence[float],
        feature_offset: Sequence[float],
        num_windows: int,
        num_doors: int,
        tau_ramp: float,
        inlet_floor: float,
    ) -> None:
        super().__init__()
        self.network = network
        self.projection = projection
        self.layout = list(layout)
        self.num_windows = int(num_windows)
        self.num_doors = int(num_doors)
        self.tau_ramp = float(tau_ramp)
        self.inlet_floor = float(inlet_floor)
        self.in_features = getattr(network, "in_features", None)
        self.out_features = getattr(network, "out_features", None)
        self.register_buffer(
            "feature_scale", torch.as_tensor(feature_scale, dtype=torch.float32)
        )
        self.register_buffer(
            "feature_offset", torch.as_tensor(feature_offset, dtype=torch.float32)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        out = self.network(features)
        return project_from_features(
            out,
            features,
            self.layout,
            self.feature_scale,
            self.feature_offset,
            projection=self.projection,
            num_windows=self.num_windows,
            num_doors=self.num_doors,
            tau_ramp=self.tau_ramp,
            inlet_floor=self.inlet_floor,
        )


def _sequence(metadata: Mapping[str, object], key: str) -> list[object]:
    value = metadata.get(key)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"checkpoint field {key!r} is not a sequence")
    return list(value)


def _numbers(metadata: Mapping[str, object], key: str) -> list[float]:
    return [float(entry) for entry in _sequence(metadata, key)]


def _boxes(metadata: Mapping[str, object], key: str) -> list[list[float]]:
    boxes: list[list[float]] = []
    for box in _sequence(metadata, key):
        if not isinstance(box, (list, tuple)):
            raise ValueError(f"checkpoint field {key!r} holds a box that is not a sequence")
        boxes.append([float(coordinate) for coordinate in box])
    return boxes


def _names(metadata: Mapping[str, object], key: str) -> list[str]:
    return [str(entry) for entry in _sequence(metadata, key)]


def _number(
    metadata: Mapping[str, object], key: str, default: float | None
) -> float | None:
    value = metadata.get(key)
    if value is None:
        return default
    return float(value)


def envelope_conditions(
    network: nn.Module,
    metadata: Mapping[str, object],
    device: torch.device | None = None,
) -> nn.Module:
    """Wrap ``network`` with the envelope conditions its checkpoint declares, or return it unchanged."""
    if not metadata.get("hard_wall_bc"):
        return network

    layout = _names(metadata, "input_layout")
    scale = _numbers(metadata, "input_scale")
    offset = _numbers(metadata, "input_offset")
    if len(scale) != len(layout) or len(offset) != len(layout):
        raise ValueError(
            "the checkpoint's feature scale/offset do not match its input_layout"
        )
    layer_m = _number(metadata, "hard_wall_bc_layer_m", default=None)
    if layer_m is None:
        raise ValueError(
            "hard_wall_bc is set but the checkpoint carries no hard_wall_bc_layer_m"
        )
    windows = _boxes(metadata, "window_bounds")
    doors = _boxes(metadata, "door_bounds")
    projection = WallOpeningProjection(
        _numbers(metadata, "bounds"),
        windows,
        doors,
        layer_m=layer_m,
        probe_standoff_m=_number(metadata, "probe_standoff_m", default=0.70) or 0.70,
    )
    wrapped = EnvelopeConditions(
        network,
        projection,
        layout,
        scale,
        offset,
        num_windows=len(windows),
        num_doors=len(doors),
        tau_ramp=_number(metadata, "tau_ramp", default=0.05) or 0.05,
        inlet_floor=_number(metadata, "inlet_floor", default=1e-3) or 1e-3,
    )
    return wrapped.to(device) if device is not None else wrapped
