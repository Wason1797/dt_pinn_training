# Review Findings & Blocking Fixes — PINN Improvement Plan v2 (`2026-12-10_203303`)

**Target Plan:** `2026-12-10_203303-pinn-improvement-plan-review-and-hard-bc_2.md` (v2)
**Codebase Reference:** `pinn_training` (`HEAD 265e4b4`) & `dt_monitoring_server`
**Verdict:** **Ready to execute starting at `P0`** once the four blocking code bugs in `P1.1`, `P2.2`, and `P2.3` and the window-recess plane alignment below are applied.

---

## 1. Four Blocking Code Bugs in v2 (Must Patch Before Running `P1`/`P2`)

### 1.1 Bug 1 (`P1.1`): Linear $c(t)$ Fails the Exact Box-Decay Test for $t > 0$

* **Defect:** In `tests/test_residual_soundness.py` (`test_transport_is_advective_and_exchange_decays_toward_the_inlet`), `t` is sampled uniformly on $[0, 100]\text{ s}$ while $c(t) = 1500 - 10t$ (constant slope $c_t = -10\text{ ppm/s}$). With $Q/V = 0.01\text{ s}^{-1}$ and $c_{\text{in}} = 500\text{ ppm}$, the exchange term varies with time:
  $$\frac{Q}{V}\big(c_{\text{in}} - c(t)\big) = 0.01\big(500 - (1500 - 10t)\big) = -10 + 0.1t$$
  The resulting residual $\frac{c_t - (Q/V)(c_{\text{in}} - c)}{c_{\text{ref}}} = -10^{-4}t$ reaches $0.01$ at $t = 100\text{ s}$, causing `assert residuals["transport"].abs().max().item() < 1e-6` to fail even when `openings_physics.py` is exact.
* **Exact Fix (`P1.1`):** Use the exact exponential ODE solution $c(t) = 500 + 1000 e^{-0.01 t}$, which satisfies $c_t = 0.01(500 - c)$ identically for all $t \in [0, 100]$:

```python
c = 500.0 + 1000.0 * torch.exp(-0.01 * t)  # c_t = -10 * exp(-0.01*t) == 0.01 * (500 - c)
```

*(And in `residuals_off`, assert `torch.allclose(residuals_off["transport"], (-10.0 * torch.exp(-0.01 * t)) / 1000.0, atol=1e-6)`.)*

---

### 1.2 Bug 2 (`P2.2`): `box[2 * axis] >= bounds[2 * axis + 1] - 1e-3` Inverts Window Sign

* **Defect:** In `WallOpeningProjection._patch_weight` and `forward`, the wall side is determined by comparing the opening's **minimum** coordinate `box[2 * axis]` against the room's **maximum** bound `bounds[2 * axis + 1] - 1e-3`. Any opening STL with thickness $> 1\text{ mm}$ fails this check—including v2's own test fixture `WINDOWS = [[1.0, 2.0, 8.99, 9.0, 1.0, 2.0]]` (`8.99 >= 8.999` is `False`). Consequently, `side` evaluates to `-1.0` instead of `+1.0`, inverting window inflow from `-1.5 m/s` to `+1.5 m/s` and failing `test_window_carries_its_signed_speed`.
* **Exact Fix (`P2.2`):** Determine `side` by comparing the opening's midpoint to the room bounding box midpoint:

```python
box_mid = 0.5 * (box[2 * axis] + box[2 * axis + 1])
room_mid = 0.5 * (self.bounds[2 * axis] + self.bounds[2 * axis + 1])
side = 1.0 if box_mid >= room_mid else -1.0
```

---

### 1.3 Bug 3 (`P2.2`): `target = -side * targets` Turns Doors into Inflows

* **Defect:** In `WallOpeningProjection.forward`, both `win_bounds` and `door_bounds` compute `target = -side * targets`. Because `-side` is the **inward** unit normal ($-Y$ on the $+Y$ wall, $+Y$ on the $-Y$ wall), doors on the $-Y$ wall (`side = -1.0`) receive `target = -(-1.0) * 0.75 = +0.75 m/s` (blowing air **into** the room along $+Y$), failing `test_door_on_the_other_face_carries_the_same_sign` (`assert abs(out[0, 1] + 0.75) < 1e-6`).
* **Exact Fix (`P2.2`):** Parameterize inlets (`flow_sign = -1.0`, inward normal) separately from outlets (`flow_sign = +1.0`, outward normal):

```python
for boxes, targets, flow_sign in (
    (self.win_bounds, win_targets, -1.0),
    (self.door_bounds, door_targets, 1.0),
):
    ...
    target = flow_sign * side * targets[:, index : index + 1]
```

---

### 1.4 Bug 4 (`P2.3`): `_unscale` Defined Outside `forward(features)` Raises `NameError`

* **Defect:** In `P2.3`, `def _unscale(layout_index: int)` references `features[:, layout_index]` while defined outside `def forward(features: torch.Tensor)`, raising `NameError: name 'features' is not defined` on the first forward call.
* **Exact Fix (`P2.3` & `P2.4`):** Place a single shared helper `project_from_features(...)` inside `training/hard_bc.py` and call it from both `training/11_...py` (plus `12` and `13a`) and `inference/10_...py` so trainer and exporter cannot drift.

---

## 2. Geometry-Recess Alignment Fix (`P2.2` / `P2.4`)

* **Issue:** In the room STL geometry, `Windows.stl` sits recessed inside the window reveal (`y ~ 8.84–9.01 m`), whereas `RoomVolume.stl` `bounds[3]` extends to `9.1471 m`. If `_patch_weight` computes `_face_weight` from `bounds[3] = 9.1471 m`, then at `y = 8.95 m` (where `sample_windows` places collocation points for `loss_windows`), `distance = 0.197 m` and `weight = (1 - 0.197 / 0.30)^2 = 0.118`. The projection would enforce only **11.8%** of `win_targets` on the window mesh, directly fighting `loss_windows` (which enforces **100%** of `window_target` there).
* **Exact Fix (`P2.2`):** Anchor each opening's inward decay ramp to its own STL center plane `opening_plane = 0.5 * (box[2 * axis] + box[2 * axis + 1])` so `weight == 1.0` across the entire opening thickness and into the reveal, decaying smoothly to `0.0` over `layer_m` into the room interior:

```python
opening_plane = 0.5 * (box[2 * axis] + box[2 * axis + 1])
inward_dist = torch.clamp(side * (opening_plane - coords[:, axis : axis + 1]), min=0.0)
weight = torch.clamp(1.0 - inward_dist / self.layer_m, min=0.0) ** 2
```

*(Note: Verify `layer_m < probe_standoff_m` where `probe_standoff_m = 0.70 m` is measured from `opening_plane` into the room, ensuring `weight == 0.0` at all 9 probe coordinates.)*

---

## 3. Complete Drop-In `training/hard_bc.py` Reference Implementation

Use this corrected implementation for `P2.2`–`P2.4`:

```python
# SPDX-License-Identifier: Apache-2.0
"""Structural boundary conditions for the envelope: remove the face-normal velocity component."""

from typing import Sequence, Tuple

import torch
import torch.nn as nn

from training.openings_physics import opening_target

_FACES: Tuple[Tuple[int, float], ...] = (
    (0, -1.0),
    (0, 1.0),
    (1, -1.0),
    (1, 1.0),
    (2, -1.0),
    (2, 1.0),
)


class WallOpeningProjection(nn.Module):
    """Zero the normal velocity on the six envelope faces and impose each opening's own target."""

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
                f"layer_m={layer_m} m reaches the probes ({probe_standoff_m} m inside the glass): the "
                "projection would impose an opening speed where loss_ic requires u = v = w = 0"
            )
        self.register_buffer("bounds", torch.tensor(list(bounds), dtype=torch.float32))
        self.register_buffer(
            "win_bounds",
            torch.tensor([list(b) for b in window_bounds], dtype=torch.float32)
            if len(window_bounds) > 0
            else torch.empty((0, 6), dtype=torch.float32),
        )
        self.register_buffer(
            "door_bounds",
            torch.tensor([list(b) for b in door_bounds], dtype=torch.float32)
            if len(door_bounds) > 0
            else torch.empty((0, 6), dtype=torch.float32),
        )
        self.layer_m = float(layer_m)

    def _face_weight(self, coords: torch.Tensor, axis: int, side: float) -> torch.Tensor:
        """1 on the face, 0 at ``layer_m`` inward, exactly 0 beyond it. Shape (N, 1)."""
        plane = self.bounds[2 * axis + (1 if side > 0 else 0)]
        distance = (coords[:, axis : axis + 1] - plane).abs()
        return torch.clamp(1.0 - distance / self.layer_m, min=0.0) ** 2

    @staticmethod
    def _opening_axis(box: torch.Tensor) -> int:
        """The axis the opening is thin along."""
        spans = torch.tensor(
            [box[1] - box[0], box[3] - box[2], box[5] - box[4]],
            device=box.device,
            dtype=box.dtype,
        )
        return int(torch.argmin(spans).item())

    def _opening_side(self, box: torch.Tensor, axis: int) -> float:
        """+1.0 if opening sits on the high face of `axis`, -1.0 if on the low face."""
        box_mid = 0.5 * (box[2 * axis] + box[2 * axis + 1])
        room_mid = 0.5 * (self.bounds[2 * axis] + self.bounds[2 * axis + 1])
        return 1.0 if box_mid >= room_mid else -1.0

    def _patch_weight(
        self, coords: torch.Tensor, box: torch.Tensor, axis: int, side: float
    ) -> torch.Tensor:
        """1 inside the opening's footprint (anchored at opening mid-plane), 0 outside. (N, 1)."""
        opening_plane = 0.5 * (box[2 * axis] + box[2 * axis + 1])
        inward_dist = torch.clamp(side * (opening_plane - coords[:, axis : axis + 1]), min=0.0)
        weight = torch.clamp(1.0 - inward_dist / self.layer_m, min=0.0) ** 2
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
        """``coords`` (N,3) physical metres; ``raw_uvw`` (N,3) m/s; targets (N, N_win), (N, N_door)."""
        if raw_uvw.shape != coords.shape:
            raise ValueError(f"raw_uvw {tuple(raw_uvw.shape)} vs coords {tuple(coords.shape)}")
        u = raw_uvw
        eye = torch.eye(3, device=u.device, dtype=u.dtype)
        for axis, side in _FACES:
            weight = self._face_weight(coords, axis, side)
            normal_component = u[:, axis : axis + 1]
            u = u - weight * normal_component * eye[axis].expand_as(u)

        for boxes, targets, flow_sign in (
            (self.win_bounds, win_targets, -1.0),  # inlets blow inward (-side)
            (self.door_bounds, door_targets, 1.0),  # outlets exhaust outward (+side)
        ):
            if boxes.numel() == 0:
                continue
            if targets.shape[1] != boxes.shape[0]:
                raise ValueError(f"{targets.shape[1]} targets for {boxes.shape[0]} openings")
            for index in range(boxes.shape[0]):
                box = boxes[index]
                axis = self._opening_axis(box)
                side = self._opening_side(box, axis)
                weight = self._patch_weight(coords, box, axis, side)
                target = flow_sign * side * targets[:, index : index + 1]
                current = u[:, axis : axis + 1]
                u = u - weight * (current - target) * eye[axis].expand_as(u)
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
    """Shared trainer + exporter wrapper: unscales (x, y, z, t, velocities) and projects uvw."""

    def _unscale(col_name: str) -> torch.Tensor:
        idx = layout.index(col_name)
        return (features[:, idx] - feature_offset[idx]) / feature_scale[idx]

    coords = torch.stack([_unscale(name) for name in ("x", "y", "z")], dim=1)
    win = torch.stack(
        [_unscale(f"window_{k + 1}_velocity") for k in range(num_windows)], dim=1
    )
    door = torch.stack(
        [_unscale(f"door_{k + 1}_velocity") for k in range(num_doors)], dim=1
    )
    time_col = _unscale("t").unsqueeze(1)
    win_t = opening_target(win, time_col, tau_ramp, inlet_floor)
    door_t = opening_target(door, time_col, tau_ramp, inlet_floor)
    return torch.cat([projection(coords, out[:, 0:3], win_t, door_t), out[:, 3:]], dim=1)
```

---

## 4. Pre-Execution Verification Checklist

* \[ \] **P0:** Mark `TRAINING_FAILURE_MODES.md` §2.1 as **Reverted** (`bee84c3`); add `[dependency-groups] dev = ["pytest>=8.3"]` and `[tool.pytest.ini_options]` to `pyproject.toml`.

* \[ \] **P1:** Use `c = 500.0 + 1000.0 * torch.exp(-0.01 * t)` in `tests/test_residual_soundness.py` and run `pytest -q` to green (`4 passed`).

* \[ \] **P2.1–P2.2:** Implement `training/hard_bc.py` using the drop-in module in §3 above and run `pytest -q tests/test_hard_bc.py` to green (`6 passed`).

* \[ \] **P2.3–P2.5:** Wire `project_from_features(...)` into both `training/11_...py` and `inference/10_...py` (`equation_audit.py`), run the 2-iteration smoke with `output_subdir=hardbc11` (no `+`), and confirm `V1` and `V6` drop to `~0.0` at iteration 2.