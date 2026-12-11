# Agent Execution Plan: Architectural Upgrades, Residual Verification & Output Validation for Room PINNs

**Target Codebase:** `pinn_training` (`training/11_train_parametric_openings_ventilation.py`, `training/12_train_parametric_openings_ventilation_time_induced.py`, `training/13_train_decoupled.py`, `training/decoupled_bundle.py`, `training/openings_physics.py`, `training/time_induced.py`)
**Objective:** Resolve open failure modes in `TRAINING_FAILURE_MODES.md` (§9.1–§9.4)—specifically non-binding wall penetration (`~26 m³/s`), weak occupant $\text{CO}_2$ response (`S4` at 2–9%), zero-occupant $\text{CO}_2$ drift (`S3`), spectral bias/saturation in plain `tanh` MLPs, and unvalidated Family 13 decoupling—while enforcing strict mathematical and operational gates.

---

## 1. Execution Tasks & Exact Implementation Snippets

### Task 1.1: Implement Exact Structural Hard Boundary Conditions (`training/hard_bc.py`)
**Rationale (`TRAINING_FAILURE_MODES.md` §1.4, §4.5, §4.7, §9.1):** Soft penalties on `walls_normal` and `face_flux` fail to bind (`walls_n` stalls at `0.76–0.80 * U_int` while leaking `~26 m³/s`), and increasing weights 10× degrades `IC` and `phy`. Replacing soft normal wall penalties with smooth R-function transfinite interpolation guarantees $\mathbf{u} \cdot \hat{\mathbf{n}} \equiv 0$ on all walls and obstacles and exact normal speeds on openings by construction, while leaving tangential wall slip unconstrained so the network does not fight an unresolvable centimeter viscous boundary layer.

Create `training/hard_bc.py`:

```python
# SPDX-License-Identifier: Apache-2.0
"""Structural hard boundary condition layer for room walls, internal obstacles, windows, and doors."""

from typing import Sequence, Tuple
import torch
import torch.nn as nn


class HardWallOpeningVelocity(nn.Module):
    """Enforces exact no-penetration on solid walls/obstacles and exact normal velocities
    on windows/doors via smooth R-function distance fields (C^inf in the interior).
    """

    def __init__(
        self,
        bounds: Tuple[float, float, float, float, float, float],
        window_bounds: Sequence[Sequence[float]],
        door_bounds: Sequence[Sequence[float]],
        obstacle_bounds: Sequence[Sequence[float]],
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.register_buffer("bounds", torch.tensor(bounds, dtype=torch.float32))
        self.register_buffer(
            "win_bounds", torch.tensor(window_bounds, dtype=torch.float32)
        )  # (N_w, 6)
        self.register_buffer(
            "door_bounds", torch.tensor(door_bounds, dtype=torch.float32)
        )  # (N_d, 6)
        if len(obstacle_bounds) > 0:
            self.register_buffer(
                "obs_bounds", torch.tensor(obstacle_bounds, dtype=torch.float32)
            )
        else:
            self.register_buffer("obs_bounds", torch.empty((0, 6), dtype=torch.float32))
        self.eps = float(eps)

    def _box_exterior_dist(
        self, coords: torch.Tensor, box: torch.Tensor
    ) -> torch.Tensor:
        """Smooth Euclidean distance outside an axis-aligned box: shape (N, 1)."""
        x, y, z = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]
        dx = torch.relu(box[0] - x) + torch.relu(x - box[1])
        dy = torch.relu(box[2] - y) + torch.relu(y - box[3])
        dz = torch.relu(box[4] - z) + torch.relu(z - box[5])
        return torch.sqrt(dx * dx + dy * dy + dz * dz + self.eps) - (self.eps ** 0.5)

    def _opening_distances(self, coords: torch.Tensor) -> torch.Tensor:
        """Distance from each point to each opening patch: shape (N, N_win + N_door)."""
        all_openings = torch.cat([self.win_bounds, self.door_bounds], dim=0)
        dists = [
            self._box_exterior_dist(coords, all_openings[k])
            for k in range(all_openings.shape[0])
        ]
        return torch.cat(dists, dim=1)  # (N, M)

    def _solid_wall_distance(
        self, coords: torch.Tensor, d_open: torch.Tensor
    ) -> torch.Tensor:
        """Smooth distance to all solid walls and obstacles, excluding opening interiors."""
        x, y, z = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]
        b = self.bounds

        # X-min, X-max, Z-min (floor), Z-max (ceiling) carry no openings
        d_sides = [
            torch.clamp(x - b[0], min=0.0),
            torch.clamp(b[1] - x, min=0.0),
            torch.clamp(z - b[4], min=0.0),
            torch.clamp(b[5] - z, min=0.0),
        ]

        # Y-max wall (windows): points inside a window opening have perim_win > 0 so d_ymax_solid > 0
        in_win_x = torch.min(
            torch.relu(x.unsqueeze(1) - self.win_bounds[:, 0].view(1, -1, 1)),
            torch.relu(self.win_bounds[:, 1].view(1, -1, 1) - x.unsqueeze(1)),
        )
        in_win_z = torch.min(
            torch.relu(z.unsqueeze(1) - self.win_bounds[:, 4].view(1, -1, 1)),
            torch.relu(self.win_bounds[:, 5].view(1, -1, 1) - z.unsqueeze(1)),
        )
        perim_win = torch.max(torch.min(in_win_x, in_win_z), dim=1)[0]
        d_ymax_solid = torch.sqrt(
            torch.clamp(b[3] - y, min=0.0) ** 2 + perim_win ** 2 + self.eps
        ) - (self.eps ** 0.5)

        # Y-min wall (doors): points inside a door opening have perim_door > 0 so d_ymin_solid > 0
        in_door_x = torch.min(
            torch.relu(x.unsqueeze(1) - self.door_bounds[:, 0].view(1, -1, 1)),
            torch.relu(self.door_bounds[:, 1].view(1, -1, 1) - x.unsqueeze(1)),
        )
        in_door_z = torch.min(
            torch.relu(z.unsqueeze(1) - self.door_bounds[:, 4].view(1, -1, 1)),
            torch.relu(self.door_bounds[:, 5].view(1, -1, 1) - z.unsqueeze(1)),
        )
        perim_door = torch.max(torch.min(in_door_x, in_door_z), dim=1)[0]
        d_ymin_solid = torch.sqrt(
            torch.clamp(y - b[2], min=0.0) ** 2 + perim_door ** 2 + self.eps
        ) - (self.eps ** 0.5)

        all_solids = [*d_sides, d_ymax_solid, d_ymin_solid]
        for m in range(self.obs_bounds.shape[0]):
            all_solids.append(self._box_exterior_dist(coords, self.obs_bounds[m]))

        # Harmonic R-function combination: smooth in interior, vanishes iff any d_i == 0
        inv_sq_sum = sum(1.0 / (d * d + self.eps) for d in all_solids)
        return torch.rsqrt(inv_sq_sum)

    def forward(
        self,
        coords: torch.Tensor,
        raw_uvw: torch.Tensor,
        win_v_target: torch.Tensor,
        door_v_target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            coords: (N, 3) raw physical coordinates
            raw_uvw: (N, 3) unconstrained network velocity output
            win_v_target: (N, N_win) ramped window speeds (>= 0, inflow along -Y)
            door_v_target: (N, N_door) ramped door speeds (>= 0, outflow along -Y)
        Returns:
            (N, 3) velocity field satisfying exact wall no-penetration & opening targets.
        """
        d_open = self._opening_distances(coords)  # (N, M)
        d_solid = self._solid_wall_distance(coords, d_open)  # (N, 1)

        speeds = torch.cat([win_v_target, door_v_target], dim=1)  # (N, M)
        u_open = torch.zeros(
            (coords.shape[0], speeds.shape[1], 3),
            device=coords.device,
            dtype=coords.dtype,
        )
        u_open[:, :, 1] = -speeds  # inflow and outflow both point along -Y

        inv_open = 1.0 / (d_open + self.eps)  # (N, M)
        inv_solid = 1.0 / (d_solid + self.eps)  # (N, 1)
        denom = inv_solid + torch.sum(inv_open, dim=1, keepdim=True)  # (N, 1)

        w_open = (inv_open / denom).unsqueeze(-1)  # (N, M, 1)
        u_bc = torch.sum(w_open * u_open, dim=1)  # (N, 3)

        prod_open = torch.prod(d_open / (d_open + 1.0), dim=1, keepdim=True)
        interior_mask = (d_solid * prod_open) / (d_solid + prod_open + self.eps)

        return u_bc + interior_mask * raw_uvw
```

**Integration instructions for Trainers 11, 12, and 13a:**
1. Instantiate `hard_bc = HardWallOpeningVelocity(bounds, window_bounds, door_bounds, [list(b.bounds) for b in obstacle_bodies]).to(device)`.
2. Inside `forward(features)` (passing raw `coords`, `t`, `window_velocity`, `door_velocity`), compute `win_tgt = opening_target(window_velocity, t, tau_ramp, inlet_floor)` and `door_tgt = opening_target(door_velocity, t, tau_ramp, inlet_floor)`, then overwrite `out[:, 0:3] = hard_bc(coords, out[:, 0:3], win_tgt, door_tgt)`.
3. Keep `loss_walls_normal`, `loss_face_flux`, `loss_windows` (velocity), and `loss_doors` (velocity) logged as diagnostic metrics, but set their loss weights to `0.0` (or verify they evaluate to `~0.0`) because they are now satisfied identically. Retain `loss_walls_scalar` (zero normal scalar flux) and window scalar inlet/sealed conditions.

---

### Task 1.2: Analytical Box-Model Detrending for Scalars (`training/openings_physics.py`)
**Rationale (`TRAINING_FAILURE_MODES.md` §2.1, §2.5, §9.3; Ma et al. 2026 Sec. 2.1):** Because $S_c / c_{\text{ref}} \approx 4.9 \times 10^{-4}$ is $76\times$ smaller than the advective scale $\approx 3.7 \times 10^{-2}$, raw-field networks ignore `n_people` (`2–9%` response on `S4`) and drift in sealed rooms (`S3`). Decomposing each scalar into its exact well-mixed analytical trajectory $\phi_{\text{box}}(t)$ plus a zero-mean 3D perturbation $\Delta \phi_\theta(\mathbf{x}, t)$ makes the occupant source and ventilation decay exact at the room-mean level from iteration 0.

Add to `training/openings_physics.py`:

```python
def analytical_box_trajectory(
    t: torch.Tensor,
    phi_0_mean: torch.Tensor,
    phi_in: torch.Tensor,
    source_rate_mean: torch.Tensor,
    air_change_rate: torch.Tensor,
) -> torch.Tensor:
    """Closed-form solution to d(phi)/dt = S_bar + (Q/V)*(phi_in - phi), phi(0) = phi_0_mean.

    Uses a 3rd-order Taylor branch for small (Q/V)*t so sealed rooms (Q/V == 0) evaluate
    smoothly to phi_0_mean + source_rate_mean * t without 0/0 division.
    """
    lam = air_change_rate  # Q / V in 1/s, shape (N, 1)
    x = lam * t
    one_minus_exp_over_lam = torch.where(
        x.abs() > 1e-5,
        -torch.expm1(-x) / lam.clamp(min=1e-9),
        t * (1.0 - 0.5 * x + (x * x) / 6.0),
    )
    return phi_0_mean * torch.exp(-x) + (source_rate_mean + lam * phi_in) * one_minus_exp_over_lam
```

**Integration instructions for Trainers 11, 12, and 13b:**
1. Compute the initial probe averages per sample: `c0_mean = probes[0].mean(dim=1, keepdim=True)`, `T0_mean = probes[1].mean(dim=1, keepdim=True)`, `W0_mean = probe_humidity_ratio(probes[1], probes[2]).mean(dim=1, keepdim=True)`.
2. Compute room-averaged source rates from `people_sources(people, room_volume_m3)`:
   - `S_c_bar = rates.co2_ppm_s` (scalar/tensor in $\text{ppm/s}$)
   - `S_T_bar = rates.temperature_k_s` ($\text{K/s}$)
   - `S_W_bar = (rates.moisture_kg_s - condensation_kg_s) / (rho * room_volume_m3)` ($\text{kg/(kg}\cdot\text{s)}$)
3. Reconstruct physical scalars in `forward(...)`:
   ```python
   c_box = analytical_box_trajectory(t, c0_mean, ambient_co2, S_c_bar, ventilation)
   T_box = analytical_box_trajectory(t, T0_mean, inlet_temperature, S_T_bar, ventilation)
   W_box = analytical_box_trajectory(t, W0_mean, outdoor_ratio, S_W_bar, ventilation)

   c_phys = c_box + c_ref * raw_out[:, 4:5]
   T_phys = T_box + t_ref_scale * raw_out[:, 5:6]
   W_phys = W_box + humidity_ref * raw_out[:, 6:7]
   ```
4. Enforce `loss_bulk` as a **zero-mean perturbation constraint** on `raw_out[:, 4:7]` over `bulk_pts` (`torch.mean(raw_out_bulk[:, 4:7], dim=0) ** 2`), ensuring the neural perturbation $\Delta\phi_\theta$ never hijacks the room average.

---

### Task 1.3: Upgrade Backbone to RFF + Adaptive GELU `RFFTimeInducedMLP` & Cross-Stage Transfer
**Rationale (`TRAINING_FAILURE_MODES.md` §1.1, §5.2, §5.5; Botarelli et al. 2025 Sec. 6.2–6.3, 7.1; Ma et al. 2026 Sec. 2.1):** Plain `tanh` MLPs suffer from saturation and spectral bias near window jets, columns, and occupant plumes. Adding Random Fourier Features ($k=48$) on `(x, y, z)` and Adaptive GELU activations eliminates spectral bias while maintaining `layer_size=384` (the empirically verified MPS/GPU working-set sweet spot in §5.5).

Update `training/time_induced.py` and `training/decoupled_bundle.py`:

```python
# training/time_induced.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

TIME_COLUMN = 3


class AdaptiveGELU(nn.Module):
    """Trainable-slope Adaptive GELU (Jagtap et al. 2020; Botarelli et al. 2025)."""

    def __init__(self, init_a: float = 1.0) -> None:
        super().__init__()
        self.a = nn.Parameter(torch.tensor(float(init_a)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.a * x)


class RandomFourierEncoding(nn.Module):
    """Fixed Random Fourier Feature projection on normalized spatial coordinates (x, y, z)."""

    def __init__(self, coord_dim: int = 3, num_freqs: int = 48, sigma: float = 2.0) -> None:
        super().__init__()
        B = torch.randn(coord_dim, num_freqs) * float(sigma)
        self.register_buffer("B", B)
        self.out_dim = coord_dim + 2 * int(num_freqs)

    def forward(self, coords_norm: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * math.pi * (coords_norm @ self.B)
        return torch.cat([coords_norm, torch.sin(proj), torch.cos(proj)], dim=-1)


class RFFTimeInducedMLP(nn.Module):
    """RFF-encoded, Adaptive-GELU, FiLM-time-modulated MLP.
    Compatible with 40-input (Family 12) and 22-input (Family 13) layouts.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_layers: int = 6,
        layer_size: int = 384,
        code_dim: int = 64,
        num_rff: int = 48,
        rff_sigma: float = 2.0,
        time_column: int = TIME_COLUMN,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.num_layers = int(num_layers)
        self.layer_size = int(layer_size)
        self.code_dim = int(code_dim)
        self.time_column = int(time_column)

        self.rff = RandomFourierEncoding(coord_dim=3, num_freqs=num_rff, sigma=rff_sigma)
        backbone_in = self.rff.out_dim + (self.in_features - 4)

        self.time_net = nn.Sequential(
            nn.Linear(1, self.code_dim),
            AdaptiveGELU(),
            nn.Linear(self.code_dim, self.code_dim),
            AdaptiveGELU(),
        )
        self.layers = nn.ModuleList()
        self.films = nn.ModuleList()
        self.acts = nn.ModuleList()

        prev = backbone_in
        for _ in range(self.num_layers):
            self.layers.append(nn.Linear(prev, self.layer_size))
            self.films.append(nn.Linear(self.code_dim, 2 * self.layer_size))
            self.acts.append(AdaptiveGELU())
            prev = self.layer_size

        self.head = nn.Linear(self.layer_size, self.out_features)

    def forward(self, x: torch.Tensor, return_act_mean: bool = False):
        t = x[:, self.time_column : self.time_column + 1]
        xyz = x[:, 0:3]
        rest = torch.cat([x[:, 3 : self.time_column], x[:, self.time_column + 1 :]], dim=-1)

        h = torch.cat([self.rff(xyz), rest], dim=-1)
        z_t = self.time_net(t)

        act_abs_sum = 0.0
        for layer, film, act in zip(self.layers, self.films, self.acts):
            gamma, beta = film(z_t).chunk(2, dim=-1)
            h = act((1.0 + gamma) * layer(h) + beta)
            if return_act_mean:
                act_abs_sum = act_abs_sum + h.detach().abs().mean().item()

        out = self.head(h)
        if return_act_mean:
            return out, act_abs_sum / len(self.layers)
        return out
```

**Cross-Stage Transfer & Family 13 Wiring (`training/decoupled_bundle.py` & `13b_train_passive_scalars.py`):**
1. Update `build_stage` in `training/decoupled_bundle.py` to instantiate `RFFTimeInducedMLP` when `config.get("time_induced")` is present, storing `time_induced` inside `model_config` (§5.2).
2. In `13b_train_passive_scalars.py`, initialize `co2` and `humidity` networks from `flow` stage weights (copying `rff.B`, `time_net`, `layers`, `films`, and `acts`, while leaving the 1-channel `head` freshly initialized) so Stage 2 inherits spatial awareness of walls, obstacles, and jet shear layers (Botarelli et al. 2025, Sec. 7.1).
3. Ensure Stage 2 converts `%RH` probe columns to humidity ratio $W$ (`kg/kg`) via `relative_humidity_to_ratio_torch` *before* applying `feature_scaling` (§8, §9.4).

---

### Task 1.4: ReLoBraLo Dynamic Loss Balancing & Learning Rate Schedule
**Rationale (`TRAINING_FAILURE_MODES.md` §4.5, §4.6, §6.4; Botarelli et al. 2025 Sec. 5.2):** Manual static weights either allow PDE terms to crush `IC`/`bulk` or cause boundary terms to starve neighboring terms. Implement ReLoBraLo (`alpha=0.95`, `beta=0.99`, `tau=1.0`) across the active loss groups (`phy`, `ic`, `bulk`, `walls_scalar`, `win_scalar`, `sealed`), paired with exponential LR decay (`gamma=0.999947`) and explicit LR re-assertion at Stage 2 handover (§6.4).

```python
# training/loss_balancing.py
from typing import Dict
import torch


class ReLoBraLoBalancer:
    """Relative Loss Balancing with Random Lookback (Bischof & Kraus 2021; Botarelli et al. 2025)."""

    def __init__(
        self,
        keys: list[str],
        alpha: float = 0.95,
        beta: float = 0.99,
        temperature: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        self.keys = list(keys)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.temperature = float(temperature)
        self.eps = float(eps)
        self.weights: Dict[str, float] = {k: 1.0 for k in self.keys}
        self.prev_losses: Dict[str, float] | None = None
        self.init_losses: Dict[str, float] | None = None

    def update(self, raw_losses: Dict[str, torch.Tensor]) -> Dict[str, float]:
        vals = {k: float(raw_losses[k].detach().item()) for k in self.keys}
        if self.init_losses is None:
            self.init_losses = dict(vals)
            self.prev_losses = dict(vals)
            return dict(self.weights)

        # Short-term relative progress (current vs previous step)
        ratios_prev = {
            k: vals[k] / (self.prev_losses[k] * self.temperature + self.eps)
            for k in self.keys
        }
        max_prev = max(ratios_prev.values())
        exp_prev = {k: torch.exp(torch.tensor(ratios_prev[k] - max_prev)).item() for k in self.keys}
        sum_prev = sum(exp_prev.values()) + self.eps
        w_hat_prev = {k: len(self.keys) * exp_prev[k] / sum_prev for k in self.keys}

        # Long-term lookback relative progress (current vs initial step)
        ratios_init = {
            k: vals[k] / (self.init_losses[k] * self.temperature + self.eps)
            for k in self.keys
        }
        max_init = max(ratios_init.values())
        exp_init = {k: torch.exp(torch.tensor(ratios_init[k] - max_init)).item() for k in self.keys}
        sum_init = sum(exp_init.values()) + self.eps
        w_hat_init = {k: len(self.keys) * exp_init[k] / sum_init for k in self.keys}

        # Bernoulli random lookback draw
        rho = 1.0 if torch.rand(()).item() < self.beta else 0.0
        for k in self.keys:
            hist = rho * self.weights[k] + (1.0 - rho) * w_hat_init[k]
            self.weights[k] = self.alpha * hist + (1.0 - self.alpha) * w_hat_prev[k]

        self.prev_losses = dict(vals)
        return dict(self.weights)
```

---

## 2. Human-Readable Equations and Residuals

All equations are evaluated in physical units ($\mathbf{x} = (x, y, z)$ in $\text{m}$, $t \in [0, 300]\text{ s}$) and non-dimensionalized by fixed reference scales ($c_{\text{ref}} = 1000\text{ ppm}$, $T_{\text{ref}} = 5.0\text{ K}$, $W_{\text{ref}} = 0.002\text{ kg/kg}$).

### 2.1 Governing Partial Differential Equations ($\Omega \times (0, T]$)

1. **Incompressible Continuity:**
   $$\mathcal{R}_{\text{cont}} = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} + \frac{\partial w}{\partial z} = 0$$

2. **Navier–Stokes Momentum with Boussinesq Buoyancy:**
   $$\mathcal{R}_{\text{mom}, x} = \frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} + w\frac{\partial u}{\partial z} + \frac{1}{\rho}\frac{\partial p}{\partial x} - \nu\nabla^2 u = 0$$
   $$\mathcal{R}_{\text{mom}, y} = \frac{\partial v}{\partial t} + u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y} + w\frac{\partial v}{\partial z} + \frac{1}{\rho}\frac{\partial p}{\partial y} - \nu\nabla^2 v = 0$$
   $$\mathcal{R}_{\text{mom}, z} = \frac{\partial w}{\partial t} + u\frac{\partial w}{\partial x} + v\frac{\partial w}{\partial y} + w\frac{\partial w}{\partial z} + \frac{1}{\rho}\frac{\partial p}{\partial z} - \nu\nabla^2 w - \beta(T - T_{\text{amb}}) = 0$$
   *(Buoyancy sign check: when $T > T_{\text{amb}}$, $\partial_t w = +\beta(T - T_{\text{amb}}) > 0$, accelerating warm air upward along $+z$.)*

3. **Conservative Scalar Transport with Ventilation Exchange (`TRAINING_FAILURE_MODES.md` §2.1–§2.4):**
   With hard wall BCs eliminating boundary mass leaks ($\nabla \cdot \mathbf{u} \to 0$ globally), conservative flux form prevents unphysical scalar creation:
   $$\mathcal{R}_{\text{CO}_2} = \frac{1}{c_{\text{ref}}}\left[\frac{\partial c}{\partial t} + \mathbf{u}\cdot\nabla c + c(\nabla\cdot\mathbf{u}) - D\nabla^2 c - S_c(\mathbf{x}, n_{\text{people}}) - \frac{Q}{V}(c_{\text{amb}} - c)\right] = 0$$
   $$\mathcal{R}_{T} = \frac{1}{T_{\text{ref}}}\left[\frac{\partial T}{\partial t} + \mathbf{u}\cdot\nabla T + T(\nabla\cdot\mathbf{u}) - \alpha\nabla^2 T - S_T(\mathbf{x}, n_{\text{people}}) - \frac{Q}{V}(T_{\text{in}} - T)\right] = 0$$
   $$\mathcal{R}_{W} = \frac{1}{W_{\text{ref}}}\left[\frac{\partial W}{\partial t} + \mathbf{u}\cdot\nabla W + W(\nabla\cdot\mathbf{u}) - D_h\nabla^2 W - \frac{\dot{m}_{\text{gen}}(n_{\text{people}}) - \dot{m}_{\text{cond}}}{\rho V} - \frac{Q}{V}(W_{\text{out}} - W)\right] = 0$$
   *(Exchange sign check: when $c > c_{\text{amb}}$ and $S_c = 0$, $\partial_t c = -\frac{Q}{V}(c - c_{\text{amb}}) < 0$, decaying toward $c_{\text{amb}} = 420\text{ ppm}$.)*

### 2.2 Perturbation Form Under Box-Model Decomposition
Decomposing $\phi(\mathbf{x}, t) = \phi_{\text{box}}(t) + \phi_{\text{ref}}\,\Delta\phi_\theta(\mathbf{x}, t)$, where $\phi_{\text{box}}(t)$ solves $\frac{d\phi_{\text{box}}}{dt} = \bar{S}_\phi + \frac{Q}{V}(\phi_{\text{in}} - \phi_{\text{box}})$ with $\phi_{\text{box}}(0) = \bar{\phi}_{\text{probes}}$, transforms the $\text{CO}_2$ residual into:
$$\mathcal{R}_{\text{CO}_2} = \frac{\partial \Delta c_\theta}{\partial t} + \mathbf{u}\cdot\nabla(\Delta c_\theta) + \left(\frac{c_{\text{box}}(t)}{c_{\text{ref}}} + \Delta c_\theta\right)(\nabla\cdot\mathbf{u}) - D\nabla^2(\Delta c_\theta) - \frac{S_c(\mathbf{x}) - \bar{S}_c}{c_{\text{ref}}} + \frac{Q}{V}\Delta c_\theta = 0$$

### 2.3 Exact Boundary, Initial, and Macroscopic Constraints

- **Opening Mass Balance Identity (§2.6):**
  $$Q = \sum_{k=1}^{6} v_{\text{win}, k} A_{\text{win}, k}, \qquad v_{\text{door}, d} = (1 - \mathbb{I}_{\text{sealed}})\frac{Q}{A_{\text{door, total}}}$$
- **Opening Velocity Ramp (§3.3):**
  $$v_{\text{target}}(t) = \min(v, v_{\text{floor}}) + \big(v - \min(v, v_{\text{floor}})\big)\tanh\!\left(\frac{3t}{\tau_{\text{ramp}}}\right), \quad v_{\text{floor}} = 10^{-3}\text{ m/s}, \quad \tau_{\text{ramp}} = 0.05\text{ s}$$
- **Wall No-Penetration & Opening Velocity:**
  $$\mathbf{u}(\mathbf{x}, t) \cdot \hat{\mathbf{n}} \equiv 0 \;\;\forall \mathbf{x} \in \partial\Omega_{\text{wall}} \cup \partial\Omega_{\text{obs}}, \qquad \mathbf{u}(\mathbf{x}, t) \equiv (0, -v_{\text{target}}(t), 0) \;\;\forall \mathbf{x} \in \partial\Omega_{\text{open}}$$
- **Wall Zero Normal Scalar Flux (Adiabatic / Impermeable):**
  $$\mathcal{L}_{\text{wall, scalar}} = \mathbb{E}_{\partial\Omega_{\text{wall}} \cup \partial\Omega_{\text{obs}}}\left[\left(\frac{\nabla c \cdot \hat{\mathbf{n}}}{c_{\text{ref}}}\right)^2 + \left(\frac{\nabla T \cdot \hat{\mathbf{n}}}{T_{\text{ref}}}\right)^2 + \left(\frac{\nabla W \cdot \hat{\mathbf{n}}}{W_{\text{ref}}}\right)^2\right]$$
- **Window Scalar Inlet / Sealed Gate ($g_k = \frac{v_{\text{win}, k}}{v_{\text{win}, k} + v_{\text{gate}}}$):**
  $$\mathcal{L}_{\text{win, scalar}} = \sum_{\phi \in \{c, T, W\}} \mathbb{E}_{\partial\Omega_{\text{win}, k}}\left[g_k\left(\frac{\phi - \phi_{\text{in}, k}}{\phi_{\text{ref}}}\right)^2 + (1 - g_k)\left(\frac{\partial_y \phi}{\phi_{\text{ref}}}\right)^2\right]$$
- **Probe Initial Condition ($t = 0$, 9 probe points $\mathbf{x}_p$):**
  $$\mathcal{L}_{\text{IC}} = \frac{1}{9}\sum_{p=1}^9 \left[\left(\frac{c(\mathbf{x}_p, 0) - c_{\text{probe}, p}}{c_{\text{ref}}}\right)^2 + \left(\frac{T(\mathbf{x}_p, 0) - T_{\text{probe}, p}}{T_{\text{ref}}}\right)^2 + \left(\frac{W(\mathbf{x}_p, 0) - W_{\text{probe}, p}}{W_{\text{ref}}}\right)^2\right]$$
- **Zero-Mean Perturbation Conservation ($\forall t \in [0, 300]\text{ s}$ on $4^3$ deterministic lattice):**
  $$\mathcal{L}_{\text{bulk}} = \mathbb{E}_{t}\left[\big(\langle \Delta c_\theta(\cdot, t) \rangle_V\big)^2 + \big(\langle \Delta T_\theta(\cdot, t) \rangle_V\big)^2 + \big(\langle \Delta W_\theta(\cdot, t) \rangle_V\big)^2\right]$$

---

## 3. Mathematical Soundness Validation of Residuals in Code

Create and execute `pytest tests/test_residual_soundness.py` **before** launching any training run. This suite prevents sign inversions (§2.2), vacuous zero residuals (§7.4), broken autograd graphs (§8), and dimensional constant errors (§8).

```python
# tests/test_residual_soundness.py
import math
import torch
from training.openings_physics import (
    compute_mass_balance_residuals,
    relative_humidity_to_ratio,
    ratio_to_relative_humidity,
    analytical_box_trajectory,
    opening_target,
    G_PER_M3_PER_PPM,
)
from training.hard_bc import HardWallOpeningVelocity
from training.time_induced import RFFTimeInducedMLP


def test_non_solenoidal_manufactured_solution():
    """§7.4: Verify every PDE residual matches exact analytical derivatives on a
    non-divergence-free manufactured field (div(u) != 0) so vacuous zero residuals fail.
    """
    N = 128
    coords = torch.rand((N, 3), requires_grad=True) * 4.0 + 1.0
    t = torch.rand((N, 1), requires_grad=True) * 100.0
    x, y, z = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]

    # Manufactured fields with div(u) = 2x + 3y^2 + 4z^3 != 0
    u = x ** 2 + 0.5 * t
    v = y ** 3 - 0.2 * t
    w = z ** 4 + 0.1 * t
    p = 2.0 * x + 3.0 * y - 4.0 * z
    c = 500.0 + 10.0 * x * y + 2.0 * t
    T = 20.0 + 0.5 * y * z - 0.01 * t
    W = 0.008 + 1e-4 * x * z + 1e-6 * t
    out = torch.cat([u, v, w, p, c, T, W], dim=1)

    nu, rho, D, Dh, alpha = 1.5e-5, 1.2, 0.05, 0.05, 2.0e-5
    beta, t_amb = 0.033, 20.0
    c_ref, t_ref, w_ref = 1000.0, 5.0, 0.002
    vent = torch.full((N, 1), 0.01)
    c_amb = 420.0

    res = compute_mass_balance_residuals(
        coords=coords, t=t, out=out, nu=nu, rho=rho, D=D,
        humidity_diffusivity=Dh, ventilation=vent,
        outdoor_ratio=torch.full((N, 1), 0.006),
        moisture_generation_kg_s=0.0, condensation_kg_s=0.0,
        room_volume_m3=400.0, humidity_ref=w_ref,
        beta=beta, t_ambient=t_amb, alpha=alpha,
        t_ref=t_ref, c_ref=c_ref, co2_source_ppm_s=0.5,
        co2_exchange=c_amb, scalar_exchange=True,
    )

    expected_cont = 2.0 * x + 3.0 * (y ** 2) + 4.0 * (z ** 3)
    assert res["continuity"].abs().mean().item() > 1.0, "Continuity must not be identically zero"
    assert torch.allclose(res["continuity"], expected_cont, atol=1e-4)

    expected_mx = 0.5 + u * (2.0 * x) + (2.0 / rho) - nu * 2.0
    assert torch.allclose(res["momentum_x"], expected_mx, atol=1e-4)

    # Buoyancy sign check: -beta * (T - t_amb)
    expected_mz = 0.1 + w * (4.0 * (z ** 3)) + (-4.0 / rho) - nu * (12.0 * (z ** 2)) - beta * (T - t_amb)
    assert torch.allclose(res["momentum_z"], expected_mz, atol=1e-4)

    expected_co2 = (2.0 + u * (10.0 * y) + v * (10.0 * x) - 0.5 - 0.01 * (c_amb - c)) / c_ref
    assert torch.allclose(res["transport"], expected_co2, atol=1e-4)


def test_ventilation_exchange_sign_box_decay():
    """§2.2: Prove the exchange sign drives CO2 toward c_amb (decay when c > c_amb)."""
    N = 16
    coords = torch.rand((N, 3), requires_grad=True)
    t = torch.rand((N, 1), requires_grad=True)
    # Exact decay: c(0)=1500, c_amb=500, Q/V=0.01 -> dc/dt = -10 ppm/s
    c = 1500.0 - 10.0 * t
    out = torch.cat([
        torch.zeros((N, 4)),
        c,
        torch.full((N, 1), 20.0),
        torch.full((N, 1), 0.008),
    ], dim=1)
    res = compute_mass_balance_residuals(
        coords=coords, t=t, out=out, nu=1.5e-5, rho=1.2, D=0.05,
        humidity_diffusivity=0.05, ventilation=torch.full((N, 1), 0.01),
        outdoor_ratio=torch.full((N, 1), 0.008),
        moisture_generation_kg_s=0.0, condensation_kg_s=0.0,
        room_volume_m3=400.0, humidity_ref=0.002,
        beta=0.033, t_ambient=20.0, alpha=2e-5, t_ref=5.0, c_ref=1000.0,
        co2_source_ppm_s=0.0, co2_exchange=500.0, scalar_exchange=True,
    )
    assert res["transport"].abs().max().item() < 1e-6


def test_analytical_box_trajectory_ode_identity():
    """Verify analytical_box_trajectory satisfies d(phi)/dt == S + (Q/V)*(phi_in - phi)
    for both ventilated (lam > 0) and sealed (lam == 0) regimes.
    """
    for lam_val in [0.0, 1e-7, 0.008]:
        t = torch.linspace(0.0, 300.0, 50).unsqueeze(1).requires_grad_(True)
        phi_0 = torch.full_like(t, 600.0)
        phi_in = torch.full_like(t, 420.0)
        S = torch.full_like(t, 0.493)
        lam = torch.full_like(t, lam_val)

        phi = analytical_box_trajectory(t, phi_0, phi_in, S, lam)
        dphi_dt = torch.autograd.grad(phi.sum(), t)[0]
        ode_rhs = S + lam * (phi_in - phi)
        assert torch.allclose(dphi_dt, ode_rhs, atol=1e-5)


def test_hard_bc_exact_satisfaction():
    """§9.1: Verify HardWallOpeningVelocity enforces zero wall penetration & exact opening speeds."""
    bounds = (0.0, 10.0, 0.0, 9.0, 0.0, 3.0)
    win_bounds = [[1.0, 2.0, 8.99, 9.0, 1.0, 2.0]]
    door_bounds = [[4.0, 5.0, 0.0, 0.01, 0.0, 2.1]]
    obs_bounds = [[3.0, 3.5, 4.0, 4.5, 0.0, 3.0]]

    bc_layer = HardWallOpeningVelocity(bounds, win_bounds, door_bounds, obs_bounds)
    win_v = torch.tensor([[1.5]])
    door_v = torch.tensor([[0.75]])

    # Solid floor away from door -> velocity == 0
    p_floor = torch.tensor([[5.0, 5.0, 0.0]])
    u_floor = bc_layer(p_floor, torch.tensor([[3.0, -2.0, 1.0]]), win_v, door_v)
    assert torch.allclose(u_floor, torch.zeros_like(u_floor), atol=1e-4)

    # Solid obstacle face -> velocity == 0
    p_obs = torch.tensor([[3.0, 4.25, 1.5]])
    u_obs = bc_layer(p_obs, torch.tensor([[2.0, 2.0, -1.0]]), win_v, door_v)
    assert torch.allclose(u_obs, torch.zeros_like(u_obs), atol=1e-4)

    # Window center -> velocity == (0, -1.5, 0)
    p_win = torch.tensor([[1.5, 9.0, 1.5]])
    u_win = bc_layer(p_win, torch.tensor([[3.0, -2.0, 1.0]]), win_v, door_v)
    assert torch.allclose(u_win, torch.tensor([[0.0, -1.5, 0.0]]), atol=1e-4)

    # §3.3 Closed opening floor cap: velocity == 0 must stay identically 0
    t_zero = torch.zeros((1, 1))
    assert opening_target(torch.tensor([[0.0]]), t_zero, tau_ramp=0.05, floor=1e-3).item() == 0.0


def test_constants_and_psychrometrics():
    """§8: Guard against dimensional errors in CO2 unit conversion and %RH <-> W."""
    assert math.isclose(G_PER_M3_PER_PPM, (44.01 / 0.02405) * 1e-6, rel_tol=1e-6)
    for rh in [20.0, 50.0, 85.0]:
        for temp in [17.0, 25.0]:
            w = relative_humidity_to_ratio(rh, temp)
            rh_back = ratio_to_relative_humidity(w, temp)
            assert math.isclose(rh, rh_back, rel_tol=1e-5)


def test_rff_network_non_saturation():
    """§1.1: Ensure RFFTimeInducedMLP does not saturate at initialization."""
    net = RFFTimeInducedMLP(in_features=40, out_features=7, num_layers=6, layer_size=384)
    x = torch.empty((256, 40)).uniform_(-1.0, 1.0)
    out, act_mean = net(x, return_act_mean=True)
    assert out.shape == (256, 7)
    assert act_mean < 0.90, f"Network saturated at init: mean |act| = {act_mean:.3f}"
```

---

## 4. Plan to Validate Outputs and Training Runs in Code

Implement `scripts/validate_pipeline.py` to enforce the four-stage operational gate protocol (`TRAINING_FAILURE_MODES.md` §5, §6, §7, §8):

### Stage A: Pre-Flight & CLI Contract Checks (Before Launching Training)
1. **Entry-Point `--help` Sweep (§8):** Run `python <script> --help` on every script in `training/*.py`, `inference/*.py`, and `scripts/*.py`; fail immediately if any raises prior to parsing arguments.
2. **Smoke Run Isolation (§6.5):** For smoke runs, enforce `+run_date=smoke +output_subdir=<unique_stem> max_iters=2 evaluation.every=2`, reject `base_fraction=1.0`, and verify via `pgrep -f train_parametric_` that no live training process shares the target directory.
3. **Initialization Health (§1.1, §4.8):** On iteration 0, assert `mean(|activation|) < 0.90`, `raw_phy > 0.0`, and $\left|\text{Weighted Total} - \sum_k w_k \cdot \text{raw}_k\right| < 10^{-5}$.

### Stage B: In-Training Memory & Checkpoint Hygiene (Every `snapshot_every` Iterations)
1. **MPS Unified Memory Release (§6.8):** Execute `gc.collect()` and `torch.mps.empty_cache()` before and after spawning subprocess audits (`--resolution 16 --chunk 2048`) to prevent Metal buffer cache swap.
2. **Checkpoint Contract Verification (§5.1–§5.4, §6.4):** Verify that `checkpoint["model_config"]` records `activation`, `num_layers`, `layer_size`, `time_induced`, `scalar_form`, `input_scale`, and `output_scale`, that the output directory stem includes the model family name, and that `optimizer.param_groups[0]["lr"]` equals the stage's configured LR after `optimizer.load_state_dict`.
3. **Subprocess Diagnostics (§7.5):** On any failed audit invocation, print the child exit code and last 4 lines of `stderr`.

### Stage C: Post-Training Completion & Quarantine Checks (Before Grading)
1. **Completion Check (§6.2):** Verify `model_final.pth` exists, `pgrep -f train_parametric_` returns empty, and the final row of `loss_history.csv` reaches `max_iters` (splitting the CSV wherever iteration counts reset if multiple launches concatenated, §6.6).
2. **Tree-vs-Metadata Quarantine (§6.1):** Compare all keys in `checkpoint["model_config"]` and `extra_metadata` against the current codebase schema; quarantine any checkpoint predating current physics flags rather than fine-tuning it.

### Stage D: Physical & Scenario Response Audit (`35 × 35 × 35` Grid = `42,875` Nodes)
Never judge convergence from the training loss curve alone (§7.7). Run `scripts/equation_audit.py --balanced` and `scripts/compare_to_measurements.py` across paired scenarios:

| Gate | Physical Property | Test Scenario | Pass Criterion & Physical Unit Guard (§7.2, §7.3) |
| :--- | :--- | :--- | :--- |
| **A1 / A2** | Continuity & Momentum RMS | Balanced open (`v_door = 0.5 m/s`) | Report dimensionless ratio AND physical RMS ($\text{s}^{-1}$, $\text{m/s}^2$) |
| **V1 / V2** | Wall normal & tangential speed | Balanced open (`v_door = 0.5 m/s`) | Max normal speed $\le 0.05\,U_{\text{int}}$ (`0.0` via Hard BC); tangential $\le 0.30\,U_{\text{int}}$ |
| **V5 / V6** | Opening flux match & envelope leak | Balanced open (`v_door = 0.5 m/s`) | $\lvert Q_{\text{win}} - Q_{\text{door}} \rvert / Q_{\text{win}} \le 0.05$; net envelope leak $\le 0.10\,Q_{\text{win}}$ |
| **V7** | Temporal responsiveness | Balanced open (`0 -> 300 s`, `c_0 = 1500 ppm`) | Room mean $\Delta \bar{c} \ge 50\text{ ppm}$ decaying toward $c_{\text{amb}} = 420\text{ ppm}$ |
| **S1 / S2** | Probe IC & bulk consistency | `t = 0`, 9 probe coordinates | Probe MAE $\le 4\%$ of range; interior mean within probe `[min, max]` envelope |
| **S3** | Zero-occupant conservation | Sealed (`v = 0`), `n_people = 0`, `300 s` | $\lvert \bar{c}(300) - \bar{c}(0) \rvert \le 15\text{ ppm}$ ($\le 0.05\text{ ppm/s}$ drift floor) |
| **S4** | Occupant generation rate | Sealed (`v = 0`), `n_people = 40` vs `0` | $\frac{\Delta \bar{c}_{40} - \Delta \bar{c}_0}{300\text{ s}}$ within $\pm 15\%$ of theoretical $0.493\text{ ppm/s}$ |
| **Adapter** | Serving parity | Trainer snapshot vs inference client | Max pointwise discrepancy $\le 10^{-3}\text{ ppm}$ and $\le 10^{-4}\text{ K}$ across all $42,875$ nodes |