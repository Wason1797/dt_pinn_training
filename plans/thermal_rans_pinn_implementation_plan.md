# Thermal RANS PINN — Execution & Implementation Plan

Target codebase: `training/rans_train.py` (architecture baseline: `fourier_mlp_v3`, 382,788 params).  
Objective: Extend the data-free 3D room airflow RANS PINN to predict local temperature $T \in [10, 40]\text{ }^\circ\text{C}$ and capture thermal buoyancy (mixed/natural convection) across low-to-moderate indoor air speeds ($0\text{--}5\text{ m/s}$), driven by live readings from the 9 room sensor stations.

---

## 1. System Contract: Inputs, Outputs & Sensor Mapping

To keep the network compact, fast on MPS/CUDA, and consistent with the existing parametric surrogate design, the model expands from **10 inputs $\to$ 12 inputs** and **4 outputs $\to$ 5 outputs**.

### 1.1 Network Input Vector `(N, 12)`
$$\mathbf{z}_{\text{in}} = [\tilde{x}, \tilde{y}, \tilde{z}, \tau, \mu_1, \mu_2, \mu_3, \mu_4, \mu_5, \mu_6, \theta_{\text{in}}, \theta_{\text{room}}]$$

| Index | Symbol | Physical Meaning | Range | Fourier Lift? |
| :--- | :--- | :--- | :--- | :--- |
| `0..2` | $\tilde{x}, \tilde{y}, \tilde{z}$ | Non-dimensional spatial coordinates $(\mathbf{x} - \mathbf{x}_c)/L_{\text{ref}}$ | $\approx [-1, 1]$ | **Yes** (64 freqs) |
| `3` | $\tau$ | Local time within current window | $[0, 1]$ | No (linear) |
| `4..9` | $\mu_1 \dots \mu_6$ | Active window speed fractions ($u_{\text{win},k} / u_{\max}$) | $[0, 1]^6$ | No (linear) |
| `10` | $\theta_{\text{in}}$ | Dimensionless incoming window air temperature | $[0, 1]$ | No (linear) |
| `11` | $\theta_{\text{room}}$ | Dimensionless bulk/ambient room temperature | $[0, 1]$ | No (linear) |

### 1.2 Network Output Vector `(N, 5)`
$$\mathbf{z}_{\text{out}} = [\tilde{u}, \tilde{v}, \tilde{w}, \tilde{p}, \theta]$$
* **Physical Velocity:** $\mathbf{u} = U_{\text{ref}} \cdot \psi(\mu) \cdot \ell(\mathbf{x}) \cdot \text{raw\_uvw}$ ($\text{m/s}$)
* **Physical Pressure:** $p = \rho U_{\text{ref}}^2 \cdot \tilde{p}$ ($\text{Pa}$)
* **Physical Temperature:** $T = T_{\min} + \Delta T_{\text{span}} \cdot \theta = 10.0 + 30.0 \cdot \theta$ ($^\circ\text{C}$), **unmasked** by $\ell(\mathbf{x})$ or $\psi(\mu)$.

### 1.3 Live Digital Twin Mapping (9 Sensor Stations)
Do **not** pre-interpolate the 9 stations onto a 3D mesh via Kriging/IDW before querying or training. Let the PDE perform physical advection-diffusion interpolation:
1. **During Training:** Purely parametric and data-free. Sample $(\theta_{\text{in}}, \theta_{\text{room}}) \in [0, 1]^2$ alongside $\mu \in [0, 1]^6$ via an 8D Sobol sequence.
2. **During Live Inference (Room 130):**
   * Compute $\theta_{\text{room}} = \text{clip}\left(\frac{\bar{T}_{\text{interior/doors}} - 10.0}{30.0}, 0.0, 1.0\right)$ from the spatial average of interior/door stations (or room centre derived value).
   * Compute $\theta_{\text{in}} = \text{clip}\left(\frac{\bar{T}_{\text{open\_windows}} - 10.0}{30.0}, 0.0, 1.0\right)$ from stations `W1`–`W6` at currently open windows.
3. **During Validation / Optional Fine-Tuning:** Evaluate $\theta(\mathbf{x}_s)$ directly at the 9 exact 3D station coordinates $\mathbf{x}_s \in \mathbb{R}^{9 \times 3}$ to compute sensor MAE (or an optional sparse assimilation loss $L_{\text{stations}}$).

---

## 2. Governing Equations & Non-Dimensional Residuals

### 2.1 Scales & Constants ($10\text{ }^\circ\text{C} \to 40\text{ }^\circ\text{C}$)
With $T_{\min} = 10\text{ }^\circ\text{C}$, $T_{\max} = 40\text{ }^\circ\text{C}$, $\Delta T_{\text{span}} = 30\text{ K}$, and reference air temperature $T_0 = 25\text{ }^\circ\text{C} = 298.15\text{ K}$:
* Thermal expansion coefficient: $\beta = \frac{1}{T_0} \approx 3.354 \times 10^{-3}\text{ K}^{-1}$
* Molecular Prandtl number: $Pr = 0.71$
* Turbulent Prandtl number (indoor RANS Reynolds analogy): $Pr_t = 0.85$
* Global Richardson / Archimedes number ($L_{\text{ref}} = 7.7359\text{ m}$, $U_{\text{ref}} = 12.5101\text{ m/s}$):
  $$Ri_0 = \frac{g \beta \Delta T_{\text{span}} L_{\text{ref}}}{U_{\text{ref}}^2} \approx 0.0488$$
  *(Note: At low window speeds $u \approx 0.05\text{--}0.5\text{ m/s}$, local velocity $\tilde{u} \sim 0.004\text{--}0.04$, making the local Richardson number $Ri_0 / \tilde{u}^2 \sim 30\text{--}3000$, so buoyancy strongly governs vertical plume deflection.)*

### 2.2 Turbulent Thermal Diffusivity
Reuses the existing differentiable Chen–Xu `eddy_viscosity` ($\tilde{\nu}_t$):
$$\tilde{\alpha}_{\text{eff}}(\mathbf{x}) = \frac{1}{Re_0 Pr} + \frac{\tilde{\nu}_t(\mathbf{x})}{Pr_t}$$

### 2.3 Updated $z$-Momentum Residual (Oberbeck–Boussinesq)
Only the vertical ($i = z$, index `2`) component of `momentum_residual()` changes, subtracting buoyancy relative to the room's baseline $\theta_{\text{room}}$:
$$R_{\text{mom},z} = \left[ \frac{1}{\Delta \tau}\frac{\partial \tilde{w}}{\partial \tau} + \tilde{u}_j \frac{\partial \tilde{w}}{\partial \tilde{x}_j} + \frac{1}{2}\tilde{w}\frac{\partial \tilde{u}_j}{\partial \tilde{x}_j} + \frac{\partial \tilde{p}}{\partial \tilde{z}} - 2\frac{\partial \tilde{\nu}_{\text{eff}}}{\partial \tilde{x}_j}\tilde{S}_{zj} - \tilde{\nu}_{\text{eff}}\left(\nabla^2 \tilde{w} + \frac{\partial (\nabla \cdot \tilde{\mathbf{u}})}{\partial \tilde{z}}\right) \right] - Ri_0 (\theta - \theta_{\text{room}})$$

### 2.4 New Energy Transport Residual (`energy`)
Written in skew-symmetric advection form (centered on $\theta - \theta_{\text{room}}$ so non-zero $\nabla \cdot \tilde{\mathbf{u}}$ mid-training cannot inject artificial thermal energy) with full variable-diffusivity product rule $-\nabla \cdot (\tilde{\alpha}_{\text{eff}} \nabla \theta)$:
$$R_{\text{energy}} = \frac{1}{\Delta \tau}\frac{\partial \theta}{\partial \tau} + \tilde{u}_j \frac{\partial \theta}{\partial \tilde{x}_j} + \frac{1}{2}(\theta - \theta_{\text{room}})\frac{\partial \tilde{u}_j}{\partial \tilde{x}_j} - \frac{\partial \tilde{\alpha}_{\text{eff}}}{\partial \tilde{x}_j}\frac{\partial \theta}{\partial \tilde{x}_j} - \tilde{\alpha}_{\text{eff}} \frac{\partial^2 \theta}{\partial \tilde{x}_j^2} = 0$$
*(Omit $\frac{1}{\Delta \tau}\frac{\partial \theta}{\partial \tau}$ in Stage 4 steady state.)*

### 2.5 Thermal Boundary & Initial Conditions
1. **Active Inlets (`windows_T`):** Incoming jet carries $\theta_{\text{in}}$ where windows are open, smoothly relaxing to $\theta_{\text{room}}$ if a specific window is completely shut ($\mu_k = 0$):
   $$R_{\text{win},T} = \theta - \left( \gamma_k \theta_{\text{in}} + (1 - \gamma_k)\theta_{\text{room}} \right), \quad \gamma_k = \tanh\left(\frac{\mu_k \cdot g(\tau)}{0.02}\right)$$
2. **Doors (`doors`, 5th column):** Zero normal thermal gradient on outflow ($\frac{\partial \theta}{\partial n_{\text{out}}} = 0$), appended directly to `door_residual` with `DOOR_GRAD_SCALE = 0.05`:
   $$R_{\text{door}} = \left[\tilde{p}, \; 0.05 \frac{\partial \tilde{u}}{\partial n_{\text{out}}}, \; 0.05 \frac{\partial \tilde{v}}{\partial n_{\text{out}}}, \; 0.05 \frac{\partial \tilde{w}}{\partial n_{\text{out}}}, \; 0.05 \frac{\partial \theta}{\partial n_{\text{out}}}\right]$$
3. **Walls & Sealed Panes (`walls_T`):** Weakly isothermal wall surface condition at the room bulk temperature ($\theta = \theta_{\text{room}}$) evaluated on the two sealed panes plus sampled near-wall surface nodes (`d_wall < 0.04 m`). Avoids noisy STL triangle normal differentiation.
4. **Initial Condition (`ic_T`):**
   * Stage 1 (`window 1`): $\theta(\tau=0) - \theta_{\text{room}} = 0$ (room starts at uniform $\theta_{\text{room}}$).
   * Stages 2–3 (`windows 2–3`): $\theta(\tau=0) - \theta_{\text{prev}}(\tau=1) = 0$ from the frozen `previous_model`.

---

## 3. Code Modifications in `training/rans_train.py`

### Phase A: Configuration & Reference Scales
Update `RunConfig`, `Scales`, and `reference_scales()` to carry thermal constants and $Ri_0$.

```python
# In RunConfig:
    # thermal physics (10 C to 40 C)
    t_min: float = 10.0
    t_max: float = 40.0
    t_ref_kelvin: float = 298.15  # 25 C reference for beta = 1 / T_0
    gravity: float = 9.81
    pr_laminar: float = 0.71
    pr_turbulent: float = 0.85
    # loss balancing floors for thermal keys
    floor_energy: float = 2.0
    floor_windows_t: float = 4.0
    floor_walls_t: float = 1.0
    points_walls: int = 1600
```

```python
# In Scales:
    t_min: float = 10.0
    t_span: float = 30.0
    ri_0: float = 0.0488
    pr_laminar: float = 0.71
    pr_turbulent: float = 0.85

# In reference_scales(geometry, u_max, nu, window_edges, ...):
    t_span = float(t_max - t_min)
    beta_thermal = 1.0 / float(t_ref_kelvin)
    ri_0 = float(gravity) * beta_thermal * t_span * l_ref / (u_ref ** 2)
```

---

### Phase B: Network Architecture & Warm-Start Adapter
Bump `MODEL_ARCH = "fourier_mlp_v4_thermal"`. Add a bounded temperature head (`[-0.05, 1.05]` range via scaled Sigmoid) so early random weights cannot produce extreme temperatures that destabilize $z$-momentum via buoyancy.

```python
MODEL_ARCH = "fourier_mlp_v4_thermal"


class FourierMLP(nn.Module):
    """(N, 12) -> (N, 5): [u~, v~, w~, p~, theta]. Spatial Fourier lift only."""

    def __init__(
        self,
        in_features: int = 12,
        out_features: int = 5,
        n_f: int = 64,
        width: int = 256,
        layers: int = 6,
        fourier_spatial: float = 3.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(int(seed))
        self.spatial_dims = 3
        self.param_dims = int(in_features) - self.spatial_dims  # 9 (tau + 6 mu + 2 theta)
        frequencies = (
            torch.rand(self.spatial_dims, n_f, generator=generator) * 2.0 - 1.0
        ) * fourier_spatial
        self.frequencies = nn.Parameter(frequencies)

        self.encoded_width = 2 * int(n_f) + self.param_dims  # 128 + 9 = 137
        self.first = nn.Linear(self.encoded_width, width)
        self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(layers - 1))
        self.activations = nn.ModuleList(AdaptiveGELU(width) for _ in range(layers))
        self.velocity = nn.Linear(width, 3)
        self.pressure = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 1))
        self.temperature = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 1))

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_f = int(n_f)
        self.width = int(width)
        self.layers = int(layers)

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        angle = 2.0 * math.pi * (features[:, : self.spatial_dims] @ self.frequencies)
        return torch.cat(
            [torch.sin(angle), torch.cos(angle), features[:, self.spatial_dims :]],
            dim=-1,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.activations[0](self.first(self.encode(features)))
        for index, linear in enumerate(self.hidden):
            hidden = self.activations[index + 1](linear(hidden))
        # Structural bound [-0.05, 1.05]: prevents runaway buoyancy spikes early in training
        # while keeping gradients non-zero at 0.0 (10 C) and 1.0 (40 C).
        theta = 1.10 * torch.sigmoid(self.temperature(hidden)) - 0.05
        return torch.cat([self.velocity(hidden), self.pressure(hidden), theta], dim=-1)
```

#### Warm-Starting from Your Existing `fourier_mlp_v3` Checkpoint
Add a migration branch to `warm_start_from()` so you do not lose your 32,000-step airflow solution:

```python
def load_v3_into_v4_thermal(model: FourierMLP, v3_state: Mapping[str, torch.Tensor]) -> None:
    """Copy trained 10-input airflow weights into 12-input thermal-airflow network."""
    own = model.state_dict()
    for key, tensor in v3_state.items():
        if key == "first.weight":
            # Copy the 135 existing columns (128 Fourier + tau + 6 mu); zero-init the 2 theta columns
            own[key][:, :135].copy_(tensor)
            own[key][:, 135:].zero_()
        elif key in own and own[key].shape == tensor.shape:
            own[key].copy_(tensor)
    model.load_state_dict(own)
```

---

### Phase C: `Field` & Autograd (`evaluate()`)
Extend `Field` and `evaluate()` so thermal derivatives are computed **only** when requested (5 extra backward passes on interior points; 1 on doors; 0 on windows/walls/IC/slabs).

```python
@dataclass
class Field:
    coords: torch.Tensor
    uvw: torch.Tensor
    pressure: torch.Tensor
    theta: torch.Tensor                      # (N, 1) dimensionless temperature in [0, 1]
    theta_room: torch.Tensor                 # (N, 1) baseline room temperature from features[:, 11:12]
    jacobian: torch.Tensor | None
    laplacian: torch.Tensor | None
    grad_theta: torch.Tensor | None          # (N, 3) d theta / d x_j~
    lap_theta: torch.Tensor | None           # (N, 1) sum_j d2 theta / d x_j~2
    mask: torch.Tensor
    wall_distance: torch.Tensor
    tau: torch.Tensor | None = None
    du_dtau: torch.Tensor | None = None
    dtheta_dtau: torch.Tensor | None = None  # (N, 1) d theta / d tau
```

Inside `evaluate()`:
```python
    theta = raw[:, 4:5]  # NOT masked by ell or quiescent_gate
    theta_room = linked[:, 11:12]

    grad_theta = None
    lap_theta = None
    if need_jacobian:
        grad_theta = torch.autograd.grad(
            theta.sum(), x_tilde, create_graph=True, retain_graph=True
        )[0]
    if need_laplacian and grad_theta is not None:
        lap_theta = sum(
            torch.autograd.grad(
                grad_theta[:, j].sum(), x_tilde, create_graph=True, retain_graph=True
            )[0][:, j : j + 1]
            for j in range(3)
        )

    dtheta_dtau = None
    if transient:
        dtheta_dtau = torch.autograd.grad(
            theta.sum(), tau, create_graph=True, retain_graph=True
        )[0]
```

---

### Phase D: Updated Momentum, Energy & Boundary Residuals

```python
def _effective_diffusivity(
    field: Field, scales: Scales, nu_floor: float = 0.0
) -> torch.Tensor:
    """(N, 1) dimensionless thermal diffusivity: 1/(Re_0 * Pr) + nu_t / Pr_t."""
    turbulence = eddy_viscosity(
        field.uvw, field.wall_distance, scales.h_room, scales.l_ref
    )
    laminar_nu = max(1.0 / scales.re_0, float(nu_floor))
    alpha_laminar = laminar_nu / float(scales.pr_laminar)
    return alpha_laminar + (turbulence / float(scales.pr_turbulent))


def energy_residual(
    uvw: torch.Tensor,
    theta: torch.Tensor,
    theta_room: torch.Tensor,
    coords: torch.Tensor,
    alpha_eff: torch.Tensor,
    dt_tau: float | None = None,
    dtheta_dtau: torch.Tensor | None = None,
    jac: torch.Tensor | None = None,
    grad_theta: torch.Tensor | None = None,
    lap_theta: torch.Tensor | None = None,
) -> torch.Tensor:
    """R_energy (N, 1): skew-symmetric turbulent advection-diffusion of temperature."""
    if dt_tau is not None and dtheta_dtau is None:
        raise ValueError("dt_tau without dtheta_dtau in transient energy residual")
    if grad_theta is None:
        grad_theta = torch.autograd.grad(
            theta.sum(), coords, create_graph=True, retain_graph=True
        )[0]
    if lap_theta is None:
        lap_theta = sum(
            torch.autograd.grad(
                grad_theta[:, j].sum(), coords, create_graph=True, retain_graph=True
            )[0][:, j : j + 1]
            for j in range(3)
        )
    if jac is None:
        jac = jacobian(uvw, coords)

    divergence = jac.diagonal(dim1=1, dim2=2).sum(dim=1, keepdim=True)
    # Skew-symmetric scalar advection centered on theta_room
    advection = (uvw * grad_theta).sum(dim=1, keepdim=True) + 0.5 * (
        theta - theta_room
    ) * divergence

    if alpha_eff.requires_grad:
        alpha_grad = torch.autograd.grad(
            alpha_eff.sum(), coords, create_graph=True, retain_graph=True
        )[0]
    else:
        alpha_grad = torch.zeros_like(coords)

    diffusion = -(alpha_grad * grad_theta).sum(dim=1, keepdim=True) - alpha_eff * lap_theta
    residual = advection + diffusion
    if dt_tau is not None and dtheta_dtau is not None:
        residual = residual + dtheta_dtau / float(dt_tau)
    return residual
```

In `momentum_residual()`, add optional buoyancy parameters `(theta=None, theta_room=None, ri_0=0.0)`:
```python
    if theta is not None and theta_room is not None and float(ri_0) != 0.0:
        buoyancy_z = float(ri_0) * (theta - theta_room).reshape(-1)
        # Subtract buoyancy from z-momentum (index 2)
        buoyancy = torch.stack(
            [torch.zeros_like(buoyancy_z), torch.zeros_like(buoyancy_z), buoyancy_z],
            dim=1,
        )
        residual = residual - buoyancy
```

In `door_residual()`, append the normal thermal gradient as column 5:
```python
def door_residual(field: Field, outward: torch.Tensor) -> torch.Tensor:
    """R_door (N, 5) = [p~, 0.05 * (grad u~).n_out, 0.05 * (grad theta).n_out]."""
    if field.jacobian is None or field.grad_theta is None:
        raise ValueError("door_residual needs need_jacobian=True")
    normal = outward.reshape(-1, 3)
    du_dn = (field.jacobian * normal.unsqueeze(1)).sum(dim=-1)          # (N, 3)
    dtheta_dn = (field.grad_theta * normal).sum(dim=-1, keepdim=True)   # (N, 1)
    return torch.cat(
        [field.pressure, DOOR_GRAD_SCALE * du_dn, DOOR_GRAD_SCALE * dtheta_dn], dim=1
    )
```

In `boundary_residuals()`, add the thermal window, wall, and IC terms:
```python
    # 1. Window thermal target: active windows inject theta_in; shut windows sit at theta_room
    theta_in_win = batch.windows[..., 10:11].reshape(-1, 1)
    theta_room_win = batch.windows[..., 11:12].reshape(-1, 1)
    drive = mu_rows.gather(1, window_index.reshape(-1, 1))
    gate_win = torch.tanh((drive * ramp) / QUIESCENT_DELTA)
    target_theta_win = gate_win * theta_in_win + (1.0 - gate_win) * theta_room_win
    residuals["windows_t"] = window_field.theta - target_theta_win

    # 2. Walls & sealed panes thermal BC: weakly isothermal at theta_room
    if batch.walls is not None and len(batch.walls) > 0:
        wall_field = evaluate(
            model, mask_module, batch.walls, scales, False,
            need_jacobian=False, need_laplacian=False,
        )
        residuals["walls_t"] = wall_field.theta - wall_field.theta_room

    # 3. Initial condition for temperature: Stage 1 starts at theta_room; Stages 2-3 match frozen prev
    if stage.transient and batch.initial is not None and batch.previous_theta is not None:
        residuals["ic_t"] = ic_field.theta - batch.previous_theta
```

---

### Phase E: Low-Speed & Thermal Parameter Sampling (`sample_parameters`)
Because Room 130 frequently operates at very low speeds ($0.01\text{--}0.10\text{ m/s}$, i.e., $\mu \in [0.002, 0.02]$) where buoyancy dominates, lower the sparse-row speed floor from `0.2` to `0.01` using log-uniform sampling, and expand Sobol from 6D to 8D:

```python
def sample_parameters(n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, 8) in [0, 1]^8: [mu_1..mu_6, theta_in, theta_room]."""
    n_sobol = int(round(0.70 * n))
    n_sparse = int(round(0.20 * n))
    n_anchor = n - n_sobol - n_sparse
    n_high = 1 if n >= 4 else 0
    if n >= 3:
        n_anchor = max(1, n_anchor)
        n_sparse = max(1, n_sparse)
        n_sobol = max(0, n - n_sparse - n_anchor - n_high)

    engine = torch.quasirandom.SobolEngine(
        dimension=8, scramble=True, seed=int(rng.integers(0, 2**31 - 1))
    )
    sobol = (
        engine.draw(n_sobol).numpy().astype(np.float64) if n_sobol else np.zeros((0, 8))
    )

    sparse = np.zeros((n_sparse, 8))
    for row in range(n_sparse):
        active = 1 if row % 2 == 0 else int(rng.integers(2, 4))
        chosen = rng.choice(6, size=active, replace=False)
        # Log-uniform in [0.01, 1.0] (~0.05 m/s to 5.0 m/s) to cover buoyancy-dominated low speeds
        sparse[row, chosen] = np.exp(rng.uniform(np.log(0.01), 0.0, size=active))
        sparse[row, 6:8] = rng.random(2)

    # Quiescent anchor: all windows closed (mu = 0), isothermal room (theta_in == theta_room)
    anchor = np.zeros((n_anchor, 8))
    if n_anchor > 0:
        t_amb = rng.random((n_anchor, 1))
        anchor[:, 6:8] = np.repeat(t_amb, 2, axis=1)

    high = np.zeros((n_high, 8), dtype=np.float64)
    if n_high > 0:
        high[:, :6] = rng.uniform(0.80, 1.00, size=(n_high, 6))
        high[:, 6:8] = rng.random((n_high, 2))

    out = np.concatenate([sobol, sparse, anchor, high])[:n]
    rng.shuffle(out, axis=0)
    return out
```

#### Wall Surface Point Sampler (No STL Normals Needed)
Pre-extract near-wall grid nodes once in `main()` right after building `fluid`:
```python
def wall_surface_pool(grid: DistanceGrid, bounds: Sequence[float], band: float = 0.045) -> np.ndarray:
    """(M, 3) metres: grid nodes hugging interior walls (|d_wall| <= band) inside the room bbox."""
    near = grid.values <= float(band)
    idx = np.argwhere(near)
    pts = np.asarray(grid.origin) + idx * np.asarray(grid.spacing)
    b = np.asarray(bounds, dtype=float)
    inside_box = (
        (pts[:, 0] >= b[0]) & (pts[:, 0] <= b[1])
        & (pts[:, 1] >= b[2]) & (pts[:, 1] <= b[3])
        & (pts[:, 2] >= b[4]) & (pts[:, 2] <= b[5])
    )
    return pts[inside_box]
```
In `make_batch()`, sample `cfg.points_walls` from this pool (filtering out open inlet/door boxes) plus the 400 `closed_points` on `window_0` and `window_7`, and store them in `batch.walls`.

---

### Phase F: Loss Reduction, Balancing & VTU Snapshot Export
1. Update `LOSS_KEYS`:
   ```python
   LOSS_KEYS: Tuple[LossKey, ...] = (
       "momentum_x", "momentum_y", "momentum_z", "continuity", "energy",
       "windows", "windows_t", "doors", "walls_t",
       "flux", "slab_flux", "door_flux", "sealed", "ic", "ic_t",
   )
   ```
2. In `scalar_losses()`:
   ```python
   if "energy" in residuals:
       losses["energy"] = residuals["energy"].pow(2).mean()
   if "windows_t" in residuals:
       losses["windows_t"] = residuals["windows_t"].pow(2).mean()
   if "walls_t" in residuals:
       losses["walls_t"] = residuals["walls_t"].pow(2).mean()
   if stage.transient and "ic_t" in residuals:
       losses["ic_t"] = residuals["ic_t"].abs().mean()
   ```
3. In `export_snapshot()`, write physical Celsius to ParaView `.vtu`:
   ```python
   theta = field.theta.detach().cpu().numpy().ravel()
   cloud["temperature_dimless"] = theta
   cloud["temperature_c"] = scales.t_min + scales.t_span * theta
   ```

---

## 4. Verification & Testing Plan

Execute verification in four strict gates before launching a full 32,000-step production run:

### Gate 1: Float64 Analytical Manufactured-Solution Unit Test (`tests/test_thermal_equations.py`)
Run in `torch.float64` on CPU (matching your existing equation gates):
1. Define smooth analytical fields on $\tilde{\mathbf{x}} \in [-0.5, 0.5]^3$:
   * $\tilde{\mathbf{u}} = [\sin(\pi \tilde{x})\cos(\pi \tilde{y}), -\cos(\pi \tilde{x})\sin(\pi \tilde{y}), 0.2 \sin(\pi \tilde{z})]$
   * $\theta = 0.4 + 0.3 \cos(\pi \tilde{x})\sin(\pi \tilde{y})\cos(\pi \tilde{z}) + 0.1 \tau$, $\theta_{\text{room}} = 0.4$
   * $\tilde{\alpha}_{\text{eff}} = 0.02 + 0.01 \tilde{x}^2$
2. Compute exact analytical $R_{\text{energy}}$ via SymPy or closed-form derivatives and assert `torch.max(torch.abs(R_autograd - R_exact)) < 1e-11`.
3. Assert `momentum_residual(..., theta=theta, theta_room=theta_room, ri_0=0.0488)[:, 2]` differs from `ri_0=0.0` by `-0.0488 * (theta - theta_room)` to `< 1e-13`.

### Gate 2: Smoke Contract & Warm-Start Test
Run:
```bash
.venv/bin/python training/rans_train.py --smoke --tag thermal_smoke
```
Verify:
* All 4 stages run 10 iterations on MPS/CUDA in `float32` with zero NaNs (especially checking `FluidMask` on `sealed` panes and `walls_t`).
* `loss_history.csv` logs all 15 keys (`L_energy`, `L_windows_t`, `L_walls_t`, `L_ic_t`).
* `.vtu` file exports `temperature_c` within `[8.5, 41.5]` °C.
* Test `--warm-start outputs/2026-12-14/rans_ns_finetune/model_final.pth` and verify step-0 airflow audit `A1` and `A7` remain $\approx 0.98$ immediately upon loading!

### Gate 3: Automated Consistency Audits (`A11` – `A13` in `audit_field()`)
Append three data-free physical thermal gates to `audit_field()` and `audit.json`:

| Audit Key | Test Configuration | Physical Requirement | Pass Target |
| :--- | :--- | :--- | :--- |
| **`A11_thermal_bounds_violation`** | 3,000 interior points tested across 5 pairs of $(\theta_{\text{in}}, \theta_{\text{room}})$ | **Maximum Principle:** No interior point can be colder than $\min(\theta_{\text{in}}, \theta_{\text{room}})$ or hotter than $\max(\theta_{\text{in}}, \theta_{\text{room}})$ when no internal heat source exists. Measures `max(0, min_bound - theta, theta - max_bound)` in °C. | $< 0.3\text{ }^\circ\text{C}$ |
| **`A12_isothermal_drift`** | Compare velocity field at $\theta_{\text{in}}=\theta_{\text{room}}=0.2$ ($16\text{ }^\circ\text{C}$) vs. $\theta_{\text{in}}=\theta_{\text{room}}=0.8$ ($34\text{ }^\circ\text{C}$) at $\mu = 0.5$ | **Zero-Buoyancy Invariance:** An isothermal room has $\theta - \theta_{\text{room}} = 0$ everywhere, so buoyancy vanishes and velocity must not drift with absolute temperature. | RMS $\Delta \mathbf{u} / \text{RMS } \mathbf{u} < 0.03$; $\max |\theta - \theta_{\text{room}}| < 0.02$ |
| **`A13_buoyancy_sign`** | Single window open at low speed ($\mu_2 = 0.08 \implies 0.4\text{ m/s}$), probed $1.5\text{ m}$ inward along jet cone; compare cold jet ($10\text{ }^\circ\text{C}$ into $25\text{ }^\circ\text{C}$ room) vs. hot jet ($40\text{ }^\circ\text{C}$ into $25\text{ }^\circ\text{C}$ room) | **Archimedes Plume Direction:** Warm jet must deflect upward relative to cold jet ($\langle w_{\text{hot}} \rangle - \langle w_{\text{cold}} \rangle > 0$). | $\Delta \bar{w} > +0.02\text{ m/s}$ (`1.0` pass / `0.0` fail) |

### Gate 4: 9-Station Digital Twin Holdout Check
Create `scripts/eval_stations.py` containing the `(x, y, z)` coordinates of `Station-W1..W6`, `Station-D1..D2`, and `room centre`:
1. Feed a logged snapshot from Room 130 (e.g., $\bar{T}_{\text{room}} = 21.5\text{ }^\circ\text{C}$, window speeds $0.01\text{--}0.09\text{ m/s}$, window temperatures $20.8\text{--}21.9\text{ }^\circ\text{C}$).
2. Query the PINN at all 9 station coordinates in $< 5\text{ ms}$.
3. Verify predicted station temperatures match measured station temperatures within **MAE $< 0.5\text{ }^\circ\text{C}$** and predicted interior speeds stay within the observed $0.01\text{--}0.10\text{ m/s}$ natural/mixed-convection envelope.

---

## 5. Recommended Training Schedule (Warm-Started)

Because `load_v3_into_v4_thermal()` preserves your trained velocity and pressure features from `rans_ns_finetune/model_final.pth`, you can cut the schedule from 32,000 steps to **20,000 steps** (~19 hours on MPS, or ~3–4 hours on CUDA):

1. **Stage 1 (`[0, 15] s`, coarse 6,150 pts):** `6,000` steps at `lr = 5e-4` (lets the new `temperature` head warm up without blowing up the pre-trained velocity weights; note `lr` is `5e-4` rather than `1e-3` to protect warm-started layers).
2. **Stage 2 (`[15, 75] s`, coarse 6,150 pts):** `4,000` steps at `lr = 3e-4`.
3. **Stage 3 (`[75, 300] s`, fine 10,250 pts + RAR):** `4,000` steps at `lr = 3e-4` (update `score_points` in RAR to include `+ residuals["energy"].detach().abs()` so anchors also cluster along sharp thermal plume edges!).
4. **Stage 4 (`steady t = 300 s`, fine 10,250 pts + RAR):** `6,000` steps at `lr = 3e-4`.