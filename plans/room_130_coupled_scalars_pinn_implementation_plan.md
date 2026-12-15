# Room 130 Digital Twin: Coupled $\text{CO}_2$, Moisture & Thermal PINN Implementation Guide

## 1. Executive Summary & Architectural Contract

This document provides an execution-ready blueprint to implement `training/train_scalars_pinn.py`, importing and reusing the geometry, distance grids, sampling utilities, and trained airflow backbone from `training/train_rans_temperature.py`.

### Core Architectural Decisions
1. **Frozen Airflow Backbone (`fourier_mlp_v4_thermal`):** The pre-trained RANS model is loaded in `.eval().requires_grad_(False)` mode to supply 3D airflow velocity $\mathbf{u}_{\text{flow}}$ and eddy viscosity $\nu_t$. Its internal temperature prediction is **discarded** during PDE residual evaluation; instead, temperature $T$ is re-solved from scratch alongside $\text{CO}_2$ and moisture so all three fields honor the live 9-sensor initial state and internal occupant heat generation.
2. **Conserved Scalar Formulation:** The network solves transient 3D Convection-Diffusion-Reaction (CDR) PDEs over a $T_{\text{ref}} = 300\text{ s}$ (5-minute) horizon for three conserved/transportable variables:
   * $C_{\text{dry}}$: Water-vapor-corrected dry-air $\text{CO}_2$ mole fraction ($\text{ppm}$)
   * $x_{\text{H}_2\text{O}}$: Water-vapor mole fraction (dimensionless, $\text{mol}/\text{mol}$)
   * $T$: Air temperature ($^\circ\text{C}$)
   Relative humidity $RH(\mathbf{x}, t) \in [0, 100]\%$ and virtual temperature $T_v(\mathbf{x}, t)$ ($\text{K}$) are recovered algebraically via Magnus-Tetens at inference and inside the buoyancy coupling loop.
3. **Static Spot-Based Occupant Model ($N_{\text{people}} \in \{0, \dots, 40\}$):**
   * $M_{\max} = 40$ known static seating/standing spots $\{\mathbf{x}_{\text{spot}, k}\}_{k=1}^{40}$ are defined inside the fluid domain (excluding walls and pillars).
   * In each training scenario (and live rollout), $N_{\text{people}} \in \{0, \dots, 40\}$ active spots are randomly selected without replacement. Each active person acts as a compact volumetric Gaussian kernel centered at their breathing/plume height ($\sigma_{xy} \approx 0.35\text{ m}, \sigma_z \approx 0.30\text{ m}$), normalized numerically over `fluid_voxels` so total room injection equals $N_{\text{people}} \cdot \dot{q}_\phi$.
   * **Important Network Input Contract:** Individual spot coordinates are **not** passed into the neural network; the network receives only the normalized scalar headcount $N_{\text{people}}^* = N_{\text{people}} / 40.0$, learning the expected spatial plume distribution while the PDE residual enforces exact spot-level sources.
4. **Exact STL Geometry & Coordinate Alignment:** All dimensions, patch planes, normals, reference scales, and grids are imported directly from `train_rans_temperature.py`:
   * **6 Active Windows (`inlets`):** Located on $y = 8.836\text{ m}$, inward normal $(0, -1, 0)$, total area $10.5522\text{ m}^2$.
   * **2 Doors (`doors`):** Located on $y = 0.095\text{ m}$, outward normal $(0, -1, 0)$, total area $4.2176\text{ m}^2$.
   * **2 Sealed Panes (`closed_windows`):** `window_0` and `window_7`, zero velocity, zero scalar mass flux, Robin thermal BC.
   * **Reference Scales:** $L_{\text{ref}} = 7.7359\text{ m}$, $U_{\text{ref}} = 12.5101\text{ m/s}$, $u_{\max} = 5.0\text{ m/s}$, $Re_0 = 6.409 \times 10^6$, $Pr = 0.71$, $Pr_t = 0.85$, $Sc_t = 0.70$, $T \in [10.0, 40.0]\text{ }^\circ\text{C}$.

---

## 2. File Structure & Integration Map

Create `training/train_scalars_pinn.py` alongside `training/train_rans_temperature.py`. Reuse the following symbols verbatim via import:

```python
from training.train_rans_temperature import (
    AdaptiveGELU,
    DistanceGrid,
    FluidMask,
    FourierMLP,
    Geometry,
    Grids,
    LossBalancer,
    Patch,
    Scales,
    assert_patch_is_open,
    batch_geometry,
    build_grids,
    dtype_for,
    eddy_viscosity,
    evaluate as evaluate_flow,
    fluid_seeds,
    fluid_voxels,
    frame_weight,
    frame_weight_rows,
    load_checkpoint,
    load_geometry,
    load_grids,
    refine_by_residual,
    reference_scales,
    resolve_device,
    sample_interior,
    sample_patch,
    save_grids,
    wall_surface_pool,
)
```

---

## 3. Step-by-Step Implementation Plan

### Step 1: Physical Constants, Scales & Occupant Source Rates

Define a dedicated `ScalarConfig` dataclass and physical constants consistent with `train_rans_temperature.py`:

| Parameter | Symbol | Value | Units / Notes |
| --- | --- | --- | --- |
| Forecast Horizon | $T_{\text{ref}}$ | `300.0` | $\text{s}$ (5 minutes; $\tilde{t} = t / T_{\text{ref}} \in [0, 1]$) |
| Reference Length | $L_{\text{ref}}$ | `scales.l_ref` (`7.7359`) | $\text{m}$ (from `reference_scales`) |
| Max Occupants | $N_{\max}$ | `40` | Integer $N_{\text{people}} \in \{0, \dots, 40\}$ |
| Atmospheric Pressure | $P_{\text{atm}}$ | `1013.25` | $\text{hPa}$ |
| Air Density / Specific Heat | $\rho, c_p$ | `1.204`, `1005.0` | $\text{kg/m}^3$, $\text{J/(kg}\cdot\text{K)}$ |
| $\text{CO}_2$ Reference Scales | $C_{\text{ref}}, \Delta C_{\text{ref}}$ | `420.0`, `1000.0` | $\text{ppm}$ ($\hat{C}^* = (\hat{C}_{\text{dry}} - 420)/1000$) |
| Moisture Reference Scales | $x_{\text{ref}}, \Delta x_{\text{ref}}$ | `0.010`, `0.015` | $\text{mol/mol}$ ($\hat{x}^* = (\hat{x}_{\text{H}_2\text{O}} - 0.010)/0.015$) |
| Temperature Reference Scales | $T_{\text{min}}, \Delta T_{\text{span}}$ | `10.0`, `30.0` | $^\circ\text{C}$ ($\hat{T}^* = (\hat{T} - 10.0)/30.0$, matches `train_rans_temperature.py`) |
| Molecular Diffusivities | $D_{m,\text{CO}_2}, D_{m,\text{H}_2\text{O}}, \alpha_m$ | `1.60e-5`, `2.42e-5`, `2.13e-5` | $\text{m}^2/\text{s}$ ($\alpha_m = \nu / Pr$) |
| Turbulent Schmidt / Prandtl | $Sc_t, Pr_t$ | `0.70`, `0.85` | Dimensionless |
| Per-Person $\text{CO}_2$ Rate | $\dot{q}_{\text{CO}_2}$ | `5.5` | $\text{ppm}\cdot\text{m}^3/\text{s}$ ($\approx 0.0055\text{ L/s}$ pure $\text{CO}_2$ at $1.15\text{ met}$) |
| Per-Person Sensible Heat | $\dot{Q}_{\text{sens}}$ | `70.0` | $\text{W/person} \implies \dot{q}_T = \dot{Q}_{\text{sens}} / (\rho c_p) \approx 0.05785\text{ K}\cdot\text{m}^3/\text{s}$ |
| Per-Person Moisture Rate | $\dot{m}_{\text{H}_2\text{O}}$ | `50.0` | $\text{g/(h}\cdot\text{person)} \implies \dot{q}_{\text{H}_2\text{O}} = \frac{\dot{m}_{\text{H}_2\text{O}}/3600}{1000 \cdot M_{\text{H}_2\text{O}}} \cdot \frac{R T_0}{P_{\text{atm}}} \approx 1.88 \times 10^{-5}\text{ m}^3/\text{s}$ |
| Wall Convective Coefficient | $h_{\text{wall}}$ | `4.0` | $\text{W/(m}^2\cdot\text{K)} \implies \gamma_{\text{wall}} = h_{\text{wall}} / (\rho c_p) \approx 3.306 \times 10^{-3}\text{ m/s}$ |

---

### Step 2: Static 40-Spot Occupancy Registry & Volumetric Kernel

Implement `OccupancySpotField` to map a randomly sampled subset of $N_{\text{people}} \in \{0, \dots, 40\}$ known room spots into exact volumetric sources $S_C, S_x, S_T$ without passing spot coordinates into the network:

1. **Known 40 Spots (`spots_xyz` of shape `(40, 3)`):**
   * Define 40 realistic seated/standing coordinates inside the Room 130 interior floorplan (e.g., 5 rows $\times$ 8 desks spanning $x \in [1.5, 14.0]\text{ m}$, $y \in [1.5, 7.8]\text{ m}$, at breathing/plume release height $z = 1.20\text{ m}$), filtered against `fluid_voxels` and minimum wall distance $d_{\text{wall}} \ge 0.45\text{ m}$ so no spot sits inside a pillar or wall.
2. **Precomputed Per-Spot Normalization (`spot_norm_volumes` of shape `(40,)`):**
   * Each spot $k$ has an unnormalized Gaussian plume kernel:
     $$g_k(\mathbf{x}) = \exp\left(-\frac{(x - x_k)^2 + (y - y_k)^2}{2\sigma_{xy}^2} - \frac{(z - z_k)^2}{2\sigma_z^2}\right), \qquad \sigma_{xy} = 0.35\text{ m},\; \sigma_z = 0.30\text{ m}$$
   * At startup, integrate each $g_k(\mathbf{x})$ over all `fluid_voxels` ($V_{\text{cell}} = \Delta x \Delta y \Delta z$) to obtain $Z_k = \sum_{\mathbf{x}_v \in \Omega_{\text{fluid}}} g_k(\mathbf{x}_v) V_{\text{cell}}$ ($\text{m}^3$). Thus $\int_\Omega \frac{g_k(\mathbf{x})}{Z_k}\,dV = 1.000$ even if a spot sits near a pillar or table.
3. **Batch Source Evaluation:**
   * For scenario $b$ in a batch of $B$ scenarios, draw $N_b \in \{0, \dots, 40\}$ and sample $N_b$ distinct indices $\mathcal{I}_b \subset \{0, \dots, 39\}$ (encoded as a binary mask $\mathbf{m} \in \{0, 1\}^{B \times 40}$ with $\sum_k m_{b,k} = N_b$).
   * At query point $\mathbf{x}$ belonging to scenario $b$:
     $$\psi_{\text{occ}}(\mathbf{x}, \mathbf{m}_b) = \sum_{k=1}^{40} m_{b,k} \frac{g_k(\mathbf{x})}{Z_k} \quad [\text{m}^{-3}], \qquad \int_\Omega \psi_{\text{occ}}(\mathbf{x}, \mathbf{m}_b)\,dV = N_b$$
   * Volumetric source rates at $\mathbf{x}$:
     $$S_C(\mathbf{x}) = \dot{q}_{\text{CO}_2} \psi_{\text{occ}}, \qquad S_x(\mathbf{x}) = \dot{q}_{\text{H}_2\text{O}} \psi_{\text{occ}}, \qquad S_T(\mathbf{x}) = \dot{q}_T \psi_{\text{occ}}$$

```python
class OccupancySpotField(nn.Module):
    """Static 40-spot occupant source generator with exact fluid-volume normalization."""

    def __init__(
        self,
        spots_m: np.ndarray,
        grid: DistanceGrid,
        fluid: np.ndarray,
        sigma_xy: float = 0.35,
        sigma_z: float = 0.30,
    ) -> None:
        super().__init__()
        spots = np.asarray(spots_m, dtype=np.float64)  # (40, 3)
        if spots.shape != (40, 3):
            raise ValueError(f"Expected (40, 3) spots, got {spots.shape}")

        # Numerical volume integral over fluid voxels so every spot integrates to 1.0
        voxels = np.argwhere(fluid)
        centres = np.asarray(grid.origin) + voxels * np.asarray(grid.spacing)  # (Nv, 3)
        cell_vol = float(np.prod(grid.spacing))
        diff = centres[:, None, :] - spots[None, :, :]  # (Nv, 40, 3)
        d_xy2 = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2
        d_z2 = diff[:, :, 2] ** 2
        kernels = np.exp(-0.5 * d_xy2 / (sigma_xy**2) - 0.5 * d_z2 / (sigma_z**2))
        norm_volumes = kernels.sum(axis=0) * cell_vol  # (40,) in m^3

        self.register_buffer("spots", torch.as_tensor(spots, dtype=torch.float32))
        self.register_buffer(
            "inv_norm_vol", torch.as_tensor(1.0 / norm_volumes, dtype=torch.float32)
        )
        self.inv_2sig_xy2 = 0.5 / (sigma_xy**2)
        self.inv_2sig_z2 = 0.5 / (sigma_z**2)

    def density(self, coords_m: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
        """
        coords_m: (N, 3) in metres
        active_mask: (N, 40) binary {0, 1} mask for each point's scenario
        returns psi_occ: (N, 1) in m^-3, integrating over fluid volume to N_people
        """
        diff = coords_m.unsqueeze(1) - self.spots.to(coords_m.dtype).unsqueeze(0)  # (N, 40, 3)
        g = torch.exp(
            -(diff[..., 0] ** 2 + diff[..., 1] ** 2) * self.inv_2sig_xy2
            - (diff[..., 2] ** 2) * self.inv_2sig_z2
        )
        weighted = g * self.inv_norm_vol.to(coords_m.dtype).unsqueeze(0) * active_mask
        return weighted.sum(dim=1, keepdim=True)
```

---

### Step 3: Module A — Thermodynamic Conversions & 9-Sensor Analytical $t=0$ Field

Implement psychrometric helpers (usable in both NumPy for live preprocessing and PyTorch for differentiable PDE coupling) and the analytical 9-sensor $t=0$ field reconstructor aligned with the STL room coordinates ($y_{\text{win}} = 8.836\text{ m}$, $y_{\text{door}} = 0.095\text{ m}$):

1. **Magnus-Tetens Conversions:**
   $$p_{\text{sat}}(T) = 6.1094 \exp\left(\frac{17.625\,T}{T + 243.04}\right)\;[\text{hPa}], \qquad x_{\text{H}_2\text{O}} = \frac{(RH/100)\,p_{\text{sat}}(T)}{P_{\text{atm}}}$$
   $$C_{\text{dry}} = \frac{C_{\text{wet}}}{1 - x_{\text{H}_2\text{O}}}, \qquad RH = 100 \cdot \frac{x_{\text{H}_2\text{O}}\,P_{\text{atm}}}{p_{\text{sat}}(T)}, \qquad T_v = (T + 273.15)\big(1 + 0.378\,x_{\text{H}_2\text{O}}\big)$$

2. **Analytical $t=0$ Basis Function $\Phi_0(\mathbf{x}; \boldsymbol{\eta})$:**
   Define $y_{\text{dist}} = y_{\text{win}} - y \in [0, L_y']$ where $y_{\text{win}} = 8.836\text{ m}$ and $L_y' = y_{\text{win}} - y_{\text{door}} = 8.741\text{ m}$, and $z \in [z_{\min}, z_{\max}]$ with $H = z_{\max} - z_{\min} = 3.136\text{ m}$:
   $$\Phi_0(x, y, z; \boldsymbol{\eta}) = \beta_0 + \beta_1 \tilde{x} + \left(\sum_{j=1}^{6} w_j \exp\left(-\frac{(x - x_{W,j})^2}{2\ell_x^2}\right)\right) e^{-y_{\text{dist}} / L_{\text{mix}}} + \phi_y(y_{\text{dist}})\left(\alpha_0 + \alpha_1 \tilde{x}\right) + \alpha_2 \sin\left(\frac{\pi y_{\text{dist}}}{L_y'}\right) + \alpha_z \left[\cos\left(\frac{\pi (z_w - z_{\min})}{H}\right) - \cos\left(\frac{\pi (z - z_{\min})}{H}\right)\right]$$
   where $\phi_y(y_{\text{dist}}) = \frac{1}{2}\big(1 - \cos(\pi y_{\text{dist}} / L_y')\big)$, $\tilde{x} = (x - x_c)/L_{\text{ref}}$, and $L_{\text{mix}} = 0.4 L_y'$.
   * **Why PyTorch-Differentiable Analytical $\Phi_0$ Matters:** Because the trial function is $\hat{\phi}(\mathbf{x}, \tilde{t}) = \phi_0(\mathbf{x}) + (1 - e^{-2\tilde{t}})\Delta\phi_{\text{ref}}\mathcal{N}_{\theta,\phi}$, computing $\nabla \hat{\phi}$ and $\nabla^2 \hat{\phi}$ in the PDE residual automatically differentiates through $\phi_0(\mathbf{x})$ as well. Evaluating $\phi_0(\mathbf{x})$ inside the PyTorch forward pass guarantees exact derivatives of the initial field with zero truncation error.

```python
def magnus_psat_hpa(temp_c: torch.Tensor) -> torch.Tensor:
    return 6.1094 * torch.exp((17.625 * temp_c) / (temp_c + 243.04))


def rh_to_xh2o(temp_c: torch.Tensor, rh_pct: torch.Tensor, p_atm: float = 1013.25) -> torch.Tensor:
    return (rh_pct / 100.0) * magnus_psat_hpa(temp_c) / float(p_atm)


def xh2o_to_rh(temp_c: torch.Tensor, x_h2o: torch.Tensor, p_atm: float = 1013.25) -> torch.Tensor:
    return (100.0 * x_h2o * float(p_atm) / magnus_psat_hpa(temp_c)).clamp(0.0, 100.0)


def virtual_temp_kelvin(temp_c: torch.Tensor, x_h2o: torch.Tensor) -> torch.Tensor:
    return (temp_c + 273.15) * (1.0 + 0.378 * x_h2o)
```

---

### Step 4: Frozen Flow Backbone & Buoyancy/Turbulence Coupling

Wrap the trained `fourier_mlp_v4_thermal` model to supply detached airflow velocity $\mathbf{u}_{\text{flow}}$ and eddy viscosity $\nu_t$ at any 3D query coordinate:

```python
class FrozenFlowBackbone:
    """Evaluates pre-trained fourier_mlp_v4_thermal as a frozen, detached flow/turbulence provider."""

    def __init__(self, checkpoint_path: Path, device: str) -> None:
        self.model, self.mask_module, _, _ = load_checkpoint(checkpoint_path, device=device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.device = device
        self.dtype = dtype_for(device)

    def query(
        self,
        x_tilde: torch.Tensor,
        mu: torch.Tensor,
        theta_in: torch.Tensor,
        theta_room: torch.Tensor,
        scales: Scales,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Queries frozen airflow at steady/asymptotic state (tau = 1.0).
        Returns detached physical tensors:
          u_flow_ms: (N, 3) in m/s
          nu_t_m2s:  (N, 1) in m^2/s
          shear_z2:  (N, 1) = (du/dz)^2 + (dv/dz)^2 in s^-2 for Richardson damping
        """
        n = x_tilde.shape[0]
        tau_one = torch.ones((n, 1), device=self.device, dtype=self.dtype)
        features = torch.cat([x_tilde.detach(), tau_one, mu, theta_in, theta_room], dim=-1)
        with torch.enable_grad():
            field = evaluate_flow(
                self.model,
                self.mask_module,
                features,
                scales,
                transient=False,
                need_jacobian=True,
                need_laplacian=False,
            )
            u_flow_ms = field.uvw * float(scales.u_ref)
            nu_t_dimless = eddy_viscosity(
                field.uvw, field.wall_distance, scales.h_room, scales.l_ref
            )
            nu_t_m2s = nu_t_dimless * float(scales.u_ref * scales.l_ref)
            # d u_i / d z = (U_ref / L_ref) * d u_i~ / d z~
            scale_uz = float(scales.u_ref / scales.l_ref)
            du_dz = field.jacobian[:, 0, 2:3] * scale_uz
            dv_dz = field.jacobian[:, 1, 2:3] * scale_uz
            shear_z2 = du_dz**2 + dv_dz**2
        return u_flow_ms.detach(), nu_t_m2s.detach(), shear_z2.detach()
```

#### Coupled Velocity & Anisotropic Diffusivities
Using the **newly predicted** $\hat{T}(\mathbf{x}, \tilde{t})$ and $\hat{x}_{\text{H}_2\text{O}}(\mathbf{x}, \tilde{t})$:
1. **Virtual Temperature & Buoyancy Drift:**
   $$\hat{T}_v(\mathbf{x}, \tilde{t}) = (\hat{T} + 273.15)(1 + 0.378\,\hat{x}_{\text{H}_2\text{O}}), \qquad \bar{T}_v = \text{mean}_{\text{scenario}}(\hat{T}_v)$$
   $$w_{\text{buoy}}(\mathbf{x}) = c_b \sqrt{g\,\ell_b\,\left|\frac{\hat{T}_v - \bar{T}_v}{\bar{T}_v}\right|} \cdot \text{sign}\big(\hat{T}_v - \bar{T}_v\big), \qquad c_b = 0.35,\; \ell_b = 0.5\text{ m}$$
   $$\mathbf{u}_{\text{total}}(\mathbf{x}) = \big(u_{\text{flow}},\; v_{\text{flow}},\; w_{\text{flow}} + w_{\text{buoy}}\big)$$
2. **Occupancy-Augmented Turbulent Diffusivity & Richardson Vertical Damping:**
   When windows are shut ($\boldsymbol{\mu} = \mathbf{0}$), `quiescent_gate` sets $\mathbf{u}_{\text{flow}} = \mathbf{0}$ and $\nu_t \to 0$. Adding a plume-mixing floor $D_{\text{occ}}(N_{\text{people}}) = 0.008 \cdot (N_{\text{people}} / 40.0)^{1/3}\;\text{m}^2/\text{s}$ prevents unphysical stagnation spikes in occupied closed rooms:
   $$D_{\text{eff},\parallel}^{(C)} = D_{m,\text{CO}_2} + \frac{\nu_t}{Sc_t} + D_{\text{occ}}, \qquad D_{\text{eff},\parallel}^{(x)} = D_{m,\text{H}_2\text{O}} + \frac{\nu_t}{Sc_t} + D_{\text{occ}}, \qquad \alpha_{\text{eff},\parallel}^{(T)} = \frac{\nu}{Pr} + \frac{\nu_t}{Pr_t} + D_{\text{occ}}$$
   $$Ri(\mathbf{x}) = \frac{(g / \bar{T}_v)(\partial \hat{T}_v / \partial z)}{(\partial u_{\text{flow}}/\partial z)^2 + (\partial v_{\text{flow}}/\partial z)^2 + 10^{-4}}, \qquad D_{\text{eff},z}^{(\phi)} = \frac{D_{\text{eff},\parallel}^{(\phi)}}{1 + 5.0 \max(0, Ri(\mathbf{x}))}$$

---

### Step 5: Hard-Constrained Conditioned RFF-MLP (`ConditionedScalarsRFFMLP`)

#### Input Vector Specification ($\mathbb{R}^{186}$)
1. **Anisotropic Spatial RFF ($\mathbb{R}^{96}$):**
   $$\gamma(\tilde{\mathbf{x}}) = \big[\sin(2\pi \tilde{\mathbf{x}}\mathbf{B}),\; \cos(2\pi \tilde{\mathbf{x}}\mathbf{B})\big], \qquad \mathbf{B} \in \mathbb{R}^{3 \times 48} \sim \mathcal{N}\big(\mathbf{0},\, \text{diag}(1.5^2, 1.5^2, 0.5^2)\big)$$
   *(Fixed buffer, not trainable, preserving sharp horizontal jet/plume resolution while keeping vertical profiles smooth.)*
2. **Scenario Conditioning Vector $\boldsymbol{\xi} \in \mathbb{R}^{90}$:**
   * $\tilde{t} = t / 300.0 \in [0, 1]$ (1)
   * $N_{\text{people}}^* = N_{\text{people}} / 40.0 \in [0, 1]$ (1) — **scalar count only; spot coordinates are never passed**
   * $\mathbf{v}_{\text{vent}}^* \in \mathbb{R}^8$: 6 window speed fractions $\mu_1\dots\mu_6$, normalized total ventilation flow $Q^* = Q_{\text{in}} / Q_{\text{ref}}$, and mean window speed $\bar{\mu}$
   * Outdoor inflow scalars $(3)$: $C_{\text{amb}}^*$, $x_{\text{H}_2\text{O,in}}^*$, $T_{\text{in}}^*$
   * Initial vertical virtual-temperature stratification $(2)$: $(T_{v,0}(z_{\text{top}}) - T_{v,0}(z_{\text{bot}})) / 10.0$ and $\bar{T}_{v,0}^* = (\bar{T}_{v,0} - 293.15)/15.0$
   * Initial field anchor evaluations $(3 \times 25 = 75)$: $\mathbf{c}_{0,\text{anc}}^* \in \mathbb{R}^{25}$, $\mathbf{x}_{0,\text{anc}}^* \in \mathbb{R}^{25}$, $\mathbf{T}_{0,\text{anc}}^* \in \mathbb{R}^{25}$ sampled at the 25 fixed room anchor points (enables seamless 5-minute autoregressive rollouts).

#### Network Architecture & Hard-Constrained Trial Function
```python
class ConditionedScalarsRFFMLP(nn.Module):
    """
    Modified MLP with Anisotropic Random Fourier Features and 3 scalar output heads
    (CO2_dry, x_H2O, T_celsius) using a hard-constrained t=0 trial ansatz.
    """

    def __init__(
        self,
        cond_dim: int = 90,
        n_rff: int = 48,
        width: int = 256,
        layers: int = 4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(int(seed))
        # Anisotropic frequencies: higher resolution in horizontal (x, y), smoother in vertical (z)
        stds = torch.tensor([[1.5], [1.5], [0.5]], dtype=torch.float32)
        b_mat = torch.randn((3, n_rff), generator=gen) * stds
        self.register_buffer("B", b_mat)

        in_dim = 2 * n_rff + cond_dim  # 96 + 90 = 186
        self.u_proj = nn.Linear(in_dim, width)
        self.v_proj = nn.Linear(in_dim, width)
        self.first = nn.Linear(in_dim, width)
        self.gates = nn.ModuleList(nn.Linear(width, width) for _ in range(layers - 1))

        # Separate shallow heads prevent fast thermal/moisture plumes from corrupting CO2 features
        self.head_co2 = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 1))
        self.head_h2o = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 1))
        self.head_temp = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(
        self,
        x_tilde: torch.Tensor,
        tau_tilde: torch.Tensor,
        cond: torch.Tensor,
        phi0_phys: torch.Tensor,
        phi_scales: Tuple[float, float, float] = (1000.0, 0.015, 30.0),
    ) -> torch.Tensor:
        """
        x_tilde:   (N, 3) dimensionless spatial coordinates
        tau_tilde: (N, 1) dimensionless time t / 300 in [0, 1]
        cond:      (N, 89) conditioning vector excluding tau_tilde
        phi0_phys: (N, 3) exact initial physical fields [C0_ppm, xH2O_0, T0_c] at t=0
        returns:   (N, 3) physical predictions [C_dry_ppm, x_H2O, T_c]
        """
        angle = 2.0 * math.pi * (x_tilde @ self.B)
        z_in = torch.cat([torch.sin(angle), torch.cos(angle), tau_tilde, cond], dim=-1)

        u_gate = F.silu(self.u_proj(z_in))
        v_gate = F.silu(self.v_proj(z_in))
        h = F.silu(self.first(z_in))
        for gate_layer in self.gates:
            g = F.silu(gate_layer(h))
            h = (1.0 - g) * u_gate + g * v_gate

        delta_net = torch.cat(
            [self.head_co2(h), self.head_h2o(h), self.head_temp(h)], dim=-1
        )
        # Hard-constraint time gate: identically 0 at tau_tilde = 0
        time_gate = 1.0 - torch.exp(-2.0 * tau_tilde)
        scale_vec = torch.tensor(phi_scales, device=x_tilde.device, dtype=x_tilde.dtype)
        return phi0_phys + time_gate * scale_vec * delta_net
```

---

### Step 6: Pure-Physics Residual Equations & Loss Formulation

Let $\hat{\phi}^* = (\hat{\phi} - \phi_{\text{ref}}) / \Delta\phi_{\text{ref}}$ for $\phi \in \{C_{\text{dry}}, x_{\text{H}_2\text{O}}, T\}$, $T_{\text{ref}} = 300\text{ s}$, and dimensionless spatial gradient $\nabla^* = L_{\text{ref}} \nabla$.

#### 1. Interior CDR PDE Residuals (`pde_co2`, `pde_h2o`, `pde_temp`)
$$\mathcal{R}_{\text{PDE},\phi} = \frac{\partial \hat{\phi}^*}{\partial \tilde{t}} + \left(\frac{T_{\text{ref}}}{L_{\text{ref}}}\mathbf{u}_{\text{total}}\right) \cdot \nabla^* \hat{\phi}^* - \left(\frac{T_{\text{ref}}}{L_{\text{ref}}^2}\right) \nabla^* \cdot \Big(\mathbf{D}_{\text{eff}}^{(\phi)} \nabla^* \hat{\phi}^*\Big) - \frac{T_{\text{ref}}}{\Delta\phi_{\text{ref}}} S_\phi(\mathbf{x}; \mathbf{m}_b) = 0$$
* Note: Expand $\nabla^* \cdot (\mathbf{D}_{\text{eff}}^{(\phi)} \nabla^* \hat{\phi}^*) = \nabla^* D_{\text{eff},\parallel}^{(\phi)} \cdot \nabla^*_\parallel \hat{\phi}^* + \partial_{z^*} D_{\text{eff},z}^{(\phi)} \partial_{z^*} \hat{\phi}^* + D_{\text{eff},\parallel}^{(\phi)}(\partial_{x^*x^*}\hat{\phi}^* + \partial_{y^*y^*}\hat{\phi}^*) + D_{\text{eff},z}^{(\phi)}\partial_{z^*z^*}\hat{\phi}^*$.
* Using the chain rule on $\hat{\phi} = \phi_0(\mathbf{x}) + g(\tilde{t})\Delta\phi_{\text{ref}}\mathcal{N}_\theta$, autograd with respect to $\tilde{\mathbf{x}}$ and $\tilde{t}$ automatically differentiates both $\phi_0(\mathbf{x})$ and $\mathcal{N}_\theta$.

#### 2. Self-Switching 6-Window Danckwerts Inflow BC (`win_co2`, `win_h2o`, `win_temp`)
On the 6 active inlet apertures ($y = 8.836\text{ m}$, inward normal $\mathbf{n}_{\text{in}} = (0, -1, 0)$):
$$u_{\text{in},+} = \max\big(0,\; \mathbf{u}_{\text{flow}} \cdot \mathbf{n}_{\text{in}}\big)$$
$$\mathcal{R}_{\text{win},\phi} = \frac{T_{\text{ref}}}{L_{\text{ref}}} u_{\text{in},+} \big(\hat{\phi}^* - \phi_{\text{in}}^*\big) - \frac{T_{\text{ref}}}{L_{\text{ref}}^2} D_{\text{eff},\parallel}^{(\phi)} \big(\mathbf{n}_{\text{in}} \cdot \nabla^* \hat{\phi}^*\big) = 0$$
* When window $k$ is open ($\mu_k > 0$), $u_{\text{in},+} > 0$ enforces convective-diffusive entry of outdoor air $(C_{\text{amb}}, x_{\text{H}_2\text{O,in}}, T_{\text{in}})$.
* When window $k$ is shut ($\mu_k = 0$), $u_{\text{in},+} = 0$ and the equation collapses automatically to a zero-flux solid wall $\mathbf{n}_{\text{in}} \cdot \nabla^* \hat{\phi}^* = 0$.

#### 3. Walls, Sealed Panes & Door Outflow BCs (`bc_co2`, `bc_h2o`, `bc_temp`)
Evaluated on `wall_surface_pool` (which includes walls, floor, ceiling, pillars, and the two sealed panes `window_0`/`window_7`) plus the 2 door outlets (`door_0`, `door_1`):
* **$\text{CO}_2$ and Moisture (all walls, sealed panes, and door outlets):**
  $$\mathcal{R}_{\text{BC},C} = \mathbf{n} \cdot \nabla^* \hat{C}^*, \qquad \mathcal{R}_{\text{BC},x} = \mathbf{n} \cdot \nabla^* \hat{x}^*$$
* **Temperature (Robin BC on walls & sealed panes; Neumann outflow on doors):**
  $$\mathcal{R}_{\text{wall},T} = \frac{T_{\text{ref}}}{L_{\text{ref}}^2} \alpha_{\text{eff},\parallel}^{(T)} \big(\mathbf{n}_{\text{wall}} \cdot \nabla^* \hat{T}^*\big) + \frac{T_{\text{ref}}}{L_{\text{ref}}} \gamma_{\text{wall}} \big(\hat{T}^* - T_{\text{wall}}^*\big), \qquad \mathcal{R}_{\text{door},T} = \mathbf{n}_{\text{out}} \cdot \nabla^* \hat{T}^*$$
  where $\gamma_{\text{wall}} = h_{\text{wall}} / (\rho c_p)$ and $T_{\text{wall}} = \bar{T}_0$ (the scenario's initial room-mean temperature).

#### 4. Global Room Conservation Residuals (`mass_co2`, `mass_h2o`, `energy_glob`)
For each scenario $b$ at sampled time $\tilde{t}_b$, integrate over $M_{\text{vol}}$ bulk fluid points and door/window patches:
$$\mathcal{R}_{\text{glob},\phi} = \frac{V_{\text{eff}}}{\Delta\phi_{\text{ref}}} \left\langle \frac{\partial \hat{\phi}}{\partial t} \right\rangle_\Omega - \frac{N_b\,\dot{q}_\phi}{\Delta\phi_{\text{ref}}} - \frac{1}{\Delta\phi_{\text{ref}}} \sum_{k=1}^{6} A_k \langle u_{\text{in},+} (\phi_{\text{in}} - \hat{\phi}) \rangle_{W_k} + \frac{1}{\Delta\phi_{\text{ref}}} \sum_{d=1}^{2} A_d \langle (\mathbf{u}_{\text{flow}}\cdot\mathbf{n}_{\text{out}}) (\hat{\phi} - \phi_{\text{ref}}) \rangle_{D_d} + \mathcal{S}_{\text{wall\_loss},\phi}$$
*(where $\mathcal{S}_{\text{wall\_loss},C} = \mathcal{S}_{\text{wall\_loss},x} = 0$, and $\mathcal{S}_{\text{wall\_loss},T} = \frac{A_{\text{wall}}\gamma_{\text{wall}}}{\Delta T_{\text{span}}} \langle \hat{T} - T_{\text{wall}} \rangle_{\text{wall}}$).*

---

### Step 7: Synthetic Scenario Generator & Collocation Sampling

In `make_scalar_batch()`, draw `batch_scenarios = 8` distinct physical scenarios per training step:

1. **Initial Field Synthesis ($\phi_0$):**
   * **75% Analytical 9-Sensor Family:** Sample random $(\beta_0, \beta_1, \mathbf{w}, \alpha_0, \alpha_1, \alpha_2, \alpha_z)$ within realistic room bounds ($C_0 \in [420, 1800]\text{ ppm}$, $RH_0 \in [25, 80]\%$, $T_0 \in [16, 28]\text{ }^\circ\text{C}$, vertical stratification $|\Delta T_z| \le 3\text{ K}$).
   * **25% Evolved Multi-Plume Rollout Family:** Add 2–3 smooth 3D Gaussian blobs onto the analytical baseline so the network stays accurate on chained 5-minute rollouts ($t = 5 \to 10 \to 15\text{ min}$) when the starting field is no longer a pure 9-sensor fit.
2. **Occupancy Sampling ($N_b \in \{0, \dots, 40\}$):**
   * Row 0: $N_0 = 0$ (empty room flushing/equilibration).
   * Row 1: $N_1 \in \{25, \dots, 40\}$ with $\boldsymbol{\mu} = \mathbf{0}$ (crowded closed-room accumulation).
   * Rows 2–7: $N_b \sim \text{Uniform}\{0, \dots, 40\}$, drawing $N_b$ random spots from `OccupancySpotField`.
3. **Ventilation & Outdoor Conditions:**
   * Reuse `sample_parameters(batch_scenarios, rng)` from `train_rans_temperature.py` for $[\mu_1\dots\mu_6, \theta_{\text{in}}, \theta_{\text{room}}]$ (forcing $\boldsymbol{\mu} = \mathbf{0}$ on Row 1).
   * Convert $\theta_{\text{in}}$ to $T_{\text{in}} \in [10, 40]\text{ }^\circ\text{C}$, sample $RH_{\text{in}} \sim \mathcal{U}(20, 90)\% \implies x_{\text{H}_2\text{O,in}}$, and sample $C_{\text{amb}} \sim \mathcal{U}(400, 460)\text{ ppm}$.
4. **Collocation Cloud (`n_interior = 8,192`):**
   * `25%` uniform bulk fluid (`sample_interior` bulk stratum)
   * `25%` window jet cones & door balls (`sample_interior` jet/door strata)
   * `35%` **occupancy spot neighborhood** (sampled within $2.5\sigma$ of the active spots in each scenario so sharp occupant plumes are resolved with low variance)
   * `15%` RAR residual anchors (`refine_by_residual`)
   * Time coordinates warped toward early transient development: $\tilde{t} = U^{1.3}$, $U \sim \mathcal{U}(0, 1)$.

---

### Step 8: Training Curriculum & ReLoBraLo Balancing

Use `LossBalancer` from `train_rans_temperature.py` across the 12 scalar loss keys (`pde_co2`, `pde_h2o`, `pde_temp`, `win_co2`, `win_h2o`, `win_temp`, `bc_co2`, `bc_h2o`, `bc_temp`, `mass_co2`, `mass_h2o`, `energy_glob`):

| Stage | Steps | Interior Points | Learning Rate | Buoyancy Coupling | Notes |
| --- | --- | --- | --- | --- | --- |
| **Stage 1: Warmup** | `5,000` | `4,096` | `1e-3 -> 5e-4` (cosine) | Linear ramp $0 \to 1$ over first 2,000 steps | Stabilizes initial boundary & plume gradients before full buoyancy feedback |
| **Stage 2: Refinement + RAR** | `20,000` | `8,192` | `5e-4 -> 2.5e-5` (cosine) | Full ($1.0$) | RAR refresh every `1,000` steps (`rar_pool = 12,000`, `rar_fraction = 0.15`) |

* **Recommended ReLoBraLo Floors:** `pde_*`: `2.0`, `win_*`: `4.0`, `bc_*`: `1.5`, `mass_*` / `energy_glob`: `3.0`.
* **Autograd Memory Budget:** Because the airflow backbone is frozen and detached, computing first and second spatial derivatives for 3 scalars requires only **12 backward passes** per interior chunk (`3` time + `3` spatial gradients + `9` diagonal Hessian terms, or `15` total), fitting comfortably inside a single graph (`interior_chunks = 1`, $< 14\text{ GB}$ on 32 GB MPS).

---

### Step 9: Data-Free Consistency Audit Gates (`S1`–`S6`)

Implement `audit_scalars_field()` mirroring `audit_field()` in `train_rans_temperature.py` and write results to `audit_scalars.json`:

1. **`S1_closed_accumulation` ($N_{\text{people}} = 30, \boldsymbol{\mu} = \mathbf{0}$):**
   * Verify $\Delta \overline{\hat{C}}_{\text{dry}}(300\text{ s})$ matches $\frac{30 \cdot \dot{q}_{\text{CO}_2} \cdot 300}{V_{\text{eff}}}$ within $< 4\%$, and $\Delta \overline{\hat{x}}_{\text{H}_2\text{O}}(300\text{ s})$ matches $\frac{30 \cdot \dot{q}_{\text{H}_2\text{O}} \cdot 300}{V_{\text{eff}}}$ within $< 4\%$.
2. **`S2_empty_flushing` ($N_{\text{people}} = 0, \boldsymbol{\mu} = 0.5\cdot\mathbf{1}$):**
   * Starting from elevated $C_0 = 1400\text{ ppm}, T_0 = 28\text{ }^\circ\text{C}, RH_0 = 70\%$ with outdoor $C_{\text{amb}} = 420\text{ ppm}, T_{\text{in}} = 16\text{ }^\circ\text{C}, RH_{\text{in}} = 40\%$, verify monotonic exponential decay of all three room-mean scalars toward outdoor values.
3. **`S3_selective_window` (`window_4` at $\mu_4 = 0.8$, all other windows $\mu_k = 0$):**
   * Verify localized $\text{CO}_2$ drop and temperature change directly downstream of `window_4` while the opposite end of the room (`window_1` / `window_6`) remains near initial conditions.
4. **`S4_occupancy_monotone` ($N_{\text{people}} \in \{0, 10, 20, 40\}$):**
   * Verify strictly positive slopes $\partial \overline{\hat{C}}_{\text{dry}}/\partial N > 0$, $\partial \overline{\hat{x}}_{\text{H}_2\text{O}}/\partial N > 0$, and $\partial \overline{\hat{T}}/\partial N > 0$.
5. **`S5_psychrometric_bounds`:**
   * Verify recovered $RH(\mathbf{x}, t) \in [0\%, 100\%]$ across all test scenarios and verify cooling at constant $x_{\text{H}_2\text{O}}$ increases $RH$.
6. **`S6_rollout_continuity`:**
   * Chain three 5-minute steps ($0 \to 300 \to 600 \to 900\text{ s}$) via the 25 anchor points and confirm exact $C^0$ continuity across step boundaries ($\max |\hat{\phi}^{(k)}(\mathbf{x}, 1) - \hat{\phi}^{(k+1)}(\mathbf{x}, 0)| = 0$).

---

### Step 10: Live Digital Twin Inference & Autoregressive Rollout Pipeline

```python
@torch.no_grad()
def predict_room_horizon(
    sensor_readings: dict,          # 9 stations: {name: {"co2_ppm", "temp_c", "rh_pct"}}
    window_mus: np.ndarray,         # (6,) speed fractions in [0, 1]
    outdoor_conditions: dict,       # {"co2_ppm": 420.0, "temp_c": 16.0, "rh_pct": 50.0}
    n_people_schedule: list[int],   # Headcount for each 5-min step, e.g., [15, 15, 25]
    query_coords_m: np.ndarray,     # (Nq, 3) output grid/sensor coordinates
    module_a: ModuleAReconstructor,
    flow_backbone: FrozenFlowBackbone,
    scalar_model: ConditionedScalarsRFFMLP,
    anchor_coords_m: np.ndarray,    # (25, 3) fixed room anchors
    scales: Scales,
) -> list[dict]:
    """
    Executes multi-step 5-minute autoregressive forecasts.
    At step 0, phi_0 comes from the 9-sensor analytical reconstructor (Module A).
    At step k > 0, phi_0 is updated from step k-1's predicted field at t = 300 s,
    allowing mid-horizon changes in headcount N_people or window openings.
    """
    # 1. Reconstruct continuous t=0 physical fields [C_dry, x_H2O, T_c] from 9 sensors
    phi0_query = module_a.reconstruct(sensor_readings, query_coords_m)     # (Nq, 3)
    phi0_anchors = module_a.reconstruct(sensor_readings, anchor_coords_m)  # (25, 3)

    results = []
    for step_idx, n_people in enumerate(n_people_schedule):
        # 2. Build conditioning vector xi from phi0_anchors, n_people/40, window_mus, outdoor_conditions
        cond_single = build_conditioning_vector(
            n_people=n_people,
            window_mus=window_mus,
            outdoor=outdoor_conditions,
            phi0_anchors=phi0_anchors,
            scales=scales,
        )
        # 3. Evaluate query points at t = 300 s (tau_tilde = 1.0)
        x_tilde_q = (query_coords_m - scales.centre) / scales.l_ref
        tau_one_q = torch.ones((len(query_coords_m), 1), device=x_tilde_q.device)
        pred_q = scalar_model(
            x_tilde_q, tau_one_q, cond_single.expand(len(query_coords_m), -1), phi0_query
        )
        rh_q = xh2o_to_rh(pred_q[:, 2:3], pred_q[:, 1:2])
        results.append({
            "time_s": (step_idx + 1) * 300.0,
            "co2_dry_ppm": pred_q[:, 0].cpu().numpy(),
            "x_h2o": pred_q[:, 1].cpu().numpy(),
            "temp_c": pred_q[:, 2].cpu().numpy(),
            "rh_pct": rh_q[:, 0].cpu().numpy(),
        })

        # 4. Advance initial state to t = 300 s for next 5-minute rollout block
        phi0_query = pred_q
        x_tilde_a = (anchor_coords_m - scales.centre) / scales.l_ref
        tau_one_a = torch.ones((len(anchor_coords_m), 1), device=x_tilde_a.device)
        phi0_anchors = scalar_model(
            x_tilde_a, tau_one_a, cond_single.expand(len(anchor_coords_m), -1), phi0_anchors
        )

    return results
```