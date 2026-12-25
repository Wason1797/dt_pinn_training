# Data-Free Dynamic Parametric Airflow — Implementation Plan

Target file: `training/train_rans_temperature.py` (latest `v8_global_time` baseline with `A15`, detached `ds_dt_tilde`, and 13 loss keys).

## 1. Goal & Physical Formulation

Upgrade `training/train_rans_temperature.py` to learn genuine 3D transient airflow evolution—starting from irrotational displacement flow at $t = 0^+$ and forming narrow jets, shear layers, and recirculation over $t \in [0, 300]\text{ s}$—while **preserving full parametric capability** (all 6 window speeds $\mu_1 \dots \mu_6$, thermal contrast $\theta_{\text{in}}, \theta_{\text{room}}$, and all `sample_parameters()` scenarios) and increasing network capacity (`width: 256 -> 384`, +128 neurons per layer).

### Key Simplification: Reuse `FluidMask` (No New `nn.Module`)

`FluidMask` already stores `origin`, `spacing`, and `dims` as registered buffers and runs differentiable `F.grid_sample(..., mode="bilinear", align_corners=True, padding_mode="border")` on `coords_m`. Adding one optional `potential_basis` buffer `(1, 18, nz, ny, nx)` and a 10-line `potential_velocity(coords_m, mu)` method directly on `FluidMask` keeps `evaluate()`, `audit_field()`, `export_snapshot()`, `save_checkpoint()`, and `load_checkpoint()` signatures unchanged—no extra module to pass around or move to `device`/`dtype`.

### Why This Formulation Works Where v8 Stayed Rank-1

1. **Exact parametric** $t = 0^+$ **initial condition via 6-window linear superposition:**
   In an incompressible room ($\nabla \cdot \mathbf{u} = 0$), setting $\mathbf{u}_{\text{inlet}} = \mu_k \mathbf{U}_{\max}$ while $\mathbf{u}_{\text{interior}} = \mathbf{0}$ violates mass conservation. Instead, an instantaneous step at the inlets sets the interior at $t = 0^+$ to **irrotational potential flow** $\mathbf{u}_{\text{pot}}(\mathbf{x}; \boldsymbol{\mu}) = \nabla \phi(\mathbf{x}; \boldsymbol{\mu})$.
   Because $\nabla^2 \phi = 0$ is **linear**, solve it once per inlet ($k = 1 \dots 6$) with $\mu_k = 1$ on window $k$ and $0$ on the other 5 windows, then superpose for any $\boldsymbol{\mu}$:

   $$
   \mathbf{u}_{\text{pot}}(\mathbf{x}; \boldsymbol{\mu}) = \sum_{k=1}^{6} \mu_k\,\mathbf{u}_{\text{pot}}^{(k)}(\mathbf{x})
   $$

   * Continuity ($\nabla \cdot \mathbf{u} = 0$) and door outflow ($Q_{\text{door}} = Q_{\text{inlet}}$) hold at $t = 0^+$ for every $\boldsymbol{\mu}$, and $\mathbf{u}_{\text{pot}}(\mathbf{x}; \mathbf{0}) \equiv \mathbf{0}$ (`A3` exact).

   * Interior vorticity is zero at $t = 0^+$ (broad semicircular fan from open windows, gentle radial suction at doors—no jets or eddies yet).

   * For $t > 0$, vorticity peels off the window frames and walls and advects inward at $\sim 0.5\,U_{\text{in}}$, forming focused jets over $5\text{–}15\text{ s}$.

2. **Increased network capacity (`width = 384`, +128 neurons per layer):**
   Keeps the full 12D `(x~, y~, z~, s, mu_1..6, theta_in, theta_room)` input and all `sample_parameters()` scenarios while increasing trunk capacity by $\sim 2.2\times$.

3. **Fresh weights + causal time-weighting (no steady warm start):**
   Do **not** warm-start from `ft5`/`ft6` (which initializes the room in the steady jet basin and doesn't match `width = 384`). Train fresh with causal time-weighting over the existing log-time coordinate $s \in [0, 1]$ (`LOG_TIME_T0_S = 5.0`, so `[0, 15] s` occupies a full third of the bins).

## 2. Exact Changes (`training/train_rans_temperature.py`)

### 2.1 Add `potential_basis` Buffer & Method to `FluidMask`

In `FluidMask.__init__()`, accept `potential_basis: np.ndarray | None = None` (`(6, nx, ny, nz, 3)` float32, dimensionless `u_pot^(k) / U_ref`) and register it on the same lattice:

```
if potential_basis is not None:
    # (6, nx, ny, nz, 3) -> (6, 3, nz, ny, nx) -> (1, 18, nz, ny, nx)
    pot = torch.as_tensor(potential_basis, dtype=torch.float32).permute(0, 4, 3, 2, 1)
    self.register_buffer("potential_basis", pot.reshape(1, 18, *pot.shape[2:]))
else:
    self.register_buffer("potential_basis", torch.zeros((0,), dtype=torch.float32))

```

Add one helper method on `FluidMask` reusing the exact `unit` / `sample` transform from `wall_distance()`:

```
def potential_velocity(self, coords: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """(N, 3) metres + (N, 6) mu -> (N, 3) dimensionless u_pot(x; mu)."""
    basis_vol = _buffer(self, "potential_basis")
    if basis_vol.numel() == 0:
        return torch.zeros_like(coords)
    unit = (coords - self.origin.to(coords.dtype)) / (
        (self.dims.to(coords.dtype) - 1.0) * self.spacing.to(coords.dtype)
    )
    sample = (2.0 * unit - 1.0).reshape(1, 1, 1, -1, 3)
    sampled = F.grid_sample(
        basis_vol.to(coords.dtype),
        sample,
        mode="bilinear",
        align_corners=True,
        padding_mode="border",
    )  # (1, 18, 1, 1, N)
    basis = sampled.reshape(6, 3, -1).permute(2, 0, 1)  # (N, 6, 3)
    return (mu.to(coords.dtype).unsqueeze(-1) * basis).sum(dim=1)

```

In `save_checkpoint()` / `load_checkpoint()`, store/restore `potential_basis` inside the existing `"mask"` dict (just like `sealed_low`/`sealed_high`).

### 2.2 Wider `FourierMLP` (`width = 384`) & Hard $t = 0^+$ Potential Ansatz

1. **Bump `MODEL_ARCH`:** `MODEL_ARCH = "fourier_mlp_v9_potential_causal"`.

2. **Config defaults (`RunConfig`):** Set `width: int = 384` and `interior_chunks: int = 2` (keeps peak MPS footprint safely below `26.8 GB` for the wider `6x384` trunk).

3. **Zero-init `FourierMLP.velocity`:** In `FourierMLP.__init__()`, add `nn.init.zeros_(self.velocity.weight)` and `nn.init.zeros_(self.velocity.bias)` so step 0 starts at exact potential flow.

4. **Update `FourierMLP.forward_fields()` and `evaluate()`:**

   * In `FourierMLP.forward_fields()`, return the rotational velocity correction gated by `g_corr = 1.0 - torch.exp(-4.0 * s_time)` (so it is `0` at $t = 0$ and smoothly activates for $t > 0$), while keeping `g_t` on `mix` (so $\theta(\mathbf{x}, 0) \equiv \theta_{\text{room}}$):

     ```
     g_corr = 1.0 - torch.exp(-4.0 * s_time)
     uvw_corr = g_corr * (self.velocity(hidden) + dtheta_in * buoy[:, :3])
     pressure = self.pressure(hidden) + q_gate * g_corr * dtheta_in * buoy[:, 3:4]
     return uvw_corr, pressure, theta
     
     ```

   * In `evaluate()`, combine the potential-flow baseline with the gated correction:

     ```
     u_pot = mask_module.potential_velocity(coords_m, linked[:, 4:10])
     uvw = ell * (u_pot + quiescent_gate(linked[:, 4:10]) * raw_uvw)
     
     ```

   * In `boundary_residuals()`, because `u_pot` already carries the full inlet velocity at $t = 0^+$, set the velocity inlet `ramp` and `ramp_b` to `torch.ones_like(...)` (keeping `startup_ramp_from_s(...)` on `windows_t` so aperture temperature still ramps smoothly from $\theta_{\text{room}}$).

### 2.3 Causal Time-Weighting (Wang et al.)

Partition $s \in [0, 1]$ into `CAUSAL_BINS = 16` uniform bins (with `LOG_TIME_T0_S = 5.0`, bins `0..5` resolve `[0, 15] s`, `6..10` resolve `[15, 75] s`, and `11..15` resolve `[75, 300] s`):

```
CAUSAL_BINS = 16


def causal_bin_weights(bin_losses: torch.Tensor, epsilon: float) -> torch.Tensor:
    """(M,) per-bin losses -> (M,) detached causal weights w_m = exp(-eps * sum_{k < m} L_k)."""
    shifted = torch.zeros_like(bin_losses)
    shifted[1:] = torch.cumsum(bin_losses[:-1].detach(), dim=0)
    return torch.exp(-float(epsilon) * shifted).detach()

```

* Inside `interior_residuals()` / `scalar_losses()`, compute per-point squared residuals for `momentum_x/y/z`, `continuity`, and `energy`, bin them by `bin_idx = (features[:, 3] * CAUSAL_BINS).long().clamp(0, CAUSAL_BINS - 1)`, compute `w_bin = causal_bin_weights(bin_losses, stage_eps)`, and take the `w_bin[bin_idx]`-weighted mean.

* **Causal** $\varepsilon$ **schedule:** `0.5` (Stage 1) $\to$ `2.0` (Stage 2) $\to$ `5.0` (Stages 3–4). Log `min_w_causal` every `log_every` steps.

### 2.4 Update `A15` in `audit_field()`

In the latest `train_rans_temperature.py`, `A15_t0_max_speed_ms` currently expects `0.0` at $t = 0$. Under the potential-flow $t = 0^+$ IC, velocity at $t = 0$ is `ell * u_pot` (non-zero). Update `A15_t0_max_speed_ms` to `A15_t0_potential_err_ms` (`max |u(0) - ell * u_pot| * u_ref`, exact `0.0`) and keep `A15_t10_to_t300_cooling_ratio` as-is.

## 3. Implementation Tasks

1. **Task 1 — 6-window potential-flow solver (`solve_potential_basis`):**
   Build the 7-point 3D finite-difference Laplacian over `fluid` voxels (`scipy.sparse.csr_matrix`), solve $\nabla^2\phi_k = 0$ for each inlet $k \in \{0 \dots 5\}$ with Neumann $\partial\phi_k/\partial n_{\text{in}} = U_{\max}$ on window $k$, homogeneous Neumann on the other 5 windows and solid walls, and Dirichlet $\phi_k = 0$ on doors (`scipy.sparse.linalg.cg`, tol `1e-8`). Compute $\mathbf{u}_{\text{pot}}^{(k)} = \nabla\phi_k / U_{\text{ref}}$ and cache to `potential_basis_v1_<grid>.npz` alongside `distance_grids_v3_*.npz`.

2. **Task 2 — Wire into `FluidMask`, `FourierMLP`, `evaluate()`, and causal loss:**
   Apply Sections 2.1–2.4 in `training/train_rans_temperature.py`, keeping all `sample_parameters()` scenarios and all 13 `LOSS_KEYS` intact.

3. **Task 3 — Unit tests (`tests/test_rans_v9_potential_causal.py`):**

   * `test_potential_basis_is_curl_free_and_mass_conserving`: on the `96x64x32` smoke grid, verify $Q_{\text{door}} / Q_{\text{inlet}} \in [0.95, 1.05]$ for single-window and all-open $\boldsymbol{\mu}$, and interior RMS vorticity $\ll$ velocity gradient norm.

   * `test_hard_potential_ic_is_exact_at_t0_and_quiescent_at_mu0`: with randomized `FourierMLP(width=384)` weights, assert `u(t=0) == ell * u_pot` to `1e-6` and `u(mu=0) == 0`.

   * `test_causal_weights_are_monotone_and_detached`: assert $w_0 = 1.0 \ge w_1 \ge \dots \ge w_{M-1} > 0$ and `w.requires_grad is False`.

## 4. Acceptance Criteria (Proving True Parametric Dynamic Evolution)

| Metric | Target | Why it proves real dynamics | 
| ----- | ----- | ----- | 
| **Shape deformation** $\Vert\mathbf{u}(t) - \mathbf{u}(300\text{ s})\Vert / \Vert\mathbf{u}(300\text{ s})\Vert$ at $t = 0.5\text{–}2\text{ s}$ | **`> 0.25`** | Rules out a rank-1 ramp (`ft6` read `0.021`). | 
| **Interior RMS vorticity** $\Vert\nabla \times \mathbf{u}\Vert$ | Rises monotonically from `~0` at $t = 0^+$ to developed shear-layer level by $t = 15\text{–}300\text{ s}$ | Confirms shear layers and eddies are genuinely forming. | 
| **Jet decay length** (window-side core) | Grows monotonically from broad potential fan at $t = 0^+$ to focused jet at $t = 300\text{ s}$ | Confirms jet penetration with time. | 
| **Parametric steady gates** (`t = 300 s`) | `A1/A7/A9` in `1.0 ± 0.05`, `A4 <= 0.40`, `A10 = 1.0`, single-window `door/win` in `0.85–1.15`, `shut_tot <= 5%` | Confirms full 6-window parametric fidelity is preserved. | 
| **Causal convergence** | `min_w_causal > 0.5` by end of training | Confirms the causal front marched cleanly across `[0, 300] s`. | 
