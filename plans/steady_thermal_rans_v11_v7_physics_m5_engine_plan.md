# Steady Thermal RANS v11 (`v7` Physics + M5 Fast Engine, From Scratch) — Implementation Plan

Target file: `training/train_rans_temperature.py` (and `training/train_scalars_pinn.py` backbone hook)
Hardware target: MacBook Pro M5 (42 GB unified memory, MPS `float32`).

## 1. Goal & Strategic Direction

Return to the proven **`v7` (`fourier_mlp_v7_buoyancy_pressure`) steady-state thermal RANS formulation**, trained **100% from scratch** (no warm start, no frozen velocity backbones, no potential-flow `u_pot` grid), while keeping every M5 speed and conditioning upgrade introduced in `v10` and applying the steady-state convergence lessons from Pal et al. (2025):

1. **Drop All Transient & Time-Stage Machinery:** Remove the time input column (`s` / `tau`), `du_dtau`, `dtheta_dtau`, `STAGE_TIME_MIX`, `startup_ramp_from_s`, `correction_gate`, `potential_flow.py` / `potential_basis` (`-113 MB` per checkpoint), causal bin weighting, and the 4-window time schedule.
2. **Pure `v7` Steady Ansatz (`11D → 5D`):** Condition strictly on `(x̃, ỹ, z̃, μ₁..μ₆, θ_in, θ_room)` (`11` inputs) and output steady `(u~, v~, w~, p~, θ)` (`5` outputs) with exact `μ = 0` quiescence (`A3 = 0`), exact isothermal invariance (`A12 = 0`), and the `v7` 4-output buoyancy velocity + thermal-pressure branch.
3. **Faster M5 Execution Engine (Even Faster Without Time):**
   * Fixed two-band Gaussian MS-RFF (`n_f = 128`, $\sigma = (1.0, 4.0)$, non-trainable buffer) + `5 × 320` `SiLU` trunk + `interior_chunks = 1`.
   * **16 `autograd.grad` passes per step** (down from `24` in v9 and `18` in v10, since `(x̃, ỹ, z̃)` is a pure 3-column spatial leaf with zero temporal derivatives) + fused `21,072`-row derivative-free boundary pass.
   * Expected step time on M5: **`~0.75 s/step` coarse, `~1.25 s/step` fine** (`~11.5 h` for a full `36,000`-step from-scratch run, or `~6.5 h` for `20,000` steps).
4. **Pal et al. (2025) Steady Convergence Upgrades:**
   * **Hard Door Pressure Gauge** (optional/recommended): Multiply base pressure by distance to the door plane or raise static `continuity` priority so divergence (`A4`) converges cleanly below `0.35` from scratch.
   * **Continuous Training + `ReduceLROnPlateau`:** Replace the 4 time-window resets with a **2-phase spatial resolution schedule** (Coarse warmup $\to$ Fine full-resolution polish with RAR) using continuous Adam moments and plateau LR decay.
5. **Clean Handoff to the Transient Scalar Model:** `train_scalars_pinn.py` queries this steady model `(u_steady(x; μ, θ), ν_t(x; μ, θ))` independent of time (with an optional smooth physical opening ramp $g(t)$ if desired) while the scalar PINN alone owns time $t$ and learns transient $\text{CO}_2 / \text{H}_2\text{O} / \text{tracer}$ transport.

---

## 2. What Gets Deleted vs. What Stays

| Component | Action | Why |
| --- | --- | --- |
| `training/potential_flow.py` & `FluidMask.potential_basis` | **Delete / remove from trainer** | Only existed for the $t = 0^+$ impulsive-start IC; saves `113 MB` per checkpoint and removes the `A15` $t=0$ discretization mismatch. |
| `CAUSAL_BINS`, `causal_bin_weights`, `min_w_causal` | **Delete** | Steady PDE has no time bins or causal frontier. |
| `LOG_TIME_T0_S`, `global_time_s`, `ds_dt_tilde`, `STAGE_TIME_MIX` | **Delete** | No time coordinate in the airflow model. |
| `startup_ramp_from_s`, `correction_gate` | **Delete** | Steady inlets deliver full `(U_max / U_ref) * mu_k * frame` and full `theta_in` target immediately. |
| `A15` transient audit keys & `probe_v9_dynamics.py` | **Delete from `AuditNumbers`** | Audit returns strictly to the steady physical gates `A1–A14`. |
| `v7` thermal mixing & 4D `buoyancy_vel` head | **Keep (`v7` exact)** | Preserves exact isothermal invariance (`dtheta_in = 0 => buoy = 0`), thermal bounds (`mix in (0, 1)`), and buoyant thermal-pressure coupling (`A13`). |
| `FluidMask` (`ell = tanh(d_wall / delta_wall)` + exact `sealed_low/high`) | **Keep** | Hard no-slip wall layer (`A5`) and exact zero leakage on closed end panels (`A2 = 0`). |
| `v10` `5 × 320` `SiLU` + fixed MS-RFF `n_f = 128`, $\sigma=(1.0, 4.0)$ | **Keep** | Fast `64`-aligned Metal GEMMs, non-drifting Laplacian scales, `2×` spatial frequency resolution across room height. |
| `v10` 16-pass steady AD engine + fused boundary forward | **Keep & simplify** | `x_tilde` is `(N, 3)` everywhere; `laplacian_and_div_grad` + shared `_effective_viscosities` + fused `windows/walls/slabs` forward. |

---

## 3. Architecture & Forward Pass (`fourier_mlp_v11_steady_msrff`)

### 3.1 Input Contract (`FEATURE_DIM = 11`, `AIRFLOW_PARAM_DIMS = 6`)

Drop column 3 (`s` / `tau`) from `to_features()`:
* **Columns `0..2`:** dimensionless spatial coordinates `(x̃, ỹ, z̃)`
* **Columns `3..8`:** six window speed parameters `(μ₁, μ₂, μ₃, μ₄, μ₅, μ₆) ∈ [0, 1]⁶`
* **Columns `9..10`:** `(θ_in, θ_room) ∈ [0, 1]²`

*(Compatibility option: if you prefer zero signature churn in downstream scripts, `to_features` can keep `11` columns cleanly and `FrozenFlowBackbone` in `train_scalars_pinn.py` simply drops `tau` before calling the flow backbone.)*

### 3.2 `FourierMLP` (`11 → 5`, `636,105` Trainable Parameters)

* **Spatial lift (`encode`):** Fixed two-band Gaussian buffer `frequencies` of shape `(3, 128)` with $\sigma = (1.0, 4.0)$ $\implies$ `256` Fourier features + `6` `mu` columns = **`encoded_width = 262`** (the airflow trunk never sees `theta_in` or `theta_room`, keeping `A12` isothermal drift identically zero).
* **Trunk:** `first: Linear(262, 320)` + `4 × Linear(320, 320)` with `F.silu` activations.
* **Heads (`v7` structure, no time gates):**
  * `velocity`: `Linear(320, 3)` (**standard Xavier/Kaiming init**, **not** zero-init—zero-init was only for `u_pot` in v9/v10; standard init lets gradients flow into the trunk from step 0!).
  * `pressure`: `Linear(320, 64) -> SiLU -> Linear(64, 1)`
  * `temperature`: `Linear(320 + 8 + 6, 128) -> SiLU -> Linear(128, 128) -> SiLU -> Linear(128, 1)` (last layer zero-weight, bias `-3.0` so step-0 `mix ≈ 0.047`).
  * `buoyancy_vel`: `Linear(320 + 8 + 6 + 1, 128) -> SiLU -> Linear(128, 128) -> SiLU -> Linear(128, 4)` (last layer zero-init so step 0 starts purely isothermal).
* **Pure `v7` Steady Field Assembly:**
  ```python
  mu = features[:, 3:9]
  theta_in = features[:, 9:10]
  theta_room = features[:, 10:11]
  dtheta_in = theta_in - theta_room
  q_gate = quiescent_gate(mu)  # tanh(sum(mu) / 0.004)
  mu_gate = torch.tanh(mu / QUIESCENT_DELTA)
  thermal_input = torch.cat([hidden_first, features[:, 3:], mu_gate], dim=-1)

  mix = q_gate * torch.sigmoid(self.temperature(thermal_input))
  theta = theta_room + dtheta_in * mix

  buoy = self.buoyancy_vel(torch.cat([thermal_input, mix.detach()], dim=-1))
  raw_uvw = self.velocity(hidden) + dtheta_in * buoy[:, :3]
  pressure = self.pressure(hidden) + q_gate * dtheta_in * buoy[:, 3:4]
  ```
  And inside `evaluate()`:
  ```python
  uvw = q_gate * ell * raw_uvw
  ```
  Check at `μ = 0`: `q_gate = 0` $\implies$ `uvw = 0` (`A3 = 0`), `theta = theta_room`, and buoyant pressure perturbation `= 0`.

---

## 4. Steady PDE Engine & Loss Formulation (16 Autograd Passes)

### 4.1 Steady `evaluate()` & `interior_residuals()`
With `transient` completely removed:
* `x_tilde = features[:, :3].detach().clone().requires_grad_(True)` is the **only** derivative leaf.
* Autograd pass count per interior step:
  * `3` passes: `jacobian(uvw, x_tilde)` $\to$ `(N, 3, 3)`
  * `9` passes: `laplacian_and_div_grad(jac, x_tilde)` $\to$ `lap (N, 3)` and `div_grad (N, 3)`
  * `1` pass: `grad_theta = autograd.grad(theta, x_tilde, ones)` $\to$ `(N, 3)`
  * `3` passes: `lap_theta` $\to$ `(N, 1)`
  * `1` pass (in `momentum_residual`): `pressure_gradient` $\to$ `(N, 3)`
  * `1` pass (in `interior_residuals`, shared): `nu_grad = autograd.grad(nu_eff.sum(), x_tilde)` $\to$ shared with `energy_residual` as `alpha_grad = nu_grad / pr_turbulent`
  * **Total = `18` passes (16 spatial field passes + 1 pressure + 1 shared `nu_t`), zero `tau` graph nodes.**
* `momentum_residual` and `energy_residual` drop `dt_tau` and `du_dtau` / `dtheta_dtau` altogether.

### 4.2 Boundary Residuals (Full Steady Targets + Hard/Strong Continuity Priority)
* **`windows`:** `u_target = (U_max / U_ref) * mu_k * frame * inward` (no `ramp`).
* **`windows_t`:** `gate = tanh(drive / delta) * frame` (no `ramp`); `target = gate * theta_in + (1 - gate) * theta_room`.
* **`window_inflow` (`flux`, `door_flux`, `slab_flux`):** full steady `q_in` (no `ramp_b`).
* **`BALANCED_KEYS` (12 active keys, `sealed` excluded):**
  Following Pal et al. Table 1 (where high-`Re` internal flows need strong continuity priority over momentum to drive divergence down from scratch), raise `FLOOR_CONTINUITY` from `2.0` to **`4.0`** (keeping total floors `< 12` by trimming redundant flux floors slightly: `FLOOR_FLUX = 0.5`, `FLOOR_SLAB_FLUX = 0.5`, sum of floors `= 12.5` capped or `base_weight` scaled, or keep ReLoBraLo with `FLOOR_CONTINUITY = 3.0` so `sum(floors) = 12.0` -> `11.5 < 12`). Specifically:
  * `FLOOR_CONTINUITY = 3.0` (up from `2.0`)
  * `FLOOR_WINDOWS = 2.0`, `FLOOR_WINDOWS_T = 1.5` (down from `2.0`)
  * `FLOOR_MOMENTUM = 0.5` (`x, y`), `FLOOR_MOMENTUM_Z = 1.5`
  * `FLOOR_ENERGY = 0.5`, `FLOOR_WALLS_T = 0.25`
  * `FLOOR_FLUX = 0.5`, `FLOOR_SLAB_FLUX = 0.75`, `FLOOR_DOOR_FLUX = 0.25`
  * Sum of floors = **`11.25 < 12` active keys** — valid for ReLoBraLo while giving `continuity` `50%` stronger baseline pull from step 0.

---

## 5. From-Scratch Training Schedule (No Time Windows)

Training a 3D turbulent RANS + thermal model across 8 continuous parameters from scratch needs enough steps in a **fixed** loss landscape (in `v7`, `ft5` looked great because it accumulated `>50,000` steady steps across warm starts; `v10` only got `6,710` steps while fighting moving time windows).

Replace the 4 time-window stages with a **3-Stage Spatial Curriculum (`36,000` steps total, `~11–12 h` on M5)**:

| Stage | Steps | Point Budget | RAR | Optimizer & LR Schedule | Purpose |
| --- | ---: | --- | --- | --- | --- |
| **Stage 1: Coarse Bulk Spin-Up** | `12,000` | `COARSE` (`5,280` int) | Off | Adam `lr = 8e-4` $\to$ Cosine to `3e-4` | Rapidly establish inlet jets, global mass balance (`slab_flux`, `door_flux`), and bulk thermal mixing from random init (`0.75 s/step` $\approx 2.5\text{ h}$). |
| **Stage 2: Fine Full-Room Resolution** | `12,000` | `FINE` (`8,800` int) | Every `1,000` steps (`15%` anchors) | Warm Adam, `lr = 3e-4` + **`ReduceLROnPlateau`** (`patience=500`, `factor=0.8`, `min_lr=5e-5` on rolling 100-step unweighted PDE+BC proxy, or smooth Cosine `3e-4 -> 8e-5`) | Resolve shear layers, door-throat contraction, wall slopes (`A5`), and drive divergence `A4 < 0.45` (`1.25 s/step` $\approx 4.2\text{ h}$). |
| **Stage 3: Fine High-Precision Polish** | `12,000` | `FINE` (`8,800` int) | Every `1,000` steps (`20%` anchors) | Warm Adam, `lr = 8e-5` $\to$ Cosine to `1e-5` | Fine-grain buoyancy (`A13`), low-speed single-window corners, and push `A4` into the `0.25–0.40` band (`1.25 s/step` $\approx 4.2\text{ h}$). |

*(Note: Keep warm Adam moments across all 3 stage boundaries—no time distribution shift occurs between stages anymore, so Adam's curvature estimates stay valid across the entire 36k run!)*

---

## 6. Coupling Interface for the Transient Scalar Model (`train_scalars_pinn.py`)

Once `v11` finishes, `train_scalars_pinn.py` consumes it as a steady 3D flow + eddy-diffusivity field:

1. **In `FrozenFlowBackbone` (`training/train_scalars_pinn.py`):**
   * Accept `(x, y, z, tau_scalar, mu_1..6, theta_in, theta_room)` (`12` columns) from the scalar trainer.
   * Strip column `3` (`tau_scalar`) to form the `11`-column steady feature tensor `(x~, y~, z~, mu_1..6, theta_in, theta_room)` when querying `v11`.
   * Return `(u_steady, nu_t_steady, theta_steady)` (or multiply `u_steady` by an optional smooth physical window-opening ramp `tanh(t / 2.0 s)` if the scalar scenario starts from closed windows at $t = 0$).
2. **Why this makes the scalar transient clean:**
   * The scalar PINN (`CO2` / `H2O` / tracer) solves $\partial C / \partial t + \mathbf{u}_{\text{steady}} \cdot \nabla C = \nabla \cdot (D_{\text{eff}} \nabla C) + S(\mathbf{x}, t)$ on **linear time** with zero pressure/continuity coupling, where real 30–300 s room-clearing and plume-transport transients happen naturally.

---

## 7. Implementation Tasks (Ordered, Test-First)

1. **Phase 1 — Strip Time, Potential Basis & Causal Weighting (`train_rans_temperature.py`):**
   * Set `MODEL_ARCH = "fourier_mlp_v11_steady_msrff"`, `FEATURE_DIM = 11`, `AIRFLOW_PARAM_DIMS = 6`.
   * Remove `potential_basis` from `FluidMask`, `save/load_checkpoint`, and `main()` (and remove `training/potential_flow.py` + `scripts/probe_v9_dynamics.py` + their tests).
   * Remove `CAUSAL_*`, `causal_*`, `STAGE_TIME_MIX`, `global_time_s`, `startup_ramp_from_s`, `correction_gate`, and `A15_*` audit keys.
   * ** critical fix:** Remove `nn.init.zeros_(self.velocity.weight)` / `bias` in `FourierMLP.__init__` so the base velocity head uses standard PyTorch linear init from scratch (keep zero-init **only** on `buoyancy_vel[-1]` and `temperature[-1].weight`).
2. **Phase 2 — Steady 16-Pass `evaluate()` & `3-Stage` Curriculum:**
   * Simplify `evaluate()` to a single `(N, 3)` `x_tilde` leaf while keeping `laplacian_and_div_grad`, `_effective_viscosities`, and `_fuse_rows` in `boundary_residuals()`.
   * Update `plan_stages()` to the 3-stage steady curriculum (`12k` coarse / `12k` fine / `12k` fine polish; `PROGRESS_TIMES_S` replaced by a 3-scenario steady progress plot: e.g. all-open `mu=0.3`, single-window `window_2=0.8`, low-speed buoyant `mu=0.08`).
   * Set `FLOOR_CONTINUITY = 3.0`, `FLOOR_WINDOWS_T = 1.5`, `FLOOR_FLUX = 0.5`.
3. **Phase 3 — Update `FrozenFlowBackbone` in `train_scalars_pinn.py`:**
   * Slice `[0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]` (dropping the scalar `tau` column `3`) when evaluating a `v11` steady checkpoint, and update `tests/scalars_support.py`.
4. **Phase 4 — Rebuild Docs & Run Verification Gates:**
   * Update `docs/build_model_docs.py` for `v11` steady `11D -> 5D`, run `pytest -q` and `ruff check --select E4,E7,E9,F`.
   * Run a **30-step M5 benchmark** (`--max-iters 30`) to log `s/step` (`~0.75 s` / `~1.25 s`) and peak RSS (`< 20 GB`).
   * Run a **2,000-step Stage-1 sanity check** (`--max-iters 2000`, `~45 min` on M5) and verify `continuity`, `momentum`, and `windows` all drop monotonically by `>5–10×` and `A4` already falls below `1.0` before launching the full `36,000`-step from-scratch run.

---

## 8. Acceptance Criteria for the Full From-Scratch Steady Run (`36,000` steps)

| Gate | Target | Meaning |
| --- | --- | --- |
| **`A1_flux_ratio` & `A9_door_throughflow_ratio`** | **`0.97 – 1.03`** | Global mass conservation from inlets to doors. |
| **`A7_jet_ratio_mean`** | **`0.95 – 1.03`** | Full inlet velocity delivery across open windows. |
| **`A4_divergence_ratio`** | **`≤ 0.40`** (stretch `≤ 0.30`) | Clean divergence-free 3D interior velocity field for scalar advection. |
| **`A2_sealed_max_speed_ms` & `A3_quiescent_max_speed`** | **`0.0000` (exact)** | Zero closed-pane leakage and zero flow when all windows are shut. |
| **`A6_sensitivity_min` & `A10_monotone`** | **`A6 ≥ 0.40`, `A10 = 1.0`** | Every individual window independently and monotonically drives the room. |
| **`A11` bounds, `A12` isothermal, `A13` buoyancy, `A14` response** | **`A11 < 0.2 C`, `A12 = 0`, `A13 > 0`, `A14 ≥ 0.20`** | Physically consistent steady thermal & buoyant stratification. |