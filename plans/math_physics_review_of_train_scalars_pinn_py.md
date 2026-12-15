# Mathematical & Physics Review: `training/train_scalars_pinn.py`

**Overall Verdict:** Almost all PDEs, boundary conditions, unit conversions, and dimensional scalings are **mathematically exact**. However, there is **one genuine physics/conditioning bug** in `sample_scenario_setup` that makes `bc_temp` and `energy_glob` ill-posed during training, plus one minor observation.

---

## 1. Confirmed Correct (Verified Line-by-Line)

* **Source Rates & Constants:**
  * `SOURCE_CO2 = 5.5` $\text{ppm}\cdot\text{m}^3/\text{s}$, `SOURCE_HEAT = 0.05785` $\text{K}\cdot\text{m}^3/\text{s}$, `SOURCE_H2O = 1.886e-5` $\text{m}^3/\text{s}$ (with the `/ 1000.0` $\text{g} \to \text{kg}$ conversion properly applied), `GAMMA_WALL = 3.306e-3` $\text{m/s}$, and `ALPHA_M = 2.127e-5` $\text{m}^2/\text{s}$ are all dimensionally and numerically exact.
* **Thermodynamics:** Magnus-Tetens saturation vapor pressure, $RH \leftrightarrow x_{\text{H}_2\text{O}}$, dry/wet $\text{CO}_2$ dilution, and virtual temperature $T_v$ are exact.
* **40-Spot Occupancy Normalization:** Integrating each Gaussian kernel over `fluid_voxels` ensures $\int_\Omega \psi_{\text{occ}}\,dV = N_{\text{people}}$ regardless of pillar/wall proximity.
* **Interior CDR PDE (`cdr_residual`):** Non-dimensionalization with $\tilde{t} = t / T_{\text{ref}}$ and $\tilde{\mathbf{x}} = (\mathbf{x} - \mathbf{x}_c) / L_{\text{ref}}$ is exact; `d_tau[:, field, :]` properly slices `(N, 3, 1) -> (N, 1)`.
* **Boundary Conditions (`window_scalar_residual`, `robin_temp_residual`, `neumann_residual`):**
  * Danckwerts inflow BC has the exact sign for inward normal $\mathbf{n}_{\text{in}}$ and collapses cleanly to zero-flux Neumann when $u_{\text{in},+} = 0$.
  * Robin thermal wall BC has the exact sign for outward normal $\mathbf{n}_{\text{out}} = -\nabla |d| / \|\nabla |d|\|$.
* **Global Conservation (`global_conservation_residual`):** All four terms share units $\text{unit}_\phi \cdot \text{m}^3/\text{s}$, signs are exact, and `window_exchange` properly uses `room_mean_phi = pred_bulk.mean(dim=0)`.
* **Buoyancy & Richardson Damping:** Units of $Ri(\mathbf{x})$ are dimensionless, `buoyancy_velocity` is guarded against zero-crossing singularities, and both `w_buoy` and `d_z_factor` are cleanly detached from the parameter graph.

---

## 2. Issue to Fix Before Production Training

### Decoupled & Unobserved Wall Temperature `t_room_c` in `sample_scenario_setup`

* **Location:** `sample_scenario_setup` (lines 593–600) and `compute_loss_terms` (lines 952, 1007).
* **The Problem:**
  1. In `sample_scenario_setup`, `t_room = T_MIN_C + DELTA_T_C * params[:, 7]` is sampled independently in $[10, 40]\text{ }^\circ\text{C}$, while the initial air temperature field $T_0(\mathbf{x})$ has its mean $\beta_0$ sampled independently in $[18, 26]\text{ }^\circ\text{C}$.
  2. `setup.t_room_c` is **not passed into the 89-column conditioning vector `cond`**, yet it is used as the wall surface temperature $T_{\text{wall}}$ in both `robin_temp_residual` (`bc_temp`) and `wall_loss_t` (`energy_glob`), and as `theta_room` in `flow.query`.
  3. Because the network has no input telling it what `t_room_c` is, `bc_temp` and `energy_glob` receive an unobservable random target $T_{\text{wall}} \in [10, 40]\text{ }^\circ\text{C}$ on every step, creating irreducible noise in the thermal losses and mismatching the frozen airflow backbone's `theta_room`.
* **Fix:** Anchor `t_room_c` to the scenario's initial room-mean temperature $\bar{T}_0$ (which the network *does* observe via the 25 temperature anchors `anchor_t` in `cond`, and which matches `audit_setup` and `predict_room_horizon`):

```python
# In sample_scenario_setup (after sampling `coefficients`):
t_room = coefficients[:, 2, 0].copy()  # initial room-mean temperature (beta_0 of T_0)
```

*(Keep `t_in = T_MIN_C + DELTA_T_C * params[:, 6]` as-is so outdoor inflow temperature still spans the full $[10, 40]\text{ }^\circ\text{C}$ range.)*

---

## 3. Minor Observation (Non-Blocking)

* **Global Conservation `wall_loss_t` Sampling:** `wall_loss_t` evaluates `t_wall` on `wall_global_points` (`global_patch_points = 24` points per scenario), which is a slightly noisy Monte Carlo estimate of the mean wall temperature over $486.8\text{ m}^2$. This is unbiased and non-blocking, but if `energy_glob` exhibits high step-to-step variance during training, increasing `global_patch_points` from `24` to `64` (forward-only, zero autograd cost) will tighten the estimate at negligible runtime cost.