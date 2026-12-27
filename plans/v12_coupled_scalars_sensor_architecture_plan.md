# v12 Coupled Scalars Plan (Rev 3): Self-Contained Ventilation Prior, Conservative Transport & Extensible Sensor Field

Prepared 2026-12-27 against `training/train_scalars_pinn.py` (`scalars_rff_mlp_v2`) and `training/train_rans_temperature.py` (`fourier_mlp_v12_steady_msrff`, `rans_v12_base`).

Target files:

* `training/train_scalars_pinn.py`
* `tests/test_scalars_pinn.py` (and/or existing `tests/test_scalars_*.py` suite)
* `docs/build_model_docs.py` (+ rebuilt `docs/coupled-scalars.html`)

---

## 1. Goal, Literature Basis & Summary of Revisions

Couple the converged `rans_v12_base` flow and decoupled 6-channel thermal backbone into `training/train_scalars_pinn.py` so **temperature ($T$), water-vapor mole fraction ($x_{\text{H}_2\text{O}}$ / RH), and dry $\text{CO}_2$** inherit `v12`'s clean single-window ventilation plumes from step `0`, while cutting wasted autograd graphs, adding conservative variable-diffusivity transport, enforcing psychrometric saturation bounds, and keeping scalar checkpoints `100%` self-contained at inference time.

### What Was Folded In Across Revisions 2 & 3

1. **Prior wired across all `7` evaluation & derivative sites while keeping `model.forward()` 4-arg compatible:** Embeds the frozen `v12` ventilation-prior submodule (`~52k` params, `~208 KB`) inside `ConditionedScalarsRFFMLP`, keeps `ConditionedScalarsRFFMLP.forward(x_tilde, tau_tilde, cond, phi0_phys)` as the 4-argument trainable branch $\hat{\phi}_{\text{train}}$ (preserving all direct unit-test calls), and threads `evaluate_scalar_with_prior(...)` (`0th / 1st / tau / 2nd` derivatives) across interior PDE, window Danckwerts BC, door Neumann BC, wall Neumann/Robin BC, global conservation (`bulk` + `wall_global`), `predict_at_points()`, and `S1–S6` audits.
2. **Clamped `[0.0, 1.0]` thermal inputs inside `vent_prior.query()` & `FrozenFlowBackbone`:** Clamps `(theta_in, theta_room)` to `[0.0, 1.0]` inside `vent_prior.query()` (and inside `FrozenFlowBackbone.query()` / `query_interior()`) so `v12`'s `temperature` and `buoyancy_vel` heads never extrapolate outside their $[10, 40]\ ^\circ\text{C}$ training box on winter/summer extremes, while keeping the physical amplitude $(\phi_{\text{in}} - \bar{\phi}_0)$ completely unclamped.
3. **Scope of `has_prior = False` & standalone `load_scalar_checkpoint()`:** Stores `vent_prior` inside `ConditionedScalarsRFFMLP`'s `state_dict` (`has_prior` bool buffer) so `load_scalar_checkpoint(path)` runs standalone without external flow files. Because `train_rans_temperature.load_checkpoint()` refuses legacy `v11` checkpoints by design, `has_prior = False` serves strictly for unattached `ConditionedScalarsRFFMLP()` unit-test instances and synthetic flow stubs.
4. **Exact analytical `dTv/dz` for the Richardson number (`Ri`):** Replaces `autograd.grad(tv.sum(), x_tilde)` (which dropped $\partial m_{v12}/\partial\tilde{z}$ on detached $m_{v12}$) with the exact chain rule on the assembled total spatial gradient `grad`, saving `8` backward passes per step.
5. **First-order-only `FrozenFlowBackbone` queries (3-tuple `query()` preserved):** Keeps `flow.query(...)` returning `(u_flow_ms, nu_t, shear_z2)` (with `need_shear: bool = True` default, `False` at boundary/global sites to skip all backward passes) and adds `flow.query_interior(...)` using `evaluate_flow(..., need_jacobian=False)` + first-order `create_graph=False` grads so zero second-order RANS graphs or unused `grad_theta` passes are allocated.
6. **Detached-$T$ psychrometric guard, occupied Row-3 single-window draws & separated `window_5` in `S3`:** Detaches `T` inside $x_{\text{sat}}(T)$ so excess moisture cannot push temperature upward; samples `0..40` occupants on Row `3`'s single-window anchor; and separates `window_5` (`0.69 m` from open `window_4`) from distant shut windows `1, 2, 6` in `S3`.
7. **Complete $M$-sensor `ModuleAReconstructor` (`fit`, `reconstruct`, `fit_arrays`) with scale-invariant per-field weights:** Updates `ModuleAReconstructor.fit()` (`L461`) from `for name in SENSOR_NAMES` to `for name in self.sensor_names` so custom $M$-sensor layouts work through `fit()` and `reconstruct()` as well as `fit_arrays()`, and normalizes inverse-variance weights $w_{i,f} = 1/\sigma_{i,f}^2$ to unit mean *per field* before solving the ridge system.

### Key Literature Takeaways Applied

* **Detrended background-plus-residual learning (`Ma et al., Building Simulation 2026`, §2.1, §3.2.4, §3.2.6):** Using $m_{v12}(\tilde{\mathbf{x}}, \boldsymbol{\mu})$ as the $t > 0$ ventilation trend prevents regression-to-mean bias in sparsely observed zones; dry-air $\text{CO}_2$ conversion, Tukey IQR + Z-score glitch filtering, and propagated sensor variance harden `ModuleAReconstructor`.
* **Two-stage frozen-flow sequential coupling (`Yang et al., Phys. Fluids 2025`; `Laubscher, Phys. Fluids 2021`):** Freezing Navier–Stokes and $\nu_t$ before solving transient scalar transport prevents stiff momentum gradients from corrupting scalar plumes.
* **Lewis-number similarity (`Zhang et al., Phys. Fluids 2024`; `Wei & Ooka, Build. Environ. 2025`):** Because $Le_t = Sc_t / Pr_t = 0.70 / 0.85 = 0.824 \approx 1$, turbulent ventilation plumes for $T$, $x_{\text{H}_2\text{O}}$, and $\text{CO}_2$ share nearly identical 3D spatial morphology, while $\delta_{\text{net}}$ learns the species-specific Neumann/Robin wall adjustments and occupant sources.

---

## 2. Current Sensor Field Setup & Future Extensibility

### 2.1 Plan View ($x$–$y$ Plane, Room $\approx 15.5\text{ m} \times 9.2\text{ m}$)

All `9` current station probes (`P0`, `W1–W6`, `D1–D2`) sit at ceiling height $z = 2.801\text{ m}$. The `25` conditioning anchors (`A`) span $3$ heights, and the `40` occupancy spots (`o`) sit at seated breathing height $z = 1.20\text{ m}$.

```text
y [m]   Window Wall (y = 8.84 m): 6 Active Inlets [w1..w6], 2 Closed End Panes [X]
 9.0 +---[X]----[w1] [w2]----[w3]----[w4] [w5]----[w6]---[X]---+
     |                                                         |
 8.1 |           W1   W2      W3      W4   W5      W6          |  <- 6 Window Probes (z = 2.80 m)
 7.5 |    A     o   o   o   o   A   o   o   o   A   o      A   |  <- Anchors (z = 0.35, 2.75 m)
     |          o   o   o   o       o   o   o       o          |
 4.6 |    A     o   o   o   o  [P0] o   o   o   A   o      A   |  <- Center Probe P0 (z = 2.80 m)
     |          o   o   o   o   A   o   o   o       o          |     Mid Anchors (z = 1.55 m)
 1.5 |    A     o   o   o   o   A   o   o   o   A   o      A   |  <- Anchors (z = 0.35, 2.75 m)
 0.8 |      D1                                      D2         |  <- 2 Door Probes (z = 2.80 m)
 0.1 +----[Door 1]---------------------------------[Door 2]----+
     0    2     4   5   6   8   10    12    14    15.5  x [m]
```

### 2.2 Elevation View ($y$–$z$ Plane, Height $3.14\text{ m}$)

```text
z [m]
 3.1 +---------------------------------------------------------+  Ceiling
 2.8 |   D1,D2                 P0                    W1..W6    |  <- ALL 9 SENSORS (coplanar!)
 2.7 |      A                                           A      |  <- Top Anchors (z = 2.75 m)
     |                                                         |
 1.6 |                         A                               |  <- Mid Anchors (z = 1.55 m)
 1.2 |        o     o     o    o    o     o     o              |  <- Occupants (z = 1.20 m)
     |                                                         |
 0.4 |      A                                           A      |  <- Bottom Anchors (z = 0.35 m)
 0.0 +-[Doors]--------------------------------------[Windows]--+  Floor
     0.1    1.5               4.6                  7.5  8.1 8.8  y [m]
```

### 2.3 Exact Current Station Coordinates (`SENSOR_COORDS_M`)

| Station Name | $x$ (m) | $y$ (m) | $z$ (m) | Zone |
| --- | ---: | ---: | ---: | --- |
| `probe_0` | `7.793` | `4.571` | `2.801` | Room center (ceiling) |
| `probe_window_1` | `4.412` | `8.136` | `2.801` | `0.70 m` inside `window_1` |
| `probe_window_2` | `5.095` | `8.136` | `2.801` | `0.70 m` inside `window_2` |
| `probe_window_3` | `7.793` | `8.136` | `2.801` | `0.70 m` inside `window_3` |
| `probe_window_4` | `9.808` | `8.136` | `2.801` | `0.70 m` inside `window_4` |
| `probe_window_5` | `10.499` | `8.136` | `2.801` | `0.70 m` inside `window_5` |
| `probe_window_6` | `13.197` | `8.136` | `2.801` | `0.70 m` inside `window_6` |
| `probe_door_1` | `2.123` | `0.795` | `2.801` | `0.70 m` inside `door_1` |
| `probe_door_2` | `12.851` | `0.795` | `2.801` | `0.70 m` inside `door_2` |

### 2.4 Hardware Extensibility (Zero PINN Retraining)

Because `ConditionedScalarsRFFMLP` is conditioned on the **25 fixed `ANCHOR_COORDS_M`** evaluated from `ModuleAReconstructor`'s 12-term $\Phi_0$ fit (rather than the `9` raw sensor channels), adding new sensors requires **zero retraining**:

* **Highest-value hardware upgrade:** All `9` current sensors sit on $z = 2.801\text{ m}$, making $\Phi_0$'s 12th column $\cos(\pi z_w) - \cos(\pi z / H)$ constant across all probes (vertical stratification $\alpha_z$ is currently unobservable at $t = 0$). Adding **2–3 sensors at breathing/floor height ($z \approx 0.35\text{–}1.20\text{ m}$)** makes $\alpha_z$ directly identifiable and feeds live vertical stratification into `cond[:, 12]`.

---

## 3. Four-Phase Implementation Plan (`training/train_scalars_pinn.py`)

### Phase 1 — First-Order `FrozenFlowBackbone` Queries & Conservative Variable-Diffusivity CDR

1. **Keep `FrozenFlowBackbone.query()` 3-Tuple Compatible, Clamp `[0, 1]` Thermal Inputs & Skip Boundary Autograd (`~L740–786`):**
   * Clamp `theta_in` and `theta_room` to `[0.0, 1.0]` inside both `query()` and `query_interior()` so `v12`'s `buoyancy_vel` head never extrapolates outside its $[10, 40]\ ^\circ\text{C}$ training box on extreme scenarios.
   * Add `need_shear: bool = True` to `query(self, x_tilde, mu, theta_in, theta_room, *, need_shear: bool = True)` so existing callers/tests unpacking `u_flow, nu_t, shear = flow.query(...)` remain `100%` unbroken.
   * When `need_shear=False` (window BC, wall BC, and global conservation—`24` calls/step), run under `torch.no_grad()` with `evaluate_flow(..., need_jacobian=False, need_laplacian=False)` and return `(u_flow_ms, nu_t, torch.zeros_like(nu_t))` (**zero** autograd passes).
   * Add `query_interior(self, x_tilde, mu, theta_in, theta_room)` for `interior_residuals_for_scenario()`: evaluate `evaluate_flow(..., need_jacobian=False, need_laplacian=False)` on a local `x_leaf = x_tilde.detach().clone().requires_grad_(True)` under `torch.enable_grad()` and compute **first-order only (`create_graph=False`)** spatial derivatives for `du_dz`, `dv_dz`, and `grad_nu_t`:
     ```python
     def query_interior(
         self,
         x_tilde: torch.Tensor,
         mu: torch.Tensor,
         theta_in: torch.Tensor,
         theta_room: torch.Tensor,
     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
         """Return detached (u_flow_ms (N,3), nu_t_m2s (N,1), shear_z2 (N,1), grad_nu_t_ms (N,3)).

         Uses need_jacobian=False + three first-order create_graph=False backward passes (u, v,
         nu_t), avoiding evaluate_flow's create_graph=True second-order graph and unused grad_theta.
         """
         dtype, device = x_tilde.dtype, x_tilde.device
         x_leaf = x_tilde.detach().clone().requires_grad_(True)
         t_in_clamped = theta_in.to(device=device, dtype=dtype).clamp(0.0, 1.0)
         t_rm_clamped = theta_room.to(device=device, dtype=dtype).clamp(0.0, 1.0)
         features = torch.cat(
             [x_leaf, mu.to(device=device, dtype=dtype), t_in_clamped, t_rm_clamped],
             dim=-1,
         )
         with torch.enable_grad():
             field = evaluate_flow(
                 self.model,
                 self.mask_module,
                 features,
                 self.scales,
                 need_jacobian=False,
                 need_laplacian=False,
             )
             u_flow_ms = field.uvw * float(self.scales.u_ref)
             nu_t = eddy_viscosity(
                 field.uvw,
                 field.wall_distance,
                 self.scales.h_room,
                 self.scales.l_ref,
             ) * float(self.scales.u_ref * self.scales.l_ref)
             scale_uz = float(self.scales.u_ref / self.scales.l_ref)
             du_dz = (
                 torch.autograd.grad(
                     field.uvw[:, 0].sum(), x_leaf, create_graph=False, retain_graph=True
                 )[0][:, 2:3]
                 * scale_uz
             )
             dv_dz = (
                 torch.autograd.grad(
                     field.uvw[:, 1].sum(), x_leaf, create_graph=False, retain_graph=True
                 )[0][:, 2:3]
                 * scale_uz
             )
             grad_nu_t = torch.autograd.grad(
                 nu_t.sum(), x_leaf, create_graph=False, retain_graph=False
             )[0] / float(self.scales.l_ref)
             shear_z2 = du_dz**2 + dv_dz**2
         return u_flow_ms.detach(), nu_t.detach(), shear_z2.detach(), grad_nu_t.detach()
     ```

2. **Conservative Variable-Diffusivity Drift in `cdr_residual()` (`~L869–910`):**
   * Add optional `grad_d_parallel: torch.Tensor | None = None` (`(N, 3)` in $\text{m}/\text{s}$: `grad_nu_t / SC_TURBULENT` for $\text{CO}_2, \text{H}_2\text{O}$ and `grad_nu_t / PR_TURBULENT` for $T$) and `grad_d_z: torch.Tensor | None = None` (`(N, 1)` in $\text{m}/\text{s}$: `grad_d_parallel[:, 2:3] * d_z_factor.detach()`, treating the local Richardson damping factor $f_{Ri}$ as locally frozen so second derivatives of flow velocity are not needed).
   * In `cdr_residual()`, include the conservative drift term $L_{\text{ref}}(\partial_x D_\parallel \partial_{\tilde{x}}\phi + \partial_y D_\parallel \partial_{\tilde{y}}\phi + \partial_z D_z \partial_{\tilde{z}}\phi)$:
     ```python
     diffusion = (
         d_parallel * (hess_diag[:, 0:1] + hess_diag[:, 1:2]) + d_z * hess_diag[:, 2:3]
     )
     if grad_d_parallel is not None:
         dz_grad = grad_d_parallel[:, 2:3] if grad_d_z is None else grad_d_z
         diffusion = diffusion + float(l_ref) * (
             grad_d_parallel[:, 0:1] * grad_phi[:, 0:1]
             + grad_d_parallel[:, 1:2] * grad_phi[:, 1:2]
             + dz_grad * grad_phi[:, 2:3]
         )
     ```

---

### Phase 2 — Self-Contained `v12` Ventilation Prior Across All `7` Sites & Exact `dTv/dz`

1. **Bundle the Frozen `v12` Ventilation Prior Inside `ConditionedScalarsRFFMLP` (`~L545–635`):**
   * Keep `ConditionedScalarsRFFMLP.forward(self, x_tilde, tau_tilde, cond, phi0_phys)` **unchanged as the 4-argument trainable branch** returning $\hat{\phi}_{\text{train}}$ so every existing direct unit-test call (`model(x_tilde, tau_tilde, cond, phi0)`) continues to work without modification.
   * Add a lightweight frozen submodule `FrozenVentilationPrior(nn.Module)` (`51,974` non-trainable parameters = `~208 KB` in `float32`: `frequencies` `(3, 128)`, `inlet_x_tilde` `(6,)`, `inlet_y_tilde` `()`, `has_prior` bool buffer, and `temperature` `270 -> 128 -> 128 -> 6` with `requires_grad_(False)`).
   * Inside `FrozenVentilationPrior.query(x_tilde, mu, theta_in, theta_room, order=0|1|2)`:
     * **Clamp `(theta_in, theta_room)` to `[0.0, 1.0]`** (`theta_in.clamp(0.0, 1.0)`, `theta_room.clamp(0.0, 1.0)`) before building the 270-dim input so `v12`'s temperature head never extrapolates outside its $[10, 40]\ ^\circ\text{C}$ training domain on extreme outdoor/initial temperatures, while leaving the physical amplitude $(\phi_{\text{in}} - \bar{\phi}_0)$ outside the prior completely unclamped.
   * Add `model.attach_flow_prior(flow.model, flow_arch=...)`:
     * When `flow_arch == "fourier_mlp_v12_steady_msrff"`, copy `frequencies`, `inlet_x_tilde`, `inlet_y_tilde`, and `temperature.state_dict()` into `model.vent_prior`, set `has_prior = True`, and zero-initialize the final linear layer (`[-1]`) of `head_co2`, `head_h2o`, and `head_temp` so step `0` starts cleanly on $\phi_0 + \hat{\phi}_{\text{prior}}$.
     * **Scope of `has_prior = False`:** Because `train_rans_temperature.load_checkpoint()` refuses legacy `v11` checkpoints by design, `has_prior = False` (`vent_prior` returning `0.0` identically) is strictly for unattached `ConditionedScalarsRFFMLP()` instances and synthetic unit-test flow stubs.
   * Because `vent_prior` lives inside `model.state_dict()`, `save_scalar_checkpoint()` and `load_scalar_checkpoint()` automatically persist and restore it — **standalone inference works anywhere on disk without needing `--flow-checkpoint`**.

2. **Exact Additive Prior & Detached Analytical Derivatives Helper (`evaluate_scalar_with_prior`):**
   * For scenario `index`, let $\Delta\phi_{\text{vent}} = \phi_{\text{in}} - \bar{\phi}_0$ (`(1, 3)`, where $\bar{\phi}_0 = \text{setup.coefficients}[\text{index}, :, 0]$ is a spatial constant and $\phi_{\text{in}} = [C_{\text{amb}},\, x_{\text{in}},\, T_{\text{in}}]$), $\theta_{\text{in}} = (T_{\text{in}} - 10)/30$, and $\theta_{\text{room}} = (\bar{T}_0 - 10)/30$ (clamped to `[0, 1]` inside `vent_prior.query`).
   * Query `model.vent_prior.query(x_tilde, mu, theta_in, theta_room, order=0|1|2)`:
     * `order=0` (`torch.no_grad()`): returns `(m, None, None)` — used by `predict_at_points()`, `t_wall` (`wall_global`), `bulk` (`d_tau_bulk` only differentiates in $\tilde{\tau}$, where $m$ is constant in $\tilde{\tau}$), and `S1–S6` audits.
     * `order=1` (1 first-order `create_graph=False` pass on a local `x_leaf`): returns detached `(m, grad_m, None)` — used by `window`, `door`, and `wall` BCs.
     * `order=2` (`grad_m` with `create_graph=True` + 3 diagonal `hess_diag_m` passes with `create_graph=False`, all detached): returns `(m, grad_m, hess_diag_m)` — used only by `interior_residuals_for_scenario()`.
   * Assemble `(pred, d_tau, grad_x, hess_diag_x)` up to requested `deriv_order` (`0`, `1`, `'tau'`, or `2`):
     $$\hat{\phi}(\tilde{\mathbf{x}}, \tilde{\tau}) = \hat{\phi}_{\text{train}}(\tilde{\mathbf{x}}, \tilde{\tau}) + g(\tilde{\tau})\,m_{v12}(\tilde{\mathbf{x}})\,(\phi_{\text{in}} - \bar{\phi}_0)$$
     with $r = 2 + 30 Q^*$, $g(\tilde{\tau}) = 1 - e^{-r\tilde{\tau}}$, and $g'(\tilde{\tau}) = r\,e^{-r\tilde{\tau}}$:
     * `pred = pred_train + (g * m) * delta_vent`
     * `d_tau = d_tau_train + (g_prime * m) * delta_vent` *(for `'tau'` and `2`)*
     * `grad_x = grad_train + (g * grad_m).unsqueeze(1) * delta_vent.unsqueeze(-1)` *(for `1` and `2`, shape `(N, 3, 3)`)*
     * `hess_x = hess_train + (g * hess_diag_m).unsqueeze(1) * delta_vent.unsqueeze(-1)` *(for `2`, shape `(N, 3, 3)`)*
   * **All `7` call sites share this unified field:**
     1. `interior_residuals_for_scenario` (`deriv_order=2`, `flow.query_interior`)
     2. `compute_loss_terms` — window Danckwerts BC (`deriv_order=1`, `flow.query(..., need_shear=False)`)
     3. `compute_loss_terms` — door Neumann BC (`deriv_order=1`)
     4. `compute_loss_terms` — wall Neumann/Robin BC (`deriv_order=1`, `flow.query(..., need_shear=False)`)
     5. `compute_loss_terms` — global conservation `pred_bulk` & `d_tau_bulk` (`deriv_order='tau'`, `flow.query(..., need_shear=False)`) and `t_wall` (`deriv_order=0`)
     6. `predict_at_points` (`deriv_order=0`) — progress figures & `S1–S5` audits automatically include the prior
     7. `audit_scalars_field` `S6` ($\tilde{\tau} = 0 \implies g(0) = 0 \implies \hat{\phi} \equiv \phi_0$ to `0.0`, whether called via `model(...)` or `evaluate_scalar_with_prior(...)`).

3. **Fix `grad_tv` / Richardson Number Using Assembled `grad` (`~L1578–1583`):**
   * Replace `grad_tv = torch.autograd.grad(tv.sum(), x_tilde, retain_graph=True)[0]` with the exact analytical chain rule on $T_v = (T + 273.15)(1 + 0.378\,x_{\text{H}_2\text{O}})$ using the total spatial gradient `grad` (which already includes $\partial m_{v12}/\partial\tilde{z}$):
     ```python
     tv = virtual_temp_kelvin(pred[:, 2:3], pred[:, 1:2])
     tv_mean = tv.detach().mean(dim=0, keepdim=True)
     dtv_dz_tilde = (
         (1.0 + 0.378 * pred[:, 1:2]) * grad[:, 2, 2:3]
         + 0.378 * (pred[:, 2:3] + 273.15) * grad[:, 1, 2:3]
     )
     dtv_dz_physical = dtv_dz_tilde / l_ref
     ri = richardson_number(dtv_dz_physical, tv_mean, shear)
     ```

---

### Phase 3 — Detached-$T$ Psychrometric Guard, Occupied Single-Window Row & `S3` Audit

1. **Detached-$T$ Psychrometric Saturation Guard (`interior_residuals_for_scenario` / `compute_loss_terms`):**
   * Compute saturation mole fraction with **detached** temperature (`pred[:, 2:3].detach().clamp(-20.0, 60.0)`) so `pde_h2o` never pushes temperature upward to hide excess moisture:
     ```python
     x_sat = (magnus_psat_hpa(pred[:, 2:3].detach().clamp(-20.0, 60.0)) / float(P_ATM_HPA)).detach()
     psychro_penalty = (
         F.relu(-pred[:, 1:2]) + F.relu(pred[:, 1:2] - x_sat)
     ) / float(DELTA_X)
     ```
   * Fold `psychro_penalty.mean()` into `pde_h2o` (and apply the same detached check on `pred_bulk` into `mass_h2o`), keeping `SCALAR_LOSS_KEYS` at `12` keys.

2. **Occupied Single-Window Anchor Row (`sample_scenario_setup`, `~L1107–1135`):**
   * Set `SCENARIO_ANCHOR_ROWS = 4`:
     * Row `0` (`batch >= 1`): all windows shut, `0` people (flat steady anchor).
     * Row `1` (`batch >= 2`): all windows shut, `15..40` people (`S1` accumulation).
     * Row `2` (`batch >= 3`): multi-window open flush, `0` people (`S2` empty flush).
     * Row `3` (`batch >= 4`): **single-window open** (`1` random window $k \in \{0..5\}$ at $\mu_k \sim \text{Uniform}(0.2, 0.8)$, other `5` shut) with **`people[3] = int(rng.integers(0, N_MAX + 1))`** so both empty and occupied single-window rooms are trained on every step.

3. **Extended Multi-Scalar `S3` Audit (`audit_scalars_field`, `~L2996–3020`):**
   * In `S3` (`window_4` open at $\mu_4 = 0.8$, initial `1400 ppm`, `50% RH` at `24 °C`, outdoor `420 ppm`, `40% RH` at `16 °C`):
     * Check selective drops (`near_drop > far_drop` and `near_drop > 0`) across **all three scalars**: $\text{CO}_2$ (`S3_near_drop_ppm`), moisture (`S3_near_drop_x`), and temperature (`S3_near_drop_temp_c`), requiring all three to pass for `S3_pass`.
     * Log distant unventilated shut windows (`window_1, window_2, window_6`, $> 3.3\text{ m}$ from `window_4`) separately from adjacent `window_5` (`0.69 m` from `window_4`, physically inside `window_4`'s spreading plume).

---

### Phase 4 — Architecture Version Bump & Complete $M$-Sensor `ModuleAReconstructor`

1. **Bump `SCALAR_MODEL_ARCH = "scalars_rff_mlp_v3"` (`~L2004`):**
   * Record `"has_vent_prior": bool(model.vent_prior.has_prior.item())` in `model_shape` inside `save_scalar_checkpoint()` and restore seamlessly via `model.load_state_dict(payload["model"])` in `load_scalar_checkpoint()`.

2. **Extensible, Scale-Invariant `ModuleAReconstructor` (`~L429–486`, Including `fit()` & `reconstruct()`):**
   * Allow arbitrary $M \ge 1$ sensors in `__init__(self, basis, sensor_coords_m=SENSOR_COORDS_M, sensor_names: Sequence[str] | None = None)`:
     * Validate `self.sensor_coords_m.ndim == 2 and self.sensor_coords_m.shape[1] == 3 and len(self.sensor_coords_m) >= 1`.
     * Set:
       ```python
       if sensor_names is not None:
           if len(sensor_names) != len(self.sensor_coords_m):
               raise ValueError(
                   f"expected {len(self.sensor_coords_m)} sensor_names, got {len(sensor_names)}"
               )
           self.sensor_names = tuple(str(name) for name in sensor_names)
       elif len(self.sensor_coords_m) == len(SENSOR_NAMES):
           self.sensor_names = SENSOR_NAMES
       else:
           self.sensor_names = tuple(f"probe_{i}" for i in range(len(self.sensor_coords_m)))
       ```
   * **Update `fit()` (`L461`)** from `rows = [readings[name] for name in SENSOR_NAMES]` to:
     ```python
     def fit(
         self,
         readings: Mapping[str, Mapping[str, float]],
         weights: np.ndarray | None = None,
     ) -> np.ndarray:
         rows = [readings[name] for name in self.sensor_names]
         return self.fit_arrays(
             np.array([row["co2_ppm"] for row in rows], dtype=np.float64),
             np.array([row["temp_c"] for row in rows], dtype=np.float64),
             np.array([row["rh_pct"] for row in rows], dtype=np.float64),
             weights=weights,
         )
     ```
     (and forward optional `weights: np.ndarray | None = None` in `reconstruct(self, readings, query_coords_m, weights=None)` as well so custom $M$-sensor layouts work seamlessly across `fit_arrays()`, `fit()`, and `reconstruct()`).
   * In `fit_arrays(self, co2_wet_ppm, temp_c, rh_pct, weights: np.ndarray | None = None)`:
     * Validate `len(co2) == len(temp) == len(rh) == len(self.sensor_coords_m)`.
     * When `weights` is `None`, use the pre-factored unweighted `self._solver`.
     * When `weights` (`(M,)` or `(M, 3)` inverse variances $1/\sigma_{i,f}^2$) is provided, normalize weights to unit mean **per field** ($\tilde{w}_{:, f} = w_{:, f} / \operatorname{mean}(w_{:, f})$) and solve $(A^\top \tilde{W}_f A + \lambda_f I)\theta_f = A^\top \tilde{W}_f y_f$ with $\lambda_f = \texttt{RIDGE\_LAMBDA}\cdot\operatorname{tr}(A^\top \tilde{W}_f A)/12$.
   * Add `filter_sensor_outliers(values: np.ndarray, z_thresh: float = 3.5) -> np.ndarray` (Tukey IQR fence + MAD Z-score boolean inlier mask) for live sensor preprocessing.

3. **Unit Tests (Test-First):**
   * `test_additive_ventilation_prior_derivatives_match_live_autograd_all_orders`: verify `deriv_order` `0`, `1`, `'tau'`, and `2` match full live `autograd.grad` through `vent_prior` (`atol=1e-12` in `float64`), including exact analytical `dtv_dz_tilde`, and verify `[0.0, 1.0]` clamping on out-of-range `(theta_in, theta_room)` (e.g. `t_in_c = 2.0 °C`, `t_room_c = 45.0 °C`).
   * `test_scalar_checkpoint_roundtrip_is_standalone_with_v12_prior`: save and reload a `v3` checkpoint via `load_scalar_checkpoint()` after deleting the source flow file and verify `predict_at_points()` reproduces identical $\tau > 0$ predictions, while direct 4-argument `model(x, tau, cond, phi0)` calls remain intact.
   * `test_conservative_cdr_includes_grad_d_drift_and_query_skips_boundary_grad`: verify `cdr_residual` drift and `flow.query(..., need_shear=False)` under `no_grad`.
   * `test_reconstructor_fit_and_reconstruct_support_extended_vertical_sensors_and_weights`: verify a `12`-sensor dictionary (`9` ceiling + `3` breathing-height probes) works through `fit()` and `reconstruct()` to recover vertical stratification $\alpha_z$, and verify scale-invariant weighted ridge matches unweighted ridge under uniform per-field $\sigma_f^2$.

---

## 4. Verification & Production Launch Sequence (Once `rans_v12_base` Finishes)

1. **Docs, Lint, Unit Tests & CPU Smoke Check:**
   ```bash
   .venv/bin/python docs/build_model_docs.py
   .venv/bin/python -m ruff format training/train_scalars_pinn.py tests/ docs/build_model_docs.py
   .venv/bin/python -m ruff check training/train_scalars_pinn.py tests/ docs/build_model_docs.py --select E4,E7,E9,F
   PYTHONPATH=. .venv/bin/python -m pytest -q
   PYTHONPATH=. .venv/bin/python training/train_scalars_pinn.py \
     --flow-checkpoint outputs/<date>/rans_v12_base/model_final.pth \
     --smoke --tag smoke_scalars_v3 --device cpu --no-terminal-images
   rm -rf outputs/$(date +%Y-%m-%d)/smoke_scalars_v3
   ```
2. **Production `25,000`-Step Coupled Scalar Training on M5 MPS:**
   ```bash
   caffeinate -i .venv/bin/python training/train_scalars_pinn.py \
     --flow-checkpoint outputs/<date>/rans_v12_base/model_final.pth \
     --tag scalars_v3_v12 --device mps --no-terminal-images
   ```
3. **Acceptance Gates (`audit_005000.json` $\to$ `audit_scalars.json` at `25,000`):**
   * `S1_pass = True` (`CO2` & `H2O` closed-room accumulation error `< 4%`, `T` Robin accumulation error `< 10%`).
   * `S2_pass = True` (monotone flushing across `t = 0, 15, 60, 300 s` for all 3 fields).
   * `S3_pass = True` (selective single-window `window_4` drop `near > far > 0` for **`CO2`, `x_H2O`, and `T`**, with unventilated shut windows `1, 2, 6` holding flat).
   * `S4_pass = True` (monotone occupancy response across `0, 10, 20, 40` people for all 3 fields).
   * `S5_pass = True` (`0.0 <= S5_rh_min` and `S5_rh_max <= 100.0` unclamped, plus cooling-at-constant-$x$ RH rise).
   * `S6_pass = True` (`S6_t0_max_error == 0.0` exact hard $t = 0$ constraint).