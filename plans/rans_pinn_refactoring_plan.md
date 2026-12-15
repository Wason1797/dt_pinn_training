# Agent Implementation Spec: High-Impact Loss, Regime, and Performance Refactors for `training/rans_train.py`

## Scope & Constraints for the Coding Agent

* **Target File:** `training/rans_train.py` (plus minor resume/eval bugfixes noted in Section 2.4)
* **Architectural Constraint:** Keep `ModifiedFourierNet` and `FluidMask` (with one clean parameter-routing adjustment in 1.5) intact. Do **not** introduce auxiliary neural networks (no pre-fit distance MLPs), vector potentials ($\nabla \times \mathbf{\Psi}$), Augmented Lagrangian multipliers, or external third-party packages.
* **Verification Gate:** Every refactor must preserve CLI compatibility (`--smoke`, `--dry-run`, `--resume`) and checkpoint format (`save_checkpoint` / `load_checkpoint`). Run `.venv/bin/python training/rans_train.py --smoke` after each phase to verify shapes, finite losses, and step times.

---

## Diagnostic Update from `RANS_EVAL_i25996.md` (Why the Plan Changed)

Evaluating `model_interrupted.pth` at iteration 25,996 (1,996 steps into Stage 4) proved two things that directly change the loss priorities:

1. **The $13.17\text{ m/s}$ Velocity Spike is a Door-Aperture Jet Caused by `floor_door_flux > floor_windows`:**
   Every peak speed in the 11-case sweep ($13.17\text{ m/s}$ at $v=4\text{ m/s}$, $11.14\text{ m/s}$ at $v=3\text{ m/s}$) sits at `y = 0.16 m, x = 2.14 m` — right inside `door_0`. Because `door_flux` is floored at `3.0` against **imposed** inflow `q_in`, while `windows` has **no floor** (`w = 0.89`, raw loss barely moving from `0.110` to `0.082`), whenever windows under-deliver ($13.96\text{ m}^3\text{/s}$ delivered vs. $36.27\text{ m}^3\text{/s}$ imposed at $v=4\text{ m/s}$; `door/win` up to `5.97` at $v=1\text{ m/s}$), the optimizer manufactures mass inside the room and blasts a narrow $13\text{ m/s}$ jet out of `door_0` to satisfy `door_flux`!
2. **Non-Monotone $\mu$ Inversion ($Q_{\text{win}} = 25.24 \to 13.96 \to 3.63\text{ m}^3\text{/s}$ from $3 \to 5\text{ m/s}$) Comes from Sinusoidal Wrapping of $\mu$ in the Fourier Layer + Unfloored `windows` MSE/L1:**
   Passing $\mu_1 \dots \mu_6$ through $\sin(2\pi \mathbf{X} \mathbf{F})$ and $\cos(2\pi \mathbf{X} \mathbf{F})$ causes periodic wrapping when trainable frequencies grow, so increasing $\mu$ from $0.6 \to 1.0$ wraps past the peak of $\sin(\cdot)$ and **inverts** the predicted velocity! Tsgoev et al. (2026) specifically documented this Fourier parametric failure mode (42–64% higher error across flow regimes).
3. **Continuity *Did* Drop 3.5× Once Stage 4 Reached 6,400 Fine Points:**
   A4 dropped from `5.105` (iter 20,000) to `1.475` (iter 25,996), confirming that point density + steady fine-grid steps actively reduce divergence—provided `door_flux` stops forcing artificial mass creation when `windows` lags behind.

---

## Part 1: Loss Function & Physics Refactors (No Complex Math)

### 1.1 Fix the `windows` vs. `door_flux` Tug-of-War & Prevent Momentum Starvation

**Why (`i25996` finding):** `door_flux` (`floor = 3.0`) demands that doors exhaust the *imposed* window flow `q_in`, while `windows` (`floor = 0.0`, weight `0.89`) is allowed to deliver only 8–38% of `q_in`. That mismatch forces the PDE to invent mass (`door/win = 5.97` at $v = 1\text{ m/s}$) and shoot $13.17\text{ m/s}$ jets out of `door_0`. Meanwhile, `flux` (unnormalized) is dead (`0.1%` share), and `momentum_x,y,z` have no floor (`4.6%` share).

**What to change:**

1. **Floor `windows` ABOVE `door_flux`, and couple `flux` (normalized) to *measured* inflow:**
   * Add `floor_windows: float = 8.0` and `floor_momentum: float = 2.0` to `RunConfig`.
   * Lower `floor_door_flux` from `3.0` to `1.0` (or `0.0`) and replace the dead unnormalized `"flux"` term with a **`q_ref`-normalized measured mass balance**:
     $$R_{\text{balance}} = \frac{Q_{\text{door}}^{\text{measured}} - Q_{\text{win}}^{\text{measured}}}{q_{\text{ref}}}$$
     with `floor_flux: float = 3.0`.
   * **Why this works:** `windows` (`floor = 8.0`) now forces the inlets to actually deliver `q_in` first, while normalized `flux` (`floor = 3.0`) forces doors to pass *what actually entered the windows* rather than manufacturing phantom air at `door_0` when `windows` hasn't converged yet!
2. **Switch `windows` from L1 to Squared Error + Normal-Flux Penalty (or Huber):**
   * Currently `windows` uses `.abs().sum(dim=1).mean()`, whose gradient magnitude is constant ($\pm 1$) regardless of whether an inlet is off by $0.05\text{ m/s}$ or $4.5\text{ m/s}$ (explaining why `windows` barely moved from `0.110 -> 0.082` in Stage 4 while MSE terms `door_flux` and `slab_flux` dropped $14\text{--}21\times$).
   * Change `scalar_losses` for `"windows"` to MSE (scaled by $(U_{\text{ref}}/u_{\text{max}})^2 \approx 6.26$ so it is $O(1)$ at unit error):
     ```python
     losses["windows"] = (residuals["windows"].pow(2).sum(dim=1)).mean() * (scales.u_ref / scales.u_max) ** 2
     ```
     Now a window delivering 8% of $5\text{ m/s}$ produces a massive restoring gradient instead of a flat L1 slope.

### 1.2 Decouple Parameters $(\tau, \mu_1 \dots \mu_6)$ from the Periodic `sin`/`cos` Lift

**Why (`i25996` finding):** At iteration 25,996, `Q_win` rises up to $v = 3\text{ m/s}$ ($25.24\text{ m}^3\text{/s}$) and then **inverts and collapses** at $v = 4\text{ m/s}$ ($13.96\text{ m}^3\text{/s}$) and $v = 5\text{ m/s}$ ($3.63\text{ m}^3\text{/s}$). In `ModifiedFourierNet`, `features` `(N, 10)` multiplies all 10 inputs—including $\mu \in [0,1]^6$—into `sin(2*pi * features @ frequencies)`. Because `self.frequencies` is trainable, any frequency $> 0.25$ causes $\sin(2\pi f \mu)$ to bend downward and invert as $\mu \to 1$, destroying monotonicity ("faster inlet $\to$ more mass").

**What to change in `ModifiedFourierNet` (3-line change, same architecture width/depth):**

* Apply the Fourier `sin`/`cos` lift **only** to the 3 spatial coordinates `features[:, :3]` (`frequencies` shape `(3, n_f)`), and concatenate the raw linear parameters `features[:, 3:]` (`tau` and `mu_1..mu_6`, 7 scalars) directly onto `encoded`:
  ```python
  angle = 2.0 * math.pi * features[:, :3] @ self.frequencies  # frequencies is (3, n_f)
  encoded = torch.cat([torch.sin(angle), torch.cos(angle), features[:, 3:]], dim=-1)  # (N, 2*n_f + 7)
  ```
* Update `gate1`, `gate2`, and `first` input dimensions from `2 * n_f` to `2 * n_f + (in_features - 3)`.
* **Result:** Spatial coordinates keep full multi-scale Fourier representation, while $\mu_1 \dots \mu_6$ enter monotonically without sinusoidal phase-wrapping (matching Tsgoev et al., 2026).

### 1.3 Anchor the Pressure Gauge & Tame Door Jets (`p = 0` Dirichlet + Outflow Gradient)

**Why (`i25996` finding):** Currently `door_residual()` enforces $-\tilde{p}\mathbf{n} + 2\nu_{\text{eff}}\tilde{\mathbf{S}}\mathbf{n} - \text{backflow} = \mathbf{0}$. Because $\tilde{p}$ and $2\nu_{\text{eff}}\frac{\partial \tilde{v}}{\partial \tilde{y}}$ appear in the same sum, the network can spike local velocity gradient $\frac{\partial \tilde{v}}{\partial \tilde{y}}$ inside `door_0` (producing the $13.17\text{ m/s}$ door spike and $54.4\% / 45.6\%$ door asymmetry) and cancel it by shifting $\tilde{p}$.

**What to change in `door_residual()`:**

* Separate the pressure gauge $\tilde{p}|_{\text{doors}} = 0$ from the zero-normal-gradient outflow condition $(\nabla \tilde{\mathbf{u}})\mathbf{n}_{\text{out}} = \mathbf{0}$ so they cannot cancel each other:
  ```python
  normal = outward.reshape(-1, 3)
  normal_component = (field.uvw * normal).sum(dim=1, keepdim=True)
  backflow = 0.5 * theta0(normal_component, delta_backflow) * (field.uvw ** 2).sum(dim=1, keepdim=True)
  du_dn = (field.jacobian * normal.unsqueeze(1)).sum(dim=-1)  # (N, 3) zero normal velocity gradient
  p_err = field.pressure + backflow                           # (N, 1) p = 0 on outflow + backflow penalty
  return torch.cat([p_err, 2.0 * nu_eff * du_dn], dim=1)      # (N, 4), reduced via .pow(2).sum(dim=1).mean()
  ```

### 1.4 Energy-Safe Skew-Symmetric Advection in `momentum_residual()`

**Why:** Non-conservative advection $(\tilde{\mathbf{u}} \cdot \nabla)\tilde{\mathbf{u}}$ injects artificial kinetic energy proportional to $-\frac{1}{2}|\tilde{\mathbf{u}}|^2 (\nabla \cdot \tilde{\mathbf{u}})$ wherever $\nabla \cdot \tilde{\mathbf{u}} < 0$ (such as the converging throat ahead of `door_0`). Adding $\frac{1}{2}\tilde{\mathbf{u}}(\nabla \cdot \tilde{\mathbf{u}})$ eliminates spurious energy creation mid-training while remaining identical to $(\tilde{\mathbf{u}} \cdot \nabla)\tilde{\mathbf{u}}$ when $\nabla \cdot \tilde{\mathbf{u}} = 0$.

**What to change in `momentum_residual()`:**

```python
divergence = jac.diagonal(dim1=1, dim2=2).sum(dim=1, keepdim=True)
advection = (jac * uvw.unsqueeze(1)).sum(dim=-1) + 0.5 * uvw * divergence
```

### 1.5 Analytically Seal Closed Panes (`window_0`, `window_7`) & Smooth Wall Distance

**Why (`i25996` finding):** At iter 25,996, sealed-pane leakage doubled (`A2_sealed_mean_speed_ms`: `8.48e-4 -> 1.83e-3`), and in asymmetric shut-window cases (`2 shut`), closed windows leaked up to `0.91 m³/s` because `A2_sealed_mask_mean` is `0.0449` (`4.5%` open). Meanwhile, `A5_wall_slope` regressed from `0.708` to `0.611`.

**What to change:**

1. Increase `grid_smooth_voxels` in `RunConfig` from `1.0` to `1.5` to soften voxel-cell derivative jumps near walls.
2. Pass the two `geometry.closed_windows` aperture boxes (`low`, `high`, `plane`) as small buffers into `FluidMask`. Compute exact point-to-rectangle distance $d_{\text{sealed}}(\mathbf{x})$ to both closed panes and multiply `ell = ell * torch.tanh(d_sealed / self.delta_wall)`. This guarantees `A2_sealed_mask_mean == 0.0000` without shrinking open window masks.

---

## Part 2: Training Regime & Operational Bugfixes

### 2.1 Sample $\mu \in [0, 1]^6$ Across ALL Four Stages (Eliminate the Stage-4 Cold-Start Shock)

**Why (`i25996` finding):** Stages 1–3 spent 24,000 steps (22 hours!) memorizing `mu = 0.5`. When Stage 4 finally turned on random $\mu$, `A6` sensitivity immediately **halved** (`1.014 -> 0.514`) as the network unlearned its overfit `mu = 0.5` mapping, and `v = 1 m/s` & `v = 5 m/s` remained severely broken.

**What to change:**

1. In `plan_stages()`, set `parameterised = True` for **all four stages** (`index in (0, 1, 2, 3)`).
2. Strengthen `sample_parameters(n, rng)` to explicitly bracket the corners of `[0, 1]^6` when `n >= 4` (default `batch_mu = 8`):
   * 1 row: all-closed `0.0` anchor (guarantees A3 = 0).
   * 1 row: high-speed symmetric/near-max anchor `rng.uniform(0.8, 1.0, size=6)` (fixes the $v = 4\text{--}5\text{ m/s}$ collapse).
   * 2 rows: sparse single-inlet / dual-inlet draws (preserves A6 single-window sensitivity and trains `1..5 shut` cases).
   * Remaining rows (`4` of `8`): scrambled Sobol over `[0, 1]^6` (include low-speed `0.1..0.3` coverage so $v = 1\text{ m/s}$ is well-trained).
3. Expand `audit_field()` to test **three speed points** (`mu = 0.2`, `mu = 0.5`, `mu = 1.0`) and log monotonicity (`Q_win(0.2) < Q_win(0.5) < Q_win(1.0)`) directly in `audit.json`.

### 2.2 Persist Optimizer State on Stage Transitions *and* Checkpoints

**Why (`i25996` finding):** Section 6 of `RANS_EVAL_i25996.md` notes an important correction: `save_checkpoint()` currently **does not save** `optimiser.state_dict()` or `balancer` weights (`torch.save` only writes `model`, `mask`, `config`, `scales`, `stage_index`, `stage_step`, `iteration`, `previous_state`). Both stage boundaries *and* `--resume` start with a cold Adam optimizer (`v_t = 0`), causing destructive step-1 jumps.

**What to change:**

1. Create `optimiser = torch.optim.Adam(...)` **once** before the stage loop; at each new stage, update `group["lr"] = stage.lr` on the existing optimizer instead of re-instantiating `Adam`.
2. Save and restore `"optimiser": optimiser.state_dict()` and `"balancer_weights": weights` inside `save_checkpoint()` and `load_checkpoint()` so `--resume` is truly seamless.
3. Add `--run-date` CLI argument (defaulting to `""` $\to$ today, or inheriting `payload["config"]["run_date"]` when `--resume` is passed unless overridden) so resuming a run past midnight appends cleanly to the same run directory instead of splitting `loss_history.csv` across two dates!
4. Set gentle viscosity continuation in `RunConfig`: `nu_floor_w1: float = 5e-4`, `nu_floor_w2: float = 1e-4`, `nu_floor_w3: float = 0.0`, `nu_floor_steady: float = 0.0`.

### 2.3 Wire Existing `refine_by_residual()` (RAR) + Fix `eval_field_sweep.py` NaN Check

1. **Activate RAR in Stages 3 & 4:** Keep a persistent `rar_anchors` tensor of `15%` of `points_interior` (`960` points), refreshed every `2_000` steps from a `20_000`-point fluid pool scored by `|continuity| + ||momentum||` averaged across `mu = 0.3` and `mu = 0.9`.
2. **Fix false-negative leak assertion in `scripts/eval_field_sweep.py`:** Exclude rows where `Q_imp == 0` (the `all shut` case) before computing `leak / Q_imp` so `0/0 = NaN` no longer causes `all(value < 0.05 ...)` to print `NO` when max leak is `0.030`.

---

## Part 3: Performance Improvements (5×–10× Faster Training on MPS/CUDA)

At **4.94–5.19 s/step** in Stage 4, iterating on loss changes takes 32 hours per run. Implement these five optimizations to drop step time to **~0.4–0.7 s/step** (3–5 hours total, or 4× more collocation points in the same time).

### 3.1 Replace 18 Spatial Autograd Passes with Central Finite-Difference Stencils (5×–8× Speedup)

**Why:** `RANS_EVAL_i25996.md` Section 2 confirms that central finite-difference divergence on the lattice agrees closely with exact autograd A4 (`audit A4 / finite difference = 1.19–1.31, mean 1.25`). Replacing the **18 nested `autograd.grad(..., create_graph=True)` passes per chunk** (75 graph builds per step!) with a batched 7-point spatial stencil ($h = 10^{-2}$ in dimensionless $\tilde{\mathbf{x}}$, plus $\tau \pm h_\tau$ in transient stages) per **Tsgoev et al. (2026, Section 3.1.3 & Appendix A)** cuts unified memory from 14–21 GB down to ~2 GB and eliminates `interior_chunks`.

**How to implement (`use_fd_derivatives: bool = True` in `RunConfig`, `fd_step: float = 1e-2`):**

1. For interior `features` `(N, 10)`, build 7 spatial stencil points ($\tilde{\mathbf{x}}_0, \tilde{\mathbf{x}}_0 \pm h\mathbf{e}_x, \tilde{\mathbf{x}}_0 \pm h\mathbf{e}_y, \tilde{\mathbf{x}}_0 \pm h\mathbf{e}_z$; 9 points if `stage.transient` by adding $\tau_0 \pm h_\tau$).
2. Evaluate `model` and `mask_module` in **one single forward pass** `(K * N, 10)` with standard first-order backprop wrt network weights (**zero** `autograd.grad` calls!).
3. Compute $\nabla \tilde{\mathbf{u}}$, $\nabla \tilde{p}$, $\nabla \nu_{\text{eff}}$, and $\tilde{\nabla}^2 \tilde{\mathbf{u}}$ directly from stencil differences:
   $$\frac{\partial f}{\partial \tilde{x}_i} = \frac{f(\tilde{\mathbf{x}} + h\mathbf{e}_i) - f(\tilde{\mathbf{x}} - h\mathbf{e}_i)}{2h}, \qquad \tilde{\nabla}^2 \tilde{\mathbf{u}} = \sum_{i=1}^3 \frac{\tilde{\mathbf{u}}(\tilde{\mathbf{x}} + h\mathbf{e}_i) - 2\tilde{\mathbf{u}}(\tilde{\mathbf{x}}) + \tilde{\mathbf{u}}(\tilde{\mathbf{x}} - h\mathbf{e}_i)}{h^2}$$
4. Use a 2-point inward normal stencil ($\tilde{\mathbf{x}}_{\text{door}}$ and $\tilde{\mathbf{x}}_{\text{door}} - h\mathbf{n}_{\text{out}}$) for `du_dn` on `doors` so `door_residual()` also uses zero `autograd.grad` calls.
5. Once memory drops 7×, double `points_interior` from `6_400` to `16_000–25_600` to drive A4 divergence well below `0.5`.

*(Note: Keep `evaluate(..., need_jacobian=True)` intact for `audit_field()` so A4 is still audited with exact `autograd`!)*

### 3.2 Eliminate All 27 Mid-Step GPU $\to$ CPU Sync Stalls

**Why:** Calling `float(value.detach())` or `.item()` flushes the Metal/CUDA queue and blocks the CPU. `accumulate_step()` calls `float(...)` 27 times per step *before* `optimiser.step()`.

**What to change:**

1. Keep `total` and `terms_total` as detached `0-D` GPU `torch.Tensor` accumulators throughout the step.
2. Refactor `LossBalancer` to maintain `weights`, `initial`, and `previous` as `(K,)` GPU tensors; execute `update()` completely on `device` without `.item()` or Python dicts in the inner loop.
3. Transfer scalars to CPU via a single `.cpu().tolist()` call **only** on `iteration % cfg.log_every == 0` or `iteration % cfg.plot_every == 0` (zero GPU syncs on 90% of steps).

### 3.3 Precompute Static Voxel Tables & Vectorize All Sampling on GPU (`FastSampler`)

**Why:** Every step, `make_batch()` runs `np.argwhere(fluid)` twice over 1.57M voxels, `np.nonzero` 6 times for slabs, a ~2,000-iteration Python `for` loop in `edges()`, a fresh `SobolEngine` init, and 16 CPU `float64` $\to$ MPS `float32` copies.

**What to change:**

1. Precompute once at startup on `(device, dtype)`:
   * `fluid_voxels_gpu` `(192, 128, 64)` bool tensor and `fluid_centres_gpu` `(N_fluid, 3)` float32 tensor.
   * `slab_pools_gpu` (list of 6 `(N_plane_i, 3)` coordinate tensors) and `slab_areas_tilde` `(6, 1)`.
   * Persistent `SobolEngine(dimension=6, scramble=True, seed=cfg.seed)`.
2. Vectorize `edges()` using `(8, 3)` opening tensors + `torch.randint` / `torch.where` (zero Python loops).
3. Construct `Batch` tensors directly in `float32` on `device` (`< 0.5 ms` per step, zero host-to-device copies).

### 3.4 Fuse All Forward Passes into One Megabatch

**Why:** Separate `model(...)` launches for `windows`, `doors`, `slabs`, `closed`, `ic`, and interior chunks under-utilize GPU cores.

**What to change:**

* Concatenate all forward-only point sets (`windows` + `slabs` + `closed` + `ic`, ~22,288 rows—and if `use_fd_derivatives=True`, include the interior and door stencil rows too!) into **one single `model(all_features)` call**, apply `mask_module` once, and `torch.split` the output back into each residual view.

### 3.5 Enable `torch.compile`, `foreach=True` Adam, and `torch.inference_mode()`

1. Pass `foreach=True` to `torch.optim.Adam` and `torch.nn.utils.clip_grad_norm_`.
2. Wrap `fast_model = torch.compile(model)` (with `try/except` fallback to eager `model` if Metal compiler support is unavailable, and always pass the unwrapped `model` to `save_checkpoint` so state dict keys never get `_orig_mod.` prefixes). Keep batch tensor shapes fixed within each stage to prevent recompilation.
3. Replace `torch.no_grad()` with `torch.inference_mode()` in IC target generation, snapshot export, progress plotting, and non-Jacobian audit queries.

---

## Recommended Execution Order for the Agent

1. **Phase 1 (Fast Pipeline & Resume Fixes — Zero Physics Change):** Implement **3.2** (zero GPU sync stalls), **3.3** (`FastSampler` on GPU), **3.4** (fused forward megabatch), **3.5** (`foreach=True`, `torch.compile`, `inference_mode`), and **2.2's checkpoint/date fixes** (`--run-date` + saving optimizer state). Verify speedup on `--smoke`.
2. **Phase 2 (Fix the `i25996` Physics Bugs):** Implement **1.2** (remove $\mu, \tau$ from periodic `sin`/`cos` lift to fix $3 \to 5\text{ m/s}$ flow inversion), **1.1** (`floor_windows = 8.0` + MSE `windows` loss + normalized measured `flux` balance + `floor_momentum = 2.0` to kill the $13.17\text{ m/s}$ `door_0` jet), **1.3** (split door `p = 0` and `du_dn = 0`), **1.4** (skew-symmetric advection), **1.5** (analytic closed-window seal + `grid_smooth_voxels = 1.5`), and **2.1–2.3** (all-stage parametric $\mu$ with high-speed anchor, warm Adam continuation, RAR every 2,000 steps, and `eval_field_sweep.py` NaN fix).
3. **Phase 3 (Finite-Difference Stencil + Point Scaling):** Implement **3.1** (`use_fd_derivatives = True`, $h = 10^{-2}$), verify that `audit_field()` (using exact `autograd` A4) agrees within ~20% on `--smoke`, and raise `points_interior` from `6_400` to `16_000–25_600`.