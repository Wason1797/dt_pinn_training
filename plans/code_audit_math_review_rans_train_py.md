# Code & Mathematical Audit: `training/rans_train.py`

Audited against `2026-12-11_113318-rans-ns-pinn_3.md` (`plan_3.md`).

---

## 1. Executive Summary

The core differential operators in `rans_train.py`—specifically `momentum_residual`, `continuity`, `eddy_viscosity`, `door_residual`, `flux_residual`, the `(nz, ny, nx)` `FluidMask` permutation, and `accumulate_step` gradient accumulation—are **mathematically exact** in their signs, tensor contractions, and non-dimensional scalings.

However, auditing how batches, temporal coordinates, boundary ramps, and diagnostics are wired into those operators reveals **four critical math/physics bugs** (two of which break transient time-marching and steady-state evaluation) alongside several lifecycle and plan-compliance deviations that should be patched before launching a 30k–290k training run.

---

## 2. Equation-by-Equation Verification Matrix

| Equation / Operator | Function in `rans_train.py` | Math Verdict | Verification Details |
| :--- | :--- | :--- | :--- |
| **Spatial Non-Dimensionalization & Chain Rule** | `to_features`, `evaluate` | **Exact** | Isotropic $L_{\text{ref}}$ preserves angles, strain symmetry, and $\tilde{\nabla}^2 = L_{\text{ref}}^2 \nabla^2$. `coords_m = x_tilde * scales.l_ref + centre` applies $\frac{\partial \ell}{\partial \tilde{x}_j} = L_{\text{ref}} \frac{\partial \ell}{\partial x_j}$ automatically via autograd. |
| **Continuity ($\tilde{R}_{\text{cont}}$)** | `continuity` | **Exact** | `jacobian.diagonal(dim1=1, dim2=2).sum(dim=1, keepdim=True)` computes $\frac{\partial \tilde{u}_1}{\partial \tilde{x}_1} + \frac{\partial \tilde{u}_2}{\partial \tilde{x}_2} + \frac{\partial \tilde{u}_3}{\partial \tilde{x}_3}$. |
| **Chen & Xu Eddy Viscosity ($\tilde{\nu}_t$)** | `eddy_viscosity`, `_effective_viscosity` | **Exact** | $\tilde{\nu}_t = 0.03874 \sqrt{\|\tilde{\mathbf{u}}\|_2^2 + \varepsilon_u^2} \, \frac{l_m}{L_{\text{ref}}}$ with $l_m = \frac{H}{10}\tanh\!\left(\frac{\kappa d}{H/10}\right)$ and $\tilde{\nu}_{\text{eff}} = \frac{1}{Re_0} + \tilde{\nu}_t$ matches dimensionless scaling $\frac{\nu_t}{U_{\text{ref}} L_{\text{ref}}}$ and keeps $\frac{\partial \tilde{\nu}_t}{\partial \tilde{\mathbf{u}}}$ finite at $\tilde{\mathbf{u}} = \mathbf{0}$. |
| **3D Variable-Viscosity RANS Momentum ($\tilde{\mathbf{R}}_{\text{mom}}$)** | `momentum_residual` | **Exact** | `(jac * uvw.unsqueeze(1)).sum(dim=-1)` contracts over derivative index $j$ ($\tilde{u}_j \frac{\partial \tilde{u}_i}{\partial \tilde{x}_j}$); product-rule term $-2 \frac{\partial \tilde{\nu}_{\text{eff}}}{\partial \tilde{x}_j}\tilde{S}_{ij}$, viscous term $-\tilde{\nu}_{\text{eff}}\!\left(\tilde{\nabla}^2 \tilde{u}_i + \frac{\partial \tilde{R}_{\text{cont}}}{\partial \tilde{x}_i}\right)$, and transient term $+\frac{1}{\Delta \tau}\frac{\partial \tilde{u}_i}{\partial \tau}$ all have exact signs and coefficients. |
| **Door Traction + Backflow ($\tilde{\mathbf{R}}_{\text{door}}$)** | `theta0`, `door_residual` | **Exact** | $-\tilde{p}\hat{\mathbf{n}} + 2\tilde{\nu}_{\text{eff}}\tilde{\mathbf{S}}\hat{\mathbf{n}} - \frac{1}{2}\Theta_0(\tilde{\mathbf{u}}\cdot\hat{\mathbf{n}})\|\tilde{\mathbf{u}}\|_2^2\hat{\mathbf{n}}$ opposes inward backflow kinetic energy ($\tilde{\mathbf{u}}\cdot\hat{\mathbf{n}} < 0$) and vanishes under outflow. |
| **Global Volumetric Mass Flux ($\tilde{R}_{\text{flux}}$)** | `flux_residual` | **Exact** | Divides `areas_m2` by $L_{\text{ref}}^2$ (`tilde_areas`) and reuses structured window/door batches without extra forward passes. |
| **Chunked Gradient Accumulation** | `accumulate_step` | **Exact** | Scaling each interior chunk by `share = len(piece) / total_points` yields the exact full-batch gradient and exact full-batch loss means. |
| **Time Coordinate $\tau$ Sampling** | `make_batch` | **Broken** | `tau_interior` is hardcoded to `0.5` in every stage while IC handoffs, snapshots, and audits query `tau = 1.0` (see **C-01**). |
| **Window Inlet Ramp ($\tilde{\mathbf{R}}_{\text{win}}$)** | `boundary_residuals` | **Broken in W2–W3** | `ramp = tanh(5 * tau)` re-fires in Windows 2 and 3, slamming inlets shut at $t = 15\text{ s}$ and $t = 75\text{ s}$ (see **C-02**). |
| **6D Parameter Space Coverage** | `make_batch` | **Broken** | `sample_parameters` (70/20/10 Sobol/sparse/quiescent mix) is defined but never called (see **C-03**). |
| **ReLoBraLo Temperature & Audit A2/A7** | `LossBalancer`, `audit_field` | **Math Bugs** | Softmax divides by `temperature` twice ($T^2$); Audit A7 drops `mu = 0.5` and double-weights `frame`; Audit A2 misses `u_ref` and `max` (see **C-04**). |

---

## 3. Critical Math & Physics Bugs (Must Fix Before Training)

### C-01: `tau_interior` Is Hardcoded to `0.5` Across All Stages (and `tau_window` Is Random in the Steady Stage)
* **Location:** `make_batch` (lines 1291–1319)
* **Current Code:**
  ```python
  tau_interior = np.full((len(sampled.points), 1), 0.5)   # line 1291
  ...
  tau_window = rng.random((batch_mu, 1))                  # line 1298
  ...
  closed = to_features(closed_points, np.full((len(closed_points), 1), 0.5), ...)
  ```
* **Why It Breaks Physics:**
  1. **Transient Windows 1–3 (`stage.transient == True`):** The interior RANS momentum and continuity equations are only ever supervised at the single instant $\tau = 0.5$—never across $\tau \in [0, 1]$. Yet at the end of Window $m$, `previous_model` is queried at **`tau = 1.0`** (line 1330) to generate the initial condition for Window $m+1$, a temporal slice where the interior PDE had zero supervision!
  2. **Steady Stage 4 (`stage.transient == False`):** The plan (`T-24`, `T-36`) locks $\tau \equiv 1.0$ ($t = 300\text{ s}$), and `export_snapshot` (line 1419), `audit_field` (line 1545), and `progress` plots (line 1733) all evaluate the trained network at **`tau = 1.0`**. Because `make_batch` trains Stage 4 interior points exclusively at `tau = 0.5` and randomizes `tau_window` over `[0, 1]`, inference and audit query $\tau = 1.0$ where the steady interior PDE was never enforced.
* **Recommended Fix:**
  ```python
  tau_interior = (rng.random((len(sampled.points), 1)) if stage.transient
                  else np.ones((len(sampled.points), 1)))
  tau_window = (rng.random((batch_mu, 1)) if stage.transient
                else np.ones((batch_mu, 1)))
  tau_closed = (rng.random((len(closed_points), 1)) if stage.transient
                else np.ones((len(closed_points), 1)))
  ```

---

### C-02: Startup Ramp `g(tau) = tanh(5 * tau)` Slams Windows Shut at the Start of Windows 2 & 3 (+ Unneeded Boundary `du_dtau`)
* **Location:** `boundary_residuals` (lines 1117–1136)
* **Current Code:**
  ```python
  window_field = evaluate(model, mask_module, batch.windows.reshape(-1, 10), scales,
                          stage.transient, need_jacobian=False, need_laplacian=False)
  ...
  if stage.transient and window_field.tau is not None:
      ramp = torch.tanh(5.0 * window_field.tau)
  else:
      ramp = torch.ones_like(frame)
  ...
  door_field = evaluate(model, mask_module, batch.doors.reshape(-1, 10), scales, stage.transient,
                        need_jacobian=True, need_laplacian=False)
  ```
* **Why It Breaks Physics & Wastes Compute:**
  1. `stage.transient` is `True` in Windows 1, 2, **and** 3. Because local $\tau$ resets to $0$ at the start of Window 2 ($t = 15\text{ s}$) and Window 3 ($t = 75\text{ s}$), `tanh(5.0 * tau)` forces the window inlet velocities back to **zero** at $t = 15\text{ s}$ and $t = 75\text{ s}$. This directly contradicts `R_IC` (which enforces the full-speed velocity field carried over from $\tau = 1$ of the prior window) and violates `T-36` (`ramp g(tau) = tanh(5 tau)` belongs to **Window 1 only**).
  2. Passing `stage.transient` (`True`) to `evaluate()` for `window_field` and `door_field` executes **6 extra `autograd.grad` backward passes per step** to compute `du_dtau` on `9,600` boundary points that never use `du_dtau`.
* **Recommended Fix:**
  Pass `transient=False` on both `window_field` and `door_field`, and gate the startup ramp strictly on `stage.window == 1`:
  ```python
  window_field = evaluate(model, mask_module, batch.windows.reshape(-1, 10), scales,
                          transient=False, need_jacobian=False, need_laplacian=False)
  ...
  if stage.window == 1:
      tau_win = batch.windows[..., 3:4].reshape(-1, 1)
      ramp = torch.tanh(5.0 * tau_win)
  else:
      ramp = torch.ones_like(frame)
  ...
  door_field = evaluate(model, mask_module, batch.doors.reshape(-1, 10), scales,
                        transient=False, need_jacobian=True, need_laplacian=False)
  ```

---

### C-03: `sample_parameters` (70/20/10 Sobol + Sparse + Quiescent Mix) Is Dead Code
* **Location:** `sample_parameters` (lines 452–474) vs. `make_batch` (lines 1292, 1297, 1323)
* **Issue:** `sample_parameters` carefully implements the planned 70% Sobol, 20% sparse 1–3 open windows, and 10% all-closed quiescent anchor ($\boldsymbol{\mu} = \mathbf{0}$), but `make_batch` never calls it—using raw `rng.random((..., 6))` instead. In 6 dimensions, uniform random sampling lands in $\mu_k < 0.05 \;\forall k$ with probability $(0.05)^6 = 1.56 \times 10^{-8}$, meaning the quiescent state ($\boldsymbol{\mu} = \mathbf{0}$) and single-window modes are never trained!
* **Recommended Fix:**
  In `make_batch`, replace `rng.random((..., 6))` with `sample_parameters(..., rng)`:
  ```python
  mu = sample_parameters(batch_mu, rng) if stage.parameterised else np.full((batch_mu, 6), 0.5)
  mu_interior = (np.repeat(mu, math.ceil(len(sampled.points) / batch_mu), axis=0)[:len(sampled.points)]
                 if stage.parameterised else np.full((len(sampled.points), 6), 0.5))
  ```
  *(Note: Also set `closed_mu = sample_parameters(len(closed_points), rng)` when `stage.parameterised` is `True` rather than hardcoding `0.5` on `closed` at line 1317!)*

---

### C-04: Formula Errors in `audit_field` (A7 & A2) and `LossBalancer` ($T^2$ Temperature Scaling)
1. **Audit A7 (`audit_field`, lines 1545 & 1561–1565) Evaluates to `~0.455` on an Exact Solution:**
   * A1/A7 queries the network at `half = np.full((1, 6), 0.5)` ($\mu_k = 0.5$), so the true target normal speed is $0.5 \cdot \frac{U_{\max}}{U_{\text{ref}}} \cdot w_{\text{frame}}(\mathbf{x})$.
   * Current code:
     ```python
     frame = frame_weight(points, patch, scales.delta_frame).ravel()
     weighted = float(((field.uvw.detach().cpu().numpy() @ normal) * frame).mean())
     c_k = float(frame.mean())
     target = scales.u_max / scales.u_ref
     jet_ratios.append(weighted / max(c_k * target, 1e-12))
     ```
   * Two errors: `target` omits `0.5` (`mu_k`), and `weighted` multiplies `u · n` by `frame` a second time (`mean(frame^2) ≈ 0.779`) while dividing by `c_k = mean(frame) ≈ 0.855`. A model with zero inlet error gets `0.5 * 0.779 / 0.855 = 0.455` instead of `1.0`!
   * **Fix:**
     ```python
     frame = frame_weight(points, patch, scales.delta_frame).ravel()
     c_k = float(frame.mean())
     imposed_mean = 0.5 * (scales.u_max / scales.u_ref) * c_k
     jet_ratios.append(mean_normal / max(imposed_mean, 1e-12))
     ```
2. **Audit A2 (`audit_field`, lines 1573–1574) Omits `scales.u_ref` and Checks Mean $|v|$ Instead of `max |u|` in m/s:**
   * Acceptance Criterion 2 (§14) and `T-42` require `max |u| < 1e-3 m/s` on the closed end panels. Line 1573 computes dimensionless `np.abs(closed_field.uvw[:, 1]).mean()`.
   * **Fix:**
     ```python
     closed_speed_ms = np.linalg.norm(closed_field.uvw.detach().cpu().numpy(), axis=1) * scales.u_ref
     numbers["A2_sealed_max_speed_ms"] = float(closed_speed_ms.max())
     numbers["A2_sealed_mean_speed_ms"] = float(closed_speed_ms.mean())
     ```
3. **`LossBalancer` Divides by `self.temperature` Twice (lines 1052–1055 & 1070):**
   * `ratios_previous` and `ratios_initial` divide by `self.temperature`, and `_softmax_times_k` divides by `self.temperature` a second time (`torch.exp((values - values.max()) / self.temperature)`), yielding $1/T^2$.
   * **Fix:** Keep `ratios = value / (ref + self.eps)` and divide by `self.temperature` only once inside `_softmax_times_k`.

---

## 4. Sub-Voxel Mask Floor & Frame Taper Stiffness (Physics & Conditioning)

### S-01: Fixing the Sub-Voxel Mask Leak on `window_0` and `window_7` (Why `"sealed"` Was Needed & Why Gate `T-28` Will Fail)
* **Root Cause:** In `build_distance_grid` (lines 389–395), `raw = np.abs(raw)` folds distances positive *before* smoothing/interpolation, and `on_surface = raw < 0.5 * float(np.min(spacing))` thresholds against half the finest (`z`) spacing (`0.5 * 0.055 = 0.027 m`). Because `y`-spacing at `192×128×64` is `0.079 m`, a flat `y`-plane (`sealed_quad` at `y = 8.836 m`) lying between two `y`-grid planes has `raw ≈ 0.039 m > 0.027 m` on both sides—so `on_surface` never clamps those nodes to `0`, and trilinear interpolation of positive numbers never reaches `0`!
* **Consequence:** Gate `T-28` requires `‖u‖∞ < 1e-3` on `window_0` and `window_7` **with random network weights** (hard constraint). Even with the soft `"sealed"` loss added, random weights before training will fail `T-28`!
* **Clean Fix:**
  1. Triangulate `sealed_quad` (`faces=np.array([3, 0, 1, 2, 3, 0, 2, 3])`) so `mask_surface` stays a pure triangle mesh rather than mixed triangle/quad `PolyData`.
  2. In `build_distance_grid`, clamp surface nodes using half the **3D voxel diagonal** (or `0.5 * np.linalg.norm(spacing)`) on actual surface-intersecting cells, **or** subtract a sub-voxel deadband in `FluidMask.wall_distance`:
     ```python
     half_voxel = 0.5 * torch.max(self.spacing.to(coords.dtype))
     return (values.reshape(-1, 1) - half_voxel).clamp_min(0.0)
     ```
     *(Verify `assert_patch_is_open` still exceeds `0.95` at aperture centers—at `d = 0.30 m`, `(0.30 - 0.04) / 0.12 = 2.17`, $\tanh(2.17) = 0.974 > 0.95$, while any wall plane within half a voxel is clamped strictly to `0.000`!)* Doing this restores true hard no-slip on `window_0` and `window_7` and lets you drop the unplanned 9th `"sealed"` loss key if strict 8/7 plan key parity is desired.

### S-02: Match `delta_frame` to `delta_wall` (`0.12 m` Instead of `0.05 m`)
* Near the cut window frame ($d_{\text{edge}} \to 0$), `window_residual` demands $\tilde{\mathbf{u}} \sim \tanh(d / 0.05)$ while `FluidMask` multiplies the raw network velocity by $\ell(\mathbf{x}) \sim \tanh(d / 0.12)$. For their product to match, the raw network head `raw[:, 0:3]` must spike by $0.12 / 0.05 = \mathbf{2.4\times}$ right along the sharp window perimeter.
* **Recommendation:** Set `delta_frame: float = 0.12` (or use `frame = window_field.mask.detach()`) so the raw network output remains smooth and $\mathcal{O}(1)$ across the entire aperture.

---

## 5. Plan Compliance, Dead Code & Resume Bugs

### 5.1 Unit Test & Contract Drift Against `plan_3.md`
If your test suite (`tests/test_rans_*.py`) is written directly from the code blocks in `plan_3.md`, **five planned tests will currently fail**:

1. **`test_defaults_are_the_planned_run` (`T-10`):** Asserts `cfg.points_interior == 19_200`, whereas `RunConfig` changed default `points_interior` to `4800` (line 61).
2. **`test_smoke_shrinks_everything_but_keeps_the_contract` (`T-10`):** Asserts `cfg.grid_dims == (48, 32, 16)`, whereas `parse_args(["--smoke"])` sets `(96, 64, 32)` (line 126).
3. **`test_stage_plan_covers_the_horizon` (`T-36`):** Asserts `80_000 + 40_000 + 50_000 + 120_000 = 290_000` total iterations, whereas `RunConfig` scaled defaults $10\times$ down to `8_000 / 4_000 / 5_000 / 13_000 = 30_000` (lines 76–79).
   * *LR Decay Warning:* Because `lr_decay` was left at `0.999947` (calibrated for `80k–120k` steps), over `8,000` steps LR only decays to $0.65 \cdot lr_0$ (instead of $0.014 \cdot lr_0$). If keeping the `30,000`-step default schedule, adjust `lr_decay` to `~0.9997` (or use `CosineAnnealingLR(optimiser, T_max=stage.iterations, eta_min=stage.lr * 0.02)` so LR decay adapts automatically to any `--max-iters` or stage length!).
4. **Startup Figure Filename (`T-40`, `§3.1`, `§14`):** `write_startup_artifacts` writes `conditions_initial.png` (line 630), whereas the plan and acceptance gate check for `geometry_and_conditions.png`.
5. **Manifest `c_k` Entry (`§2.4`, `T-13`):** `write_manifest` (lines 555–582) does not record per-patch inlet profile factor `c_k` or mask openness diagnostics from `assert_patch_is_open`.

### 5.2 Unwired Features (Dead Code in `rans_train.py`)
1. **RAR (`refine_by_residual`, line 489):** Implemented and configured (`rar_every`, `rar_pool`, `rar_fraction`), but **never called in `main()`**. Moreover, `make_batch` resamples fresh interior points every step via `sample_interior(...)` rather than maintaining a persistent refined spatial pool in Stage 4 (`stage.parameterised == True`).
   * *Fix:* Maintain a persistent spatial pool (e.g., `32,000` points) in Stage 4 from which mini-batches are drawn, and call `refine_by_residual` every `cfg.rar_every` steps by scoring `cfg.rar_pool` candidate points averaged across `4` random `mu` vectors.
2. **Grid Caching (`save_grids` / `load_grids`, lines 409–423):** Implemented per `T-14`, but `main()` rebuilds both VTK distance grids from scratch on every run/resume instead of checking `(run_dir / "distance_grids.npz").exists()`.
3. **CLI `--lr` Override (`parse_args`, line 119):** `cfg.lr` is populated by `--lr`, but `plan_stages` hardcodes `lrs = [1e-3, 5e-4, 5e-4, 5e-4]` (line 1261) and ignores `cfg.lr`. Scale stage LRs as `[2.0 * cfg.lr, cfg.lr, cfg.lr, cfg.lr]`.

### 5.3 Checkpoint Resume & `SIGINT` Lifecycle Bugs in `main()`
1. **CSV Truncation on Resume (line 1698 vs. line 1715):** `history_path.open("w")` runs *before* `if cfg.resume:`, wiping out `loss_history.csv` whenever a run is resumed! Only write the header when `not (cfg.resume and history_path.exists())`.
2. **Corrupted `previous_model` & Step Counter on Mid-Stage Resume (lines 1716–1722):**
   * If resuming from `model_latest.pth` saved at step `4,000 / 5,000` of Stage 3 (`stage_index == 2`), line 1721 sets `previous_model = copy.deepcopy(model)` (the partially trained Stage 3 network!) instead of loading `model_stage2.pth` (the frozen end-of-Window-2 network), and the inner loop runs all `stage.iterations` again from `step = 0`.
   * *Fix:* Store `previous_model_state` (or load `model_stage{stage_index}.pth`) and `stage_step` in `save_checkpoint` so mid-stage resume restores the exact frozen IC model, remaining step count, optimizer state, and scheduler state.
3. **`SIGINT` Overwrites Stage Checkpoint & Saves Wrong `stage_index` (lines 1773–1786):**
   * When `SIGINT` sets `state["stop"] = True` mid-stage, breaking out of the inner `for step` loop immediately executes `save_checkpoint(run_dir / ("model_stage%d.pth" % (index + 1)), ...)` *before* `if state["stop"]: break`—writing a half-trained checkpoint as a completed stage!
   * Then at line 1785, `model_interrupted.pth` saves `stage_index` (which is still `0` unless resumed) instead of `index`.
   * *Fix:* Put `if state["stop"]: break` **before** saving `model_stage%d.pth`, and pass `index` to `model_interrupted.pth`.

### 5.4 Snapshot Lattice & Physical Timestamp (`export_snapshot`, lines 1415–1419 & 1747–1751)
* `export_snapshot` ignores its `dims` parameter (`cfg.inference_dims`) and slices `np.argwhere(fluid)[::stride]` in 1D C-order (which creates striped aliasing planes whenever `stride` shares a factor with `nz`), and `main()` hardcodes `moment = 300.0` (`t300`) even during Window 1 ($t = 15\text{ s}$) and Window 2 ($t = 75\text{ s}$).
* **Fix:** Downsample `fluid` in 3D (`fluid[::sx, ::sy, ::sz]`) using ratios from `grid.dims` to `dims`, and set `moment = scales.window_edges[stage.window] if stage.transient else scales.window_edges[-1]`.

---

## 6. Priority Fix Checklist

- [ ] **1. Fix `tau` sampling in `make_batch` (`C-01`):** Sample `tau ~ U(0, 1)` on interior/window/closed points when `stage.transient` is `True`, and lock `tau = 1.0` everywhere when `stage.transient` is `False`.
- [ ] **2. Restrict startup ramp to Window 1 & disable boundary `du_dtau` (`C-02`):** Gate `tanh(5 * tau)` on `stage.window == 1`, and pass `transient=False` to `evaluate()` for `window_field` and `door_field`.
- [ ] **3. Wire `sample_parameters` into `make_batch` (`C-03`):** Use the 70/20/10 Sobol/sparse/quiescent sampler whenever `stage.parameterised` is `True`.
- [ ] **4. Fix `audit_field` A7/A2 & `LossBalancer` temperature (`C-04`):** Include `0.5` (`mu`) without double-squaring `frame` in A7, multiply A2 by `scales.u_ref` and report `max`, and remove the duplicate `/ self.temperature` in `LossBalancer`.
- [ ] **5. Eliminate sub-voxel wall leak & frame-taper spike (`S-01`, `S-02`):** Triangulate `sealed_quad`, apply half-voxel clamping so `window_0`/`window_7` pass Gate `T-28` at random initialization, and set `delta_frame = 0.12`.
- [ ] **6. Align lifecycle, RAR, and test contracts (`§5`):** Rename startup plot to `geometry_and_conditions.png` (or update tests), wire `save_grids`/`load_grids` and Stage 4 RAR, use `cfg.lr` + adaptive LR decay (`CosineAnnealingLR` or recalibrated `lr_decay`), and guard `SIGINT`/resume checkpoints.