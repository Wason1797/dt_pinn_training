# Technical Review: `2026-12-12_091924-rans-train-conservation.md`

Reviewed against `rans_audit_assessment_20000.mmd` (and the 20,474-step stop numbers) plus the active codebase (`training/rans_train.py` at `HEAD = 4c255ae`).

---

## 1. Synthesis of Recent Progress & What This Plan Gets Right

Looking across the last three stages of our work—the **20k/20.4k audit**, the **initial 6-point improvement proposal**, and **your new execution plan**—your engineering pushback and empirical checks in `§1.3` and `Tasks 1–7` make this a substantially better plan:

1. **Shifting Steps to the Transient Spin-Up (`10k / 6k / 6k / 8k`, Task 6) Is Spot-On:** Your observation that Stage 4 inherits a dead interior topology from Stages 1–3—and that coarse transient steps (`2.25 s/step`) cost half as much as fine steps (`4.2 s/step`)—is completely right. Fixing room-wide through-flow during the filling windows before launching the 6D $\boldsymbol{\mu}$ sweep is both physically sounder and faster (`26.3 h` schedule baseline).
2. **Keeping `delta_frame = 0.05` (`c_k = 0.863`, Task 5) Is the Right Call:** Measuring that `delta_frame = 0.12` cuts inlet momentum drive by `-20%` (`c_k = 0.687`) across the narrow `0.571 m` window apertures while `A7` masks the drop was an essential catch. Keeping `0.05` preserves exact comparability with `rans_ns`.
3. **Floors Only, No `626x` Continuity Multiplier (`CORRECTION-2`, Task 3) & `nu_floor = 0.0` Default (`CORRECTION-3`, Task 7):** Preserving raw residual definitions in `loss_history.csv` so `rans_ns` and `rans_ns2` can be plotted on the same axis—and refusing to silently alter the PDE Reynolds number unless measured on a probe—is disciplined scientific computing.
4. **Deferring RAR (Task 8) & Archiving Audits First (Task 1):** Right priority order. Point density is not what swallowed 92.5% of the mass flux; weak interior continuity/flux enforcement did.

---

## 2. Five Critical Bugs & Traps in the Execution Plan (Fix Before Coding)

While the high-level architecture of `2026-12-12_091924-rans-train-conservation.md` is strong, five concrete bugs in `Tasks 1–6` will either **break voxel-area conservation by ~20%**, **corrupt transient Window 1 slab targets**, or **fail your unit tests immediately**.

### Bug 1 (CRITICAL — Physics & Geometry): `sample_slab_planes` Overestimates Fluid Area `A_sec` by `~19%` on `fluid_voxels` (`Task 4d`)

Look closely at `sample_slab_planes` in **Task 4d**:
```python
half = 0.5 * spacing[1]
nodes = np.argwhere(fluid)
coords = np.asarray(grid.origin, dtype=float) + nodes * spacing
...
band = np.abs(coords[:, 1] - float(position)) <= half
...
areas.append(float(band.sum()) * spacing[0] * spacing[2])
```
Two separate errors collide here:
1. **Eroded `fluid` Under-Counts Cross-Sectional Area by `~19%`!** Remember how `fluid_voxels` (`rans_train.py:450-485`) works: it applies `ndimage.binary_erosion(passable)` and *keeps the eroded set* (`0.811` of bbox at `192×128×64` vs `0.958` passable!), stripping a 1-voxel rind off the floor, ceiling, walls, and internal columns. Across a $15.47 \times 3.14\text{ m}$ room section ($\approx 48.5\text{ m}^2$ true area), stripping 1–1.5 voxels around the perimeter and obstacles shrinks `band.sum() * dx * dz` to **$\sim 39\text{–}41\text{ m}^2$**!
   * **What happens if `A_sec` is 19% too small?** `slab_flux_residual` enforces $A_{\text{sec}} \cdot \overline{(-v)} = Q_{\text{in}}$. If $A_{\text{sec}}$ is $19\%$ too small, the trainer forces the interior velocity $-v$ to be **$19\%$ too fast**, which then **fights** `continuity` ($\nabla\cdot\mathbf{u} = 0$) and overshoots `A1` at the doors (`A1 -> 1.19`)!
   * Even worse: in `--smoke` (`96×64×32`), `fluid_voxels` shrinks from `0.811` to **`0.634`** of the bbox! That means `A_sec` changes by **28% depending on grid resolution**!
2. **Boundary Straddling on `<= 0.5 * spacing[1]`:** If `position` happens to lie halfway between two $y$-grid planes (`|y_j - position| == 0.5 * dy` within float rounding), `<= half` captures **two** $y$-planes of voxels instead of one, **doubling `A_sec` to `~96 m²`**!

* **Exact Fix for Task 4d:**
  1. Snap each `position` to the **single nearest $y$-grid index** `j = int(np.argmin(np.abs(ys - float(position))))` instead of `np.abs(...) <= half` (guarantees exactly 1 voxel slab, zero chance of double-counting).
  2. Measure `A_sec` from the **un-eroded** `grids.domain.values[:, j, :] > 0.0` (or sample across the un-eroded interior cross-section where `mask > 0`, since `FluidMask` already drives $\mathbf{u} \to \mathbf{0}$ smoothly in the wall rind!). Specifically, if you sample slab points across the full cross-section `domain_passable = grids.domain.values[:, j, :] > 0.5 * min(spacing)` (before `binary_erosion`), then $\int_{\text{section}} (-v)\,dx\,dz$ integrates the *entire* room cross-section including the boundary layer where $\ell(\mathbf{x})$ tapers velocity to zero, matching $Q_{\text{in}}$ to $< 1\%$ at *both* `96×64×32` and `192×128×64`!

---

### Bug 2 (CRITICAL — Transient Physics): `imposed` in `slab_flux_residual` Needs `tau` Per Sample & Window-1 Ramp `tanh(5 * tau)` (`Task 4c / 4e`)

Look at `slab_flux_residual` in **Task 4c** and the wiring in **Task 4e**:
* `slab_flux_residual` takes `imposed: torch.Tensor` of shape `(B,)` (one scalar per $\boldsymbol{\mu}_b$ vector).
* In **Window 1** (`[0, 15] s`, now **10,000 steps — 33% of your entire run!**), window inflow ramps up from zero via `g(tau) = tanh(5.0 * tau)`. At $\tau = 0.02$ ($t = 0.3\text{ s}$), the windows are barely cracked open ($g(0.02) = 0.10$) and the room is at rest (`R_IC` forces $\mathbf{u}(\tau=0) = \mathbf{0}$ everywhere inside the room, including at $y = 1.5\text{ m}$!).
* Even more subtly: in Window 1 ($t \in [0, 15]\text{ s}$), **is instantaneous slab flux equal to instantaneous window inflow?**
  * **Check the physics (`§5` of the audit!):** Incompressible $\nabla \cdot \mathbf{u} = 0$ has **infinite acoustic wave speed**! By the Divergence Theorem on the sub-volume between the $+y$ wall ($y = 8.84\text{ m}$) and any plane $y = y_s$, because $\nabla \cdot \mathbf{u} = 0$ holds at every instant $t$ and $\mathbf{u} = \mathbf{0}$ on the side walls, floor, and ceiling:
    $$\int_{y = y_s} (-v(x, y_s, z, t))\,dx\,dz = Q_{\text{in}}(t) \quad \textbf{at every instant } t \ge 0!$$
  * **HOWEVER**, that identity only holds if the slab at $y = y_s$ is evaluated at the **exact same $\tau_b$** as $Q_{\text{in}}(\tau_b)$ **AND** `imposed` includes the Window-1 ramp `tanh(5.0 * tau_b)`!
  * If `make_batch` assigns random `tau` per point on the slab (or forgets `tanh(5.0 * tau_b)` in `imposed` during Window 1), then at $\tau = 0$, `R_IC` demands $v = 0$ while `slab_flux` demands $-v = Q_{\text{in}}(\tau=1)$, creating a **direct mathematical contradiction** at $t = 0$!

* **Exact Fix for Task 4e:**
  1. In `make_batch`, give all $M$ points on slab $(s, b)$ the **same** `tau_window[b]` used by `batch.windows[b]` (shape `(B, 1)`), so every slab $(s, b)$ is a synchronous spatial integral at instant $\tau_b$.
  2. Compute `imposed` (`shape (B,)`) in `boundary_residuals` using the **exact same `ramp` and `c_k`** as the windows:
     ```python
     # c_k: precomputed mean frame_weight per active window, shape (6,)
     # batch.mu: (B, 6), tau_b: batch.windows[:, 0, 0, 3] -> shape (B,)
     ramp_b = torch.tanh(5.0 * tau_b) if stage.window == 1 else torch.ones_like(tau_b)
     q_in_b = ((scales.u_max / scales.u_ref) * ramp_b.unsqueeze(1)
               * (batch.mu * c_k_tensor.unsqueeze(0) * tilde_areas[:6].unsqueeze(0))).sum(dim=1)
     ```
     Now at $\tau_b = 0$ in Window 1, `ramp_b = 0 -> q_in_b = 0`, which agrees **identically** with `R_IC` ($\mathbf{u}(\tau=0) = \mathbf{0}$)!
  3. In **Task 4e item 4**, pass `transient=False` (NOT `transient=stage.transient`) into `evaluate()` for the slabs! Just like `window_field`, `slab_flux_residual` only uses `uvw` (`0` derivatives). Passing `transient=stage.transient` runs 3 wasted `autograd.grad(..., tau)` backward passes on `8,192` slab points every step!

---

### Bug 3: `LossBalancer` Existing Invariant Test Will Break When Floors Are Added (`Task 3`)

Check your existing test suite before editing `LossBalancer`:
* Earlier in `Phase 6 (T-26)`, you wrote `test_weights_sum_to_the_number_of_terms()` in `tests/test_rans_training.py` (or `test_rans_model.py`).
* Because `floors` defaults to `None` (`{}`), existing unit tests that construct `LossBalancer(keys)` *without* `floors` will still pass `sum(w) == K`. **Good!**
* **However**, look at how `LossBalancer.update()` interacts with `self.weights` on subsequent steps when you clamp `self.weights[key] = max(self.weights[key], floor)` **in-place** (`Task 3c`):
  ```python
  self.weights[key] = (self.alpha * (rho * self.weights[key] + (1.0 - rho) * lam_initial[key])
                       + (1.0 - self.alpha) * lam_previous[key])
  ...
  self.weights[key] = max(self.weights[key], float(floor))
  ```
  Wait—trace what happens if `continuity` briefly spikes at step 10 so its unclamped ReLoBraLo weight rises to `6.0`, and then decays: that works fine. What if `continuity` sits below `5.0` (say `lam_previous = 0.8`)? Because `self.weights["continuity"]` was clamped to `5.0`, on the next step `0.95 * 5.0 + 0.05 * 0.8 = 4.79`, which is immediately clamped back to `5.0`. Meanwhile, **none of the other weights know `self.weights["continuity"]` was clamped**, so their own EMA updates remain completely unaffected and bounded in `(0, K)`. That is actually very clean!
* **One catch in `Task 4e` + `Task 6`:** Check `points_per_slab` under `--smoke`!
  * In `Task 4d`, `sample_slab_planes` raises `ValueError` if `band.sum() < per_plane`, and uses `replace=False`.
  * At `192×128×64`, one $y$-slice has `192 × 64 ≈ 12,288` total voxels (`~10,000` fluid voxels) $\gg 256$.
  * Under `--smoke` (`96×64×32`), one $y$-slice has `96 × 32 = 3,072` total voxels (`~1,950` eroded fluid voxels), which is still $> 256$, **provided** `parse_args(["--smoke"])` scales `points_per_slab = 64` (so `--smoke` doesn't evaluate `2 × 4 × 256 = 2,048` slab points when `points_interior` is only `600`!). Add `points_per_slab=64` to the `if args.smoke:` `replace(...)` block in `parse_args`.

---

### Bug 4: Three Typos in the Plan's Test Snippets That Will Fail `pytest` / `ruff` (`Tasks 1a, 4e, 6a`)

Catch these before copy-pasting from the plan:
1. **Task 1a (`%06d` vs 7-digit `0005000`):**
   * Task 1c writes `"audit_%06d.json" % int(iteration)` $\rightarrow$ for `5_000`, `%06d` produces **`audit_005000.json`** (6 digits) and **`audit_010000.json`** (6 digits).
   * Task 1a asserts `(tmp_path / "audit_0005000.json").exists()` and `"audit_0010000.json"` (**7 digits**)! That test will fail on the very first run. Use 6 digits (`audit_005000.json`, `audit_010000.json`) in both places to match `iter_%06d.png` and `iter_%06d_t300...vtu`.
2. **Task 6a (SyntaxError — missing closing quote):**
   * The last line of `test_the_coarse_stages_stay_coarse()` in Task 6a has an unterminated string literal:
     `assert fine.n_interior // config.interior_chunks == 1_600, "the chunk is what sets peak memory` (missing trailing `"`).
3. **Task 4f (`grep -c "slab_flux"` expects `2`, which is right, but check `log.info` in `main()`):**
   * In `rans_train.py:2934-2945`, the 10-step progress line explicitly prints all 9 terms (`momx momy momz | cont | win door seal flux ic`). Add `slab %.1e` (`row.get("slab_flux", 0.0)`) to that format string in Task 4e so the new 10th term isn't invisible during the 31-hour run!

---

### Bug 5: The `SIGINT` Lost-474-Steps Mystery You Noted in `§1.2` & Risk Table — 2-Line Diagnosis

In `§1.2` and the Risk Table, you noted:
> *"The last run lost 474 steps on Ctrl-C despite logging that it saved (`model_latest.pth` is at 20 000, not 20 474)."*

Look at `rans_train.py:2995-3005` (`rans_train_4.py`) to see **why** that happened:
* On `SIGINT`, `main()` did **not** write `model_latest.pth`—it wrote **`model_interrupted.pth`** (`line 3001`), **AND THEN** on the very next line (`line 3003`), it unconditionally overwrote **`model_final.pth`** with `stage_index = 3, stage_step = 0`!
* Meanwhile, `model_latest.pth` is only written at `iteration % cfg.snapshot_every == 0` (`20,000`), so `model_latest.pth` stayed at `20,000` while your 20,474 weights were actually written to `model_interrupted.pth` (and `model_final.pth`)!
* **2-Line Fix Worth Including in Task 1:** When `state["stop"]` is `True` at the end of `main()`, write **both** `model_interrupted.pth` and `model_latest.pth` (at `stage_step = completed_step`), and **do not** write `model_final.pth` when `state["stop"]` is `True` (an interrupted run is not final!).

---

## 3. Answers & Recommendations on Your Three Open Questions (`§5`)

1. **Open Question 1 — Fresh Run vs. Resume from `20,000`?**
   * **Start fresh (`--tag rans_ns2`).** Not only do `LOSS_KEYS` and `loss_history.csv` gain `slab_flux`, but as you rightly argued in Task 6, `model_latest.pth` at step 20,000 spent 17,000 steps baking in a stalled interior field where jets die 2 m from the windows. Resuming in Stage 4 skips the `22,000` transient spin-up steps where `slab_flux` and `floor_continuity = 5.0` establish room-wide through-flow.
2. **Open Question 2 — Is `8,000` Steps in Stage 4 Enough for a 6D Parameter Box (`10k / 6k / 6k / 8k`)?**
   * **Slight tweak recommended: `8_000 / 5_000 / 5_000 / 12_000` (or `9_000 / 5_000 / 5_000 / 11_000`).**
   * Why? Look at `loss_history.csv` from `rans_ns` (`§2` of the audit):
     * Window 1 (`[0, 15] s`, single $\boldsymbol{\mu} = 0.5$) already converged cleanly by `5,000–8,000` steps (`5.13e-3 -> 4.52e-3`, barely moving in the last 3,000 steps). With `slab_flux` and `floor_continuity = 5.0` active from step 1, `8,000` steps in Window 1 + `5,000` in Window 2 + `5,000` in Window 3 = `18,000` transient steps (`60%` of the run) is plenty to establish full window-to-door through-flow at fixed $\boldsymbol{\mu} = 0.5$.
     * Conversely, Stage 4 has to generalize from **1 point** ($\boldsymbol{\mu} = 0.5\,\mathbf{1}$) to the **entire 64-corner 6D hypercube** $[0, 1]^6$! At `3,000` steps into Stage 4 (iteration `20,000`), `loss_history.csv` had only dropped from `1.46e-1` to `2.18e-2` (still $6\times$ higher than Stage 3's `3.49e-3`) and `A6` sensitivity was only `0.68`. Cutting Stage 4 to `8,000` risks stopping while the 6D interpolation loss is still actively descending.
     * Also consider adding **1-window-open rows** inside `sample_parameters`'s 20% sparse stratum (`active = 1` on half the sparse draws, `2–3` on the other half—a 2-line tweak in `sample_parameters`, no schema change). Since `A6` tests changing *one* inlet at a time (`0.2 -> 1.0`), explicitly showing 1-window draws speeds up `A6` convergence inside an `8k–11k` Stage 4 budget.
3. **Open Question 3 — Report `A1` Per Door as Well as Total?**
   * **Yes — add `A1_door0_flux_m3s` and `A1_door1_flux_m3s` (or `A1_door0_ratio`, `A1_door1_ratio` summing to `A1_flux_ratio`) in Task 1.**
   * Right now `A8_door0_share` divides `door0 / (door0 + door1)`. When `door0 + door1` is near zero (or if `door0 = +2 m³/s` outflow and `door1 = -1.8 m³/s` backflow!), `door0 / total` looks huge or noisy while `A1` hides which door is backflowing. Reporting `A1_door0_ratio = Q_door0 / Q_in` and `A1_door1_ratio = Q_door1 / Q_in` at $\boldsymbol{\mu} = 0.5\,\mathbf{1}$ makes backflow vs. symmetric exhaust immediately legible.

---

## 4. Pre-Execution Checklist (Patch Into Plan Before Starting Task 1)

- [ ] **Task 1:** Fix `audit_0005000.json` $\to$ `audit_005000.json` (6-digit `%06d`), add `A1_door0_ratio` / `A1_door1_ratio` if desired, and guard `model_final.pth` behind `if not state["stop"]:` while updating `model_latest.pth` on `SIGINT`.
- [ ] **Task 2 (`QUIESCENT_DELTA`):** Consider `QUIESCENT_DELTA = 0.02` right from the start (as noted in your Risk Table: $\tanh(0.05 / 0.02) = 0.987$ vs $0.762$ at low speed $\mu = 0.05$, while still exact `0.0` at $\boldsymbol{\mu} = \mathbf{0}$ and $C^\infty$ smooth).
- [ ] **Task 3:** Confirm `floors` defaults to `None` so existing `test_weights_sum_to_the_number_of_terms` stays green.
- [ ] **Task 4 (`sample_slab_planes` & `boundary_residuals`):**
  - Snap each slab $y_s$ to a **single** $y$-grid index `j = int(np.argmin(np.abs(ys - y_s)))` (no `<= 0.5 * dy` double-layer risk).
  - Compute `A_sec` and sample slab points over the **un-eroded** room cross-section (`grids.domain.values[:, j, :] > 0.5 * min(spacing)` masked to the interior room component before erosion, or add the 1-voxel perimeter correction) so `A_sec` is the true $\sim 48.5\text{ m}^2$ cross-section rather than the $19\%$-shrunk eroded area.
  - Share `tau_window` (`(B, 1)`) across each slab $(s, b)$, include Window-1's `tanh(5.0 * tau_b)` ramp and `c_k` in `imposed`, and call `evaluate(..., transient=False, need_jacobian=False, need_laplacian=False)` on the slabs.
  - Scale `points_per_slab = 64` inside `--smoke` and add `slab %.1e` to the 10-step `log.info` progress line.
- [ ] **Task 6:** Fix the missing closing quote in `test_the_coarse_stages_stay_coarse`, and consider `9_000 / 5_000 / 5_000 / 11_000` so Stage 4 retains enough steps for 6D $\boldsymbol{\mu}$ generalization.