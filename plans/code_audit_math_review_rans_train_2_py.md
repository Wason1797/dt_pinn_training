# Code & Mathematical Audit (Pass 2): `training/rans_train_2.py`

Audited against the Pass-1 Code Review and `2026-12-11_113318-rans-ns-pinn_3.md` (`plan_3.md`).

## 1. Executive Summary

`rans_train_2.py` is a huge step forward. **Every core PDE equation, boundary operator, and all four critical Pass-1 mathematical bugs (`C-01` through `C-04`) have been cleanly resolved**, alongside a major upgrade in static type safety (`TypedDict`, `LossKey`, `Generic[BalancerKey]`), `CosineAnnealingLR` scheduling, 3D snapshot striding, and `SIGINT`/resume checkpoint protection.

However, a line-by-line check of the new parameter-broadcasting and checkpoint-resume code in `rans_train_2.py` caught **2 newly introduced bugs in `make_batch` and `main`** (one silently **drops the quiescent $\boldsymbol{\mu} = \mathbf{0}$ anchor from every interior, closed-panel, and IC batch** due to integer-division truncation + unshuffled strata; the other skips the entire next stage when resuming from a `model_stage{k}.pth` boundary checkpoint) plus **4 minor polish/plan-alignment items**.

---

## 2. Verification of Pass-1 Fixes & Mathematical Soundness

| Item | Status in `rans_train_2.py` | Verification Notes |
| :--- | :--- | :--- |
| **Core PDE & BC Operators** (`momentum_residual`, `continuity`, `eddy_viscosity`, `door_residual`, `flux_residual`, `accumulate_step`) | **Verified Exact** | All spatial chain-rule scalings ($L_{\text{ref}}$), variable-viscosity product rules ($-2\frac{\partial \tilde{\nu}_{\text{eff}}}{\partial \tilde{x}_j}\tilde{S}_{ij}$), divergence gradient retention ($-\tilde{\nu}_{\text{eff}}\frac{\partial \tilde{R}_{\text{cont}}}{\partial \tilde{x}_i}$), dimensionless area scaling ($A_k / L_{\text{ref}}^2$), and chunk gradient weights remain mathematically exact. |
| **C-01 (`tau` sampling across stages)** | **Fixed** | `make_batch` (lines 1423–1428, 1460–1461) now samples $\tau \sim \mathcal{U}(0, 1)$ on interior, window, door, and closed-panel points during transient stages (`1..3`) and locks $\tau \equiv 1.0$ everywhere in Stage 4 (`steady`). |
| **C-02 (Window 1 startup ramp & boundary `du_dtau`)** | **Fixed** | `boundary_residuals` (lines 1222–1245) passes `transient=False` to `evaluate()` for `window_field` and `door_field` (saving 6 `autograd.grad` passes/step) and restricts `tanh(5.0 * tau)` strictly to `stage.window == 1`. |
| **C-03 (`sample_parameters` wired in)** | **Partially Fixed (See `N-01`!)** | `make_batch` now calls `sample_parameters(batch_mu, rng)`, **but** `len(points) // batch_mu` truncation drops the last row (`mu[7]`, which is the $\boldsymbol{\mu} = \mathbf{0}$ anchor!). See **N-01** below. |
| **C-04 (`audit_field` A7/A2 & `LossBalancer` $T^2$)** | **Fixed** | `LossBalancer._softmax_times_k` (line 1168) removed duplicate `/ self.temperature`; `A7` (lines 1676–1679) compares `mean_normal` directly against `0.5 * (u_max / u_ref) * c_k` (`1.000` on an exact field); `A2` (lines 1690–1692) multiplies by `scales.u_ref` and reports both mean and max speed in $\text{m/s}$. |
| **S-01 (Sub-voxel deadband rationale)** | **Documented Tradeoff** | Lines 491–496 document empirically why a global sub-voxel deadband was rejected (the $0.143\text{ m}$ window recess drops center mask from `0.975` to `0.949 < 0.95`). Using `sealed_quad` + soft `"sealed"` loss is a sound engineering tradeoff, **provided** Gate `T-28`'s random-weight threshold on `window_0`/`window_7` is adjusted to match (see **P-03**). |
| **Lifecycle (`CosineAnnealingLR`, `--lr`, 3D `.vtu` stride, CSV append, `SIGINT`)** | **Fixed** | `CosineAnnealingLR` adapts cleanly to any stage length; `lrs = [2.0 * cfg.lr, ...]` honors `--lr`; 3D modulo striding prevents $z$-plane aliasing; `SIGINT` no longer overwrites `model_stage{k}.pth`. |

---

## 3. Newly Introduced Bugs in `rans_train_2.py` (Fix Before Running)

### N-01: Integer-Division Truncation in `make_batch` Silently Drops the Quiescent Anchor ($\boldsymbol{\mu} = \mathbf{0}$) from Interior & Closed Batches!

Look closely at how `sample_parameters` (lines 586–608) interacts with `np.repeat` in `make_batch` (lines 1433–1436, 1462–1463, 1470–1471) and `cfg_batch_mu` (lines 1397–1399):

1. **Unshuffled Deterministic Ordering in `sample_parameters(8, rng)`:**
   For `n = 8`:
   * `n_sobol = round(0.70 * 8) = 6` $\rightarrow$ rows `0..5` are Sobol `[0, 1]^6`.
   * `n_sparse = round(0.20 * 8) = 2` $\rightarrow$ rows `6..7`? Wait: `6 + 2 = 8`, so **`n_anchor = 8 - 6 - 2 = 0`!**
   * **Double Whammy #1 (`n = 8` gives ZERO quiescent anchors!):** Because `round(0.70 * 8) = 6` and `round(0.20 * 8) = 2`, `n_anchor = n - n_sobol - n_sparse = 8 - 6 - 2 = 0`! And under `--smoke` (`batch_mu = 2`, though `cfg_batch_mu` hardcodes `8`—see below), `n = 8` **never generates a single $\boldsymbol{\mu} = \mathbf{0}$ row in the entire training run!**
2. **Double Whammy #2 (`// batch_mu` floor division crashes when not divisible, and drops the last `mu` row whenever there is a remainder):**
   Look at lines 1434–1436 (and identically lines 1462 & 1470):
   ```python
   per_mu = max(1, len(sampled.points) // batch_mu)
   mu_interior = (np.repeat(mu, per_mu, axis=0)[:len(sampled.points)] if stage.parameterised
                  else np.full((len(sampled.points), 6), 0.5))
   ```
   Suppose `len(sampled.points)` is **not** an exact multiple of `8` (for instance, `--smoke` sets `points_interior = 600`, which is divisible by `8` (`75`), **except** `closed_points` has `400` (`50 * 8`), while if `points_interior = 1000` or `n_ic = 60` under `--smoke`: `60 // 8 = 7` $\rightarrow$ `np.repeat(mu, 7, axis=0)` has length **`56`**, whereas `ic_points` has length **`60`**!).
   * Calling `to_features(ic_points, ..., ic_mu)` when `len(ic_points) == 60` and `len(ic_mu) == 56` will immediately **crash with `ValueError: cannot reshape array of size 336 into shape (60,newaxis)`** at line 1002!
   * Conversely, if you use `math.ceil(N / batch_mu)` *without* shuffling `mu`, any remainder truncates from the **tail** of `mu` (where `anchor` lives).
3. **Double Whammy #3 (`cfg_batch_mu` ignores `cfg.batch_mu`):**
   Line 1398 hardcodes `return 8 if stage.parameterised else 1`, ignoring `cfg.batch_mu` (`2` in `--smoke` and configurable in `RunConfig`).

* **Clean Fix for All Three:**
  1. In `sample_parameters(n, rng)`: Ensure at least `1` anchor row whenever `n >= 4` (or sample each of the `n` rows probabilistically with `[0.70, 0.20, 0.10]` weights so `E[anchor] = 10%` works for **any** `n`, including `n = 2` or `n = 8`!), **and shuffle row order** (`rng.shuffle(out, axis=0)`):
     ```python
     if n >= 4:
         n_anchor = max(1, int(round(0.10 * n)))
         n_sparse = max(1, int(round(0.20 * n)))
         n_sobol = n - n_sparse - n_anchor
     ```
     followed by `out = np.concatenate([sobol, sparse, anchor])[:n]; rng.shuffle(out, axis=0); return out`.
  2. In `make_batch`: Use **`math.ceil(N / batch_mu)`** instead of `N // batch_mu` so `len(repeated) >= N` is guaranteed for every `N` (no `ValueError` reshape crash when `N % batch_mu != 0`!):
     ```python
     def _tile_mu(mu_arr: np.ndarray, count: int) -> np.ndarray:
         reps = max(1, math.ceil(count / len(mu_arr)))
         return np.repeat(mu_arr, reps, axis=0)[:count]
     ```
  3. Pass `cfg.batch_mu` into `make_batch` (or `Stage`): `batch_mu = cfg.batch_mu if stage.parameterised else 1`.

---

### N-02: Resuming from `model_stage{k}.pth` Skips Stage `k+1` Entirely (and Resuming Mid-Stage Leaves `CosineAnnealingLR` & `SIGINT` `step` Out of Sync)

Trace what happens at the end of Stage 1 (`index = 0`, line 1957) and then on `--resume model_stage1.pth`:

1. **End-of-Stage Checkpoint Bug (line 1957 vs. line 1861):**
   At the end of Stage 1 (`index = 0`, `stage.iterations = 8000`), line 1957 saves:
   ```python
   save_checkpoint(run_dir / ("model_stage%d.pth" % (index + 1)), model, mask_module, cfg,
                   scales, index + 1, iteration, [], stage_step=stage.iterations,
                   previous=previous_model)
   ```
   Notice it saves **`stage_index = index + 1 = 1`**, **`stage_step = 8000`** (Stage 1's length!), and **`previous = None`** (Stage 1's `previous_model`, *before* line 1960 updates `previous_model = copy.deepcopy(model)`!).
   Now trace resuming with `--resume model_stage1.pth` (lines 1844–1882):
   * `stage_index = 1` (Window 2, whose length is `4000` steps!).
   * `stage_step = 8000`!
   * `previous_state` is `None`, so line 1859 falls back to `copy.deepcopy(model)` (lucky here for Stage 1, **wrong** for `model_stage2.pth` where `previous_state` is Stage 1's end model instead of Stage 2's end model!).
   * Then at line 1882 (`index = 1`, Window 2): `start_step = stage_step = 8000`, and `for step in range(8000, 4000):` executes **ZERO iterations**—skipping Window 2 completely and overwriting `model_stage2.pth` with Window 1's weights!
   * **Fix:** Update `previous_model = copy.deepcopy(model).eval().requires_grad_(False)` **before** `save_checkpoint(model_stage{k}.pth)`, and save `stage_index = index + 1` with **`stage_step = 0`** and **`previous = previous_model`**!
     ```python
     if state["stop"]:
         break
     previous_model = copy.deepcopy(model).eval().requires_grad_(False)
     save_checkpoint(run_dir / ("model_stage%d.pth" % (index + 1)), model, mask_module, cfg,
                     scales, index + 1, iteration, [], stage_step=0,
                     previous=previous_model)
     ```
2. **Fast-Forwarding `CosineAnnealingLR` & Guarding `step` on Mid-Stage Resume (lines 1871, 1882, 1971):**
   * When resuming mid-stage at `start_step > 0`, `CosineAnnealingLR` starts at `last_epoch = -1` (`lr = stage.lr` instead of the cosine-decayed rate at `start_step`), and the ETA timer `rate = elapsed / max(step + 1, 1)` (line 1916) divides elapsed seconds since resume by total `step + 1` instead of `step - start_step + 1`.
   * Also, if `SIGINT` arrives before the first step of a loop completes (`step == start_step` before `iteration += 1`), line 1971 saves `stage_step = step + 1`, advancing past an unexecuted step. Track `completed_step = start_step` (updated to `step + 1` right after `iteration += 1`) and advance the scheduler `for _ in range(start_step): scheduler.step()` on resume.

---

## 4. Minor Polish & Plan-Alignment Notes

### P-01: Inlet Edge Amplification (`delta_frame = 0.05 m` vs. `delta_wall = 0.12 m`)
`RunConfig` still sets `delta_wall: float = 0.12` and `delta_frame: float = 0.05` (lines 45–46). Because $\tilde{\mathbf{u}} = \tanh(d_{\text{wall}} / 0.12) \cdot \hat{\mathbf{u}}_{\text{raw}}$ while the inlet target demands $\tanh(d_{\text{edge}} / 0.05)$, the raw velocity head $\hat{\mathbf{u}}_{\text{raw}}$ has to amplify by $0.12 / 0.05 = 2.4\times$ along every window frame edge. Setting `delta_frame: float = 0.12` keeps the raw network head smooth and $\mathcal{O}(1)$ right up to the frame.

### P-02: Unused / Unwired Helpers (`save_grids`/`load_grids` and `refine_by_residual`)
* **Distance Grid Cache:** `save_grids` and `load_grids` (lines 410–424) are ready to use, but `main()` (line 1785) always calls `build_grids(...)`. Adding a 4-line check on `grid_cache = run_dir / "distance_grids.npz"` saves ~6 seconds of VTK implicit-distance computation on every resume.
* **RAR (`refine_by_residual`, line 623):** Still not called in `main()`. Either wire it into Stage 4 (`if stage.parameterised and step > 0 and step % cfg.rar_every == 0:`) over a persistent spatial interior pool, or note in `RunConfig` that `rar_*` is reserved for future pool-based training so it isn't mistaken for active RAR in thesis documentation.

### P-03: Sync `tests/test_rans_*.py` Expectations with Empirical Adjustments in `rans_train_2.py`
Because `rans_train_2.py` made four well-reasoned empirical adjustments relative to `plan_3.md`, make sure your test files match these exact contracts so `pytest` doesn't fail on intentional changes:
1. **Gate `T-28` (Random-Weight Velocity on Closed Windows `window_0`, `window_7`):** Because `FluidMask` opted against a sub-voxel deadband (lines 491–496, mean mask `~0.067` at `192×128×64`), random weights before training will have `‖u‖∞ ~ 0.05–0.15` on `window_0`/`window_7` rather than `< 1e-3` (it is driven `< 1e-3` during training by the `"sealed"` loss term, verified by `A2_sealed_max_speed_ms`). Update `T-28` to test `mask_mean < 0.10` on `closed_windows` at random init and verify `< 1e-3 m/s` in `T-42` (`A2`).
2. **`T-10` Defaults & Smoke Grid:** `points_interior == 4800` (chunked across `4` chunks), default stage lengths `8000 / 4000 / 5000 / 13000` (`30,000` total), and `--smoke` `grid_dims == (96, 64, 32)`.
3. **Startup Plot Filename:** `write_startup_artifacts` writes `conditions_initial.png` (line 741), whereas `plan_3.md` referred to `geometry_and_conditions.png`.
4. **9 / 8 Loss Keys (`LOSS_KEYS`):** Includes `"sealed"` alongside the 8 planned keys.

### P-04: Duplicate Attribute Assignments in `ModifiedFourierNet.__init__`
In `ModifiedFourierNet.__init__` (lines 899–902 and 920–924), `self.in_features`, `self.n_f`, `self.width`, and `self.layers` are assigned twice (top and bottom of `__init__`). Harmless, just delete the duplicate 4 lines at the top or bottom.

---

## 5. Final Sign-Off Checklist

- [ ] **1. Fix `sample_parameters` (`n = 8` anchor count + shuffle) and `_tile_mu` (`math.ceil`) in `make_batch` (`N-01`)** so $\boldsymbol{\mu} = \mathbf{0}$ is actually trained and non-divisible point counts never raise `ValueError`.
- [ ] **2. Fix `model_stage{k}.pth` checkpoint saving (`stage_step=0` and updated `previous_model`) + fast-forward `CosineAnnealingLR` on resume (`N-02`)**.
- [ ] **3. Optional conditioning & speed tweaks (`P-01`, `P-02`):** Consider `delta_frame = 0.12` and caching `distance_grids.npz` in `run_dir`.
- [ ] **4. Align `tests/test_rans_*.py` with the empirical constants (`P-03`)** and launch `--smoke`!