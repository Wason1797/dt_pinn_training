# Evaluation & Corrections: `train_rans_temperature.py` Execution Plan

Reviewed document: `2026-12-15_104421-train-rans-temperature.md`  
Cross-checked against: `training/rans_train.py` (`fourier_mlp_v3`, 2,410 lines)

## Executive Assessment

**Overall Verdict: Very Strong (Ready for execution after 4 targeted code corrections and 3 physics/training refinements).**

The plan shows high engineering discipline: forking `train_rans_temperature.py` so existing `rans_train` tests remain untouched, catching the `96x64x32` eroded-fluid trap in `wall_surface_pool`, deferring Gate 4 rather than hallucinating Room 130 sensor coordinates, and enforcing a strict `float64` SymPy manufactured-solution TDD loop are all spot-on.

However, cross-referencing the plan line-by-line against `rans_train.py` reveals **four concrete runtime/silent-bug traps** that will either crash pytest/training or corrupt interior sampling, plus **three physical/optimisation refinements** worth folding in before Task 1.

---

## 1. Critical Corrections (Will Break Tests or Corrupt Sampling)

### Correction 1: `score_points()` in Task 9 still passes 6 parameter columns to `to_features()`
* **Where:** Task 9 (`main` -> `score_points`) vs. `rans_train.py` lines 2158–2165.
* **The Bug:** In `rans_train.py`, RAR scoring builds features with:
  ```python
  block = to_features(
      sub,
      np.ones((len(sub), 1)),
      np.full((len(sub), 6), level),
      scales,
  )
  ```
  Task 5 updates `to_features()` to raise `ValueError` unless the stacked tensor has **12 columns** (`FEATURE_DIM = 12`). Task 9 updates the residual sum inside `score_points()` to include `residuals["energy"]`, **but forgets to change `(len(sub), 6)` to 8 parameter columns**. As soon as Stage 3 step 0 hits `rar_every`, `to_features` will crash with `ValueError: expected 12 features, got 10` (both in `--smoke` at Stage 3 step 0 and in production after 10,000 steps!).
* **The Fix:** Score RAR across both velocity *and* a non-isothermal contrast (so RAR actually sees thermal plume gradients; if `theta_in == theta_room == level`, $\nabla \theta \approx 0$ and `residuals["energy"]` contributes almost nothing!):
  ```python
  # Replace `for level in (0.3, 0.9):` in score_points with:
  rar_cases = (
      # Low speed + cold jet (buoyancy-dominated plume edge)
      np.array([[0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.05, 0.50]]),
      # High speed + warm jet (shear-dominated jet edge)
      np.array([[0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.95, 0.50]]),
  )
  for params_row in rar_cases:
      for start in range(0, len(points), chunk):
          sub = points[start : start + chunk]
          block = to_features(
              sub,
              np.ones((len(sub), 1)),
              np.repeat(params_row, len(sub), axis=0),
              scales,
          ).to(device=device, dtype=dtype)
  ```

### Correction 2: `wall_surface_pool` on `grids.mask` includes **exterior** wall faces inside `geometry.bounds`
* **Where:** Task 5 (`wall_surface_pool`).
* **The Bug:** `geometry.bounds` is the outer bounding box of `RoomVolume.stl`, which includes recessed window pockets (`y = 8.836 m` inside a `9.155 m` bounding box), recessed doorway alcoves, and any interior columns/indentations. Because `grids.mask` stores unsigned `|d_wall|` across the entire padded lattice, filtering only by `geometry.bounds` and `grid.values <= 0.04` selects nodes sitting **outside** the fluid room behind the window wall (`8.836 < y <= 9.155`) and outside recessed walls. Supervising `walls_t` outside the room wastes capacity and pulls interior splines across the wall.
* **The Fix:** Keep your decision not to intersect directly with `fluid` (which is empty at `< 0.04 m` on the `96x64x32` smoke grid), and instead require each candidate lattice node `(i, j, k)` with `|d_wall| <= band` to be **within 1 voxel of `fluid`** via a single 3D binary dilation (`ndimage.binary_dilation(fluid, iterations=1)` or `iterations=2` on smoke):
  ```python
  near_fluid = ndimage.binary_dilation(fluid, structure=ndimage.generate_binary_structure(3, 2), iterations=1)
  indices = np.argwhere((grid.values <= float(band)) & near_fluid)
  ```
  *Why this is strictly better:* Every true interior wall node is immediately adjacent to a `fluid` voxel (even on the `96x64x32` smoke grid!), whereas nodes outside the window-pocket backplane are separated from `fluid` by impassable wall nodes and are cleanly excluded. Pass `fluid: np.ndarray` into `wall_surface_pool(grids.mask, fluid, geometry, band=cfg.wall_band)`.

### Correction 3: `A13` in Task 8 uses index `mu_vec[1]` for `"window_2"` (Off-by-One Inlet Index)
* **Where:** Task 8 (`audit_field` -> `A13`).
* **The Bug:** Look at `partition_openings()` in `rans_train.py` (lines 370–381):
  * `window_0` and `window_7` are dropped into `closed_windows`.
  * `geometry.inlets` has 6 patches named **`window_1`, `window_2`, `window_3`, `window_4`, `window_5`, `window_6`** at indices **`0, 1, 2, 3, 4, 5`**.
  * In Task 8, `patch = next(p for p in geometry.inlets if p.name == "window_2")` selects **`geometry.inlets[1]`**, so `mu_vec[1] = 0.08` *happens* to line up for `window_2`, **only by coincidence**, and breaks immediately if someone changes `"window_2"` or reorders patches.
* **The Fix:** Find both the index and patch together with `enumerate(geometry.inlets)` so the parameter column and physical patch can never decouple:
  ```python
  inlet_idx, patch = next(
      (i, p) for i, p in enumerate(geometry.inlets) if p.name == "window_2"
  )
  mu_vec = np.zeros(6, dtype=np.float64)
  mu_vec[inlet_idx] = 0.08
  ```
  Also check that `probe` points lie inside `fluid` (at `1.5 m` inward from `window_2` they shouldn't hit a column, as the column in your dashboard screenshot sits mid-room toward `door_0`, but asserting `_in_fluid(grid, fluid, probe).all()` prevents probing inside a structural pillar).

### Correction 4: Mid-Run `--resume` Rebuild of `previous_model` Hardcodes Missing `out_features`
* **Where:** `rans_train.py` line 2106 (`main` -> `if cfg.resume:` -> `if previous_state is not None:`).
* **The Bug:** Task 2 updates `load_checkpoint()` to pass `out_features=shape.get("out_features", 5)`, **but `main()` also instantiates a second `FourierMLP` directly** when restoring `previous_model` on `--resume` (lines 2106–2112):
  ```python
  previous_model = FourierMLP(
      in_features=model.in_features,
      n_f=model.n_f,
      width=model.width,
      layers=model.layers,
      seed=cfg.seed,
  )
  ```
  While `out_features` defaults to `5` in the new class, passing `out_features=model.out_features` explicitly ensures consistency if `out_features` is ever parameterized. Also double-check line 172 (`rans_train.py` line count note in Current Context says "5,390 lines", whereas `rans_train.py` is ~2,410 lines—harmless context typo, just don't rely on line offsets).

---

## 2. Physics & Training Refinements (High-Value Improvements)

### Refinement 1: Closed-Window Thermal Boundary Condition (`windows_t` vs. `walls_t`)
* **Observation:** In Task 4 (`window_thermal_residual`), when a window is shut (`drive = 0`) or at `tau = 0` in Window 1 (`ramp = 0`), `gate = 0`, forcing the window aperture temperature to `theta_room`. That matches `walls_t` nicely.
* **Subtlety at the Window Frame (`frame_weight`):** For velocity, an *open* window (`mu_k = 1`) tapers velocity to `0` at the window frame via `frame(x) = tanh(d_edge / 0.05)` (`delta_frame = 0.05 m`), while `walls_t` pins wall nodes within `0.04 m` (and outside `0.06 m` of the aperture) to `theta_room`. If `windows_t` demands `theta = theta_in` right up to the aperture edge (`d_edge = 0`) while `walls_t` demands `theta = theta_room` `6 cm` away, the network must form a sharp thermal boundary layer at the window frame.
* **Recommendation:** Multiply `gate` in `window_thermal_residual` by `frame`:
  ```python
  gate = torch.tanh((drive * ramp) / float(delta)) * frame
  target = gate * theta_in + (1.0 - gate) * theta_room
  ```
  *Why:* At the core of an open window (`frame ≈ 1`), incoming air enters at `theta_in`. Right against the window sash (`frame -> 0`, where air velocity is zero and touches the wall), the target smoothly blends to `theta_room`, eliminating the $C^0$ discontinuity between `windows_t` and `walls_t`! (Just update the Task 4 unit test signature to include `frame=torch.ones_like(theta)`.)

### Refinement 2: Protect Pre-Trained Velocity Weights During Stage 1 Warm-Start
* **Observation:** When warm-starting from `fourier_mlp_v3`, `velocity` and `pressure` heads are already converged (`L_mom ~ 1e-4`), whereas `self.temperature` is freshly initialized (`theta ≈ 0.5` everywhere, `L_windows_t ~ 0.1`, `L_energy ~ 1e-2`).
* **Risk:** Because ReLoBraLo normalizes each term by its **initial value at step 0** (`r_init = L_i / L_init,i`), `L_init` for `momentum` and `continuity` at step 0 of a warm-started run is **tiny** (`~1e-4`). If step 1's gradient from the random `temperature` head perturbs the shared 6-layer trunk even slightly, `L_momentum` can jump from `1e-4` to `1e-3` (`r_init = 10.0`), causing ReLoBraLo's `softmax(r_init)` to spike momentum weights violently and thrash the trunk.
* **Recommendation (Simple, Zero-Complexity Option):** Add a `--freeze-trunk-steps` option (default `0`, set to `500` when `--warm-start` is passed from a `v3` checkpoint) **or** simply verify in Task 10 (`thermal_warm_smoke`) whether `L_continuity` spikes in the first 10 steps. Freezing `frequencies`, `first[:, :135]`, `hidden`, `activations`, `velocity`, and `pressure` (training only `first[:, 135:]` and `temperature`) for the first `500` steps of Stage 1 lets `temperature` align with the pre-trained flow field before full coupled Boussinesq fine-tuning begins. If you want to keep the code minimal, keep your current plan and only add the 500-step head warm-up if Task 10 shows `A1` dropping below `0.90`.

### Refinement 3: Progress Plot (`plot_training_setup`) & Snapshot Parameters
* **Observation:** In Task 8, both `progress/iter_XXXXXX.png` and `inference/iter_XXXXXX.vtu` evaluate at `np.full((1, 8), 0.5)` (`theta_in = 0.5` [25 °C], `theta_room = 0.5` [25 °C]).
* **Issue:** At `theta_in == theta_room == 0.5`, the room is **100% isothermal**! Every `.vtu` snapshot written during the entire 20,000-step training run will display a completely flat, uniform `25.0 °C` field in ParaView, making it impossible to visually inspect thermal plumes or cold-air sinking during training.
* **Recommendation:** Export training snapshots and progress slices with a realistic **non-isothermal** test point—for example, cool outdoor air entering a warm room:
  ```python
  # mu = 0.3 (1.5 m/s), theta_in = 0.2 (16 C), theta_room = 0.4 (22 C)
  SNAPSHOT_PARAMS = np.array([[0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.2, 0.4]], dtype=np.float64)
  ```
  Update the `.vtu` filename to `iter_%06d_t%03.0f_mu0.30_Tin16_Tr22.vtu`. That way, opening any intermediate `.vtu` in ParaView immediately reveals both the 6 thermal jets and their downward buoyancy deflection.

---

## 3. Minor Cleanups & Checklist Before Running Task 0

1. **`--smoke` Override in `parse_args()`:**
   In `rans_train.py` (lines 259–279), `--smoke` explicitly overrides `stage1_w1=20, stage1_w2=20, stage2_w3=20, stage3=20` alongside `max_iters=cfg.max_iters or 10`. Make sure Task 9 keeps `plan_stages()` checking `if cfg.max_iters > 0: lengths = [cfg.max_iters] * 4` so your Task 9 assertion `max_iters == 10` actually runs 10 steps per stage rather than 20.
2. **TypedDict Completeness (`StepRow` & `AuditNumbers`):**
   If your repo runs `mypy` or `pyright` in CI alongside `pytest`, verify `_step_row()` and `summarise_audit()` explicitly enumerate the 4 new `LossKey` entries and 4 new `AuditNumbers` keys without dynamic dict comprehensions (your plan already notes this for `summarise_audit`—check `_step_row` as well).
3. **`test_v3_adapter` Unused Counter:**
   In Task 2b, `load_v3_into_v4_thermal` defines `copied = 0` and increments `copied += 1` without asserting or logging it. Either `assert copied > 0` (good guard against an empty/corrupt dict!) or remove the variable so linters (`ruff`) don't flag `F841` unused local variable.

---

## Summary Table of Actionable Edits to the Plan

| Priority | Plan Section | Change Required |
| :--- | :--- | :--- |
| **Must Fix** | Task 9 (`score_points`) | Pass 8 parameter columns (with `theta_in != theta_room`) to `to_features()` instead of `np.full((len(sub), 6), level)`. |
| **Must Fix** | Task 5 (`wall_surface_pool`) | Intersect `grid.values <= band` with 1-voxel dilated `fluid` instead of raw `geometry.bounds` so exterior pocket nodes are excluded. |
| **Should Fix** | Task 8 (`A13` audit) | Use `enumerate(geometry.inlets)` to bind `inlet_idx` and `"window_2"` together instead of hardcoding `mu_vec[1]`. |
| **Should Fix** | Task 8 (`export_snapshot` in `main`) | Query snapshots at non-isothermal `(theta_in=0.2, theta_room=0.4)` instead of `(0.5, 0.5)` so ParaView `.vtu` files actually show thermal plumes. |
| **Nice to Have** | Task 4 (`window_thermal_residual`) | Multiply `gate` by `frame` so window-edge temperature blends smoothly into `walls_t` (`theta_room`) at the sash perimeter. |
| **Nice to Have** | Task 2b (`load_v3_into_v4_thermal`) | Replace unused `copied` variable with `if copied == 0: raise ValueError(...)` to stay clean under `ruff`/`flake8`. |