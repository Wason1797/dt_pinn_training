# Technical Review (Pass 2): `2026-12-12_093735-rans-conservation-v2.md`

Reviewed against `rans_audit_assessment_20000.mmd` (and the 20,474-step stop numbers) plus `training/rans_train.py` at `HEAD = 4c255ae`.

---

## 1. Executive Summary

`v2` resolves almost every structural issue from `v1`—specifically the Window-1 ramp synchronization on the interior slabs, `QUIESCENT_DELTA = 0.02`, 6-digit `audit_%06d.json` naming, per-door `A1` ratios, keeping `delta_frame = 0.05` with a `c_k = 0.863` tripwire, and separating `model_interrupted.pth` from `model_final.pth`.

However, **your `51.56 / 52.38 m²` measurement in `§1` inadvertently uncovered a critical domain-leakage bug in `rans_train.py` at `192×128×64`**, and **four code/typing bugs in `v2`'s new task snippets** will fail `pytest` or `uv run ty check` on the first run.

---

## 2. Critical Discovery: Why `51.56 / 52.38 m²` Proves `192×128×64` Leaked Outside the Room

In `§1`, `v2` notes that `DistanceGrid.values` is unsigned (`>= 0`), which is right, and measures eroded cross-section areas of **`51.56 m²`** and **`52.38 m²`** on `distance_grids_192x128x64.npz`.

Compare that number against the room's outer bounding box (`x ∈ [0.058, 15.529]`, `z ∈ [-0.005, 3.131]`):

$$A_{\text{bbox},xz} = 15.471\text{ m} \times 3.136\text{ m} = \mathbf{48.517\text{ m}^2}, \qquad \frac{V_{\text{bbox}}}{V_{\text{padded}}} = \frac{1}{1.10^3} = \mathbf{0.7513}$$

**No cross-section inside `RoomVolume.stl` can physically exceed `48.52 m²`, and no interior volume fraction of the `pad = 0.05` grid can exceed `0.7513`.** Measuring **`51.56–52.38 m²`** and **`fluid.mean() = 0.811`** means the flood fill escaped `RoomVolume.stl` into the `0.77 m` exterior air padding shell around the building!

### Exact Mechanism in `rans_train.py` Causing the Leak & Disabling `touches`

1. **West & East walls sit `0.97 mm` above `0.5 * min(spacing)`:**
   With `pad = 0.05` and `dims = (192, 128, 64)`, the grid spans $1.10 L_x$ over $191$ intervals ($\Delta x = 1.10 L_x / 191$). The West ($x_{\min} = 0.058$) and East ($x_{\max} = 15.529$) walls sit at exact `x`-indices $0.05 / (1.10 / 191) = \mathbf{8.6818}$ and $\mathbf{182.3182}$. The nearest grid nodes (`i = 9` and `i = 182`) are $0.3182 \times 0.0891 = \mathbf{0.02835\text{ m}}$ from the wall, whereas `0.5 * min(spacing)` uses the thin `z`-spacing ($0.5 \times 0.05476 = \mathbf{0.02738\text{ m}}$).
2. **Gaussian blur erases the West/East walls:**
   Because $0.02835 > 0.02738$, `on_surface` in `build_distance_grid` (`:394`) is `False` across the entire West and East walls! Then `gaussian_filter(raw, sigma=1.0)` blurs the $|x - x_{\text{wall}}|$ V-shaped kink and lifts `grid.values` on the West/East walls to **`~0.0735 m`** (which also breaks hard no-slip on the West/East walls to $\ell = \tanh(0.0735 / 0.12) \approx \mathbf{0.55}$!).
3. **Flood fill walks right out of the building (`190 × 56 ≈ 10,640` nodes = `51.9 m²`):**
   `passable = grid.values > 0.02738` (`:504`) is `True` straight through both end walls, so `fluid` floods the entire exterior padding shell around the room.
4. **`binary_erosion` silently disables `if touches:`:**
   `ndimage.binary_erosion(passable, structure=ones((3,3,3)))` (`:505`) defaults to **`border_value=0`**, which unconditionally zeroes `sealed[0]` and `sealed[-1]` on all 6 faces of the padded bounding box! As a result, `touches` (`room[0].any() or room[-1].any() ...` at `:518`) is a dead check that can **never** evaluate to `True` even when `room[1]` and `room[-2]` are completely flooded.

### One-Liner Diagnostic to Verify on Your Machine

```bash
.venv/bin/python -c "
import numpy as np
from training.rans_train import GEOMETRY_DIR, fluid_seeds, fluid_voxels, load_geometry, load_grids
geo = load_geometry(GEOMETRY_DIR)
grids = load_grids('outputs/2026-12-11/rans_ns/distance_grids_192x128x64.npz')
fluid = fluid_voxels(grids.domain, fluid_seeds(geo))
xs = grids.domain.origin[0] + np.arange(192) * grids.domain.spacing[0]
print('Room x bounds:', geo.bounds[0], geo.bounds[1])
print('Fluid x range:', xs[fluid.any(axis=(1, 2))].min(), xs[fluid.any(axis=(1, 2))].max())
print('Flooded to 1 voxel of outer bbox:', fluid[1].any(), fluid[-2].any())
"
```

### How to Fix It (Add as Task 0.5 Before Task 4)

1. **Never Gaussian-blur `grids.domain`:**
   In `build_grids` (`:404`), pass `smooth_voxels=0.0` for `domain` (keep `smooth_voxels=smooth_voxels` on `mask` for smooth second derivatives of $\ell(\mathbf{x})$):
   ```python
   domain = build_distance_grid(geometry.room, dims, pad, smooth_voxels=0.0)
   mask = build_distance_grid(geometry.mask_surface, dims, pad, smooth_voxels,
                              lattice=(domain.origin, domain.spacing))
   ```
2. **Fix `on_surface` clamping on `grids.mask` without breaking unsmoothed analytic tests:**
   In `build_distance_grid` (`:394-399`), move `on_surface` clamping inside `if smooth_voxels > 0.0:` and use `0.5 * float(np.max(spacing))` (or per-axis half-diagonal `0.5 * float(np.linalg.norm(spacing))` if oblique walls exist; for axis-aligned walls `0.5 * max(spacing)` suffices) so West/East walls clamp to `0.0` when smoothed while `smooth_voxels=0.0` analytic box tests stay exact to `1e-5`:
   ```python
   if smooth_voxels > 0.0:
       on_surface = raw < 0.5 * float(np.max(spacing))
       smoothed = ndimage.gaussian_filter(raw, sigma=float(smooth_voxels), mode="nearest")
       smoothed[on_surface] = 0.0
   else:
       smoothed = raw
   ```
3. **Make `fluid_voxels` mathematically leak-proof and restore `touches`:**
   By the Intermediate Value Theorem, any line segment between two **6-adjacent** grid nodes crossing a closed surface (`n_open_edges = 0`) has at least one endpoint within `0.5 * spacing[axis] <= 0.5 * max(spacing)` of the surface. Use `passable = grid.values > 0.5 * float(np.max(grid.spacing))` with 6-connectivity (`conn6 = ndimage.generate_binary_structure(3, 1)`), and pass **`border_value=1`** to `binary_erosion` so `touches` genuinely fires if an envelope ever leaks:
   ```python
   conn6 = ndimage.generate_binary_structure(3, 1)
   passable = grid.values > 0.5 * float(np.max(grid.spacing))
   sealed = ndimage.binary_erosion(passable, structure=conn6, border_value=1)
   labels, count = ndimage.label(sealed, structure=conn6)
   ```
   *(Also delete stale cached `distance_grids_192x128x64.npz` files when launching a new tag so old blurred grids are not reloaded!)*
4. **Update Task 4a's slab test:**
   Do **not** load a gitignored `outputs/2026-12-11/rans_ns/distance_grids_192x128x64.npz` artifact inside `tests/test_rans_physics.py`. Build the test grid directly from `GEOMETRY_DIR` (at `(96, 64, 32)` for speed) or a `pv.Box`, and assert that `areas[s] < 48.52` (the true interior room cross-section is `~42–46 m²`, never `51.56 m²`).

---

## 3. Four Code & `uv run ty check` Bugs in `v2`'s Task Snippets

### Bug A — Task 4e Scrambles `(M, B)` vs `(B, M)` in `slabs`, Omits MPS Device Move, and Uses Undefined `cfg` / `budget`

In `v2` Task 4e (step 3):
```python
tiled = np.repeat(plane, batch_mu, axis=0)                      # POINT-MAJOR: (p0, p0, ..., p1, p1)
tau_rows = np.repeat(tau_window.ravel(), len(plane)).reshape(-1, 1)  # MU-MAJOR: (t0, t0, ..., t1, t1)
mu_rows = np.tile(mu, (len(plane), 1))                          # POINT-MAJOR: (m0, m1, ..., m0, m1)
slab_rows.append(to_features(tiled, tau_rows, mu_rows, scales).reshape(batch_mu, len(plane), 10))
```
Look at what happens when `batch_mu = 8` and `len(plane) = 256`:
1. `tiled` and `mu_rows` are **point-major `(M, B)`**, whereas `tau_rows` is **$\mu$-major `(B, M)`**—pairing the wrong $\tau$ with the wrong $\boldsymbol{\mu}$.
2. `.reshape(batch_mu, len(plane), 10)` reshapes a point-major `(M * B, 10)` tensor into `(B, M, 10)` without transposing! Every slice `slabs[s, b, :, :]` ends up containing a scrambled mixture of **all 8 $\boldsymbol{\mu}$ vectors** instead of $\boldsymbol{\mu}_b$, completely corrupting `slab_flux_residual` in Stage 4!
3. `torch.as_tensor(..., dtype=torch.float32)` leaves `slabs` on **CPU**, crashing on MPS at the first step.
4. Neither `make_batch` (`:2150`) nor `boundary_residuals` (`:1943`) has `cfg` in scope (`cfg.slab_positions_y` raises `NameError`), `make_batch` names the variable `config = stage.points` (not `budget`), and adding `n_per_slab: int` without a default value to `SampleConfig` breaks existing 4-argument `SampleConfig(...)` unit tests.

* **Exact Drop-In Replacement for Task 4e:**
  * **In `SampleConfig` (`:610`):**
    ```python
    n_per_slab: int = 0
    slab_positions_y: Tuple[float, ...] = (7.5, 5.5, 3.5, 1.5)
    ```
    *(And populate `n_per_slab=max(4, round(cfg.points_per_slab * factor))` and `slab_positions_y=cfg.slab_positions_y` inside `stage_points(cfg)`.)*
  * **In `make_batch` (`:2200`, matching `window_columns` $\mu$-major layout):**
    ```python
    slabs = None
    slab_areas = None
    if config.n_per_slab > 0:
        slab_points, slab_areas_m2 = sample_slab_planes(
            fluid, grids.domain, config.slab_positions_y, config.n_per_slab, rng)
        slab_planes = []
        for plane in slab_points:                                     # (M, 3)
            pts = np.tile(plane, (batch_mu, 1))                       # (B*M, 3): mu-major
            rows = np.repeat(mu, len(plane), axis=0)                  # (B*M, 6): mu[b] per block
            taus = np.repeat(tau_window, len(plane), axis=0)          # (B*M, 1): tau[b] per block
            slab_planes.append(to_features(pts, taus, rows, scales)
                               .reshape(batch_mu, len(plane), 10))
        slabs = torch.stack(slab_planes, dim=0).to(device=device, dtype=dtype)   # (S, B, M, 10)
        slab_areas = (torch.as_tensor(slab_areas_m2, device=device, dtype=dtype)
                      .reshape(-1, 1) / (scales.l_ref ** 2))                     # (S, 1)
    ```
    *(Pass `slabs=slabs, slab_areas=slab_areas` into `return Batch(...)`.)*
  * **In `boundary_residuals` (derives `n_slabs` from `batch.slabs.shape`, no `cfg` needed):**
    ```python
    if batch.slabs is not None and batch.slab_areas is not None:
        n_slabs, _, per_slab, _ = batch.slabs.shape
        slab_field = evaluate(model, mask_module, batch.slabs.reshape(-1, 10), scales,
                              transient=False, need_jacobian=False, need_laplacian=False)
        tau_b = batch.windows[:, 0, 0, 3]
        ramp_b = torch.tanh(5.0 * tau_b) if stage.window == 1 else torch.ones_like(tau_b)
        c_k = frame.reshape(batch_mu, n_windows, per_window).mean(dim=2)
        tilde_inlet = (batch.areas_m2[:6] / (scales.l_ref ** 2)).reshape(1, 6)
        q_in = ((scales.u_max / scales.u_ref) * ramp_b.reshape(-1, 1)
                * (batch.mu * c_k * tilde_inlet)).sum(dim=1)
        q_ref = float((batch.areas_m2[:6] / (scales.l_ref ** 2)).sum()) * (scales.u_max / scales.u_ref)
        residuals["slab_flux"] = slab_flux_residual(
            slab_field.uvw.reshape(n_slabs, batch_mu, per_slab, 3),
            batch.slab_areas, q_in, q_ref)
    ```

---

### Bug B — Task 5a's Floor Test Will Fail on `step == 0`

Look at `LossBalancer.update()` (`:1871-1874`):
```python
if self.initial is None:
    self.initial = dict(values)
    self.previous = dict(values)
    return dict(self.weights)
```
On `step == 0` in Task 5a's loop (`for step in range(60):`), `update()` takes that early return **before** reaching line `:1886` where Task 5c puts the floor loop! It returns `weights["continuity"] == 1.0`, failing `assert weights["continuity"] >= 5.0` on iteration 0.

* **Fix:** Apply `floors` when initializing `self.weights` in `LossBalancer.__init__`:
  ```python
  self.floors: Dict[BalancerKey, float] = dict(floors or {})
  self.weights: Dict[BalancerKey, float] = {
      key: max(1.0, float(self.floors.get(key, 0.0))) for key in self.keys
  }
  ```
  Now `initial_weights()` and `step == 0` both honor the floor from iteration 1 of every stage, while `floors=None` (`max(1.0, 0.0) == 1.0`) leaves all existing unit tests untouched.

---

### Bug C — Four `uv run ty check` Static-Typing Failures

Because your gate forbids `# type: ignore` and `cast`, fix these four `TypedDict` annotations up front:

1. **Task 1a (`_write_audit` parameter type):** `_write_audit(numbers: AuditNumbers, ...)` (`:2628`) requires all keys of `AuditNumbers`; passing `numbers = {"A1_flux_ratio": 0.5}` in `test_every_audit_is_archived_with_six_digit_iterations` fails `ty check`. Widen the signature to `numbers: AuditNumbers | Mapping[str, float]`.
2. **Task 2c (`return AuditNumbers(...)` constructor in `audit_field`):** `v2` states *"no other plumbing is needed"*, but `audit_field` (`:2612-2625`) constructs `return AuditNumbers(A1_flux_ratio=..., ...)` explicitly by keyword. Add `A1_door0_ratio=numbers.get("A1_door0_ratio", float("nan"))` and `A1_door1_ratio=numbers.get("A1_door1_ratio", float("nan"))` to that `return AuditNumbers(...)` call.
3. **Task 4e (`StepRow` missing `slab_flux`):** Add `slab_flux: float` to `class StepRow(TypedDict, total=False)` (`:1768`); otherwise `row[key] = value` in `_step_row` (`:1795`) fails `ty check` once `"slab_flux"` is added to `LossKey`.
4. **Task 9c (Loop variables `index` and `step` after loop exit):** Initialize `active_stage = stage_index` and `completed_step = stage_step` before `for index, stage in enumerate(stages):`, update `active_stage = index; completed_step = start_step` at the start of each stage, and set `completed_step = step + 1` right after `iteration += 1`. Using `active_stage` and `completed_step` in the post-loop checkpoint save prevents `ty check` from flagging `index`/`step` as possibly unbound and fixes the off-by-one if `SIGINT` lands on the last iteration of a stage.

---

### Bug D — Task 3 Regression Audit on Existing `evaluate()` Tests

When adding `quiescent_gate(linked[:, 4:10])` to `evaluate()`, check any existing test in `tests/test_rans_*.py` that calls `evaluate()` with dummy features:
* Any test using `torch.zeros(N, 10)` for `features` while expecting non-zero velocity or non-zero spatial derivatives (such as Gate T-33 finite-difference checks!) will now get `0.0 == 0.0` unless `features[:, 4:10]` is non-zero (e.g., `0.5`). Grep for `evaluate(` across `tests/` during Task 3d to make sure existing derivative tests pass non-zero `mu`.

---

## 4. Answers to `v2`'s Open Questions (`§6`)

1. **Fresh run (`--tag rans_ns2`) vs. resume:** **Fresh run (`--tag rans_ns2`)** is mandatory—not only because `LOSS_KEYS` widens to 10 columns, but because fixing the `192×128×64` West/East wall leak changes both `distance_grids_192x128x64.npz` and the West/East wall no-slip mask ($\ell: 0.55 \to 0.00$).
2. **Task 10 (single-window draws in `sample_parameters`):** **Include it in this run.** It is 4 lines of code, costs zero extra compute, and gives the shorter 8,000-step Stage 4 direct supervision on the 1-window perturbations that `A6` measures.
3. **`QUIESCENT_DELTA = 0.02`:** **Approved.** Exact `0.0` at $\boldsymbol{\mu} = \mathbf{0}$, `0.9866` at $\sum \mu_k = 0.05$ ($0.25\text{ m/s}$ on a single cracked window), and `1.0000` across all normal operating speeds.

---

## 5. Final Pre-Flight Checklist for Implementation

- [ ] **Task 0.5 (Domain Leak Fix):** Disable smoothing on `grids.domain` (`smooth_voxels=0.0`), clamp `on_surface` with `0.5 * np.max(spacing)` inside `if smooth_voxels > 0.0:`, use 6-connectivity + `0.5 * np.max(grid.spacing)` + `border_value=1` in `fluid_voxels`, and verify `fluid` cross-section area is `< 48.52 m²` and `fluid[1].any() == False` at `192×128×64`.
- [ ] **Task 1:** Widen `_write_audit` type hint for unit tests and archive `audit_%06d.json`.
- [ ] **Task 2:** Add `A1_door0_ratio` / `A1_door1_ratio` to `AuditNumbers`, `summarise_audit`, **and** `return AuditNumbers(...)`.
- [ ] **Task 3:** Add `quiescent_gate` with `QUIESCENT_DELTA = 0.02` and verify existing `evaluate()` tests pass non-zero `mu`.
- [ ] **Task 4:** Use the $\mu$-major `(S, B, M, 10)` `make_batch` loop with `.to(device=device, dtype=dtype)`, add `slab_flux` to `StepRow`, and build the unit-test grid from `GEOMETRY_DIR` rather than `outputs/2026-12-11/...`.
- [ ] **Task 5:** Initialize `LossBalancer.weights` with `floors` in `__init__` so `step == 0` satisfies `>= floor`.
- [ ] **Tasks 6–10:** Apply schedule/points, `nu_floor = 0.0`, `c_k` tripwire, `checkpoint_paths` with `active_stage`/`completed_step`, and 1-window sparse draws; run the 2,000-step `--max-iters 500` directional probe before launching the full 30,000-step `--tag rans_ns2` run.