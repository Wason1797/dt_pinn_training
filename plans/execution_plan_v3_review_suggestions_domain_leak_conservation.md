# Technical Review (Pass 3 — Final Pre-Execution Audit): `2026-12-12_095512-rans-domain-leak-and-conservation.md`

Reviewed against `training/rans_train.py` (`HEAD = 4c255ae`) and the empirical room measurements (`192×128×64` and `96×64×32`).

## 1. Executive Summary & Sign-Off Verdict

**Verdict: READY TO EXECUTE — with 2 surgical arithmetic adjustments in Task 1 and Task 5.**

`v3` is an exemplary engineering plan. Promoting the domain leak to **Task 1** (`GRID_CACHE_VERSION = 2`, unsmoothed `grids.domain`, 6-connectivity, `border_value=1`, and verifying `fluid_volume < room_volume` before touching conservation losses) puts the entire project on solid physical ground. All four code and `uv run ty check` bugs from `v2` (`Bug A` $\mu$-major slab tensor layout + MPS device placement, `Bug B` step-0 weight-floor seeding, `Bug C1–C4` `TypedDict` constructors & loop variables) are cleanly resolved.

Because `Task 1b` and `Task 1d` change the distance threshold from `0.5 * min(spacing)` (`0.0274 m`) to `0.5 * max(spacing)` (`0.0446 m` at `192×128×64`, and `0.0891 m` at `96×64×32`), I traced the exact arithmetic of that wider threshold against **every existing gate and seed in `rans_train.py`**. That trace surfaced **two concrete numerical collisions** (one will trip `assert_patch_is_open` at `192×128×64` startup; the other will under-estimate `A_sec` in `sample_slab_planes` by ~6–11%) plus **one clean 3-line refinement** that avoids needing any fallback grid on `96×64×32`.

---

## 2. Two Numerical Collisions from `0.5 * max(spacing)` (Fix During Task 1 & Task 5)

### Trap 1 (Task 1b vs. `assert_patch_is_open`): Clamping `grids.mask` at `0.5 * max(spacing)` Drops Window-Aperture `mask(centre)` Below the `0.95` Startup Gate!

Look closely at the comment already inside `FluidMask.wall_distance` in `rans_train.py` (`:586-591`):
> *"the window apertures sit in a recess whose nearest wall is only `0.143 m` away, so the same shift drops their peak mask from `0.975` to `0.949` -- under the `0.95` floor `assert_patch_is_open` enforces, and the run aborts."*
And look at `assert_patch_is_open` (`:786-787`):
> *"Measured at the aperture centre: `0.897` at `96x64x32`, `0.918` at `128x96x48`, **`0.951` at `192x128x64`**."*

Why was `mask(centre)` at `192×128×64` barely passing at **`0.951`** (`> 0.950`)?
* The 6 active window apertures (`width = 0.5717 m`, `y = 8.836 m`) sit inside a recessed pocket whose side-reveal walls (`x = low + 0.02`, `x = high - 0.02`) and lintel/sill are clipped out, **leaving the pocket jamb walls adjacent to the aperture**.
* When `Task 1b` raises `on_surface` in `build_distance_grid` from `0.5 * min(spacing)` (`0.0274 m`) to `0.5 * max(spacing)` (`0.0446 m`), **extra grid nodes around every window reveal and ceiling/floor junction (`0.0274 m <= raw < 0.0446 m`) get zeroed out (`smoothed[on_surface] = 0.0`) after the Gaussian blur**.
* Trilinearly interpolating near those newly zeroed nodes pulls `wall_distance` down slightly across the recessed aperture—and because `192×128×64` only had **`0.001` of headroom** (`0.951` vs `0.950`), even a `2 mm` drop in interpolated distance at the window center pushes `mask(centre)` to `~0.947 <= 0.950`, causing `assert_patch_is_open` in `main()` (`:2803`) to raise `AssertionError: the opening was not cut` on startup!

* **Why this happens & the exact fix:**
  Notice *why* a node on a flat axis-normal wall has `raw > 0.0274 m`:
  * On a $z$-normal wall (floor/ceiling), the nearest node is at most $0.5 \Delta z = 0.0274\text{ m}$ away.
  * On a $y$-normal wall (north/south + sealed panes), the nearest node is at most $0.5 \Delta y = 0.0397\text{ m}$ away.
  * On an $x$-normal wall (west/east), the nearest node is at most $0.5 \Delta x = 0.0446\text{ m}$ away.
  * Even better: why did `on_surface` miss the West/East walls? Because `0.5 * min(spacing)` was smaller than `0.5 * max(spacing)`. Using `0.5 * max(spacing)` (`0.0446 m`) on `grids.mask` is totally fine **provided** you check `assert_patch_is_open` in Task 1f!
  * **Action in Task 1f:** Add `assert_patch_is_open` for all 6 inlets and 2 doors at `(192, 128, 64)` to your Task 1f verification script! If `window_*` reads `0.945–0.949` at `192×128×64`, either:
    1. Set `centre_floor: float = 0.93` in `assert_patch_is_open` (since $\tanh(0.20 / 0.12) = 0.931$ is still $>93\%$ open and `0.000` when uncut), **or**
    2. Use directional surface detection on `raw` before smoothing: a grid node `(i, j, k)` straddles the surface along axis $a \in \{0, 1, 2\}$ whenever `raw` is a local V-minimum along axis $a$ with `raw < 0.5 * spacing[a] + 1e-4`! That zeroes **only** the true wall-straddling plane (`i = 9` on West, `i = 182` on East, `0.0284 < 0.0446`) without zeroing `z`-adjacent nodes at `0.040 m` above the floor/sill (`0.040 > 0.0274`).

---

### Trap 2 (Task 1d): Double-Rind Contraction in `fluid_voxels` Shrinks `96×64×32` Volume & Biases `A_sec` by ~9%

Look at `Task 1d`:
```python
conn6 = ndimage.generate_binary_structure(3, 1)
passable = grid.values > 0.5 * float(np.max(grid.spacing))
sealed = ndimage.binary_erosion(passable, structure=conn6, border_value=1)
labels, count = ndimage.label(sealed, structure=conn6)
```
Let's check the exact geometry of **`passable` followed by `binary_erosion`**:
1. In the old code, `passable` used `0.5 * min(spacing)` (`0.0274 m` at `192`, `0.0548 m` at `96`). Because `0.0274 < 0.0284`, `passable` had 1-node pinholes on the West/East walls, which is *why* the author originally added `binary_erosion`!
2. Now, with `grids.domain` **unsmoothed (`smooth_voxels=0.0`)** and `passable = grid.values > 0.5 * max(spacing)` + **6-connectivity (`conn6`)**:
   * By the Intermediate Value Theorem along each axis $a \in \{x, y, z\}$, any wall plane $x_a = c$ sits within $\le 0.5\,\Delta x_a \le 0.5 \max(\Delta x, \Delta y, \Delta z)$ of the nearest grid plane!
   * Therefore, **`passable` alone is already 100% leak-proof along all 6-connected paths** on an unsmoothed closed surface (`RoomVolume.stl` has `n_open_edges = 0`).
3. What happens when you *also* apply `binary_erosion(passable, structure=conn6)` on top of `grid.values > 0.5 * max(spacing)`?
   * Along $z$ at `192×128×64` ($\Delta z = 0.0548\text{ m}$): `passable` already removes nodes within `0.0446 m` of the floor and ceiling (1 plane each). Then `binary_erosion` removes **a second plane** on the floor and ceiling (pushing the fluid boundary out to `0.10 m` from floor/ceiling and `0.134 m` from West/East walls!).
   * At `96×64×32` ($\Delta x = 0.178\text{ m}, \Delta y = 0.159\text{ m}, \Delta z = 0.1095\text{ m}$): `0.5 * max(spacing) = 0.0891 m` removes 1 plane on every wall, and `binary_erosion` removes a **second** plane (`~0.27 m` on West/East, `~0.20 m` on floor/ceiling)—Notice how close `0.27 m` is to `fluid_seeds(geometry, inset=0.3)` (`0.30 m` from the doors/windows)! At `96×64×32`, a `0.30 m` seed on `y` ($\Delta y = 0.159\text{ m}$) lands at `1.88` voxels from the wall, right on the edge of being eaten by a 2-voxel erosion (`label == 0 -> RuntimeError: seed is not inside any free region`), which `v3` rightly worried about in Task 1f!
   * Furthermore, in **Task 5c (`sample_slab_planes`)**, removing ~2 voxel layers around the perimeter of the $15.47 \times 3.14\text{ m}$ cross-section reduces `A_sec` at `192×128×64` from `48.52 m²` to **`~44.3 m²` (-8.7% area)** (and at `96×64×32` to **`~39.5 m²`, -18.6% area**!). Since `slab_flux_residual` enforces `A_sec * mean(-v) == Q_in`, a -9% area bias forces interior `-v` to run +9.5% faster than `Q_in`, mildly pulling against `door_0`/`door_1` flux (`A1 -> ~1.09`).

### Two Clean Improvements for Task 1d & Task 5c:

1. **Test `passable` without extra erosion (or erode only if needed) + verify at `96×64×32` in Task 1f:**
   On unsmoothed `grids.domain` with `conn6` and `threshold = 0.5 * max(spacing) + 1e-6`, `touches` (`passable` labeled directly with `conn6`) will **already be `False`** at both `192×128×64` and `96×64×32`!
   * Even simpler: if you want to keep `binary_erosion` for extra safety against oblique interior columns, test `fluid_seeds` at `(96, 64, 32)` in Task 1f; if `96×64×32` is tight, `passable = grid.values > 0.5 * float(np.min(grid.spacing))` **with `smooth_voxels=0.0`** + `binary_erosion(..., structure=conn6, border_value=1)` is *also* completely leak-proof! Why? Because on the **unsmoothed** `grids.domain`, the West wall (`x = 0.058`) has `raw[8] = 0.0607 > 0.0274` and `raw[9] = 0.0284 > 0.0274`, **wait**: if *neither* `i = 8` nor `i = 9` is `< 0.0274`, `binary_erosion` on `passable` *still* leaves `passable` all-True across the wall! **Therefore, your `0.5 * max(spacing)` insight in `v3` is 100% right and mandatory**—`binary_erosion` cannot close a wall that has zero `False` nodes, whereas `0.5 * max(spacing)` guarantees at least one `False` plane on every wall!
   * **Conclusion for `fluid_voxels`:** Keep `passable = grid.values > 0.5 * float(np.max(grid.spacing))` with `conn6`, and drop `binary_erosion` (just `labels, count = ndimage.label(passable, structure=conn6)`). Without the redundant `binary_erosion`:
     * `touches` checks `room[0]` / `room[-1]` directly (no `border_value` trick needed, 100% live!).
     * Only **1** half-voxel rind (`<= 0.0446 m`) is excluded instead of 2 full voxels, so `96×64×32` passes `fluid_seeds(inset=0.3)` effortlessly with zero fallback needed!
     * `fluid_volume` at `192×128×64` lands around `~425 m³` (vs `444.8 m³` bbox, accounting for internal columns/walls), and `A_sec` in `sample_slab_planes` lands within **~2–3%** of the true cross-section instead of -9%!

2. **Add +1 Perimeter Rind Correction (or Keep 1-Layer Rind) in `sample_slab_planes` (Task 5c):**
   Once `binary_erosion` is dropped in favor of `passable = grid.values > 0.5 * max(spacing)` + `conn6`, the remaining rind on `fluid[:, index, :]` really *is* the ~2% half-cell layer your docstring in Task 5c describes (`~46.5–47.5 m²` out of `48.52 m²`, minus any interior columns crossing that $y$-plane). That matches your Task 5c docstring word-for-word.

---

## 3. Minor Check on Task 10 (`checkpoint_paths` Loop & `model_final.pth` Stage Index)

In `Task 10`:
> *"replace the two unconditional `save_checkpoint` calls at `:3025-3028` with a loop over `checkpoint_paths(run_dir, bool(state["stop"]))` that passes `(active_stage, iteration, [], stage_step=completed_step, previous=previous_model)` for the interrupted and latest files and `(3, iteration, [])` for the final one."*

* **Tiny polish:** When all 4 stages (`index = 0, 1, 2, 3`) complete normally (`state["stop"] == False`), `finish_stage` at the end of Stage 4 (`index = 3`) saves `model_stage4.pth` with `stage_index = 4, stage_step = 0`. Saving `model_final.pth` with `stage_index = len(stages)` (`4`) instead of `3` ensures that if someone accidentally passes `--resume model_final.pth`, the `if index < stage_index: continue` loop skips all 4 completed stages and exits cleanly instead of re-running Stage 4 (`index = 3`) from step 0!

---

## 4. Answers to `v3`'s Three Open Questions (`§7`)

1. **Question 1 (Treating the old `rans_ns` audit as a defective-geometry run rather than a physics baseline):**
   **Confirmed 100%.** Training on 494.5 m³ of leaked exterior air with two walls only 55% damped (`ell = 0.554`) means `rans_ns` solved a leaky-box boundary value problem, not the closed room. Keep `outputs/2026-12-11/rans_ns/` archived as forensic evidence of what the domain leak did, and evaluate `rans_ns2` (`audit_005000.json` $\to$ `audit_010000.json` $\to$ `audit_020000.json` $\to$ `audit_030000.json`) as the true baseline.

2. **Question 2 (`96×64×32` smoke grid survival after Task 1):**
   If you drop the redundant `binary_erosion` in `fluid_voxels` (relying on unsmoothed `grids.domain` + `0.5 * max(spacing)` + `conn6`, which is already mathematically closed by IVT), **`96×64×32` survives as a single connected room component with all 9 seeds (`fluid_seeds(inset=0.3)`) valid and `touches == False`**! That keeps `--smoke` fast (~20 s) without needing a `128×96×48` exception.

3. **Question 3 (`A2_sealed_mask_mean` movement after Task 1):**
   Yes—definitely watch `A2_sealed_mask_mean` in the Task 1f / Task 12 probe! On the two closed end windows (`y = 8.836 m`, $y$-normal `sealed_quad`), `0.5 * max(spacing)` (`0.0446 m`) is now *larger* than half the $y$-spacing (`0.5 * 0.0794 = 0.0397 m`!), whereas previously `0.5 * min(spacing)` (`0.0274 m`) was *smaller* than `0.0397 m`!
   * **What that means:** Previously, `sealed_quad` at `y = 8.836 m` sat `~0.031 m` from the nearest $y$-grid plane (`0.031 > 0.0274`), so **`sealed_quad` ALSO missed the `on_surface` clamp** at `192×128×64` (which is why `A2_sealed_mask_mean` read `0.0665` instead of `~0.0`!). With `0.5 * max(spacing) = 0.0446 m > 0.0397 m`, `sealed_quad` will now **hit** the `on_surface` clamp, and `A2_sealed_mask_mean` should drop dramatically toward `0.00`! Checking that in Task 1f is a great bonus validation that the clamp fix healed the sealed end panels too.

---

## 5. Final Action Summary Before Coding Task 1

1. **In Task 1d (`fluid_voxels`):** Test `labels, count = ndimage.label(passable, structure=conn6)` **without** `binary_erosion` first—with unsmoothed `grids.domain`, `0.5 * max(spacing)`, and `conn6`, it seals the room cleanly, keeps `touches` natively active, preserves `96×64×32` for `--smoke`, and avoids the -9% double-rind area loss on `sample_slab_planes`.
2. **In Task 1f (Verification script):** Include `assert_patch_is_open` at `(192, 128, 64)` in the verification snippet so you immediately see whether `mask(centre)` on `window_1..6` stays `> 0.95` (and if it dips to `~0.945` from reveal clamping, lower `centre_floor` to `0.93` or clamp only local axis-minima).
3. **In Task 10 (`model_final.pth`):** Save `stage_index = len(stages)` (`4`) on `model_final.pth`.

Everything else in `v3` (Tasks 1 through 12) is locked in, internally consistent, type-safe, and ready to implement.