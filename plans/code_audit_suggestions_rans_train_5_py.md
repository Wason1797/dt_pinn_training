# Post-Execution Code Audit & Suggestions: `training/rans_train_5.py`

Audited against `2026-12-12_095512-rans-domain-leak-and-conservation.md` (`plan v3`).

---

## 1. Executive Summary & Plan Execution Ledger

`rans_train_5.py` implements all 11 tasks of `plan v3` cleanly. The domain-leak fix, PDE/BC differential operators, tensor layouts, and static-typing annotations are mathematically sound and verified:

| Component | Status | Verification Details |
| :--- | :--- | :--- |
| **Fluid Domain & West/East Wall Clamp (Task 1)** | **Verified** | Unsmoothed `grids.domain` + `0.5 * max(spacing)` + 6-connectivity (`conn6` without redundant erosion) seals the building (`46.72 m² < 48.52 m²` section), clamps West/East wall `|d|` to `0.0`, preserves `window_3` aperture openness (`0.951 / 0.873`), keeps `touches` live, and bumps `GRID_CACHE_VERSION = 2`. |
| **Quiescent Gate (`QUIESCENT_DELTA = 0.02`, Task 4)** | **Exact** | $\psi(\boldsymbol{\mu}) = \tanh(\sum \mu_k / 0.02)$ multiplies `ell * raw[:, 0:3]` inside `evaluate()` before `jacobian`/`laplacian`, giving exact $\tilde{\mathbf{u}} \equiv \mathbf{0}$ and $\nabla\tilde{\mathbf{u}} \equiv \mathbf{0}$ at $\boldsymbol{\mu} = \mathbf{0}$, `0.9866` at a single window with $\mu_k = 0.05$, and untouched pressure traction. |
| **Interior Slab Flux Equation (`slab_flux_residual`, Task 5)** | **Exact Algebra** | `q_in` matches $\sum_{k=1}^6 \tilde{A}_k \frac{U_{\max}}{U_{\text{ref}}} \mu_{b,k} c_k g(\tau_b)$ term-for-term; `(S, B, M, 10)` $\mu$-major layout aligns `mu[b]` and `tau_window[b]` across `make_batch` and `boundary_residuals`; `q_ref = 0.07048 > 0` avoids `0/0` at $\boldsymbol{\mu} = \mathbf{0}$; `transient=False` avoids redundant autograd passes. |
| **Conservation Weight Floors (Task 6)** | **Verified** | Seeded in `LossBalancer.__init__` (`continuity: 5.0`, `flux: 3.0`, `slab_flux: 3.0`) and clamped at the end of `update()`, while `floors=None` preserves `sum(w) == K`. |
| **Schedule, Viscosity Floor, Basis Draws & Checkpoints (Tasks 2–3, 7–11)** | **Verified** | `10k/6k/6k/8k` schedule, `6,400` fine interior points (`coarse_factor = 0.1875 -> 1,200`), `nu_floor = 0.0` wired to both interior and door viscosity calls, 50% single-window sparse draws, 6-digit `audit_%06d.json` archiving, per-door `A1` ratios, and `checkpoint_paths` separation (`stage_index = len(stages)` on final) are all in place. |

Before launching the 31.8-hour full run (or immediately after your 2,000-step directional probe), apply the **three targeted fixes** below to eliminate a Monte Carlo variance bias on narrow single-window jets, close a $201\times$ gradient scale gap near the doors, and restrict `A5_wall_slope` to interior room points.

---

## 2. Three Concrete Recommendations Before the Full Run

### Recommendation 1 (High Impact): Do Not Divide `n_per_slab` by `batch_mu` or `coarse_factor`

#### The Issue
There is a mismatch between the comment in `boundary_residuals` (line 1919, which assumes `4 x 8 x 256 = 8,192` slab points) and how `stage_points` (line 2036) and `make_batch` (line 2161) actually allocate points:

```python
# stage_points() (:2036)
n_per_slab=max(4, round(cfg.points_per_slab * factor)),  # 256 * 0.1875 = 48 in Stages 1-2

# make_batch() (:2161)
per_slab = max(4, round(config.n_per_slab / batch_mu))   # 256 / 8 = 32 in Stage 4!
```

Because `config.n_per_slab` (`256`) is divided by `batch_mu` (`8` in Stage 4), each $(\text{plane}, \mu)$ slice receives only **`32` random points** across a **$46.72\text{ m}^2$** cross-section (`~10,000` fluid nodes):

1. **Missed single-window plumes:** When `sample_parameters` draws a single open window (`active = 1`), the jet core at $y = 7.5\text{ m}$ occupies only $\sim 5\text{–}8\%$ of the plane's area. With $M = 32$ points, a slice averages `< 2` hits in the jet and misses the jet completely $\sim 10\text{–}17\%$ of the time.
2. **Spurious jet-flattening variance penalty:** Because `scalar_losses` squares an *in-graph* Monte Carlo sample mean $\hat{Q}_b = \tilde{A}_{\text{sec}} \frac{1}{M}\sum_{m=1}^M (-\tilde{v}_m)$, its mathematical expectation is:
   $$\mathbb{E}\!\left[R_{\text{slab}}^2\right] = \frac{\big(\mathbb{E}[\hat{Q}_b] - Q_{\text{in},b}\big)^2}{q_{\text{ref}}^2} + \frac{\tilde{A}_{\text{sec}}^2\,\text{Var}(\tilde{v}_y \mid y = y_s)}{M\,q_{\text{ref}}^2}$$
   At $M = 32$, even a physically exact multi-jet field has an irreducible variance floor of $\sim 0.02$ (`3.0 * 0.02 = 0.06` weighted loss), whose gradient $\propto \frac{1}{M}\nabla_\theta \text{Var}(\tilde{v}_y)$ actively penalizes spatial jet contrast and tries to flatten $v_y$ into a uniform plug flow!

#### The Fix
`slab_field` runs with `transient=False, need_jacobian=False, need_laplacian=False` (a pure forward pass with zero spatial autograd passes), so `4 x 8 x 256 = 8,192` points cost `< 15 ms` and `< 40 MB` on MPS while cutting the variance penalty by **$8\times$**:

```python
# 1. In stage_points() (:2036) — keep full 256 points/plane in all stages (64 under --smoke):
def scaled(factor: float, with_ic: bool) -> SampleConfig:
    return SampleConfig(
        n_interior=max(4, round(cfg.points_interior * factor)),
        n_per_window=max(4, round(cfg.points_per_window * factor)),
        n_per_door=max(4, round(cfg.points_per_door * factor)),
        n_ic=max(4, round(cfg.points_ic * factor)) if with_ic else 0,
        n_per_slab=max(4, int(cfg.points_per_slab)),
    )

# 2. In make_batch() (:2161) — allocate config.n_per_slab per (plane, mu) slice:
per_slab = max(4, int(config.n_per_slab))
```

*(Update `RunConfig.points_per_slab`'s inline comment to `# per plane, per mu vector` to match.)*

---

### Recommendation 2 (Medium Impact): Close the $201\times$ Gradient Scale Gap Between `slab_flux` and Door `flux`

#### The Issue
ReLoBraLo makes *weights* $w_s$ scale-invariant ($L_s / L_{\text{init},s}$), which means the effective parameter gradient $w_s \nabla_\theta L_s$ **retains the raw numerical scale of $L_s$**:
* `slab_flux_residual` divides by `q_ref = 0.07048`, boosting `L_slab_flux` by $1 / q_{\text{ref}}^2 \approx \mathbf{201\times}$ (`3.0 * L_slab_flux ≈ 0.56` when interior flow stalls).
* `flux_residual` (line 1545) returns unnormalized `inflow - outflow`, so `3.0 * L_flux ≈ 2.4e-3`—**$200\times$ smaller** than `slab_flux` under the same `3.0` weight floor. This leaves the final $1.4\text{ m}$ between the last interior slab ($y = 1.5\text{ m}$) and the doors ($y = 0.095\text{ m}$) comparatively under-enforced.

#### The Fix (Without Touching `flux_residual`'s Gate T-34 Contract)
Keep `flux_residual` untouched so all existing physics gates pass as-is, and do one (or both) of the following:

1. **Add a 5th slab plane right upstream of the doors (`y = 0.45 m`):**
   ```python
   # In SampleConfig (:776):
   slab_positions_y: Tuple[float, ...] = (7.5, 5.5, 3.5, 1.5, 0.45)
   ```
   This carries $\mathcal{O}(1)$ normalized cross-sectional conservation all the way to $35\text{ cm}$ upstream of the door threshold.
2. **Or normalize/boost `floor_flux`:** Alternatively, divide `residuals["flux"]` in `boundary_residuals` by `q_ref` (only in `boundary_residuals`, leaving the standalone `flux_residual()` function untouched for unit tests) so `flux` and `slab_flux` share identical dimensionless units (`1.0 == 100% of max inflow`).

---

### Recommendation 3 (Low-Medium Impact): Filter Exterior Padding Nodes Out of `A5_wall_slope` + Two Hygiene Tweaks

#### 3a. `A5_wall_slope` Samples Outside the Building (`audit_field`, line 2576)
In `audit_field`:
```python
band_index = np.argwhere((np.abs(grid.values) > 0.05) & (np.abs(grid.values) < 0.12))
```
Because `grid` (`grids.mask`) covers the `5%` padded bounding box with **unsigned** `|d|`, roughly **half** of all grid nodes with $0.05 < |d| < 0.12\text{ m}$ sit **outside the building** (above the ceiling slab at $z \approx 3.21\text{ m}$, below the floor at $z \approx -0.08\text{ m}$, and outside the exterior walls) where the PINN is never trained!
* **Fix:** Intersect the distance band with `fluid` (since `0.5 * max(spacing) = 0.0446 m < 0.05 m` at `192x128x64`, `fluid` contains every interior node in `(0.05, 0.12)`!) with a bounding-box fallback for coarse `--smoke` grids:
  ```python
  near_wall = (np.abs(grid.values) > 0.05) & (np.abs(grid.values) < 0.12)
  band_index = np.argwhere(near_wall & fluid)
  if len(band_index) < 25:
      # Fallback for coarse smoke grids where 0.5*max(spacing) >= 0.089 m: clip to room bbox
      raw_idx = np.argwhere(near_wall)
      pts = np.array(grid.origin) + raw_idx * np.array(grid.spacing)
      b = geometry.bounds
      inside_box = (
          (pts[:, 0] > b[0]) & (pts[:, 0] < b[1])
          & (pts[:, 1] > b[2]) & (pts[:, 1] < b[3])
          & (pts[:, 2] > b[4]) & (pts[:, 2] < b[5])
      )
      band_index = raw_idx[inside_box]
  ```

#### 3b. `active_stage` / `completed_step` Initialization Order on `--resume` (`main`, lines 2913–2950)
Lines 2913–2914 set `active_stage = stage_index` (`0`) and `completed_step = 0` *before* `if cfg.resume:` loads `stage_index` and `stage_step` from the checkpoint, and `completed_step` is not updated to `start_step` at the top of the stage loop. If `SIGINT` or a non-finite loss occurs on the very first resumed step before `iteration += 1`, `model_interrupted.pth` would write `stage_step = 0` instead of `start_step`.
* **Fix:** After the `if cfg.resume:` block (around line 2951), add:
  ```python
  active_stage = stage_index
  completed_step = stage_step
  ```
  And right after `start_step = ...` (line 2991), add `completed_step = start_step`.

#### 3c. `--smoke` `max_iters` Contract Check (`parse_args`, line 191)
`parse_args` changed `--smoke`'s default `max_iters` from `20` to `10` (`max_iters=cfg.max_iters or 10`). Double-check that `test_smoke_shrinks_everything_but_keeps_the_contract` in `tests/test_rans_model.py` was updated to assert `10` (note also that with 4 stages × 10 steps = `40` total steps and `inference_every=20`, `--smoke` still writes two `.vtu` snapshots at iterations `20` and `40` and runs the final audit cleanly).

---

## 3. Pre-Launch Checklist

- [ ] Fix `per_slab = max(4, int(config.n_per_slab))` in `make_batch` and `n_per_slab=max(4, int(cfg.points_per_slab))` in `stage_points` (**Rec 1**).
- [ ] Add `0.45` to `slab_positions_y` (or normalize `residuals["flux"]` by `q_ref` in `boundary_residuals`) so door-approach mass flux has the same $\mathcal{O}(1)$ gradient scale as interior slabs (**Rec 2**).
- [ ] Restrict `A5_wall_slope` `band_index` to `near_wall & fluid` (with bbox fallback for coarse grids) and sync `active_stage`/`completed_step` after `if cfg.resume:` (**Rec 3**).
- [ ] Run `uv run ruff check . && uv run ruff format --check . && uv run ty check && uv run pytest -q`.
- [ ] Run the 2,000-step directional probe (`--tag probe_conservation --max-iters 500`) and verify `A3 == 0.0`, `A1 > 0.2` (both doors positive), and `A4 < 8` before starting `--tag rans_ns2`.