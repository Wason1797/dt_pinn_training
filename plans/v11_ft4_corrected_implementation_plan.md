# v11 ft4 Corrected Implementation Plan: Structural Shut-Window Mask, Open-Pane Count Parity & Gentle Stage-2 Polish

Target files:
* `training/train_rans_temperature.py` (HEAD `382bda8`)
* `tests/test_equation_fixes.py`
* `tests/test_rans_temperature_training.py`
* `docs/build_model_docs.py` (+ rebuilt `docs/rans-thermal.html`)

Base checkpoint:
* Training machine (M5): `outputs/2026-12-24/rans_v11_ft3_calib/model_final.pth`
* Local checkout sync: `outputs/2026-12-23/rans_v11_ft3_calib/model_final.pth`
* Baseline metrics: audit `A4 = 0.5298`, `single_window2_mu0.3` `A4 = 1.506` / delivery `0.878` / `shut_abs_ratio = 8.04%`, `half_open` `A4 = 0.945` / `shut_abs_ratio = 2.50%`.

---

## 1. What Changed from the Initial `ft4` Draft Plan (4 Key Fixes)

1. **Convex distance blend instead of additive `each + 10.0 * tanh(mu / 0.004)`:**
   Active inlets are cut open in `grids.mask` (`d_grid ≈ 0.5–0.9 m` at the pane, `1.65 m` mid-room). An additive `10.0 * tanh(mu / 0.004)` offset drops below `1.65 m` whenever a Sobol draw lands in $0 < \mu_k < 6.6\times 10^{-4}$, creating a moving `min(...)` derivative kink across the room interior and choking slightly open Sobol panes. Blending $d_{\text{eff}, k} = (1 - g_k)\,d_{\text{rect}, k} + g_k\,d_{\text{grid}}$ with $g_k = \tanh(\mu_k / 10^{-3})$ gives **exact `0.0`** at $\mu_k = 0$, **exact float32 identity (`d_grid`)** for all $\mu_k \ge 0.01$ (`tanh(10) == 1.0` in float32), and zero interior kink surfaces.
2. **Compensate `1/6` open-pane mean dilution in `window_velocity_scale()`:**
   Once shut windows have `uvw = 0` structurally, `window_residual` is identically `0.0` on all 5 shut windows of a single-window row. Because `scalar_losses["windows"]` takes `.mean()` across all 6 windows, 5 structural zeros dilute the 1 open window's squared residual by `1/6` (`4.17×` effective weight vs. `25.0×` on `continuity`—the hidden `6:1` deficit that held `ft3_calib` single-window delivery at `0.878`). Multiplying the open-pane divisor by $\sqrt{f_{\text{open}, b}}$ (`1.0` when 6 windows are open, $\sqrt{3/6}$ half-open, $\sqrt{1/6}$ single-window) keeps all-open rows untouched and restores true `1:1` row-level parity between `L_windows` and `L_continuity`.
3. **Explicit `(6,) / (1, 6) / (N, 6)` shape normalization for `mu` in `FluidMask.wall_distance()`:**
   Normalizes `mu` via `.reshape(-1, n_inlets)` and checks column count `== n_inlets` so unit tests, batch evaluators, and `(N, 6)` training calls all broadcast identically.
4. **Calibrated Step-1 boundary-layer transition expectation in Phase 4:**
   Turning on the structural mask at $\mu_k = 0$ introduces a `0.12 m` no-slip rind ($\nabla \ell \cdot \mathbf{u}_{\text{raw}}$) in front of previously leaking shut panes on step 1 of `ft4_calib`. Expect a brief step-10 `L_continuity` spike that relaxes over the first few hundred Stage-1 steps—not an LR shock.

---

## 2. Physics & Math Formulation

### 2.1 Structural Shut-Window Distance Cap in `FluidMask`

For each active inlet $k \in \{1,\dots,6\}$ with degenerate aperture rectangle $[\mathbf{a}_{\text{low}, k}, \mathbf{a}_{\text{high}, k}]$ collapsed onto `patch.plane` along `patch.axis`, let $d_{\text{rect}, k}(\mathbf{x})$ be the NaN-safe Euclidean distance from $\mathbf{x}$ to aperture $k$, and let:

$$g_k(\mu_k) = \tanh\!\left(\frac{\mu_k}{\delta_{\text{inlet}}}\right), \qquad \delta_{\text{inlet}} = \texttt{INLET\_MASK\_DELTA} = 10^{-3}$$

$$d_{\text{eff}, k}(\mathbf{x}, \mu_k) = \big(1 - g_k(\mu_k)\big)\, d_{\text{rect}, k}(\mathbf{x}) + g_k(\mu_k)\, d_{\text{base}}(\mathbf{x})$$

$$d_{\text{wall}}(\mathbf{x}, \boldsymbol{\mu}) = \min\!\Big(d_{\text{base}}(\mathbf{x}),\, \min_{k=1..6} d_{\text{eff}, k}(\mathbf{x}, \mu_k)\Big)$$

where $d_{\text{base}}(\mathbf{x}) = \min\big(d_{\text{grid}}(\mathbf{x}),\, d_{\text{sealed}}(\mathbf{x})\big)$ is the existing wall + permanently sealed end-pane distance.

* **Shut window ($\mu_k = 0$):** $g_k(0) = 0 \implies d_{\text{eff}, k}(\mathbf{x}, 0) = d_{\text{rect}, k}(\mathbf{x})$. On aperture $k$, $d_{\text{wall}} = 0 \implies \ell = 0 \implies \mathbf{u} = \mathbf{0}$ and $\nu_t = 0$ **identically**.
* **Open window ($\mu_k \ge 0.01$, including `LOW_SPEED_MU_RANGE[0] = 0.01` and `LOW_SPEED_BUOYANT_MU_RANGE[0] = 0.03`):** $g_k(\mu_k) \ge \tanh(10) = 1.0$ in float32 (`0.9999999958` in float64) $\implies d_{\text{eff}, k} = d_{\text{base}}(\mathbf{x})$. All-open cases and open apertures are preserved without attenuation.
* **Thermal BC compatibility (`windows_t`):** Temperature `theta` is **not** multiplied by `FluidMask` (`ell`), so `windows_t` continues to enforce $\theta = \theta_{\text{room}}$ on shut window panes smoothly.
* **Autograd safety:** Computing $d_{\text{rect}, k}(\mathbf{x})$ with `torch.where(squared > 0.0, squared.clamp_min(1e-24).sqrt(), torch.zeros_like(squared))` guarantees finite 1st- and 2nd-order spatial derivatives (`jacobian`, `laplacian`) everywhere, including points sampled directly on a shut pane (`squared == 0.0`).

### 2.2 Open-Pane Count Parity in `window_velocity_scale()`

For parameter row $b$ with active fraction $f_{\text{open}, b} = \frac{1}{6}\sum_{k=1}^6 \mathbb{I}(\mu_{b,k} > 0)$:
* On shut panes ($\mu_{b,k} = 0$), both `field.uvw` and `target` are structurally `0.0` (`SHUT_PANE_BOOST = 1.0`).
* On open panes ($\mu_{b,k} > 0$), divide `interior_continuity_scale(features)` by $\sqrt{1 / f_{\text{open}, b}}$ (i.e. multiply the divisor by $\sqrt{f_{\text{open}, b}}$):
  $$\text{scale}_{\text{open}, b} = \text{interior\_continuity\_scale}(\text{features}_b) \cdot \sqrt{f_{\text{open}, b}}$$
  Then across the 6 windows of row $b$, $\frac{1}{6}\sum_{k=1}^6 \left(\frac{r_{b,k}}{\text{scale}_{\text{open}, b}}\right)^2 = \frac{N_{\text{open}, b}}{6} \cdot \frac{\overline{r_{\text{open}}^2}}{f_{\text{open}, b}\,\text{scale}_{\text{cont}, b}^2} = \frac{\overline{r_{\text{open}}^2}}{\text{scale}_{\text{cont}, b}^2}$, giving exact `1:1` parity with `continuity` for any number of open windows $N_{\text{open}, b} \in \{1,\dots,6\}$ while keeping $N_{\text{open}, b} = 6$ (`f_open = 1.0`) unchanged.

---

## 3. Implementation Tasks (Test-First)

### Phase 1 — Structural Shut-Window Mask in `FluidMask`, `evaluate()`, and Checkpoints

#### Task 1.1 — Add failing unit tests
1. In `tests/test_equation_fixes.py`, add `test_fluid_mask_structurally_seals_shut_active_inlets_without_attenuating_open_ones`:
   * Build `FluidMask(grids.mask, delta_wall=0.12, closed_windows=geometry.closed_windows, active_inlets=geometry.inlets)`.
   * Verify `mask.inlet_low.shape == (6, 3)` and `mask.inlet_high.shape == (6, 3)`.
   * Sample points on `window_2` (`inlets[1]`):
     * With `mu = [0.5, 0.0, 0.5, 0.5, 0.5, 0.5]` (both 1D `(6,)` and 2D `(N, 6)`), assert `mask.wall_distance(pts, mu=mu)` and `mask(pts, mu=mu)` are **identically `0.0`**, while points on `window_1` (`inlets[0]`, `mu_1 = 0.5`) match `mask.wall_distance(pts_w1, mu=None)` within `1e-7`.
     * With `mu = [0.0, 0.01, 0.0, 0.0, 0.0, 0.0]` (`window_2` at minimum sparse speed `0.01`), assert `torch.allclose(mask.wall_distance(pts, mu=mu), mask.wall_distance(pts, mu=None), atol=1e-7)`.
   * Run `evaluate(model, mask, features_on_shut_window2, scales, need_jacobian=True, need_laplacian=True)` and assert `torch.all(field.uvw == 0.0)`, `torch.isfinite(field.jacobian).all()`, and `torch.isfinite(field.laplacian).all()`.
2. In `tests/test_rans_temperature_training.py`, add `test_checkpoint_roundtrip_preserves_active_inlet_mask_buffers`:
   * Save a checkpoint from a `FluidMask` with `active_inlets=geometry.inlets`, reload via `load_checkpoint()`, and verify `loaded_mask.inlet_low` / `inlet_high` match and seal a shut inlet identically (`0.0`), while loading an older checkpoint dict without `"inlet_low"` keeps `inlet_low.shape == (0, 3)` without error.

Run (expect RED):
```bash
.venv/bin/python -m pytest tests/test_equation_fixes.py tests/test_rans_temperature_training.py -q -k "structurally_seals_shut or active_inlet_mask_buffers"
```

#### Task 1.2 — Implement in `training/train_rans_temperature.py`
1. Add module constant above `FluidMask`:
   ```python
   INLET_MASK_DELTA = 1e-3
   """Width of the per-inlet open/shut wall-distance gate: 0 at mu_k = 0, 1.0 (tanh(10)) at mu_k >= 0.01."""
   ```
2. Helper or shared degenerate-box registration in `FluidMask.__init__`:
   * Update signature:
     ```python
     def __init__(
         self,
         grid: DistanceGrid,
         delta_wall: float,
         closed_windows: Sequence[Patch] = (),
         active_inlets: Sequence[Patch] = (),
     ) -> None:
     ```
   * Register `"inlet_low"` and `"inlet_high"` buffers (`(6, 3)` when `active_inlets` is given, else `(0, 3)`), collapsing `lows[row, patch.axis] = patch.plane` and `highs[row, patch.axis] = patch.plane` identically to `sealed_low` / `sealed_high`.
3. Update `FluidMask.wall_distance` and `FluidMask.forward`:
   ```python
   def wall_distance(
       self, coords: torch.Tensor, mu: torch.Tensor | None = None
   ) -> torch.Tensor:
       ...
       # after sealed_low cap:
       inlet_low = _buffer(self, "inlet_low")
       n_inlets = int(inlet_low.shape[0])
       if n_inlets > 0 and mu is not None:
           mu_rows = mu.to(device=distance.device, dtype=distance.dtype).reshape(
               -1, n_inlets
           )
           if mu_rows.shape[0] not in (1, coords.shape[0]):
               raise ValueError(
                   f"mu has {mu_rows.shape[0]} rows for {coords.shape[0]} coords"
               )
           low = inlet_low.to(distance.dtype).unsqueeze(0)  # (1, K, 3)
           high = _buffer(self, "inlet_high").to(distance.dtype).unsqueeze(0)
           diff = coords.unsqueeze(1) - torch.minimum(
               torch.maximum(coords.unsqueeze(1), low), high
           )
           squared = (diff * diff).sum(dim=-1)  # (N, K)
           each = torch.where(
               squared > 0.0,
               squared.clamp_min(1e-24).sqrt(),
               torch.zeros_like(squared),
           )
           gate = torch.tanh(mu_rows / INLET_MASK_DELTA)  # (1 or N, K)
           effective = (1.0 - gate) * each + gate * distance
           distance = torch.minimum(
               distance, effective.min(dim=1, keepdim=True).values
           )
       return distance

   def forward(
       self, coords: torch.Tensor, mu: torch.Tensor | None = None
   ) -> torch.Tensor:
       return torch.tanh(self.wall_distance(coords, mu=mu) / self.delta_wall)
   ```
4. In `evaluate()`, pass `mu=linked[:, 3:9]`:
   ```python
   distance = mask_module.wall_distance(coords_m, mu=linked[:, 3:9])  # metres, differentiable
   ```
5. In `main()`, pass `active_inlets=geometry.inlets` when constructing `mask_module` (`assert_patch_is_open` keeps `FluidMask(grids.mask, cfg.delta_wall)` untouched).
6. In `save_checkpoint()`, store `"inlet_low"` and `"inlet_high"` in `payload["mask"]`:
   ```python
   "inlet_low": _buffer(mask_module, "inlet_low").detach().cpu(),
   "inlet_high": _buffer(mask_module, "inlet_high").detach().cpu(),
   ```
7. In `load_checkpoint()`, restore `inlet_low` and `inlet_high` when present:
   ```python
   inlet_low = mask_data.get("inlet_low")
   if inlet_low is not None and inlet_low.numel():
       mask_module.inlet_low = inlet_low.to(device=device, dtype=run_dtype)
       mask_module.inlet_high = mask_data["inlet_high"].to(
           device=device, dtype=run_dtype
       )
   ```

---

### Phase 2 — Open-Pane Count Parity, `SHUT_PANE_BOOST = 1.0`, and `FINE_ONLY_LR_STAGE3 = 5e-5`

#### Task 2.1 — Update unit tests (RED)
1. In `tests/test_equation_fixes.py::test_window_velocity_scale_splits_open_and_shut_rows`:
   * Update expectations for `SHUT_PANE_BOOST = 1.0` on shut rows and $\sqrt{f_{\text{open}}}$ open-pane count parity on open rows:
     * Single open window (`1/6` open, `mu_1 = 0.3`, `mu_mean = 0.05 -> floor 0.10`): `open_scale = (0.10 / 0.5) * sqrt(1 / 6)`.
     * Two open windows (`2/6` open, `mu = [0.3, 0.1, 0, 0, 0, 0]`, `mu_mean = 0.4/6 -> floor 0.10`): `open_scale = (0.10 / 0.5) * sqrt(2 / 6)`.
     * All six open (`6/6` open, `f_open = 1.0`): unchanged (`sqrt(1.0) = 1.0`).
     * All six shut (`mu = 0`): guarded to `1.0`.
2. In `tests/test_rans_temperature_training.py::test_the_bare_fine_only_run_gets_the_validated_warm_start_defaults`:
   * Update `lr_stage3` expectation from `1e-4` to `5e-5`.

#### Task 2.2 — Implement in `training/train_rans_temperature.py`
1. Set `FINE_ONLY_LR_STAGE3 = 5e-5` (halves the Stage-2 polish start rate so Stage 1's `3e-5` end rate only steps up `1.67×` to `5e-5 -> 2.5e-5` instead of `3.33×` to `1e-4`, and update the `--fine-only` argparse help string to say `2e-4 then 5e-5`).
2. Set `SHUT_PANE_BOOST = 1.0`.
3. In `window_velocity_scale(features: torch.Tensor, drive: torch.Tensor) -> torch.Tensor`, multiply the open-pane divisor by $\sqrt{f_{\text{open}}}$:
   ```python
   mu_block = features[:, 3:9]
   mu_max = mu_block.amax(dim=1, keepdim=True)
   mu_mean = mu_block.mean(dim=1, keepdim=True)
   open_frac = (mu_block > 0.0).to(features.dtype).mean(dim=1, keepdim=True).clamp(min=1.0 / 6.0)
   open_scale = interior_continuity_scale(features) * open_frac.sqrt()
   shut = (
       torch.clamp(mu_mean, min=LOW_SPEED_SHUT_FLOOR)
       / MOMENTUM_FORCE_SCALE_REF_MU
       / SHUT_PANE_BOOST
   )
   scale = torch.where(drive.reshape(-1, 1) > 0.0, open_scale, shut)
   return torch.where(mu_max > 0.0, scale, torch.ones_like(scale)).detach()
   ```
4. Update the stale comment above `residuals["windows"]` in `boundary_residuals()` to describe `mu_mean` + open-pane count parity and structural shut-pane sealing.

---

### Phase 3 — Model Docs, Lint/Test Gate & Smoke Contract Check

1. Update `docs/build_model_docs.py` to document:
   * Structural shut-window sealing in `FluidMask` (`INLET_MASK_DELTA = 1e-3`, exact zero velocity/eddy-viscosity on any shut inlet $\mu_k = 0$),
   * Open-pane count parity ($\sqrt{f_{\text{open}}}$) in `window_velocity_scale`,
   * Updated `--fine-only` Stage-2 rate (`5e-5 -> 2.5e-5`).
2. Rebuild HTML docs and run the full verification suite:
   ```bash
   .venv/bin/python docs/build_model_docs.py
   .venv/bin/python -m ruff format training/train_rans_temperature.py tests/test_equation_fixes.py tests/test_rans_temperature_training.py docs/build_model_docs.py
   .venv/bin/python -m ruff check training/train_rans_temperature.py tests/test_equation_fixes.py tests/test_rans_temperature_training.py docs/build_model_docs.py --select E4,E7,E9,F
   .venv/bin/python -m pytest -q
   ```
3. Run the 20-step `--smoke --fine-only` CPU check + `scripts/eval_rans_thermal.py` on the smoke checkpoint to confirm `shut_abs_ratio == 0.0` structurally on `five_open_w1_shut`, `half_open_mu0.6_024`, and `single_window2_mu0.3` before launching MPS training.

---

## 4. Execution Sequence & Go / No-Go Gates

### Step 1 — 4,000-Step Screen (`rans_v11_ft4_calib`, `~1.65 h` on M5)

Warm-start from `rans_v11_ft3_calib/model_final.pth` (`outputs/2026-12-24/...` on the M5 training machine, `outputs/2026-12-23/...` on the synced checkout):

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft4_calib --device mps --no-terminal-images \
  --warm-start outputs/2026-12-24/rans_v11_ft3_calib/model_final.pth \
  --fine-only --max-iters 2000 --audit-every 2000
```

*(Note on early logs: Step-10 `L_continuity` will start higher than `ft3_calib`'s final log line because `FluidMask` just introduced a `0.12 m` no-slip boundary layer in front of shut windows where `ft3_calib` previously had `8%` leak velocity; watch it relax rapidly across the first 300–500 steps of Stage 1.)*

Evaluate both `model_stage1.pth` (`2,000` steps) and `model_final.pth` (`4,000` steps):

```bash
PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py \
  outputs/<date>/rans_v11_ft4_calib/model_final.pth --device cpu
```

| Metric | `ft3_calib` (`4k`) | Go Gate (`ft4_calib`) | Stop / Re-examine |
| --- | ---: | --- | --- |
| `single_window2_mu0.3` `shut_abs_ratio` | `8.04%` | **`0.000%` (exact, structural)** | Any non-zero reading |
| `half_open_mu0.6_024` `shut_abs_ratio` | `2.50%` | **`0.000%` (exact, structural)** | Any non-zero reading |
| `five_open_w1_shut` `shut_abs_ratio` | `0.21%` | **`0.000%` (exact, structural)** | Any non-zero reading |
| `single_window2_mu0.3` open-pane delivery | `0.878` | **`≥ 0.93`** | `< 0.90` |
| `half_open_mu0.6_024` min open-pane delivery | `0.910` | **`≥ 0.94`** | `< 0.91` |
| `inlet delivery range` (across all sweep cases) | `0.878 – 1.018` | **`0.92 – 1.05`** | `< 0.89` or `> 1.10` |
| Audit `A4` ($\mu = 0.7$, `audit_004000.json`) | `0.5298` | **`≤ 0.525`** and lower at `4k` than `2k` | `≥ 0.540` |
| `single_window2_mu0.3` / `half_open` `A4` | `1.506` / `0.945` | **`≤ 1.48`** / **`≤ 0.93`** | `> 1.65` / `> 1.02` |
| Sweep checks failing (of 22) | `3` | **`2`** (`A4 <= 0.40`, `A13` only) | `> 2` |
| `windows` / `continuity` weighted CSV share | `24.2%` / `42.4%` | Both **`< 50%`** | Either `> 55%` with `A4` flat |
| `A1 / A9`, `A2 / A3 / A11 / A12`, `A14` | Pass | `0.95–1.05`, exact `0.0`, `≥ 0.14` | Any regression |

### Step 2 — Full 16,000-Step Run (`rans_v11_ft4`, `~6.5 h` on M5, Only If Green)

Warm-start from `rans_v11_ft4_calib/model_final.pth` (whose near-window boundary layer has already adapted to the structural shut-window mask):

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft4 --device mps --no-terminal-images \
  --warm-start outputs/<date>/rans_v11_ft4_calib/model_final.pth --fine-only
```

* **Expected outcomes at `16,000` steps:** `shut_abs_ratio = 0.000%` structurally in every case and at every stage boundary (`8k` and `16k`), open-pane deliveries cleanly inside `0.93–1.03`, `20/22` sweep checks passing, and audit `A4` advancing into the `0.44–0.48` band without any Stage-2 boundary regression.