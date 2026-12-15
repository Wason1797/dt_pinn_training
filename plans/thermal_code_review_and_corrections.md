# Code Review & Corrections: `training/train_rans_temperature.py`

Reviewed file: `training/train_rans_temperature.py` (\~2,720 lines, `fourier_mlp_v4_thermal`)

Baseline compared against: `training/rans_train.py` (`fourier_mlp_v3`) and `2026-12-15_104421-train-rans-temperature_2.md`

## Executive Summary

**Overall Verdict: Mathematically Sound & Nearly Production-Ready — 1 Memory Bug in RAR, 1 Duplicate Function, and 3 Minor Polish Items Found.**

The core multiphysics implementation is remarkably clean. Every PDE residual, autograd graph dependency, warm-start tensor slice, non-dimensional scale, and console `%` formatting placeholder was verified line by line:

* **Autograd & PDEs:** `energy_residual` skew-symmetric advection $\tilde{\mathbf{u}}\cdot\nabla\theta + \frac{1}{2}(\theta - \theta_{\text{room}})(\nabla\cdot\tilde{\mathbf{u}})$, variable thermal diffusivity $-\nabla\cdot(\tilde{\alpha}_{\text{eff}}\nabla\theta)$, and vertical Boussinesq forcing $-Ri_0(\theta - \theta_{\text{room}})\hat{\mathbf{e}}_z$ are exact.

* **Boundary & IC Wiring:** `window_thermal_residual` properly blends to $\theta_{\text{room}}$ at both shut inlets (`drive * ramp -> 0`) and window sashes (`frame -> 0`). `door_residual` appends column 5 (`0.05 * dtheta_dn`). `walls_t` uses the 26-connected dilated-fluid band excluding open apertures. Stage 1 `ic_t` targets `theta_room` while Stages 2–3 target the frozen `previous_model`.

* **Warm-Start & Logging:** `load_v3_into_v4_thermal` copies the 135 existing `first.weight` columns, zeroes columns `135:137`, and preserves fresh temperature-head weights. The 23 positional `%` format arguments in `main()`'s `log.info` match the 23 format specifiers exactly. And the new 6-panel `plot_training_setup` thermal evaluation figure is a great addition!

However, there are **two concrete code bugs** (one high-impact memory leak during Stage 3/4 RAR refreshes, and one duplicate function definition) plus **memory management & minor hygiene refinements** you should patch before launching a 20,000-step run.

## 1. Concrete Bugs (Must Fix Before Production Run)

### Bug 1 (High Impact — Memory Spike Risk at Step 10,000): `score_points` Builds Second-Order Autograd Graphs Without Freeing Accelerator Cache

* **Location:** `main()` $\to$ `score_points()` (lines 2450–2493).

* **What Happens:** Inside `score_points()`, `interior_residuals(model, mask_module, block, scales, stage)` is called with gradients enabled (because `evaluate` requires `torch.is_grad_enabled()` to compute spatial and temporal derivatives via `torch.autograd.grad(..., create_graph=True, retain_graph=True)`).

  * Compared to `fourier_mlp_v3` (17 backward passes), `v4_thermal` now performs **23 `create_graph=True, retain_graph=True` backward passes** per chunk (adding `grad_theta` \[1\], `lap_theta` \[3\], `dtheta_dtau` \[1\], and `alpha_grad` \[1\]).

  * Furthermore, in Stage 3 (`index == 2`), `stage.transient` is `True`, so `evaluate()` needlessly computes 4 transient `d/dtau` passes (`du_dtau` \[3\] + `dtheta_dtau` \[1\]) even though `score_points` evaluates at fixed `tau = 1.0`!

  * Even on a 32–42 GB machine, running 20 chunks (`2 cases x 10 chunks of 1,600`) with `create_graph=True` inside RAR without calling `empty_cache()` can temporarily stack uncollected C++ autograd subgraphs on top of resting memory right before `make_batch` allocates the 10,250-point training graph!

* **Recommended Fix:**

  1. Pass a non-transient stage copy (`replace(stage, transient=False)`) into `interior_residuals` inside `score_points`—at `tau = 1`, scoring spatial PDE stiffness (`continuity`, steady `momentum`, steady `energy`) saves 4 higher-order backward passes per chunk (80 backward passes saved per RAR refresh) and matches the `tau = 1` steady-residual scoring intent.

  2. Explicitly clear the accelerator cache (`torch.mps.empty_cache()` / `torch.cuda.empty_cache()`) right after the RAR chunk loop finishes:

```python
        def score_points(points: np.ndarray) -> np.ndarray:
            """Mean (|R_cont| + sum_i |R_mom,i| + |R_energy|) over two non-isothermal cases at tau = 1."""
            chunk = max(
                200, min(1_600, stage.points.n_interior // max(1, cfg.interior_chunks))
            )
            scoring_stage = replace(stage, transient=False)
            scores = np.zeros(len(points), dtype=np.float64)
            rar_cases = (
                np.array([[0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.05, 0.50]], dtype=np.float64),
                np.array([[0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.95, 0.50]], dtype=np.float64),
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
                    residuals = interior_residuals(
                        model, mask_module, block, scales, scoring_stage
                    )
                    scores[start : start + len(sub)] += 0.5 * (
                        residuals["continuity"].detach().abs().reshape(-1).cpu().numpy()
                        + residuals["momentum"].detach().abs().sum(dim=1).cpu().numpy()
                        + residuals["energy"].detach().abs().reshape(-1).cpu().numpy()
                    )
                    del residuals, block
            if device == "mps":
                torch.mps.empty_cache()
            elif device == "cuda":
                torch.cuda.empty_cache()
            return scores
```

### Bug 2 (Code Hygiene / Linter Failure): `_tile_rows` Is Defined Twice

* **Location:** Line 1363 and Line 1898.

* **What Happens:** `_tile_rows(rows: np.ndarray, count: int) -> np.ndarray` was added right below `to_features()` (lines 1363–1367), and *also* replaced `_tile_mu()` further down before `make_batch()` (lines 1898–1902). Both definitions are identical so Python silently overwrites the first with the second at import time, but `ruff` / `flake8` (`F811: Redefinition of unused '_tile_rows'`) and `mypy` will flag it as an error.

* **Recommended Fix:** Delete the second `_tile_rows` definition at lines 1898–1902 and keep the single definition at line 1363.

## 2. Memory Footprint Analysis (32 GB vs. 42+ GB) & Pre-Flight Safeguards

### 2.1 Projected Peak Memory (Airflow v3 vs. Thermal v4)

In `fourier_mlp_v3`, the interior batch required **17 autograd backward passes** (3 Jacobian + 9 Laplacian + 3 `du/dtau` + 1 `dp/dx` + 1 `dnu_eff/dx`) and peaked at `~20.4 GB` for `10,250` points (`interior_chunks = 1`). Adding temperature introduces **6 extra backward passes** on the interior batch (1 `grad_theta` + 3 `lap_theta` + 1 `dtheta/dtau` + 1 `dalpha_eff/dx`), expanding the second-order autograd graph by **~35%** (plus a ~4.4% weight increase):

| Training Phase | Points (`interior_chunks=1`) | Old Airflow Peak (Measured) | Projected Thermal Peak (~1.32x) | Verdict on **32 GB** Unified RAM | Verdict on **42+ GB** RAM / 40 GB VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stages 1 & 2** (Coarse) | 6,150 | ~12.9 GB | **~17.0 GB** | Safe & fast | Safe & fast |
| **Stage 3** (Fine, Transient) | 10,250 | ~20.4 GB | **~27.0 GB** | **Swap risk** (hits macOS 26.8 GB Metal wired limit $\to$ SSD thrashing) | Safe |
| **Stage 4** (Fine, Steady) | 10,250 (no `d/dtau`) | ~17.5 GB | **~23.0 GB** | Tight, likely fine if background apps are closed | Safe |
| **RAR `score_points`** | 1,600 / chunk | ~4.5 GB | **~6.0 GB** | Safe *with* `empty_cache()` (Bug 1 fix) | Safe |

### 2.2 Swap Thrashing vs. Hard OOM

* **On Apple Silicon (`mps`, 32 GB Unified Memory):** Crossing macOS's `~26.8 GB` Metal wired limit rarely throws an immediate `RuntimeError: MPS backend out of memory`. Instead, macOS spills GPU tensors into SSD swap—causing step time to jump from `~4.8 s/step` to `10+ s/step` (turning a 20-hour run into 50+ hours), just as documented in your `RunConfig` comments when `12,800` points hit 25 GB. On **42+ GB** Unified Memory, 27 GB sits well below the wired limit with zero swap.

* **On Dedicated NVIDIA GPUs (`cuda`, e.g., 40 GB A100/RTX):** CUDA has no SSD swap fallback (crossing VRAM throws a hard OOM crash), so `~27 GB` fits comfortably inside 40–42 GB VRAM, whereas a 24–32 GB discrete GPU may need `interior_chunks = 2`.

### 2.3 Two-Minute Insurance Policy: Expose `--interior-chunks` & Run a 3-Step Pre-Flight Check

1. **Expose `--interior-chunks` in `parse_args()`:** Right now `interior_chunks = 1` is hardcoded in `RunConfig` with no CLI flag. Adding `--interior-chunks` lets you switch to `2` on the command line (or on `--resume`) without editing code:

   ```python
   # In parse_args():
   parser.add_argument(
       "--interior-chunks",
       type=int,
       default=1,
       help="split interior autograd graph into N chunks (2 halves peak RAM with identical gradients)",
   )
   # And in RunConfig(...) instantiation inside parse_args():
   interior_chunks=max(1, int(args.interior_chunks)),
   ```

   If `interior_chunks = 2` is ever needed on a 32 GB machine, `accumulate_step()` already weights each chunk by `len(piece) / total_points`, cutting Stage 3 peak memory from `~27 GB` down to **`~14.5 GB`** with **exact mathematical equivalence**.

2. **60-Second Pre-Flight Memory & Timing Test (Before Full 20k Run):**
   Run 3 iterations per stage on the full `192x128x64` production grid (`10,250` Stage 3 points):

   ```bash
   .venv/bin/python training/train_rans_temperature.py --max-iters 3 --log-every 1 --tag mem_check --no-terminal-images
   ```

   *(Note: if `--log-every` is not exposed on CLI, check `outputs/<date>/mem_check/loss_history.csv` `seconds` column across stages 1–4.)*

   * **Pass Criterion (`interior_chunks=1`):** Stage 3 `s/step` is roughly **`1.6x–1.8x`** of Stage 1 `s/step` (e.g., `~3.0 s` in Stage 1 $\to$ `~5.0 s` in Stage 3). You are completely clear of swap/OOM—launch the full run with `interior_chunks=1`.

   * **Swap Warning:** If Stage 3 `s/step` jumps to **`> 8.5 s/step`** (more than `2.5x` Stage 1), Metal is swapping to SSD—pass `--interior-chunks 2` for the production run.

## 3. Subtle Edge Cases & Hygiene Refinements

### Refinement 1: Guard Against Empty `probe` in `audit_field` (`A13`) on Ultra-Coarse Synthetic Test Grids

* **Location:** `audit_field()` $\to$ `A13` (lines 2226–2240).

* **What Happens:** You added a filter in case any of the 64 ring points around `window_2` fall outside fluid:

  ```python
  if not np.all(_in_fluid(grid, fluid, probe)):
      probe = probe[_in_fluid(grid, fluid, probe)]
  ```

  On `RoomVolume.stl` at `96x64x32` and `192x128x64`, `len(probe)` is `64`. However, if a unit test ever passes a tiny synthetic `fluid` array where all 64 points at `1.5 m` depth happen to be `False`, `probe` becomes shape `(0, 3)`, and `w_hot.mean()` evaluates to `NaN` (`Mean of empty slice`), failing finiteness assertions.

* **Recommended Fix:** Only filter if at least one ring point is in fluid (or fall back to `interior_points[:64]`):

  ```python
  in_fluid_mask = _in_fluid(grid, fluid, probe)
  if in_fluid_mask.any():
      probe = probe[in_fluid_mask]
  else:
      probe = interior_points[: min(64, len(interior_points))]
  ```

### Refinement 2: Include Thermal Scales in `write_manifest()` (`geometry_manifest.json`)

* **Location:** `write_manifest()` (lines 805–831).

* **What Happens:** `save_checkpoint()` properly writes `"t_min"`, `"t_span"`, `"ri_0"`, `"pr_laminar"`, and `"pr_turbulent"` into the checkpoint's `"scales"` dictionary (lines 1711–1715), **but `write_manifest()` was not updated** and still only writes the 7 airflow scales to `geometry_manifest.json`. Adding them keeps the human-readable disk manifest complete:

  ```python
        "scales": {
            "centre": [float(v) for v in scales.centre],
            "l_ref": float(scales.l_ref),
            "u_ref": float(scales.u_ref),
            "re_0": float(scales.re_0),
            "u_max": float(scales.u_max),
            "window_edges": [float(v) for v in scales.window_edges],
            "d_tau": [float(v) for v in scales.d_tau],
            "t_min": float(scales.t_min),
            "t_span": float(scales.t_span),
            "ri_0": float(scales.ri_0),
            "pr_laminar": float(scales.pr_laminar),
            "pr_turbulent": float(scales.pr_turbulent),
        },
  ```

### Refinement 3: Minor Stale Docstrings Left Over from `rans_train.py`

None of these affect runtime behavior, but cleaning them up avoids confusion in the thesis repo:

1. **`evaluate()` docstring (line 1106):** Says `"""features (N, 10) dimensionless -> Field.` $\to$ update `(N, 10)` to `(N, 12)`.

2. **`door_residual()` docstring (line 1293):** Says `"""R_door (N, 4) = [p~, DOOR_GRAD_SCALE * (grad u~) . n_out].` $\to$ update `(N, 4)` to `(N, 5)` and mention `DOOR_GRAD_SCALE * (grad theta) . n_out`.

3. **`scalar_losses()` docstring (line 1522):** Says `"""The eight (or seven) numbers the optimiser sees` $\to$ update to `The fifteen (or thirteen) numbers`.

4. **`plan_stages()` docstring (lines 1829–1832):** Still lists old `lr 1e-3 / 5e-4` and `mu = 0.5*1` / `[0,1]^6` $\to$ update to `lr 5e-4 / 3e-4` and `[0,1]^8`.

## 4. Verification Checklist Matrix

| Component | Status | Notes |
| ----- | ----- | ----- |
| `FourierMLP` `(N, 12) -> (N, 5)` & Param Count (`399,813`) | **PASS** | Spatial Fourier lift strictly on `[:, :3]`; `theta` bounded to `[-0.05, 1.05]`. |
| `load_v3_into_v4_thermal` & `warm_start_from` | **PASS** | Safely loads `v3` without calling `RunConfig(**v3_cfg)`; zeroes cols `135:137`. |
| `Field` & `evaluate()` Autograd Leaves | **PASS** | `theta` unmasked; `grad_theta`, `lap_theta`, `dtheta_dtau` gated by flags. |
| `momentum_residual` Boussinesq `-Ri_0 * (theta - theta_room)` | **PASS** | Subtracted strictly from `z`-component (`index 2`); `Ri_0 ≈ 0.0488`. |
| `energy_residual` Skew Advection & Variable $\tilde{\alpha}_{\text{eff}}$ | **PASS** | Exact product rule `-(alpha_grad * grad_theta) - alpha_eff * lap_theta`. |
| `window_thermal_residual` & `frame` Taper Blending | **PASS** | Smoothly blends to `theta_room` on shut inlets and window frames. |
| `wall_surface_pool` 26-Connected Dilation & Aperture Filter | **PASS** | Non-empty on `96x64x32` smoke grid; excludes recessed exterior faces. |
| `plot_training_setup` 6-Panel Thermal Progress Figure | **PASS** | Cleanly renders `coolwarm` plan slice, `T` vs `y` profile, and buoyancy stats. |
| Console `log.info` `%` Format String vs. Arguments | **PASS** | 23 format specifiers match 23 arguments; zero logging errors. |
| Duplicate `_tile_rows` Definition | **FIX** | Delete duplicate at lines 1898–1902. |
| `score_points` RAR Graph / Memory Peak | **FIX** | Use `replace(stage, transient=False)` + `empty_cache()` in `score_points`. |
| 32–42 GB Memory Headroom & `--interior-chunks` Flag | **ADD** | Expose `--interior-chunks` on CLI and run 3-step `--max-iters 3` timing check. |