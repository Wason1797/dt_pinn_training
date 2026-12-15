# Evaluation & Corrections (v2): `train_rans_temperature.py` Execution Plan

Reviewed document: `2026-12-15_104421-train-rans-temperature_2.md`
Cross-checked against: `training/rans_train.py` (`fourier_mlp_v3`, 2,410 lines)

---

## Executive Assessment

**Overall Verdict: Green Light — Ready to Execute.**

All six critical fixes and refinements from the first review (`score_points` 8-column non-isothermal RAR cases, 26-connected `fluid` dilation in `wall_surface_pool`, `enumerate(geometry.inlets)` in `A13` with `_in_fluid` assertion, `frame` blending in `window_thermal_residual`, non-isothermal `SNAPSHOT_PARAMS`, and `copied == 0` guard in `load_v3_into_v4_thermal`) have been integrated cleanly and accurately.

However, a strict pass over the **new TDD import blocks and Task 10 smoke commands** reveals **two minor execution-order bugs** and **two subtle `warm_start` / checkpoint details** that would trip up an automated coding agent or strict test run if not noted upfront.

---

## 1. Remaining TDD & Execution Pitfalls (Quick Fixes During Implementation)

### Catch 1: Premature Import of `SNAPSHOT_PARAMS` in Task 5 Breaks Tasks 5–7
* **Where:** Task 5a (`tests/test_rans_temperature_training.py` top-level import block).
* **The Issue:** Task 5a's import block explicitly lists `SNAPSHOT_PARAMS`:
  ```python
  from training.train_rans_temperature import (
      GEOMETRY_DIR,
      LOSS_KEYS,
      RunConfig,
      SNAPSHOT_PARAMS,
      ...
  ```
  Yet `SNAPSHOT_PARAMS` is **not defined until Task 8b**! Furthermore, the same Task 5a import block imports `warm_start_from`, `audit_field`, `export_snapshot`, `plan_stages`, `scalar_losses`, and `stage_keys` (which already exist from the Task 0 fork, so those won't `ImportError`), **except `SNAPSHOT_PARAMS` does not exist in `rans_train.py`**. Running `pytest tests/test_rans_temperature_training.py -q` at the end of Tasks 5, 6, and 7 will fail immediately with `ImportError: cannot import name 'SNAPSHOT_PARAMS'`.
* **The Fix:** Either define `SNAPSHOT_PARAMS` early in Task 5b alongside `sample_parameters` / `to_features`, or omit `SNAPSHOT_PARAMS` from `tests/test_rans_temperature_training.py`'s top-level imports until Task 8a.

### Catch 2: Task 10 Warm-Start Smoke Test Fails on `grid_dims` Mismatch (`96x64x32` vs. `192x128x64`)
* **Where:** Task 10, Step 2 (`--smoke --tag thermal_warm_smoke --warm-start outputs/2026-12-14/rans_ns_finetune/model_final.pth`).
* **The Issue:** Look closely at `warm_start_from()` in `rans_train.py` (lines 1829–1836):
  ```python
  local_volume = _buffer(mask_module, "values")
  loaded_volume = _buffer(loaded_mask, "values").to(device=local_volume.device)
  if tuple(local_volume.shape) != tuple(loaded_volume.shape) or not torch.allclose(...):
      raise ValueError(
          f"{path} carries a wall-distance mask that differs from this run's grid; a warm "
          "start must use the same grid_dims, grid_pad and grid_smooth_voxels."
      )
  ```
  Your production checkpoint (`rans_ns_finetune/model_final.pth`) was trained at **`grid_dims = (192, 128, 64)`**, whereas `--smoke` overrides **`grid_dims = (96, 64, 32)`** (`rans_train.py` line 264). Consequently, running `--smoke --warm-start .../model_final.pth` in Task 10 Step 2 **will immediately abort with `ValueError: carries a wall-distance mask that differs from this run's grid`**!
* **The Fix for Task 10 Step 2:** Do **not** use `--smoke` when testing `--warm-start` against the production `192x128x64` checkpoint. Instead, run a 10-iteration production-grid check using `--max-iters 10`:
  ```bash
  .venv/bin/python training/train_rans_temperature.py \
    --max-iters 10 \
    --tag thermal_warm_check \
    --warm-start outputs/2026-12-14/rans_ns_finetune/model_final.pth
  ```
  Because `--max-iters 10` keeps the production `192x128x64` grid (7 seconds to build/cache) while capping all 4 stages to 10 steps (~40 steps total, ~2.5 minutes), `warm_start_from`'s strict mask-volume equality check passes AND you get a true apples-to-apples Stage 1 / final audit comparison against `A1 ≈ 0.98`!

---

## 2. Subtle Code Details to Watch While Coding

### Detail 1: `load_checkpoint` Reconstruction of `RunConfig` When Resuming Thermal Checkpoints
* **Where:** Task 2b / Task 9 (`load_checkpoint` in `rans_train.py` lines 1775–1780).
* **Check:** `load_checkpoint` rebuilds `RunConfig(**config_values)` directly from `payload["config"]`. That works cleanly for any `fourier_mlp_v4_thermal` checkpoint because all new `RunConfig` fields (`t_min`, `wall_band`, `lr_window1`, etc.) were saved by `v4`. Since `warm_start_from()` reads `payload` directly via `torch.load(...)` without calling `RunConfig(**payload["config"])` on old `v3` dicts, missing thermal fields in `v3`'s `payload["config"]` will **not** cause a `TypeError`—just make sure the implementer follows Task 2b's instruction *not* to instantiate `RunConfig(**payload["config"])` inside `warm_start_from()` when loading a `v3` checkpoint.

### Detail 2: `StepRow` Console Log Formatting in Task 9
* **Where:** Task 9 (`main` -> `if iteration % cfg.log_every == 0:`).
* **Check:** In `rans_train.py` lines 2274–2298, the format string uses positional `%` formatting (`log.info("Stage %d ... | momx %.1e ...", index + 1, ...)`). When adding the 4 new thermal placeholders (`en %.1e`, `wint %.1e`, `wallt %.1e`, `ict %.1e`), double-check the exact argument count in `log.info(...)`: Python's `logging` module catches `%` arity mismatches internally and prints `--- Logging error --- TypeError: not all arguments converted during string formatting` to stderr *without* raising an exception, which can go unnoticed in `pytest` unless you inspect `thermal_smoke/launch.log` in Task 10.

### Detail 3: `A11_thermal_bounds_violation` Early in Smoke Runs vs. Converged Runs
* **Where:** Task 8b (`audit_field` -> `A11`).
* **Check:** Because the temperature head outputs `theta in [-0.05, 1.05]` (`8.5 °C` to `41.5 °C`), an *untrained* network in `test_audit_reports_the_thermal_numbers` or `--smoke` can output `0.9` when `pairs = (0.0, 0.5)`, giving `A11_thermal_bounds_violation` up to `~16.5 °C`. Your Task 8a test wisely checks finiteness (`numbers[key] == numbers[key]`) rather than `< 0.3 °C` on an untrained network—keep it that way so unit tests don't falsely fail on random weights, and reserve the `< 0.3 °C` target for the converged 20,000-step run!

---

## Summary Checklist for Execution

1. **Task 5a:** Move `SNAPSHOT_PARAMS` import to Task 8a (or define `SNAPSHOT_PARAMS` in Task 5b) so `pytest` stays green at every intermediate commit.
2. **Task 2b:** In `warm_start_from`, read `payload["model_shape"]` and `payload["scales"]` directly from `payload`—do not pass a `v3` checkpoint's `payload["config"]` into the new `RunConfig(**...)`.
3. **Task 9:** Verify `launch.log` has zero `Logging error` lines after adding the 4 thermal terms to the console `log.info` format string.
4. **Task 10 (Step 2):** Replace `--smoke` with `--max-iters 10` when testing `--warm-start` against `rans_ns_finetune/model_final.pth` so `grid_dims` matches `(192, 128, 64)`.