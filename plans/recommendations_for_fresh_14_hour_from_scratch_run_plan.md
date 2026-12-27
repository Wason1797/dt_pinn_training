# Recommendations for Fresh 14-Hour From-Scratch Run Plan (`36,000` Steps)

Prepared from `docs/EVAL_2026-12-25_RANS_V11_FT6_CALIB.md` and `training/train_rans_temperature.py` (HEAD `1406189`).

## 1. Executive Summary

* **Verdict on `ft6_calib`:** Do **not** launch a `16,000`-step warm-start run at `ENERGY_EPS_U = 0.05`. While airflow reached series-best divergence (`A4 = 0.4414`, `fd_probe = 0.4027` beating `v7`'s `0.4362`, `0.000%` shut leakage, `0.9635–1.0385` 39-pane delivery), `0.05 × U_ref = 0.625 m/s` exceeds the room's mean airflow speed (`0.536 m/s` at `mu = 0.5`), diffusing the cold jet (`A14 = 0.1444 < 0.145`, open `w2` `17.49 °C` vs. `17.5 °C` bar, wall-band RMS `2.5×` worse) while only warming the entrenched shut-window ghost lobes by `+1 °C` (`17.20–19.22 °C`).
* **Strategic Recommendation:** Start a fresh **`36,000`-step from-scratch run (`~13.2–14.0 h` on M5 MPS)** with **three minimal 1-line edits** so the network:
  1. Never inherits `gen-1`'s baked-in shut-window thermal lobes (which were learned over 36k steps with `17.5%` shut-pane velocity leakage and no `shut_inlet_mask`),
  2. Trains from step `0` with structural velocity + thermal shut-pane seals and bounded residual scaling, and
  3. Removes the fixed $\sigma = 4.0$ Fourier AD derivative ringing ceiling (`fourier_scales = (1.0, 2.0)`).

---

## 2. Three Recommended Pre-Launch Code Changes

### Recommendation 1 — Disable Persistent RAR in the 3-Stage From-Scratch Schedule
* **Where:** `training/train_rans_temperature.py` inside `plan_stages()` (`fine_only=False` branch).
* **Change:** `uses_rar = [False, True, True]` $\to$ `uses_rar = [False, False, False]`.
* **Why:** In `ft4`, persistent RAR packed `1,320` anchors onto the `0.12 m` shut-pane no-slip rind, tripling `L_continuity` (`3.12e-3 → 9.54e-3`) and stalling `A4` at `0.5466`. Turning RAR off in `ft5_calib` and `ft6_calib` dropped `A4` to `0.4414` and `fd_probe` to `0.4027` because `sample_interior()` already draws fresh stratified jet/door/edge/bulk points every step. Leaving RAR on in Stages 2–3 of a from-scratch run would re-introduce that exact stall.

### Recommendation 2 — Lower `ENERGY_EPS_U` to `0.02` AND Pair `ENERGY_TRANSPORT_REF_U` to `0.10`
* **Where:** `training/train_rans_temperature.py` (constants above `energy_transport_scale()`).
* **Change:**
  * `ENERGY_EPS_U = 0.05` $\to$ `0.02` (`0.25 m/s` background speed floor)
  * `ENERGY_TRANSPORT_REF_U = 0.25` $\to$ `0.10` (`1.25 m/s` reference transport speed)
* **Why both must move together:**
  * Lowering `ENERGY_EPS_U` to `0.02` *without* lowering `ENERGY_TRANSPORT_REF_U` would spike the stagnant-zone transport boost from `0.25 / 0.05 = 5×` (`25×` squared) to **`0.25 / 0.02 = 12.5×` (`156×` squared)**!
  * Pairing `0.02` with `0.10` keeps the stagnant-zone boost capped at **`5×` (`25×` squared)** (`0.02 / 0.10 = 0.20`), maintains `18×` higher core stagnant diffusivity than `ft5` (`3.72e-5` vs. `2.07e-6`, `0.0036 m²/s`) so `all-open` thermal plumes cannot bleed into dead zones during fresh training, and cuts room-mean diffusivity inflation at `all_open_mu0.5` from **`1.54×` down to `1.10×`** (and open `w2` jet inflation from **`1.18×` down to `1.03×`**), preserving `A14` and sharp cold jets.

### Recommendation 3 — Lower the High-Frequency Fourier Band to `fourier_scales = (1.0, 2.0)`
* **Where:** `training/train_rans_temperature.py` (`RunConfig.fourier_scales` and `FourierMLP.__init__` default).
* **Change:** `fourier_scales: Tuple[float, ...] = (1.0, 4.0)` $\to$ `(1.0, 2.0)`.
* **Why:** `ft6_calib` already beats `v7` on macro-scale finite-difference divergence (`fd_probe = 0.4027` vs. `v7`'s `0.4362`) while pointwise AD `A4` sits at `0.4414` (vs. `v7`'s `0.3617`). That gap is sub-grid derivative ringing from the fixed $\sigma = 4.0$ Fourier band. Because we are starting from `0` and do not need to warm-start from `ft4`, cutting the upper band to `2.0` removes the ringing ceiling with zero added architectural complexity (same `5 × 320`, `636,169` params, same `MODEL_ARCH`).

---

## 3. What to Keep Unchanged (Do Not Touch)

* **Structural seals:** `FluidMask` velocity seal (`INLET_MASK_DELTA = 1e-3`, `0.000%` shut leakage) and `0.05 m` shut-inlet thermal gate (`INLET_THERMAL_DELTA_M = 0.05`).
* **Bounded residual scaling:** `CONTINUITY_MU_MEAN_FLOOR = 0.25`, `WINDOW_SPEED_FLOOR = 0.10`, `0.50` upper cap on continuity, window velocity, and mass balance, plus `window_thermal_scale` (`sqrt(open_fraction)`).
* **One-way thermal coupling:** Detached `uvw`, `jacobian`, `alpha_eff`, and `alpha_grad` in `interior_residuals()["energy"]`.
* **Balancer floors & budgets:** `FLOOR_CONTINUITY = 2.0`, `FLOOR_WINDOWS = 2.0`, `FLOOR_WINDOWS_T = 2.0`, `FLOOR_ENERGY = 0.5`, `points_per_slab = 1024`, `batch_mu = 8`, `points_interior = 8_800` (`coarse_factor = 0.6`).

---

## 4. Test & Documentation Touchpoints for the Implementation Plan

1. **`tests/test_equation_fixes.py`:**
   * Update `ENERGY_EPS_U == 0.02`, `ENERGY_TRANSPORT_REF_U == 0.10`, and the stagnant core `alpha` assertion (`> 3.0e-5`, measured `~3.54e-5` on `_thermal_scene()`).
2. **`tests/test_rans_temperature_training.py` & `tests/test_rans_v11_architecture.py`:**
   * Update any assertion that expects `uses_rar == [False, True, True]` on the 3-stage plan to `[False, False, False]`.
   * Update any default `fourier_scales == (1.0, 4.0)` assertion to `(1.0, 2.0)`.
3. **`docs/build_model_docs.py` + `docs/rans-thermal.html`:**
   * Update `&epsilon;<sub>en</sub> = 0.02`, `ENERGY_TRANSPORT_REF_U = 0.10`, `fourier_scales = (1.0, 2.0)`, and note that persistent RAR is disabled across all stages.
   * Rebuild HTML (`docs/build_model_docs.py`) and pass `pytest -q` (`358 passed`) + `ruff`.
4. **Commit structure:** Split into 2–3 clean commits (RAR off / energy constants `0.02` & `0.10` / `fourier_scales = (1.0, 2.0)` + docs) so every lever is independently revertible.

---

## 5. Recommended Launch Command & Early-Abort Monitoring (`~13.2–14.0 h` on M5)

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_fresh_s2 --device mps \
  --audit-every 6000
```

*(Uses the default 3-stage from-scratch schedule: `12,000` coarse at `8e-4` + `12,000` fine at `3e-4` + `12,000` polish at `8e-5` = `36,000` steps. Estimated wall clock on M5: `~3.2 h` Stage 1 + `~5.0 h` Stage 2 + `~5.0 h` Stage 3 = `~13.2–14.0 h`. Add `--no-terminal-images` if running detached.)*

### Checkpoints to Watch During the Run

| Milestone | Wall Clock | What to Check | Target / Early-Stop Signal |
| --- | ---: | --- | --- |
| **Step `200`** | `~3 min` | Thermal health log | `theta_std_noniso >= 0.002` (no collapse) |
| **Step `5,000`** | `~1.3 h` | `progress/iter_005000.png` (`window 2 only 0.80`) | **Key visual check:** shut windows `3–6` should stay clean warm red (`~21–22 °C`) with only a single blue plume from `window_2`. |
| **Step `12,000`** | `~3.2 h` | `audit_012000.json` (end of coarse Stage 1) | `A4 <= 0.55`, `A1/A9` in `0.95–1.05`, `A14 >= 0.145`. |
| **Step `24,000`** | `~8.2 h` | `audit_024000.json` (end of fine Stage 2) | `A4 <= 0.42`, `A14 >= 0.150`. |
| **Step `36,000`** | `~13.5 h` | Full `eval_rans_thermal.py` + `probe_ft5_lobes.py` | **Final goals:** `A4 <= 0.38–0.40` (at/near `v7`'s `0.362`), `fd_probe <= 0.39`, `shut_abs_ratio = 0.000%`, 39-pane delivery `0.95–1.04`, `A14 >= 0.150`, shut windows `1, 3, 4, 5, 6` at `1.0–2.0 m` **`>= 20.5 °C`** (no ghost lobes), open `w2` **`<= 17.2 °C`**. |