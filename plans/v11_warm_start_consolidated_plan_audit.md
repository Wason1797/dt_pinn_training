# Audit of `warm_start_recommendations_v11.md` & Consolidated v11 Warm-Start Plan

## 1. Verdict on the Auditor's Recommendations

The auditor caught **four genuine code-level improvements** that strengthen the previous plan (`2026-12-24_113713-v11-warm-start-four-changes.md`) and **one subtle variance trap** that needs a guard before implementing:

| Auditor Recommendation | Verdict | Verification & Refinement |
| --- | --- | --- |
| **Pre-flight:** Compare `M = 256, 1024` against **full-plane** `slab_flux` on all 6 planes | **Adopt** | Cleanly separates deterministic throat-mask bias from Monte Carlo `Var/M` noise in Phase 0. |
| **Change 1:** Sample `per_slab` indices **independently per `mu` row** (`replace = len(ii) < per_slab`) | **Adopt** | At `M = 1024` and `batch_mu = 8`, `8,192` hits the throat plane's `~8,200`-node ceiling; per-row sampling guarantees zero duplicate nodes inside every 1,024-point slice and adds `~11%` finite-population variance reduction. Keep `--points-per-slab` as a CLI flag (default `256` for from-scratch compatibility, pass `--points-per-slab 1024` for warm-start). |
| **Change 2:** Correlated low-speed all-open row ($s \sim U(0.04, 0.30)$), partial-open `2–5` windows (`integers(2, 6)`), and `OPEN_ISOTHERMAL_MIN_SOBOL_ROWS = 4` | **Adopt all 3** | Fixes the 6D independent-uniform trap, fills the missing `2`-open moderate/high-speed hole, and stops `sobol[0]` from wasting 1 of the 2 remaining Sobol rows on an isothermal draw (`A12` is already architectural). |
| **Change 3a:** Split velocity `windows` scaling — `scale_open` by `mu_max` (`min=0.10`), `scale_shut` by `mu_mean` (`min=0.05`) | **Adopt** | Directly targets `shut% = sum(shut_inflow) / Q_imp` (which scales with `mu_mean`, not `mu_max`), giving single-window shut panes up to `100×` squared weight without `balanced_window_weights` diluting them. |
| **Change 3b:** Divide `flux`, `door_flux`, and `slab_flux` by `q_scale = clamp(q_in/q_ref, min=0.08)/0.5` | **Adopt with guard on `slab_flux`** | Great for `flux` and `door_flux` (fixes `door/win = 1.349` at `mu = 0.1`). **Trap on `slab_flux`:** on a single-window `mu = 0.3` row, `q_in/q_ref = 0.05 -> 0.08` boosts `slab_flux` squared error `39×` while the single jet's local cross-plane $\sigma_v$ stays `~0.30`, which can re-inflate the `slab_flux` variance wall. **Refinement:** use `min = 0.08` for `flux`/`door_flux`, and a gentler floor `min = 0.15` (max `11×` squared boost) for `slab_flux`. |
| **Change 4:** Add `Stage.rar`, `Stage.eta_min` (`3e-4 -> 3e-5`, `1.2e-4 -> 2.5e-5`), and `audit_every = 8000` | **Adopt** | Fixes the `0.05 * lr` dead-tail (`6e-6`), enables RAR in Stage 1 of a 2-stage warm-start, and aligns audits with the 8k/8k stages. Keep `--fine-only` as an explicit CLI flag (rather than silently branching on `cfg.warm_start`) so existing `plan_stages` tests stay untouched. |
| **Minor CLI nit in Auditor Step 2:** `eval_rans_thermal.py outputs/<date>/rans_v11_ft1_calib` | **Fix** | Pass the checkpoint path: `.../rans_v11_ft1_calib/model_final.pth`. |

---

## 2. Consolidated Concrete Implementation Plan (Phases 0–6)

Target file: `training/train_rans_temperature.py` (plus tests and `docs/build_model_docs.py`).
All changes keep `MODEL_ARCH = "fourier_mlp_v11_steady_msrff"` (`5 × 320`, `636,169` params) unchanged so `warm_start_from()` loads `outputs/2026-12-23/rans_temperature/model_final.pth` directly.

### Phase 0 — Pre-Flight Diagnostic (No Repo Edits, ~2 min on CPU)
1. Write `.hermes/scratch/probe_v11_warm_start_claims.py` (making sure **not** to wrap `boundary_residuals()` in `torch.no_grad()`, since `doors` requires `need_jacobian=True`).
2. Run on `outputs/2026-12-23/rans_temperature/model_final.pth`:
   * **Q1 (`slab_flux` floor):** Evaluate `L_slab_flux` over 5 draws at `M = 256, 512, 1024` **and** once over **all** fluid nodes on each of the 6 `SLAB_POSITIONS_Y` planes.
     * *Decision rule:* Proceed with `M = 1024` if `mean(1024) <= 0.50 * mean(256)` and full-plane `L_slab_flux < 1.0e-3`.
   * **Q2 (`windows` open/shut split):** Print open vs. shut share of `L_windows` on an 8-vector batch to record the baseline.

### Phase 1 — `slab_flux` Budget & Per-Row Sampling (`--points-per-slab`)
1. **Test first (`tests/test_rans_temperature_training.py`):** Add `test_points_per_slab_flag_overrides_only_that_budget` (`default == 256`, `--points-per-slab 1024`, `--smoke` still pins `64`).
2. **Code (`training/train_rans_temperature.py`):**
   * Add `--points-per-slab` to `parse_args()` (before `if args.smoke:`).
   * In `sample_slab_planes()` / `make_batch()`, sample `per_slab` indices **independently per `mu` row** with `replace = len(ii) < per_slab` so there are zero duplicate nodes within any 1,024-point plane slice (even at the `~8,200`-node door throat).
3. **Commit & 30-step MPS benchmark:** Run `--max-iters 30 --points-per-slab 1024 --device mps` via `/usr/bin/time -l`. Adopt `1024` if fine `s/step <= 1.65 s` (M5) / `<= 3.6 s` (M1 Pro) and peak RSS `<= 26 GB`; otherwise fall back to `512`.

### Phase 2 — Patch `sample_parameters()` Blind Corners
1. **Test first (`tests/test_rans_temperature_training.py`):** Add `test_sample_parameters_covers_all_open_low_speed_and_partial_open_rows` verifying that across 50 seeds at `n = 8`, every batch contains an all-open low-speed row (`max(mu) <= 0.35`, with `max(mu) <= 0.10` hit frequently across seeds) and a `2–5` open partial row (`mu >= 0.15`), while keeping `2` non-isothermal Sobol rows.
2. **Code (`training/train_rans_temperature.py`):**
   * Set `OPEN_ISOTHERMAL_MIN_SOBOL_ROWS = 4` (so `n_sobol = 2` at `n = 8` stays non-isothermal).
   * Guard `n_low_open = 1 if n >= 6 else 0` and `n_partial = 1 if n >= 6 else 0` (leaving `--smoke` `batch_mu = 2` untouched).
   * **Low-speed all-open row:** `base = rng.uniform(0.04, 0.30, size=(n_low_open, 1))`, `mu = np.clip(base * rng.uniform(0.75, 1.25, size=(n_low_open, 6)), 0.03, 0.35)`.
   * **Partial-open row:** `count = int(rng.integers(2, 6))` (`2, 3, 4, or 5` open windows), `mu[chosen] = rng.uniform(0.15, 1.0, size=count)`.
3. **Verify & commit:** Run the 36,000-step support histogram check (confirm `2, 3, 4, 5` open buckets and `~18%` of `low_open` rows at `max(mu) <= 0.10`) and commit.

### Phase 3 — Low-Flow Velocity `windows` & Mass-Flux Scaling
1. **Rename & fix stale test:** Rename `continuity_velocity_scale` $\to$ `low_speed_velocity_scale` across `training/` and `tests/`; fix the 12-column fixture in `tests/test_equation_fixes.py` to 11 columns (`3:9`).
2. **Test first (`tests/test_rans_v11_engine.py` & `tests/test_equation_fixes.py`):** Update the expected `residuals["windows"]` in `test_a_fused_boundary_pass_reproduces_the_separate_window_and_wall_residuals` and add a unit test verifying `scale_open` (`mu_max`, `min=0.10`), `scale_shut` (`mu_mean`, `min=0.05`), and `q_scale` (`flux`/`door_flux` `min=0.08`, `slab_flux` `min=0.15`, all `1.0` at `mu_max == 0`).
3. **Code (`boundary_residuals` in `training/train_rans_temperature.py`):**
   * **Velocity `windows`:** For active rows (`mu_max > 0`), divide open-window rows (`drive > 0`) by `clamp(mu_max, min=0.10) / 0.5` and shut-window rows (`drive == 0`) by `clamp(mu_mean, min=0.05) / 0.5` (all detached; `1.0` when `mu_max == 0`). Do **not** apply `balanced_window_weights` to velocity `windows`.
   * **Mass-balance terms:** Compute `q_ratio = q_in.detach() / float(q_ref)` and `active = batch.mu.amax(dim=1) > 0`:
     * `q_scale_flux = where(active, clamp(q_ratio, min=0.08) / 0.5, 1.0)` $\to$ divide `residuals["flux"]` and `residuals["door_flux"]` by `q_scale_flux[:, None]`.
     * `q_scale_slab = where(active, clamp(q_ratio, min=0.15) / 0.5, 1.0)` $\to$ divide `residuals["slab_flux"]` by `q_scale_slab[None, :]`.
4. **Verify & commit.**

### Phase 4 — Fine-Only Warm-Start Schedule (`Stage.rar`, `Stage.eta_min`, CLI Flags)
1. **Test first (`tests/test_rans_temperature_training.py`):** Test `Stage.rar`, `Stage.eta_min`, `--fine-only`, `--lr-stage1`, `--lr-stage3`, `--stage-fine`, `--stage-polish`, `--audit-every`, and `max_iters_notice` (`2 x 2000 = 4000`).
2. **Code (`training/train_rans_temperature.py`):**
   * Add `rar: bool = True` and `eta_min: float | None = None` to `Stage` (at the end, with defaults).
   * In `main()`, gate RAR on `if stage.rar and cfg.rar_every > 0 and step % cfg.rar_every == 0:` and pass `eta_min = stage.eta_min if stage.eta_min is not None else stage.lr * 0.05` to `CosineAnnealingLR`.
   * Add `fine_only: bool = False` to `RunConfig` and CLI flags `--fine-only`, `--lr-stage1`, `--lr-stage3`, `--stage-coarse`, `--stage-fine`, `--stage-polish`, `--audit-every`.
   * In `plan_stages()`, when `cfg.fine_only` is `True`, return 2 fine stages with `rar=True`:
     * Stage 1 (`fine warm-start`): `stage_fine` steps, `lr = cfg.lr`, `eta_min = max(cfg.lr * 0.10, 3e-5)` (gives `3e-4 -> 3e-5`).
     * Stage 2 (`fine polish`): `stage_polish` steps, `lr = cfg.lr_stage3`, `eta_min = max(cfg.lr_stage3 * 0.20, 2.5e-5)` (gives `1.2e-4 -> 2.5e-5`, staying out of the `< 2.5e-5` dead tail).
3. **Smoke check & commit:** Run `--smoke --fine-only` (`2 × 10 = 20` steps), verify RAR fires in Stage 1 and `stage_index == 2`, then commit.

### Phase 5 — Rebuild Model Docs & Run Full Test Suite
1. Update `docs/build_model_docs.py` (steady stages, `--fine-only`, `--points-per-slab`, new sampler rows), run `.venv/bin/python docs/build_model_docs.py`, verify `.venv/bin/python -m pytest -q` (all green) and `ruff check --select E4,E7,E9,F` clean, and commit.

### Phase 6 — `4,000`-Step Fine Screen (`~1.6–1.8 h` on M5) $\to$ Full `16,000`-Step Run (`~6.3 h`)
1. **Launch screen:**
   ```bash
   caffeinate -i .venv/bin/python training/train_rans_temperature.py \
     --tag rans_v11_ft1_calib --device mps --no-terminal-images \
     --warm-start outputs/2026-12-23/rans_temperature/model_final.pth \
     --fine-only --lr 3e-4 --lr-stage3 1.2e-4 \
     --max-iters 2000 --points-per-slab 1024
   ```
2. **Evaluate screen:**
   ```bash
   PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py \
     outputs/<date>/rans_v11_ft1_calib/model_final.pth --device cpu
   ```
3. **Go / No-Go Gates (`4,000`-step screen):**
   * `A4` at `mu = 0.7`: **`<= 0.53`** and lower at `4k` than at `2k` (`model_stage1.pth`).
   * `L_slab_flux` on `mu >= 0.5`: **`< 1.2e-3`**.
   * `all_open_mu0.1`: `win/imp >= 0.85` and `door/win` in `0.85 – 1.15`.
   * `single_window2_mu0.3` `shut%`: **`<= 10%`** (target `<= 8%`, on track for `<= 5%` over `16k`).
   * `A1 / A9` in `0.95 – 1.05`; `A2 / A3 / A11 / A12 == 0.0` exactly; `A14 >= 0.14`.
4. **If green, launch full `16,000`-step warm-start (`~6.3 h` on M5):**
   ```bash
   caffeinate -i .venv/bin/python training/train_rans_temperature.py \
     --tag rans_v11_ft1 --device mps --no-terminal-images \
     --warm-start outputs/2026-12-23/rans_temperature/model_final.pth \
     --fine-only --lr 3e-4 --lr-stage3 1.2e-4 \
     --stage-fine 8000 --stage-polish 8000 \
     --audit-every 8000 --points-per-slab 1024
   ```

---

## Corrections after checking against the code (2026-12-24)

Implemented in `training/train_rans_temperature.py` (`43e6494`, `6ac65f8`, `f9eb0f3`, `b7cec57`,
`005fe7d`); full test suite 343 passed.

1. **The audit's "~11 %" finite-population variance reduction was correct** (measured: FPC =
   0.876 throat / 0.893 mid-room = 12.4 % / 10.7 % below with-replacement at M = 1024). Plan
   revision 2 "corrected" this to "8-9x" by confusing 1/FPC with 1/(1-FPC); that claim is
   withdrawn in revision 3.
2. **At M = 1024 the current single draw is already without replacement** (8 192 < 8 261 throat
   nodes) and each 1 024-row block is already a simple random sample, so per-row sampling is a
   no-op in distribution there. It matters for M > N / rows (M = 2 048 is 16 384 > 8 261) and on
   coarse grids (smoke throat 1 809 nodes) — adopted for those cases and for the independence of
   the blocks.
3. **`OPEN_ISOTHERMAL_MIN_SOBOL_ROWS = 4` breaks an existing test**
   (`test_sample_parameters_includes_a_low_speed_buoyant_row` asserts an open isothermal row at
   n = 8). That assertion moved to n = 2 000 in the same commit.
4. **The `L_slab_flux` gate cannot be restricted to `mu >= 0.5`:** the logged `slab` column is the
   mean over all (plane, mu) rows of the step, and after Phase 3 it is in scaled units — the gate
   is the logged median against the Phase 0 census calibration, plus the unscaled probe.
5. **Phase 0 measurement (exact full-plane census, 8 vectors, 20 seeds, current sampler):**
   M = 256 unscaled 2.861e-03; 512 1.626e-03; 1024 6.524e-04; 2048 2.981e-04; census 3.217e-05
   (scaled at the 0.15 floor: 3.646e-03 / 1.853e-03 / 8.425e-04 / 4.246e-04 / 1.073e-04).
   The ladder is 1/M: the Stage-3 plateau was the sampler's variance floor.
6. **Phase 0 Q2 (`windows` open/shut split on the 36 000-step checkpoint):** open panes hold
   97.0 % of sum r^2, shut panes 3.0 % — the number the 100x shut divisor is aimed at.
7. **Task 1.4 benchmark (run 2026-12-24 on the 32 GB M1 Pro, `--max-iters 30 --points-per-slab
   1024`):** 2.23 / 3.49 / 3.46 s/step coarse / fine / fine (90 steps, 276.7 s training, 287.27 s
   wall), peak footprint 23.26 GB, 0 swaps, exit 0 — against the M = 256 baseline 1.97 / 3.30 /
   3.15 s/step and 21.37 GB: +13 % / +5.7 % / +9.8 % time, +1.9 GB. Inside the adopt rule, so
   `--points-per-slab 1024` stands. Log: `outputs/bench_slab1024.log`.
