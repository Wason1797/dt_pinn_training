# v11 Simplification Plan: Recovering v7-Level Divergence (`A4`) by Removing Complexity

Target files:

* `training/train_rans_temperature.py` (HEAD `d86c5a5`)
* `tests/test_equation_fixes.py`
* `tests/test_rans_temperature_training.py`
* `tests/test_rans_v11_engine.py`
* `docs/build_model_docs.py` (+ rebuilt `docs/rans-thermal.html`)

Base checkpoint:

* `outputs/2026-12-24/rans_v11_ft4/model_final.pth` (`fourier_mlp_v11_steady_msrff`, `636,169` params, `0.000%` shut leakage, `0.924–1.024` delivery, `single_window2` `A4 = 1.465`, `half_open` `A4 = 0.884`, audit `A4 = 0.5466`).

---

## 1. Diagnosis: Why Simplicity Beats Tuning Here

Comparing `rans_v11_ft4` (`A4 = 0.5466`) against v7 `rans_finetune_5` (`A4 = 0.3617`) shows that three pieces of machinery added during `ft1–ft4` are now actively **working against** bulk divergence:

1. **Unbounded `mu_mean` continuity scaling starves $\mu \ge 0.5$:** `clamp(mu_mean, 0.10) / 0.5` gives `all_open_mu0.6` only `0.69×` and `all_open_mu1.0` only `0.25×` squared weight while giving `single_open` `25.0×` (`100×` more than $\mu = 1.0$). As a result, `58.8%` of `L_continuity` is spent on 2 sparse rows and only `26.6%` on mid/high all-open rows — which is exactly where the `v11 / v7` `A4` gap is widest (`1.63–1.73×`).
2. **Persistent RAR packs anchors into the new shut-pane wall rind:** In `ft4`, `L_continuity` climbed from `0.00312` (step 1) to `0.00954` (step 12,000), jumping `+85%` right at the step-8,000 RAR refresh. With the structural shut-inlet seal (`0.12 m` no-slip layer), persistent RAR anchors accumulate on near-wall shut-pane outliers instead of bulk jet/door divergence.
3. **Two-stage `--fine-only` reheats and resets mid-run:** Starting Stage 1 at `2e-4` regressed `A4` (`0.5501 → 0.5580`), and resetting the scheduler/balancer at step `8,000` (`3e-5 → 1e-4`) caused a second `+44%` loss spike (`1.65e-2 → 2.38e-2`).

**What we keep untouched:** the structural shut-inlet seal in `FluidMask` (`0.000%` leak), `points_per_slab = 1024`, `sample_parameters(8)` coverage, all balancer floors (`2.0`), and `MODEL_ARCH` (so `rans_v11_ft4/model_final.pth` warm-starts directly).

---

## 2. Three Simplifications (Net Code Deletion)

### Simplification 1 — Cap & Bound `interior_continuity_scale` (`[0.25, 0.50]`)

* **Change:** Replace `torch.clamp(mu_mean, min=0.10) / 0.5` with `torch.clamp(mu_mean, min=0.25, max=0.50) / 0.5` (`CONTINUITY_MU_MEAN_FLOOR = 0.25`, capped at `MOMENTUM_FORCE_SCALE_REF_MU = 0.5`).
* **Effect (zero extra complexity):**
  * Every $\mu_{\text{mean}} \ge 0.5$ case (`all_open_mu0.5, 0.6, 1.0`, audit $\mu = 0.7$) gets **`scale = 1.0` (`1.0×` squared weight)** — exact v7 parity, lifting $\mu = 1.0$ by **`4×`** and $\mu = 0.6$ by **`1.44×`**.
  * `half_open` ($\mu_{\text{mean}} = 0.30$) stays at `2.78×`.
  * `single_open` and `all_open_mu0.1` are capped at **`4.0×`** (`scale = 0.5`) instead of `25.0×`, cutting their share of `L_continuity` from `58.8%` down to `~25%` so mid/high all-open rows recover **`~65%`** of `L_continuity` (matching v7's `76%`) and naturally pulling the continuity weighted share back below `50%`.
* **Retire dead shut-pane fallback in `window_velocity_scale()`:** Because `FluidMask` structurally zeroes shut panes ($r = 0$), delete `LOW_SPEED_SHUT_FLOOR` and the `torch.where(drive > 0, ...)` branch; `window_velocity_scale(features)` becomes a single 5-line function: `interior_continuity_scale(features) * open_fraction.sqrt()` (guarded to `1.0` at $\mu_{\max} = 0$).

### Simplification 2 — Disable RAR in `--fine-only` Warm-Starts

* **Change:** In `plan_stages()`, set `rar=False` for the `--fine-only` stage.
* **Effect:** `sample_interior()` already stratifies `34.1%` jet cones, `24.4%` door balls, `9.8%` aperture edges, and `31.7%` uniform bulk fresh every step. Turning off persistent RAR in `--fine-only` eliminates the `3×` shut-pane wall-rind outlier inflation in `L_continuity` and removes `16` scoring pauses per 16k run.

### Simplification 3 — Collapse `--fine-only` from 2 Stages to 1 Smooth Cosine

* **Change:** Replace the two-stage `8k + 8k` `--fine-only` plan (`FINE_ONLY_LR`, `FINE_ONLY_LR_STAGE3`, `FINE_ONLY_STAGE_FINE`, `FINE_ONLY_STAGE_POLISH`, `FINE_ONLY_ETA_FLOORS` tuple) with **one single fine stage**:
  * `FINE_ONLY_STEPS = 16_000` (overridden by `--max-iters` or `--stage-fine`)
  * `FINE_ONLY_LR = 1e-4` $\to$ `FINE_ONLY_ETA_MIN = 1.5e-5` (smooth `6.7×` cosine decay, no `2e-4` reheat shock, no step-8,000 balancer reset)
  * `FINE_ONLY_AUDIT_EVERY = 4_000` (automatic audits at `4k, 8k, 12k, 16k`).

---

## 3. Concrete Implementation Steps (Test-First)

### Phase 1 — Continuity Bound & Simplified `window_velocity_scale`

1. **Tests (`tests/test_equation_fixes.py`):**
   * Update `test_interior_continuity_scale_uses_mu_mean_with_floor` for `CONTINUITY_MU_MEAN_FLOOR = 0.25` and upper clamp `max=0.50` ($\mu_{\text{mean}} = 0.05 \to 0.5$, $0.30 \to 0.6$, $0.50 \to 1.0$, $1.00 \to 1.0$).
   * Simplify `test_window_velocity_scale_splits_open_and_shut_rows` and `test_open_pane_count_parity_keeps_the_row_weight_equal_to_the_continuity_weight` to verify `not hasattr(module, "LOW_SPEED_SHUT_FLOOR")` and exact `interior_continuity_scale * open_fraction.sqrt()` parity.
2. **Code (`training/train_rans_temperature.py`):**
   * Set `CONTINUITY_MU_MEAN_FLOOR = 0.25`; delete `LOW_SPEED_SHUT_FLOOR`.
   * In `interior_continuity_scale()`:
     ```python
     scale = (
         torch.clamp(
             mu_mean, min=CONTINUITY_MU_MEAN_FLOOR, max=MOMENTUM_FORCE_SCALE_REF_MU
         )
         / MOMENTUM_FORCE_SCALE_REF_MU
     )
     ```
   * Simplify `window_velocity_scale(features, drive)` (keep `drive` optional/unused or remove from the single call site in `boundary_residuals` and `test_rans_v11_engine.py`).

### Phase 2 — Single-Stage, RAR-Free `--fine-only` Schedule

1. **Tests (`tests/test_rans_temperature_training.py`):**
   * Update `test_the_bare_fine_only_run_gets_the_validated_warm_start_defaults`, `test_plan_stages_fine_only_skips_the_coarse_spin_up`, and `test_max_iters_notice_counts_two_stages_when_fine_only` to expect **1 stage** (`label="fine warm-start"`, `iterations=16_000`, `lr=1e-4`, `eta_min=1.5e-5`, `rar=False`, `audit_every=4_000`; `--max-iters 4000` $\to$ `1 x 4000 = 4000`).
2. **Code (`training/train_rans_temperature.py`):**
   * Replace `FINE_ONLY_ETA_FLOORS`, `FINE_ONLY_LR_STAGE3`, `FINE_ONLY_STAGE_POLISH` with `FINE_ONLY_LR = 1e-4`, `FINE_ONLY_ETA_MIN = 1.5e-5`, `FINE_ONLY_STEPS = 16_000`, `FINE_ONLY_AUDIT_EVERY = 4_000`.
   * In `plan_stages()`, return `[Stage(label="fine warm-start", iterations=cfg.stage_fine, lr=cfg.lr, parameterised=True, points=fine, rar=False, eta_min=min(cfg.lr, FINE_ONLY_ETA_MIN), nu_floor=float(cfg.nu_floor))]` when `cfg.fine_only` is `True`.
   * Update `max_iters_notice()`, `warm_start_defaults()`, and `validate_resume_schedule()` for the single `--fine-only` stage.

### Phase 3 — Docs & Verification Gate

1. Update `docs/build_model_docs.py` (single-stage `--fine-only` without RAR, bounded `[0.25, 0.50]` continuity scale), rebuild `docs/rans-thermal.html`, and run:
   ```bash
   .venv/bin/python docs/build_model_docs.py
   .venv/bin/python -m ruff format training/train_rans_temperature.py tests/test_equation_fixes.py tests/test_rans_temperature_training.py tests/test_rans_v11_engine.py docs/build_model_docs.py
   .venv/bin/python -m ruff check training/train_rans_temperature.py tests/test_equation_fixes.py tests/test_rans_temperature_training.py tests/test_rans_v11_engine.py docs/build_model_docs.py --select E4,E7,E9,F
   .venv/bin/python -m pytest -q
   ```
2. Run `--smoke --fine-only --device cpu` (`10` steps, 1 stage, no RAR lines) and verify exit `0`.

---

## 4. Execution & Go / No-Go Gates

### Step 1 — 4,000-Step Screen (`~1.65 h` on M5)

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft5_calib --device mps \
  --warm-start outputs/2026-12-25/rans_v11_ft4/model_final.pth \
  --fine-only --max-iters 4000 --audit-every 2000
```

Evaluate with `scripts/eval_rans_thermal.py`:

| Metric | `ft4` (`16k`) | `4k` Screen Go Gate | Stop / Escalate to v12 |
| --- | ---: | --- | --- |
| Audit `A4` ($\mu = 0.7$) | `0.5466` | **`≤ 0.515`** and falling (`2k → 4k`) | `≥ 0.535` (plateaued) |
| `all_open_mu0.5` / `mu0.6` `A4` | `0.560` / `0.563` | **`≤ 0.51`** | `≥ 0.55` |
| `single_window2` / `half_open` `A4` | `1.465` / `0.884` | Hold **`≤ 1.50`** / **`≤ 0.90`** | Drift `> 1.60` / `> 0.98` |
| `shut_abs_ratio` (all shut cases) | `0.000%` | **`0.000%` (structural)** | Any non-zero |
| `inlet delivery range` | `0.924–1.024` | Hold **`0.90–1.05`** | `< 0.88` |
| `continuity` weighted share | `57.7%` | **`< 50%`** | `> 55%` |

### Step 2 — Full 16,000-Step Run (`~6.6 h` on M5, Only If Green)

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft5 --device mps \
  --warm-start outputs/<date>/rans_v11_ft5_calib/model_final.pth \
  --fine-only
```

---

## 5. Escalation Path If `A4` Floors Above `0.45` (v12 From Scratch)

If the simplified objective still plateaus around `A4 ≈ 0.44–0.48` with `FD probe < autograd A4`, the remaining gap to v7 (`0.362`) is the fixed high-frequency $\sigma = 4.0$ Fourier band in `fourier_scales = (1.0, 4.0)`. In that case, train **v12 from scratch** with `fourier_scales = (1.0, 2.0)` while keeping the exact simplified setup above (structural shut-inlet seal, `points_per_slab = 1024`, `[0.25, 0.50]` bounded continuity scaling, and single-stage RAR-free polish).