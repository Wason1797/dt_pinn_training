# Second-Pass Review: Thermal RANS PINN Temperature Collapse Plan (v2)

**Reviewed plan:** `2026-12-15_183427-fix-temperature-collapse-warm-start_2.md`
**Verdict:** **Ready to execute.** All critical, high, and medium items from the first review are cleanly resolved, measured, and backed by deterministic TDD tests.

Only **one concrete command bug** and **two minor notes** remain.

---

## 1. Bug in Task 5 Step 1: `--dry-run` Exits Before `load_checkpoint`

In `training/train_rans_temperature.py`, `main()` checks `if cfg.dry_run: return 0` **before** reaching `if cfg.resume: load_checkpoint(...)`.

As written, Task 5 Step 1:

```bash
.venv/bin/python training/train_rans_temperature.py \
  --resume outputs/2026-12-15/rans_temperature/model_final.pth --no-terminal-images --dry-run
```

will build geometry/mask, print `[dry run] geometry, mask and figures only; no training`, and exit with code `0` instead of raising `ValueError`.

**Correction:** Drop `--dry-run` (or test `load_checkpoint` directly with a 1-second one-liner so you don't even rebuild the grid):

```bash
.venv/bin/python -c \
  "from training.train_rans_temperature import load_checkpoint; load_checkpoint('outputs/2026-12-15/rans_temperature/model_final.pth')"
# expected: ValueError ... was written by model architecture 'fourier_mlp_v4_thermal';
# this trainer builds 'fourier_mlp_v5_thermal_branch' ...
```

---

## 2. Minor Notes

### 2.1 `L_walls_t` Acceptance Phrasing (Task 6)

Task 6 states:
> `L_windows_t` and `L_walls_t` fall by at least 10× from their stage-1 start (`L_windows_t` starts ~0.08–0.1 because `walls_t` is exactly 0 at init; `L_walls_t` rises from ~0 at step 0 and then must fall as the field settles on theta_room at the walls).

Because `L_walls_t` starts at $\sim 10^{-14}$ on step 0, it cannot fall $10\times$ from its step-0 value. Rephrase to:
* `L_windows_t` falls by at least $10\times$ from its stage-1 start ($\sim 0.08\text{–}0.1 \to < 0.01$).
* `L_walls_t` rises from $\sim 0$ as the inlet plume forms, then settles/falls back down (e.g. $< 10^{-3}$ by end of run).

### 2.2 Gate Behavior on `--resume` (Task 4.2c)

Setting `thermal_gate_done = False` after the resume block means resuming a v5 checkpoint past iteration 200 will run `thermal_response` once on the first resumed step (`iteration >= 200`). That is harmless (and arguably a nice sanity check on resume); just be aware it will log a `thermal health at <iter>` line on resume.

---

## 3. Summary

Everything else—the deterministic `beta=0.0` `LossBalancer` test and `ref_floor`/`ratio_cap` guard, the `hidden[0]` + raw parameter temperature branch, the `433_989` parameter count, zeroing v4's polluted $\theta$ columns in `load_airflow_into_thermal`, and aligning `A14_thermal_response` with the non-isothermal gate metric—is consistent and ready for implementation.