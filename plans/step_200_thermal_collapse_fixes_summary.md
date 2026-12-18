# Step-200 Thermal Collapse & Airflow Regression — Fixes Applied

Commit: `397ad27` — `fix(thermal): smooth ic_t, preserve warmup weight ratios, re-centre momentum force scale`

Files changed:
- `training/train_rans_temperature.py`
- `tests/test_equation_fixes.py`
- `tests/test_rans_temperature_training.py`

## Changes

### Fix A — L2 `ic_t`, raised `windows_t` floor
- `scalar_losses()` now uses `residuals["ic_t"].pow(2).mean()` instead of the L1 mean.
  The L1 subgradient snapped to a constant magnitude once θ moved off `theta_room`,
  overpowering `windows_t` and pinning the zero-initialised temperature head at the room baseline.
- `FLOOR_WINDOWS_T` raised from `1.0` to `2.0` so thermal inlet forcing leads the other thermal
  terms from step 0. Steady floor sum is now `10.25 < 15`.

### Fix B — Preserve sub-1.0 floors and ratios during balancer warm-up
- `LossBalancer.__init__()` gained `base_weight: float = 1.0` (keyword default preserves existing
  callers) and no longer clamps initial weights with `max(1.0, floor)`.
- Initial weights are `floors.get(key, base_weight)`.
- Thermal `main()` passes `base_weight=0.25`, restoring the v5 relative warm-up hierarchy:
  `windows 2.0`, `windows_t 2.0` (raised), `continuity 1.25`, `flux/slab_flux 0.75`,
  `momentum/energy/thermal_bounds/isothermal 0.5`, `walls_t/door_flux/doors/sealed/ic/ic_t 0.25`.
- Side effect noted: `train_scalars_pinn.py` imports the same `LossBalancer` with default
  `base_weight=1.0`; its scalar floors (pde/bc 0.5) now take effect instead of being clamped to 1.0.
  No scalar tests regressed.

### Fix C — Re-centre `momentum_force_scale` at mu = 0.5 and skip mu = 0
- Added `MOMENTUM_FORCE_SCALE_REF_MU = 0.5`; floor changed to `0.012`.
- Scale is now `raw / ((ref_mu * u_max/u_ref)^2)`, normalized to 1.0 at `mu = 0.5`.
- `mu == 0` rows return scale `1.0` (no amplification of the ungated pressure gradient when
  velocity is identically zero).
- At `mu = 1` scale is 4.0, the A13 low-speed buoyant row is ~0.61, closed rows are 1.0.

### Tests
- Updated `test_momentum_force_scale_amplifies_low_speed_buoyancy` for the new reference and
  closed-room guard.
- Updated `ic_t` expectation in `test_scalar_losses_include_thermal_terms_with_declared_norms`
  and `floor_windows_t` default expectation to 2.0.
- Added `test_balancer_preserves_sub_unit_floors_and_base_weight` and
  `test_ic_t_uses_squared_loss`.

## Verification

- Full test suite: `274 passed` (`uv/.venv/bin/python -m pytest -q`).
- Touched files: `ruff format --check` clean; `ruff check --select E4,E7,E9,F` clean.
- Reduced 200-step reproduction (CPU, 96x64x32 smoke grid, width 64/layers 3, 400 interior
  points, 4 mu, fresh model):
  - Before fixes: `theta_deviation_noniso ≈ 0.00068` at step 200 (collapsed).
  - After fixes: `0.01775` at step 100 and `0.19551` at step 200 — gate passes.
  - Momentum_y fell from ~2e-3 to ~1.2e-4 at step 200; continuity stayed ~0.076.
- Thermal smoke run exit 0, 40 steps, artifacts:
  `outputs/2026-12-17/smoke_step200_fix/`.

## Notes / remaining

- `A10_monotone = 0.0` is not fixed by these changes; the 2026-12-16 20k baseline also ended with
  `A10_monotone = 0.0` and `A10_worst_slope = 0.0`. Do not use `A10 = 1.0` as an acceptance
  criterion for this fix.
- Next step: launch a fresh thermal run (or a 250-step warm-start check from
  `outputs/2026-12-16/rans_temperature/model_final.pth`) and confirm the step-200 gate passes on
  the production grid; then continue the full 20k schedule.
