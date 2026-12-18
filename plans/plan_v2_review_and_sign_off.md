# Plan v2 Review & Sign-Off

Review of `2026-12-17_140828-low-complexity-pinn-fixes_2.md`.

## Verdict: Ready to Implement

All three high-priority physics/math issues and all five code/test gaps from the first review have been cleanly resolved:

* **Task 1:** Both `interior` and `ic_points` are shuffled in both `rans_train.py` and `train_rans_temperature.py`, and `train_scalars_pinn` is imported in `tests/test_equation_fixes.py`.
* **Task 2:** `BALANCER_WARMUP_STEPS = 100` and static-weight floor handling are consistent across both trainers.
* **Task 3:** `momentum_force_scale` is properly normalized by `ref_inertia` with `MOMENTUM_FORCE_SCALE_FLOOR = 0.008`, `tbnd`/`iso` are added to the console log, and Task 3.3 rebalances thermal RANS floors to `9.25 < 15`.
* **Task 4:** `QUIESCENT_DELTA = 0.004`, the open-window isothermal Sobol row (`sobol[0, 6] = sobol[0, 7]`) is guaranteed for A12, and the dead `LOW_SPEED_BUOYANT_MIN_ROWS` guard is removed.
* **Tasks 5–7:** Scalar initial sampling covers `400..2000 ppm` wet and `16..30 °C` / `25..80% RH`, `test_sampled_initial_fields_stay_physical` bounds are relaxed, and the empty-room overshoot penalty is applied to `room_mean_phi[field]` only when `q_in_g > 0`.
* **Task 8:** `eval_rans_latest.py` and `eval_scalars_latest.py` are clearly separated as post-retraining checks.

---

## Two Minor Notes (Non-Blocking)

1. **Scalar balancer inherits `BALANCER_WARMUP_STEPS = 100`:**
   `train_scalars_pinn.py` imports `LossBalancer` directly from `train_rans_temperature.py`. That is beneficial for production runs, but if any existing test in `tests/test_scalars_training.py` checks adaptive weight changes over a few steps, pass `warmup_steps=0` in that test (same as Task 2.1).
2. **Stale risk note on `isothermal_residual`:**
   In *Risks, tradeoffs, and open questions* (bullet 4), the note still says *"The balancer will see a zero term on most steps"*. With `batch_mu = 8`, `sample_parameters` now guarantees **two** isothermal rows in every batch (the closed anchor + `sobol[0]`), so `isothermal_residual` will be active on every production step.

No further edits to the plan are required before starting Task 0.