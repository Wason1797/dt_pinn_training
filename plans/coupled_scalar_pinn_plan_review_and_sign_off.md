# Review of `2026-12-18_192547-coupled-scalar-pinn-fixes.md`

## Verdict: Ready to Execute — No Blocking Issues

The implementation plan is thorough, mathematically sound, and TDD-clean. Its eight corrections to the source assessment are all genuine improvements that prevent test breakage, constant drift, and silent checkpoint incompatibility.

## 1. Verification of Key Corrections & Math

* **Architecture bump (`scalars_rff_mlp_v2`, Correction 2):** Essential catch. Even though tensor shapes are unchanged, `ConditionedScalarsRFFMLP.forward()` and `build_conditioning_vectors()` change semantics (`time_gate` reads `cond[:, 7]`, outdoor columns 9–11 are gated). Bumping `SCALAR_MODEL_ARCH` prevents old `v1` checkpoints from loading silently and also guarantees `load_scalar_checkpoint()` only sees `v2` configs carrying `audit_every` and `data_free`.
* **Single source of truth for constants (Correction 3):** Importing `QUIESCENT_DELTA` from `training/train_rans_temperature.py` and calling `fluid_wall_area_m2(geometry)` in `audit_scalars_field()` eliminates duplicate literals.
* **Advection normalization safety (Task 3):** Because `adv_scale = torch.clamp((t_ref / l_ref) * u_total.norm(dim=1, keepdim=True), min=1.0).detach()` is detached, there is no `sqrt(0)` backward `NaN` risk when `u_total == 0`.
* **Arithmetic & floors (Tasks 2, 4, 5):**
  * `time_gate` open/closed ratio at `tau = 0.05`: $(1 - e^{-17 \times 0.05}) / (1 - e^{-2 \times 0.05}) = 6.02 > 4.0$ (matches Task 2 test).
  * Floor sum: $3 \times (0.5 + 0.75 + 0.5 + 1.75) = 10.5 < 12$, with both pinned assertions in `tests/test_scalars_training.py` updated in Task 4.
  * Robin closed-room temperature expectation: `0.7430 K` for 30 people / 300 s (`S1_TEMP_REL_TOL = 0.10` is reachable and properly wired into `S1_pass`).
* **Periodic audit deduplication (Task 7):** Tracking `last_audit_step` cleanly avoids a duplicate audit at step `25,000` (and at step `2` in the `--smoke --max-iters 1 --audit-every 1` test).

## 2. Two Minor Non-Blocking Notes

1. **Task 3 wording:** Task 3 says *"Append these two tests"* for a single function (`test_window_and_cdr_advection_normalization_bounds_high_speed_residuals`) that checks both `cdr_residual` and `window_scalar_residual`. Task 9's expected count (`N + 6 passed`) is already accurate for 6 test functions in `tests/test_scalar_fixes.py`.
2. **Post-training `scripts/eval_scalars.py`:** Keep in mind that `eval_scalars.py` reads `cfg.geometry_dir` from the checkpoint; if you run training and evaluation on the same machine this works out of the box, otherwise fall back to `GEOMETRY_DIR` before running the final `--samples 256` / `--samples 1024` check.

## 3. Recommended Next Step

Execute Tasks 0–9 now (CPU `pytest` only, safe alongside the active v6 thermal run), and hold the production scalar training launch until the v6 flow checkpoint finishes and passes its acceptance gates.