# Implementation Review: `train_rans_temperature.py` (v11 Warm-Start Plan Rev 3)

## Verdict: Ready to Launch (Zero Blocking Bugs)

`training/train_rans_temperature.py` implements Revision 3 of the warm-start plan cleanly and accurately. There are **no blocking bugs, tensor shape/broadcasting mismatches, device/dtype leaks, or autograd graph errors** across either the default 3-stage from-scratch path or the 2-stage `--fine-only` warm-start path.

---

## 1. Phase-by-Phase Code Verification

| Plan Phase | Status | Verified Behaviour in `train_rans_temperature.py` |
| --- | --- | --- |
| **Phase 1:** `--points-per-slab` & `sample_slab_planes` | **Clean** | `--points-per-slab` clamps to `>= 4` and is applied before `if args.smoke:` so `--smoke` retains `64`; `sample_slab_planes(..., rows=1)` preserves the `(6, M, 3)` default shape while `make_batch` passes `rows=batch_mu` so each `(plane, mu)` block is sampled independently without replacement; the docstring records the corrected `12.4 % / 10.7 %` finite-population variance reduction (`FPC = 0.876` throat, `0.893` mid-room). |
| **Phase 2:** `sample_parameters` corners & Sobol threshold | **Clean** | `n_low_open` and `n_partial` are guarded on `n >= 6` (safe for `--smoke`'s `batch_mu = 2` and arbitrary `n`); at `n = 8`, every batch draws `2` non-isothermal Sobol rows (`OPEN_ISOTHERMAL_MIN_SOBOL_ROWS = 4`) + `2` sparse rows + `1` shut isothermal anchor + `1` correlated `low_open` row (`base U(0.04, 0.30) * spread U(0.75, 1.25)`, clipped `0.03..0.35`) + `1` `partial` row (`integers(2, 6)` windows in `0.15..1.0`) + `1` `high` corner. |
| **Phase 3:** Window & mass-balance low-speed divisors | **Clean** | `continuity_velocity_scale` / `CONTINUITY_SCALE_FLOOR` are completely renamed to `low_speed_velocity_scale` / `LOW_SPEED_SCALE_FLOOR` (`0` stale references in the trainer); `window_velocity_scale(window_rows, drive)` (`(N, 1)`, detached) splits open panes (`mu_max`, floor `0.10`) and shut panes (`mu_mean`, floor `0.05`) while guarding the `mu = 0` anchor to `1.0` and keeping `balanced_window_weights` on `windows_t` only; `drive` is deduplicated; `mass_balance_scale` detaches `q_ratio`, guards `active == False` to `1.0`, and broadcasts across `flux` `(B, 1)`, `door_flux` `(B, 1)` (`floor = 0.08`), and `slab_flux` `(S, B)` (`floor = 0.15`). |
| **Phase 4:** `Stage.rar`, `Stage.eta_min`, `--fine-only` & CLI flags | **Clean** | `Stage` appends `rar: bool = True` and `eta_min: float | None = None` last with defaults so positional `Stage(...)` calls remain valid; `plan_stages` keeps `uses_rar = [False, True, True]` by default and `[True, True]` under `--fine-only`, with `eta_mins` clamped via `min(lr, max(lr * 0.05, floor))` so tiny CLI `--lr` values never ramp upward; `--lr-stage1` / `--lr-stage3` execute after `--lr` so CLI flag order does not matter; `max_iters_notice` and `validate_resume_schedule` handle 2-stage vs. 3-stage runs; `load_checkpoint` remains backwards-compatible with checkpoints predating `"fine_only"`. |

---

## 2. One Remaining `--resume` Edge Case to Watch (Non-Blocking)

`validate_resume_schedule(cfg, saved_cfg)` prevents a silent 2-stage vs. 3-stage mismatch when `--fine-only` disagrees between the checkpoint and the CLI. However, because `main()` builds `stages = plan_stages(cfg)` and calls `write_startup_artifacts(cfg, ...)` from the **CLI `cfg`** before `load_checkpoint()` loads the checkpoint (where the saved `RunConfig` is discarded as `_`), resuming an interrupted warm-start run still requires passing the same CLI flags:

* **What happens if flags are omitted on `--resume`:** Running `--resume outputs/<date>/rans_v11_ft1/model_interrupted.pth --fine-only` without repeating `--tag rans_v11_ft1 --stage-fine 8000 --stage-polish 8000 --lr 3e-4 --lr-stage3 1.2e-4 --points-per-slab 1024` passes `validate_resume_schedule`, defaults `tag` back to `"rans_temperature"` (writing into the wrong run directory), reverts stage lengths/rates/slab budget to `12000 / 8e-5 / 256` (altering `CosineAnnealingLR`'s `T_max` mid-stage), and overwrites `run_config.json`.
* **Operational Rule (or Optional Hardening):**
  1. *No-code option:* This does **not** affect `--warm-start`. Simply pass the full CLI flag set whenever resuming an interrupted run.
  2. *Optional code hardening:* Extend `validate_resume_schedule(cfg, saved_config)` to also verify key schedule/tag fields when resuming:
     ```python
     def validate_resume_schedule(
         cfg: RunConfig, saved_config: Mapping[str, object]
     ) -> None:
         saved_fine_only = bool(saved_config.get("fine_only", False))
         if saved_fine_only != bool(cfg.fine_only):
             flag_hint = "pass --fine-only" if saved_fine_only else "omit --fine-only"
             raise ValueError(
                 f"checkpoint has fine_only={saved_fine_only} while this command has "
                 f"fine_only={cfg.fine_only}; {flag_hint} when resuming this run."
             )
         checked_keys = (
             ("tag", str),
             ("stage_fine", int),
             ("stage_polish", int),
             ("max_iters", int),
             ("lr", float),
             ("lr_stage3", float),
             ("points_per_slab", int),
         ) + ((("stage_coarse", int), ("lr_stage1", float)) if not saved_fine_only else ())
         mismatches = []
         for key, cast in checked_keys:
             if key not in saved_config:
                 continue
             saved_val = cast(saved_config[key])
             now_val = cast(getattr(cfg, key))
             same = (
                 math.isclose(saved_val, now_val, rel_tol=1e-6, abs_tol=1e-12)
                 if cast is float
                 else saved_val == now_val
             )
             if not same:
                 mismatches.append(f"{key} (checkpoint={saved_val!r}, cli={now_val!r})")
         if mismatches:
             raise ValueError(
                 "resume CLI config differs from checkpoint on: "
                 + ", ".join(mismatches)
                 + "; pass matching flags when resuming."
             )
     ```
     *(If adding this stricter check, verify no existing `--resume` unit test intentionally overrides `max_iters` or `tag` on resume; if one does, log a `log.warning(...)` instead of raising on `mismatches`.)*

---

## 3. Companion-File Pre-Launch Checklist

Before starting the `4,000`-step MPS calibration screen (`rans_v11_ft1_calib`), confirm these four companion checks across the repository:

1. **Zero stale helper/constant names across tests and scripts:**
   ```bash
   grep -rn "continuity_velocity_scale\|CONTINUITY_SCALE_FLOOR" training/ tests/ scripts/
   ```
   Ensure `tests/test_equation_fixes.py` and `tests/test_rans_v11_engine.py` import `low_speed_velocity_scale` and `LOW_SPEED_SCALE_FLOOR`, and that the command above returns zero matches.
2. **Existing test expectations updated:**
   * `tests/test_rans_v11_engine.py::test_a_fused_boundary_pass_reproduces_the_separate_window_and_wall_residuals` divides `window_residual(...)` by `window_velocity_scale(...)`.
   * `tests/test_equation_fixes.py::test_sample_parameters_includes_a_low_speed_buoyant_row` checks `(open_rows & isothermal).any()` at `n = 2_000` (since `n = 8` now has `n_sobol = 2 < OPEN_ISOTHERMAL_MIN_SOBOL_ROWS = 4`).
3. **2-stage evaluator smoke test (`scripts/eval_rans_thermal.py`):**
   Run `scripts/eval_rans_thermal.py` once on a `--smoke --fine-only` `model_final.pth` checkpoint (`len(plan_stages(cfg)) == 2`, `stage_index = 2`) to confirm it indexes `plan_stages(cfg)[-1]` rather than hardcoded `[2]`.
4. **Model documentation sync & full test suite:**
   If `docs/build_model_docs.py` was updated, re-run `.venv/bin/python docs/build_model_docs.py` so `docs/rans-thermal.html` matches, then confirm `.venv/bin/python -m pytest -q` and `ruff check` / `ruff format --check` are completely green.