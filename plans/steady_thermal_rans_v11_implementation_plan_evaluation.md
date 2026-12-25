# Evaluation of `2026-12-23_144751-steady-thermal-rans-v11.md`

## Verdict: Strong Corrections — Fix 4 Blocking Oversights in Phase 1 Before Executing

The agent's critical audit of the source claims document is sharp, honest, and well-grounded in the actual codebase. Every major correction in the Section 2 verdict table makes sense and improves the plan. However, **Phase 1 contains four unhandled call sites / hardcoded values** that will trigger `NameError`, `AttributeError`, or `RuntimeError` during `T1.15` (`pytest -q`) and `T5.1` (`--smoke`) if not patched first.

---

## 1. Validation of the Agent's Corrections (Double-Checked)

| Agent Correction | Math / Code Check | Verdict |
| --- | --- | --- |
| **Trainable parameter count `636,105 -> 636,169`** | Exact layer-by-layer tally for `11 -> 5` (`encoded_width = 262`, `thermal_input = 334`, `buoyancy_input = 335`): `first` (`262×320 + 320 = 84,160`) + `4 × hidden` (`4 × (320×320 + 320) = 410,880`) + `velocity` (`320×3 + 3 = 963`) + `pressure` (`320×64 + 64 + 64×1 + 1 = 20,609`) + `temperature` (`334×128 + 128 + 128×128 + 128 + 128×1 + 1 = 59,521`) + `buoyancy_vel` (`335×128 + 128 + 128×128 + 128 + 128×4 + 4 = 60,036`) = **`636,169`** (`636,745 - 576`). | **Exact — agent is right.** |
| **Autograd pass count stays `18` (not `16`)** | `v10` already piggybacked `du/ds` and `dtheta/ds` onto the 4-column `(N, 4)` leaf `xt`, so dropping time shrinks the leaf from `(N, 4)` to `(N, 3)` without reducing the number of `autograd.grad` calls (`3` `jac` + `9` `lap/div_grad` + `1` `grad_theta` + `3` `lap_theta` + `1` `grad_p` + `1` shared `grad_nu` = **`18`**). Real savings are removing the 18-channel `grid_sample` (`potential_velocity`), smaller `(N, 3)` backward slices, and `-113 MB` per checkpoint. | **Exact — agent is right.** |
| **Keep `v10` loss floors untouched initially (`FLOOR_CONTINUITY = 2.0`), measure in `T5.4`** | Changing `FLOOR_CONTINUITY` to `3.0` while keeping `FLOOR_WINDOWS = 2.0` would violate the pinned ordering invariant `floors["windows"] >= floors["continuity"]` in `tests/test_rans_temperature_training.py`, and changing one variable at a time (steady formulation first, floor retune only if `T5.3` shows `>50%` continuity share + stalled `A4`) is much cleaner experimental discipline. | **Sound — accept.** |
| **Keep per-stage `CosineAnnealingLR`, skip `ReduceLROnPlateau` & hard door gauge** | Avoids uncheckpointed rolling-window scheduler state under stochastic `make_batch` draws and keeps `door_residual` untouched. | **Sound — accept.** |
| **`FrozenFlowBackbone.query` builds 11 columns directly (no `tau_tilde`)** | `query()` constructs `features` from `x_tilde, mu, theta_in, theta_room`; dropping `tau_tilde` and `time_column` directly is cleaner than slicing a dummy 12-column tensor. | **Sound — accept.** |
| **Row 14 nuance ("each stage builds a fresh optimizer")** | Minor factual correction to the agent's comment in Row 14: `main()` builds **one** `optimiser = torch.optim.Adam(...)` *outside* `for index, stage in enumerate(stages):` and only updates `group["lr"] = stage.lr` at stage boundaries ("One Adam for the whole run: at a stage boundary only the rate changes"). Leaving `main()`'s existing optimizer loop untouched already preserves warm Adam moments across all 3 stages! | **No code change needed — existing `main()` already keeps warm Adam.** |

---

## 2. Four Blocking Bugs to Fix in Phase 1 Before Running

### Bug 1 — `main()`'s `score_points` (RAR scorer) will crash in Stage 2 (`NameError` & wrong `to_features` arity)

`T1.11` deletes `RAR_SCORE_TIMES_S`, `TIME_HORIZON_S`, and `global_time_s`, and `T1.7`/`T1.8` remove `transient=` from `interior_residuals()` and `tau` from `to_features()`, **but `T1.8–T1.11` never update `score_points()` inside `main()`** (which fires at `step == 0` of Stage 2 once `index >= 1` is enabled!).

`score_points()` currently loops over `for t_seconds in RAR_SCORE_TIMES_S:`, calls `global_time_s(...)`, passes 4 arguments to `to_features(sub, np.full(...), np.repeat(...), scales)`, and calls `interior_residuals(..., transient=transient)`.

**Fix (add to `T1.8` / `T1.11`):** Simplify the inner loop of `score_points()` in `main()` to evaluate the steady residual once per `params_row`:

```python
            for params_row in rar_cases:
                score_weight = 1.0 / len(rar_cases)
                for start in range(0, len(points), chunk):
                    sub = points[start : start + chunk]
                    block = to_features(
                        sub,
                        np.repeat(params_row, len(sub), axis=0),
                        scales,
                    ).to(device=device, dtype=dtype)
                    residuals = interior_residuals(
                        model,
                        mask_module,
                        block,
                        scales,
                        stage,
                    )
```

---

### Bug 2 — `Stage.window` is deleted in `T1.9`, but `main()` still reads `stage.window` when writing `loss_history.csv` (`AttributeError`)

In `T1.9`, `window: int` is removed from the `Stage` dataclass. However, `main()`'s CSV writer (`if iteration % cfg.plot_every == 0 or step == 0:`) still writes `stage.window` as the third column of every row in `loss_history.csv` (matching `"window"` in `header`), which will crash on **`step == 0` of Stage 1** with:

```text
AttributeError: 'Stage' object has no attribute 'window'
```

**Fix (add to `T1.9` / `T1.11`):** Remove `"window"` from `header` in `main()` and remove `stage.window` from `csv.writer(handle).writerow([...])` (and update any CSV column test in `tests/test_rans_artefacts.py` / `tests/test_rans_temperature_training.py` that checks the CSV header).

---

### Bug 3 — Phase 1 (`T1.15`) breaks before Phase 2 & Phase 3 unless progress/snapshot/scalar callers are handled

The plan states that `pytest -q` is run and committed at `T1.15` (end of Phase 1), *before* Phase 2 (`PROGRESS_SCENARIOS` / `export_snapshot`) and Phase 3 (`train_scalars_pinn.py`). If executed strictly in that order:

1. **`main()` lines 7041–7105** still reference `PROGRESS_TIMES_S` and `STAGE_SNAPSHOT_S` (deleted in `T1.11`) and still pass `transient=False` to `evaluate()` (deleted in `T1.5`), and **`export_snapshot()`** still calls `global_time_s` (deleted in `T1.11`) and `evaluate(..., transient=False)`. Any test exercising `export_snapshot` or `main` (`--smoke` / artefact tests) will fail with `NameError` / `TypeError` at `T1.15`.
2. **`save_checkpoint()`** still hardcodes `"in_features": getattr(model, "in_features", 12)` (should be `11`), and **`warm_start_from()`** still checks `correction_ramp_rate` (added in v9/v10; make sure `T1.13` removes `"correction_ramp_rate"` from `save_checkpoint()`, `write_manifest()`, and `warm_start_from()`).
3. **`tests/test_scalars_*.py` and `tests/test_model_docs.py` are part of `pytest -q`!** At `T1.15`, `FrozenFlowBackbone.query` in `training/train_scalars_pinn.py` still imports `global_time_s` from `training.train_rans_temperature`, passes `12` features into `FourierMLP(in_features=11)`, and calls `evaluate_flow(..., transient=False)`. Running full `pytest -q` at `T1.15` **will fail** on every `test_scalars_*` test until Phase 3 lands!

**Fix (reorder or fold into the contract switch):**
* Fold **Phase 2** (`PROGRESS_SCENARIOS` + steady `export_snapshot`) into **Phase 1** (they are inside `training/train_rans_temperature.py` and directly replace deleted `PROGRESS_TIMES_S` / `STAGE_SNAPSHOT_S` / `global_time_s` references).
* Either fold **Phase 3** (`train_scalars_pinn.py` + `tests/scalars_support.py`) into the same contract-switch commit so full `pytest -q` is genuinely 100% green on every commit, **or** scope `T1.15`'s test command to `--ignore=tests/test_scalars_training.py --ignore=tests/test_scalars_physics.py --ignore=tests/test_scalars_resume.py --ignore=tests/test_scalars_inference.py` until Phase 3 lands immediately after. (Folding Phase 2 into Phase 1 and running full `pytest -q` right after Phase 3 is cleaner and avoids a broken `HEAD` commit.)

---

### Bug 4 — `evaluate()` calls left with `transient=False` inside `audit_field`, `thermal_response`, and `export_snapshot`

`T1.5` removes `transient: bool` from `evaluate(model, mask_module, features, scales, need_jacobian=..., need_laplacian=...)`, and `T1.10` notes removing `transient` from `boundary_residuals()`, **but three other internal callers pass `transient=False` by keyword** and will raise `TypeError: evaluate() got an unexpected keyword argument 'transient'`:

* `export_snapshot()` (`evaluate(..., transient=False, need_jacobian=False, need_laplacian=False)`)
* `thermal_response()` (`evaluate(..., transient=False, need_jacobian=False, need_laplacian=False)`)
* `audit_field.field_at()` (`evaluate(..., transient=False, need_jacobian=need_jacobian, need_laplacian=False)`)

**Fix:** Add a grep gate at the end of `T1.5`:

```bash
grep -n "transient=" training/train_rans_temperature.py
```

Expected: empty output.

---

## 3. Minor Cleanup Items

1. **`save_checkpoint` fallback default:** Change `"in_features": getattr(model, "in_features", 12)` to `getattr(model, "in_features", FEATURE_DIM)` so no literal `12` survives in checkpoint metadata.
2. **`test_rans_v11_engine.py` window slice (`T1.14`):** When converting `tests/test_rans_v10_optimizations.py` to `tests/test_rans_v11_engine.py`, remember `batch.windows.reshape(-1, 12)` appears twice in `test_a_fused_boundary_pass_reproduces_the_separate_window_and_wall_residuals` — change `12` to `FEATURE_DIM` (`11`).
3. **`T5.3` grep pattern:** Console log lines in `main()` start with `"Stage %d %s | %d/%d | total ..."` (capital `Stage`, no `"step "` substring), so in `T5.3` use `grep "Stage 1 " outputs/*/v11_sanity/launch.log` rather than `grep "step "`.

---

## 4. Recommended Execution Sequence

1. Apply the 4 fixes above to the plan (`score_points` steady loop, drop `"window"` / `stage.window` from CSV, sweep all `transient=` keyword args + `"correction_ramp_rate"`, and include Phase 2 + Phase 3 before requiring full-repo `pytest -q`).
2. Land the code + doc commits and confirm full `pytest -q` and `ruff check --select E4,E7,E9,F` are 100% green.
3. Run `T5.1` (`--smoke`), `T5.2` (`--max-iters 30` M5 benchmark), and `T5.3` (`--max-iters 2000` = `6,000`-step sanity run), then check `T5.4` before kicking off the `36,000`-step `v11` run.