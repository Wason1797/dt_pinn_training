# Review of `2026-12-24_153230-v11-divergence-continuity-rar-regime.md`

## Verdict: Almost Ready — Fix 2 Code Bugs, 1 Factual Error, and 3 Minor Nits Before Executing

Phases 1 (`interior_continuity_scale`), 2 (`rar_scoring_cases`), and 4 (logging/docs) are solid and their unit tests pass. Patch the two code bugs, one wrong `audit_field` $\mu$ correction, and three minor nits below before starting execution.

---

## 1. Two Code Bugs to Fix Before Running

### Bug 1 — Task 3.2 (`warm_start_defaults` partial LR override)

* **Issue:** `if not explicit & {"lr", "lr_stage1", "lr_stage3"}:` skips **both** `lr` and `lr_stage3` defaults if any single LR flag is passed. As written, `--fine-only --lr-stage3 8e-5` silently reverts Stage 1's `lr` from `2e-4` back to `3e-4`, and `--fine-only --lr-stage1 5e-4` reverts both `lr` (`3e-4`) and `lr_stage3` (`8e-5`).
* **Fix:** Split the guard by the flag that actually controls each field:

```python
if "lr" not in explicit:
    cfg = replace(cfg, lr=FINE_ONLY_LR)
if not explicit & {"lr", "lr_stage3"}:
    cfg = replace(cfg, lr_stage3=FINE_ONLY_LR_STAGE3)
```

### Bug 2 — Task 0.1 (`probe_v11_continuity_scale.py` classification + $4\times$ unnecessary CPU cost)

* **Misclassification in `row_kind(mu)`:** `if active == 1: return "single"` runs **before** `if float(mu.max()) <= 0.15: return "buoyant"`. Because `sparse[0]` draws `1` or `2` open windows at $\mu \in [0.03, 0.15]$, half of all buoyant rows (specifically the 1-window buoyant rows with the smallest $\mu_{\text{mean}}$) get misclassified as `"single"`, under-reporting the `buoyant` share by $\sim 2\times$ and skewing the `buoyant <= 8%` floor decision rule.
  * **Fix:** Check `if float(mu.max()) <= 0.15: return "buoyant"` **before** `if active == 1: return "single"`.
* **Unnecessary Laplacian passes in Q2:** Q2 calls `evaluate(model, mask, feats, scales)` 64 times on CPU using the default `need_laplacian=True`, running 12 unused second-order backward passes per call ($\sim 4\times$ slower).
  * **Fix:** Pass `need_jacobian=True, need_laplacian=False` and drop the unused `PARAM_DIM` import.

---

## 2. One Factual Error to Revert

* **Section 1 (`Doc correction (a)`) and Task 5.2 gate table:** The plan claims `audit_field` evaluates `A4` at $\mu = 0.5$ (`half`) and changes the gate table to `audit A4 (mu 0.5, audit_004000.json)`.
* **Actual code (`training/train_rans_temperature.py:5228`):** `A4` is evaluated at **$\mu = 0.7$**:

```python
busy = field_at(interior_points, np.full((samples, 6), 0.7), need_jacobian=True)
numbers["A4_divergence_ratio"] = a4_from_jacobian(busy.jacobian, busy.uvw)
```

(`half = 0.5` is used for `A1/A2/A7/A11/A12/A14`, not `A4` or `A5`.)
* **Fix:** Drop `Doc correction (a)` and keep $\mu = 0.7$ in Task 5.2.

---

## 3. Three Minor Nits

1. **Phase 6 contingency floor sum:** Lowering **both** `FLOOR_CONTINUITY` ($2.0 \to 1.0$) and `FLOOR_WINDOWS` ($2.0 \to 1.0$) drops the 11-floor sum from `11.0` to **`9.0`**, not `10.0`.
2. **Section 6 smoke-check ordering:** The smoke check placed "after Phase 3 (before the commit)" greps for `lr .*->` and expects `lr 2.0e-04 -> 3.0e-05`, but `-> %.1e` is not added to the stage log until **Phase 4 (Task 4.1)**. Run that smoke check after Task 4.1 (or expect `lr 2.0e-04, 12 keys` in Phase 3).
3. **Phase 3 test sweep & resume note:** Run `grep -rn "points_per_slab\|n_per_slab" tests/` in Task 3.1 to catch any other test pinning `256` (such as `test_thermal_run_config_defaults_and_cli_overrides`), and note in Task 3.3's commit body that resuming a `--fine-only` run still requires repeating `--tag <tag>` alongside `--fine-only` (since `validate_resume_schedule` checks `tag`).

---

## 4. Answers to the Plan's Open Questions

1. **Keep `--fine-only` explicit** rather than making `--warm-start` imply it — `--warm-start <ckpt> --fine-only` is already zero-tweak while leaving 3-stage warm starts available if ever needed.
2. **Screen gates (`single_window` $\le 1.45$, `half_open` $\le 1.00$, `audit A4` $\le 0.555$):** Good targets; if `single_window` breaks clearly below $\sim 1.55$ with `audit A4` $\le 0.555$, `continuity` share $< 55\%$, and delivery/shut gates holding, that is still strong enough to launch the 16k run.