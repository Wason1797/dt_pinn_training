# Evaluation of Revised `2026-12-23_144751-steady-thermal-rans-v11_2.md`

## Verdict: Approved — Ready to Execute (Note 1 Minor Test-Gate Ordering Detail in `T1.19`)

The revised plan cleanly resolves all four blocking oversights from Round 1—and proactively caught an extra `in_features=12` call site in `main()` (`line 6552`) that would have crashed on the first forward pass. Every architectural, mathematical, and code-level transition is verified. There is only **one minor ordering nuance at `T1.19`** regarding `tests/test_model_docs.py` to keep in mind when running the Phase 1 full-suite gate.

---

## 1. Round-1 Fix Verification

| Item | Status | Verification |
| --- | --- | --- |
| **Extra catch: `main()` `in_features=12`** | **Verified (`T1.3` item 5)** | Changing `in_features=12` to `in_features=FEATURE_DIM` in `main()` prevents a size-mismatch crash inside `FourierMLP.encode()` on step 0. Great catch by the agent. |
| **Bug 1: `score_points` RAR steady loop** | **Verified (`T1.15`)** | `RAR_SCORE_TIMES_S` loop removed, `score_weight = 1.0 / len(rar_cases)`, 3-argument `to_features(sub, ..., scales)` used, and `transient=` dropped from `interior_residuals(...)`. Fires cleanly at `step == 0` of Stage 2 (`index >= 1`). |
| **Bug 2: `Stage.window` & causal CSV/log columns** | **Verified (`T1.11`)** | `"window"` and all five `min_w_*` columns removed from `header` and `writerow`, `minw %.2f` removed from the stage console log, and the `causal last-bin weights` log block deleted. |
| **Bug 3: Single coherent contract-switch commit** | **Verified (`T1.16–T1.19`)** | Progress scenarios (`T1.16`), steady `.vtu` export (`T1.17`), and `FrozenFlowBackbone.query` (`T1.18`) are folded into Phase 1 so `HEAD` never sits in a half-11D / half-12D broken state. |
| **Bug 4: Remaining `transient=` callers & sweep** | **Verified (`T1.5` & `T1.19`)** | `export_snapshot`, `thermal_response`, and `audit_field.field_at` drop `transient=False`, comments are reworded, and `T1.19`'s combined grep sweep guarantees zero surviving references across both trainers. |
| **Minor items (`save_checkpoint`, `FEATURE_DIM` in tests, `Stage 1 ` grep)** | **Verified (`T1.13`, `T1.14`, `T3.3`)** | All three applied cleanly. |

---

## 2. One Minor Watch-Out During `T1.19` (`tests/test_model_docs.py`)

In `T1.19` (end of Phase 1, before Phase 2 rebuilds `docs/*.html`), the plan runs the full suite:
```bash
.venv/bin/python -m pytest -q 2>&1 | tail -2
```
Check whether `docs/build_model_docs.py` imports constants directly from `training.train_rans_temperature` (such as `MODEL_ARCH`, `CAUSAL_BINS`, `CAUSAL_LOSS_REF`, or `FEATURE_DIM`):
* **If `docs/build_model_docs.py` imports any deleted constant or `MODEL_ARCH` from `training.train_rans_temperature`:** `tests/test_model_docs.py` will fail during `T1.19` (either with `ImportError` or because the live builder output no longer matches the committed v10 `docs/rans-thermal.html`).
* **If `docs/build_model_docs.py` is pure string templates with no trainer imports:** `T1.19` will pass as written.

**Easy safeguard:** If `tests/test_model_docs.py` fails at `T1.19`, either pass `--ignore=tests/test_model_docs.py` for the Phase 1 commit gate (and immediately land Phase 2 `T2.1` right after to turn the whole suite green), or fold `T2.1` into the same commit.

---

## 3. Two Tiny Polish Notes (Non-Blocking)

1. **`T1.12` (`main()` thermal health gate line):** When updating `thermal_response(...)` in `main()` at `THERMAL_GATE_ITERATION`, also update the log string right below it (`log.info("thermal health at %d (t = 15 s): %s", ...)` $\to$ `log.info("thermal health at %d: %s", ...)`) since `t_seconds=15.0` is gone.
2. **Stale section references in prose:** Two prose references still say `Task 5.4` / `Task 5.2` (Section 3 table row 4 and Section 8 risk 2) from before Phase 5 was renumbered to **Phase 3 (`T3.2` / `T3.4`)**. Purely cosmetic; the actual tasks in Section 6 are numbered `T3.1–T3.5` consistently.

---

## 4. Final Sign-Off & Execution Order

No further plan revisions are needed. Proceed directly to execution:

1. **Phase 0 (`T0.1–T0.2`):** Confirm baseline `373 passed` and inspect the `65114b1` / `0b81d3e` `v7` lines (leaving uncommitted `show_image` files untouched).
2. **Phase 1 (`T1.1–T1.19`):** Execute the steady `11D -> 5D` contract switch across `train_rans_temperature.py`, `train_scalars_pinn.py`, and the test suite; verify the empty `grep` sweep, `636,169` parameter count, `ruff`, and `pytest`, then commit.
3. **Phase 2 (`T2.1`):** Update `docs/build_model_docs.py`, regenerate `docs/*.html`, verify `tests/test_model_docs.py`, and commit.
4. **Phase 3 (`T3.1–T3.4`):** Run `--smoke` (`30` steps), the M5 benchmark (`--max-iters 30`, `90` steps) to record `s/step` and `< 22 GB` RSS, and the `6,000`-step sanity run (`--max-iters 2000`) to check `A4 <= 1.0` and `T3.4` weighted loss shares before launching the full `36,000`-step run.