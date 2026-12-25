# Review of `2026-12-24_113713-v11-warm-start-four-changes_2.md`

## Verdict: Ready to Execute After Fixing 2 Test Bugs and 1 Inverted Math Claim

Revision 2 cleanly resolves the Phase 0 `no_grad()` crash, the correlated `low_open` sampler, the split open/shut window divisor, `mass_balance_scale`, `Stage.eta_min`, and `--audit-every`. Patch the two guaranteed unit-test failures and one inverted variance claim below before starting execution.

---

## 1. Two Guaranteed Unit-Test Failures (Fix Before Running)

### Bug 1 — Task 2.1 (`test_sample_parameters_covers_all_open_low_speed_and_partial_open_rows`)
* **Issue:** `row = mu[partial][0]; assert row[row > 0].min() >= 0.15` fails on `132 / 500` seeds (including seeds `2, 4, 9, 15, 16` inside `range(50)`). `sparse[0]` (the low-speed buoyant row, `mu ∈ [0.03, 0.15]`) draws `2` open windows `~50%` of the time and shuffles ahead of `partial` into `mu[partial][0]` roughly a quarter of the time.
* **Fix:** Assert existence across all matching rows instead of indexing `[0]`:
  ```python
  assert any(r[r > 0].min() >= 0.15 for r in mu[partial]), seed
  low_candidates = mu[all_open & (mu.max(axis=1) <= 0.35)]
  assert any(r.max() / r.min() <= 1.25 / 0.75 + 1e-9 for r in low_candidates), seed
  ```
  *(The second `any(...)` also guards against the rare `~0.2%` Sobol draw that lands with all six entries `≤ 0.35` and shuffles ahead of `low_open`.)*

### Bug 2 — Task 3.2 (`test_window_velocity_scale_splits_open_and_shut_rows`)
* **Issue:** `features[0, 3:9] = 0.3  # one window open at 0.3` sets **all six** windows (`3:9`) to `0.3` instead of one window, giving `mu_mean = 0.3` and `shut_rows[0] = 0.6` instead of the asserted `0.05 / 0.5 = 0.1`.
* **Fix:** Change that line to:
  ```python
  features[0, 3] = 0.3  # one window open at 0.3
  ```

---

## 2. One Backwards Mathematical Claim (`Correction 2`)

* **Issue:** Section 1 (row 2), Task 1.5, and Task 7.2 claim that the finite-population correction ($\text{FPC} = 1 - 1023/8260 = 0.876$ throat, $0.893$ mid-room) gives an **`"~8–9x"`** variance reduction against with-replacement sampling rather than the auditor's `"~11%"`.
* **Correction:**
  $$\operatorname{Var}_{\text{WOR}} = \text{FPC} \cdot \operatorname{Var}_{\text{WR}} = 0.893\,\operatorname{Var}_{\text{WR}} \quad (\text{mid-room}), \qquad 0.876\,\operatorname{Var}_{\text{WR}} \quad (\text{throat})$$
  That is a **`10.7%`** variance reduction mid-room (`1.12×`) and **`12.4%`** at the throat (`1.14×`). The auditor's `"~11%"` figure was right; Revision 2 inverted $1 - 0.893 = 0.107$ into $1 / 0.107 \approx 9.3\times$.
* **Action:** Keep **Correction 1** (that `8,192 < 8,261` means the production single draw was already without replacement at `M = 1024`) and drop the false `8–9x` claim from Section 1, Task 1.5, and Task 7.2.

---

## 3. Four Minor Fixes (Non-Blocking)

1. **Task 0.1 census comparison (`batch_mu = 1` vs. `batch_mu = 8`):** `M = 256..2048` evaluates an 8-vector batch, whereas `census` runs `batch_mu = 1` (a single random Sobol row). Loop the census evaluation over the exact 8 `mu` rows from seed `0` (one vector at a time) and average their squared `slab_flux` so the comparison isolates sampling variance from `μ`-draw variance.
2. **Task 4.3 `eta_mins` safety clamp:** Change `max(cfg.lr * 0.05, FINE_ONLY_ETA_FLOORS[0])` to `min(cfg.lr, max(cfg.lr * 0.05, FINE_ONLY_ETA_FLOORS[0]))` (and likewise for `cfg.lr_stage3`) so a tiny CLI `--lr` can never produce `eta_min > lr` and ramp the cosine schedule upward.
3. **Task 6.1 expected test count:** Phases 1–4 add **`9`** new tests (`2` in Phase 1, `1` in Phase 2, `2` in Phase 3, `4` in Phase 4), so the expected gate is **`342 passed`** (`333 + 9`), not `340` (`333 + 7`).
4. **Formatting & CLI nits:**
   * In Task `5.1` (`docs/build_model_docs.py`), replace raw Unicode `²` and `σ` in the `limits` string with `<sup>2</sup>` and `&sigma;` to match the rest of the HTML builder.
   * In Tasks `0.2`, `2.3`, and `6.2`, use `PYTHONPATH=.` so the repo root stays importable.