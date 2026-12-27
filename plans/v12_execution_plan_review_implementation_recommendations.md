# Review & Implementation Recommendations for `2026-12-26_141820-v12-decoupled-6ch-thermal-head.md`

**Verdict: Ready to implement after patching two one-line crash bugs below.**  
All 31 line anchors, parameter counts (`628,622`), math invariants (`ENERGY_TRANSPORT_RATIO = 5.0`, `0.1032` step-0 all-open mix, `12.0` floor sum), and the test ledger (`358 -> 357 -> 359 -> 362 -> 365`) are verified against `training/train_rans_temperature.py` at HEAD `9b9fb14`.

---

## 1. Two Crash Bugs to Patch Before Coding

### Fix 1 — `NameError` on Module Import (Phase 2, T2.2 b)
* **Issue:** `class Stage` is defined at `L3416`, while `ENERGY_EPS_U` sits `636` lines below at `L4052`. Even with `from __future__ import annotations`, dataclass default values are evaluated at class-definition time, so `energy_eps_u: float = ENERGY_EPS_U` inside `Stage` will raise `NameError` on import.
* **Fix:**
  1. Move `ENERGY_EPS_U = 0.02`, `ENERGY_EPS_U_STAGES = (0.05, 0.025, 0.015)`, `FINE_ONLY_ENERGY_EPS_U = 0.015`, and `ENERGY_TRANSPORT_RATIO = 5.0` **above `class Stage`** (either next to `EDDY_EPS_U` at `~L2965` or with the top-level constants at `L50–80`).
  2. Append `energy_eps_u: float = ENERGY_EPS_U` at the **end** of `Stage` (after `eta_min`, rather than after `nu_floor`) so any positional `Stage(...)` calls cannot shift arguments.

### Fix 2 — `AttributeError` at Step 1 of `main()` (Phase 3, T3.2 c)
* **Issue:** `main()` checks `if balancer.enabled:` on every training iteration (`L6618`), but `SplitLossBalancer.__init__` forwards `enabled` to `self.groups` without binding `self.enabled` on `SplitLossBalancer` itself. Both `--smoke` and training will fail on step 1.
* **Fix:** Add `self.enabled = bool(enabled)` inside `SplitLossBalancer.__init__`:
  ```python
  self.enabled = bool(enabled)
  ```

---

## 2. Two Small Execution Notes

1. **Broaden the Phase 5 grep sweep (T5.4):**
   * Change `training/train_rans_temperature.py` to `training/` in the T5.4 `grep -rn` command so `training/train_scalars_pinn.py` is also checked for stale `fourier_mlp_v11` / `636 169` references.
   * Keep any test fixture that intentionally uses `"fourier_mlp_v11_steady_msrff"` as an obsolete architecture string to verify checkpoint refusal.
2. **Run the optional Phase 4 screen (`1.7 h`) before Commit 4:**
   * Running `rans_v12_p1_screen` between Commits 3 and 4 directly validates whether removing `shut_inlet_mask` restores the `0.06–0.30 m` band to $\ge 20\ ^\circ\text{C}$ and lifts `A14 >= 0.150` on `rans_v11_fresh` before Commit 4 breaks `v11` warm-start compatibility.

---

## 3. Verified Clean (Implement As Written)

* **Commit 1:** Deleting `INLET_THERMAL_DELTA_M`, `shut_inlet_mask`, and `wall_distance_and_thermal_gate`, moving the distance body back into `wall_distance`, and restoring `balanced_window_weights` verbatim from `94bbf50^`.
* **Commit 2:** `ENERGY_EPS_U_STAGES = (0.05, 0.025, 0.015)` with `ENERGY_TRANSPORT_RATIO = 5.0` (preserves the `0.20` = `25x` squared standstill boost across all stages).
* **Commit 3:** `SplitLossBalancer` (`9` airflow + `3` thermal keys) paired with `FLOOR_ENERGY = 1.5` in the same commit so airflow softmax weights are never perturbed.
* **Commit 4:** Decoupled 6-channel `FourierMLP` (`628,622` trainable params, `MODEL_ARCH = "fourier_mlp_v12_steady_msrff"`), `thermal_mixing_fraction(...)`, `theta.detach()` in `momentum_residual`, `buoyancy_vel` kept at `4` outputs, and adding `"prod": "∏"` to `OPERATORS` in `docs/build_model_docs.py`.