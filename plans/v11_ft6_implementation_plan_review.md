# Review of `2026-12-25_164443-v11-ft5-wall-damped-energy-diffusivity.md`

## Verdict: Approved — Ready to Execute (4 Minor Corrections / Nits)

The plan is well-structured, verified against the actual `ft5_calib` checkpoint, and has **zero blocking code or math bugs**. Reusing `_effective_diffusivity(..., eps_u=ENERGY_EPS_U)` with `EDDY_EPS_U = 1e-3`, splitting the work into three revertible commits (diffusivity floor $\to$ velocity detach $\to$ local transport divisor), and running the `4,000`-step `rans_v11_ft6_calib` screen before the `16,000`-step `rans_v11_ft6` run are all strong improvements.

Apply the four small fixes below while executing.

---

## 1. Test-Count Arithmetic (`358`, Not `359`)

* **Where:** Verdict #9, Phase 3 (T3.2), Phase 5, and the Tests/Validation ledger.
* **Issue:** The plan adds **4** new tests, not `5`:
  * Phase 0 baseline: `354`
  * Phase 1: `+2` (`test_the_energy_diffusivity_takes_its_own_background_speed_floor`, `test_the_interior_energy_residual_uses_the_wall_damped_diffusivity`) $\to$ `356`
  * Phase 2: `+1` (`test_the_energy_residual_does_not_backpropagate_into_the_velocity_heads`) $\to$ `357`
  * Phase 3: `+1` (`test_energy_transport_scale_boosts_stagnant_points_and_leaves_jets_and_the_shut_row`; the second edit only patches an existing Phase 1 test) $\to$ **`358`**
* **Fix:** Expect **`358 passed`** at the end of Phase 3 and before launching Phase 5.

---

## 2. Three Minor Hygiene Nits (Non-Blocking)

1. **Constant placement (`ENERGY_TRANSPORT_REF_U` in T1.2 vs. T3.2):**
   * T1.2 (c) introduces `ENERGY_TRANSPORT_REF_U = 0.25` in Phase 1 (with a docstring referencing `energy_transport_scale`, which does not exist until Phase 3), and T3.2 places `def energy_transport_scale(...)` *above* `ENERGY_EPS_U`.
   * **Fix:** Keep `ENERGY_EPS_U` alone in Phase 1, and add `ENERGY_TRANSPORT_REF_U = 0.25` directly above `def energy_transport_scale(...)` in Phase 3 so each commit is self-contained and constants sit above the function that uses them.
2. **Explicit `.detach()` on `energy_transport_scale` return (T3.2):**
   * `energy_transport_scale()` detaches `uvw`, which is sufficient when `features.requires_grad` is `False`, but adding `.detach()` on the returned `torch.where(...)` matches `interior_continuity_scale`, `window_velocity_scale`, and `window_thermal_scale` defensively.
3. **Checkpoint path in Phase 5 / Phase 6 commands:**
   * The launch commands point to `outputs/2026-12-24/rans_v11_ft4/model_final.pth` (the synced local checkout path). If launching on the M5 training machine where `ft4` was produced, use `outputs/2026-12-25/rans_v11_ft4/model_final.pth`, and replace `2026-12-25` in the post-run eval commands with `<date>` if the run crosses midnight.

---

## 3. Execution Sign-Off

Proceed through Phases 0–5 as written (expecting `358 passed` after Phase 3). If `rans_v11_ft6_calib` clears the Phase 5 gate table (shut windows `1, 3, 4, 5, 6` rising to $\ge 19.5\ ^\circ\text{C}$ at `1.0–2.0 m` while `A4 <= 0.47`, `fd_probe <= 0.43`, and `A14 >= 0.145`), launch the `16,000`-step `rans_v11_ft6` run from `ft4/model_final.pth`.