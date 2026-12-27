# Review & Recommendations: `ft4` Full-Run Evaluation and `ft5` Simplification Plan

## Verdict: Approve the 3-Part Simplification Plan — After Fixing 1 Visual/Thermal Leak, 3 Code Traps, and Keeping Balancer Floors at `2.0`

The simplification strategy in `v11_simplification_plan_recovering_v7_level_divergence.md` is **much stronger and safer** than the evaluation report's suggestion to lower `floor_continuity` and `floor_windows` from `2.0` to `1.0`. However, inspecting `iter_005000.jpg`–`iter_015000.jpg`, `loss_history.csv`, `train_rans_temperature.py`, and `train_scalars_pinn.py` uncovers **one visible physical defect in the `ft4` temperature field** plus **three concrete code/CLI traps** in the simplification plan that should be addressed in `ft5` so you keep every structural gain while driving `A4` down cleanly.

---

## 1. Evaluation of `EVAL_2026-12-25_RANS_V11_FT4_FULL_RUN.md` & the `ft4` Artefacts

### 1.1 What `ft4` Proved (and Why We Must Keep It)
* **Structural shut-window sealing (`FluidMask`) is a decisive win:** Shut-window velocity leakage is `0.000%` identically at `4k`, `8k`, and `16k` across every partial-open and single-window case (`17.48% → 0.000%`), open-pane delivery holds `0.924–1.024` (`0.983` on `single_window2_mu0.3`), `A9 = 1.0013`, and the two sparse-corner divergences reached series bests (`single_window2` `1.465`, `half_open` `0.884`).
* **Downstream scalar PINN handoff (`train_scalars_pinn.py`) is 100% compatible:** `FrozenFlowBackbone` loads `mask_module` via `load_checkpoint()` (which restores `inlet_low`/`inlet_high`) and calls `evaluate_flow()`. Because shut windows now return exact `u_flow_ms = 0` and `nu_t = 0`, `window_scalar_residual()` in `train_scalars_pinn.py` automatically collapses to an exact zero-flux Neumann boundary condition on shut windows instead of injecting phantom outdoor $C_{\text{amb}}, x_{\text{in}}, T_{\text{in}}$ through an `8–17%` flow leak.

### 1.2 Why the Simplification Plan's Diagnosis Beats `EVAL` Rec 2 (Lowering Floors to `1.0`)
`EVAL_2026-12-25_RANS_V11_FT4_FULL_RUN.md` notes that `continuity` reached `57.7%` weighted share (`w_continuity = 2.0` on 26/34 CSV rows) while audit `A4` stayed flat (`0.5501 → 0.5580 → 0.5466`), triggering the old rule to lower `floor_continuity` and `floor_windows` to `1.0`. **Do not lower the floors to `1.0` yet:**
1. **Why `continuity` hit `57.7%` in `loss_history.csv`:** Inspecting `loss_history.csv` confirms the simplification plan's exact mechanism:
   * At step `1`, `L_continuity` was `3.12e-3`. At step `1,000` (first RAR refresh), it jumped to `5.77e-3`, peaked at **`9.89e-3` at step `7,500`** (7 RAR refreshes packing `1,320` persistent anchors into the steep `0.12 m` $\nabla\ell \cdot \mathbf{u}_{\text{raw}}$ rind in front of newly sealed shut windows), spiked again to **`8.68e-3` at step `8,001`** (Stage-2 `3e-5 → 1e-4` reheat + fresh RAR refresh), and climbed back to `9.54e-3` at step `12,000` before settling at `4.26e-3`.
   * Meanwhile, unbounded `clamp(mu_mean, 0.10) / 0.5` gave `25.0×` squared weight to low-flow/single-window rows and only **`0.25×`–`0.69×`** to `all_open` $\mu \in [0.6, 1.0]$ (including the audit probe $\mu = 0.7$, which received only **`0.51×`** squared weight!).
2. **What lowering `floor_continuity` to `1.0` would actually do:** Halving `w_continuity` while leaving `25×` sparse-row weighting and RAR rind-packing intact would **reduce** continuity gradient on $\mu \ge 0.5$ even further (making audit `A4` worse, not better). Bounding `interior_continuity_scale` to `[0.25, 0.50]` and turning off persistent RAR in `--fine-only` directly deflates `L_continuity` back below `45%` share *while multiplying mid/high-speed continuity gradients by `1.4×–4.0×`*.

### 1.3 Critical Finding from `iter_005000.jpg`–`iter_015000.jpg`: Ghost Cold Plumes in Front of Shut Windows!
Look closely at the **middle bottom panel (`window 2 only 0.80`, temperature `[C]`)** across all three progress images (`iter_005000.jpg`, `iter_010000.jpg`, `iter_015000.jpg`):
* In the **top middle panel (speed)**, the structural `FluidMask` seal works as designed: only `window 2` ($x \approx 5.1\text{ m}$) blows a green jet into the room, and the other 5 active windows (`1, 3, 4, 5, 6`) have **zero velocity**.
* In the **bottom middle panel (temperature)**, however, **large blue `16–18 °C` cold lobes still protrude `2–4 m` into the `22 °C` room in front of shut windows `3, 4, 5, and 6`!**
* **Why this happens physically and mathematically:**
  1. In `evaluate()`, velocity `uvw` is multiplied by `ell = FluidMask(...)`, which is `0` on shut windows. Temperature `theta = theta_room + dtheta_in * mix` is **not** multiplied by `ell` (because walls and shut windows sit at `theta_room`, which means **`mix` should be `0` on shut windows!**).
  2. When window $k$ is shut ($\mu_k = 0$), $\mathbf{u} = \mathbf{0}$ and $\nu_t = 0$ on and near the shut pane, so thermal diffusivity drops to molecular laminar air ($\alpha_{\text{eff}} = \frac{1}{\text{Re}_0 \text{Pr}} \approx 2.2\times 10^{-7}$!). With $\mathbf{u} \approx \mathbf{0}$ and $\alpha_{\text{eff}} \approx 2.2\times 10^{-7}$, the interior `energy_residual` ($\mathbf{u}\cdot\nabla\theta - \nabla\cdot(\alpha_{\text{eff}}\nabla\theta)$) near a stagnant shut window is **`~10⁻¹⁰` regardless of what stagnant temperature lobe sits 20 cm off the glass!**
  3. Worse: look at `loss_history.csv` at step `16,000` — `L_windows_t` jumped **10×** in Stage 2 (`6.17e-5` at step `8,000` $\to$ **`5.23e-4` at step `16,000`**, `8.5%` of total weighted loss, `w_windows_t = 2.424`)! Because `temperature` MLP sees spatial RFFs across the whole window wall, `window_2` opening to `0.8` bleeds `mix > 0` onto neighboring shut windows `3–6` and into the stagnant pocket in front of them, fighting `windows_t` on the pane while `energy` has zero diffusive authority (`2.2e-7`) to erase the ghost cold blob 20 cm inside the room!
* **How to check/fix this cleanly (Zero `MODEL_ARCH` break):**
  * Notice that on any shut window ($\mu_k = 0$) **and** on `closed_windows`, `windows_t` and `walls_t` both ask for $\theta = \theta_{\text{room}}$, which corresponds to **`mix == 0`**. (Open windows ask for `mix = frame` at the sash, tapering to `0` at the frame edge!)
  * You do **not** want `ell_wall` to zero `theta - theta_room` on interior room walls (`walls_t` is soft/Dirichlet $\theta_{\text{room}}$, and near interior walls jets cool the wall boundary layer), **or** if `walls_t` *is* Dirichlet $\theta = \theta_{\text{room}}$ (`residuals["walls_t"] = wall_field.theta - wall_field.theta_room`!), wait: in `train_rans_temperature.py`, **every solid wall, every closed end pane, AND every shut active window ($\mu_k = 0$) has target $\theta = \theta_{\text{room}}$**, while every open door (`door_0`, `door_1`) has `ell = 1` (`d_wall` cut open) and homogeneous Neumann $\partial\theta/\partial n = 0$!
  * Wait — if you don't want to change the `theta` ansatz on warm-started `ft4` weights (multiplying `mix` by a shut-window mask mid-chain would alter `theta` near walls unless restricted strictly to shut window pockets), you can apply a **local shut-inlet thermal mask** $m_{\text{shut}}(\mathbf{x}, \boldsymbol{\mu}) = \prod_{k=1}^6 \tanh\!\Big(\frac{(1 - g_k)\,d_{\text{rect}, k}(\mathbf{x}) + g_k\,\delta_T}{\delta_T}\Big)$ (with $\delta_T \approx 0.15\text{ m}$) to `(theta - theta_room)` inside `evaluate()`, **or** keep `theta` untouched for `ft5` if airflow (`u, nu_t`) for `train_scalars_pinn.py` is the primary deliverable (since `train_scalars_pinn.py` only queries `u_flow_ms`, `nu_t`, and `shear_z2` from `FrozenFlowBackbone`, **never** `field.theta`, and `encode()` is 100% blind to `theta`!).
  * **Recommendation on the ghost cold lobes:**
    1. Because `FourierMLP.encode()` only takes `(x~, y~, z~, mu_1..mu_6)` and `buoyancy_vel` is ~`1e-4` (`A13` null), those stagnant `theta` lobes in front of shut windows `3–6` **do not affect `uvw` or `train_scalars_pinn.py`**, *except* that `L_windows_t` fighting them ate **`8.5%` (`1.9% -> 8.5%`) of the total gradient budget** at step `16,000`!
    2. Multiplying `(theta - theta_room)` in `evaluate()` by a shut-inlet-only mask `shut_thermal_mask` (which is `0.0` on any shut active inlet $\mu_k = 0$, rises over `0.12 m`, and is identically `1.0` everywhere else in the room and on all open inlets $\mu_k \ge 0.01$) structurally zeroes `windows_t` on shut windows (`L_windows_t` drops ~5×, freeing that `8.5%` gradient share back to `continuity` and `momentum`) and eliminates the boundary source of the ghost cold plumes without touching `MODEL_ARCH` or `load_state_dict`! (See Recommendation 2 below for the 6-line optional mask.)

---

## 2. Four Concrete Fixes Needed in the `ft5` Simplification Plan

Checking Phases 1–4 of `v11_simplification_plan_recovering_v7_level_divergence.md` against `train_rans_temperature.py` reveals four specific bugs/omissions to fix before coding:

### Fix 1 — CLI & Test Breakage When Collapsing `--fine-only` to 1 Stage (Phase 2)
* **Issue 1 (`--max-iters 4000` vs `--audit-every 2000`):** Look at `Step 1` of the plan:
  ```bash
  --fine-only --max-iters 4000 --audit-every 2000
  ```
  This works cleanly (`1 × 4,000 = 4,000` steps, audits at `2,000` and `4,000`), **provided** `plan_stages()` sets `lengths = [cfg.max_iters]` (length 1) when `cfg.fine_only` is `True`.
* **Issue 2 (`parse_args` & `warm_start_defaults` dead flags):** Currently `parse_args()` defines `--lr-stage3` and `--stage-polish`, and `validate_resume_schedule()` checks `("stage_polish", int)` and `("lr_stage3", float)` unconditionally (`lines 2012–2016` of `train_rans_temperature.py`)!
  * If you delete `FINE_ONLY_LR_STAGE3` and `FINE_ONLY_STAGE_POLISH` in `warm_start_defaults()` without moving `("stage_polish", int)` and `("lr_stage3", float)` into the `if not saved_fine_only:` block of `validate_resume_schedule()`, resuming a single-stage `--fine-only` run can trip false mismatches on unused Stage-3 fields.
  * Keep `--lr-stage3` and `--stage-polish` in `parse_args()` (they are still used by 3-stage from-scratch runs!), and in `validate_resume_schedule()` move `("stage_polish", int)` and `("lr_stage3", float)` inside `if not saved_fine_only:`.
  * Also check existing tests in `tests/test_rans_temperature_training.py` that pass `--fine-only --lr-stage3 ... --stage-polish ...`: update those tests cleanly so none silently pass dead flags.

### Fix 2 — `window_velocity_scale` Signature & Open-Pane Parity Interaction with `[0.25, 0.50]` Clamp (Phase 1)
* **Math check on `single_window2_mu0.3` delivery (`0.983` $\to$ don't let it slip below `0.90`!):**
  Let's check the exact squared weight on `single_window2_mu0.3` ($\mu_2 = 0.30$, $\mu_{\text{mean}} = 0.05$, $f_{\text{open}} = 1/6$) when `CONTINUITY_MU_MEAN_FLOOR` is raised from `0.10` to `0.25`:
  * Under `ft4` (`floor = 0.10`): `interior_continuity_scale` $= 0.10 / 0.50 = 0.20$ (`25.0×` squared weight). With `open_frac.sqrt()` ($\sqrt{1/6}$), the single open pane got $25.0 \times 6 = 150\times$ per-point weight (`25.0×` row-mean weight), achieving **`0.9834` delivery**!
  * Under `ft5` (`floor = 0.25`): `interior_continuity_scale` $= 0.25 / 0.50 = 0.50$ (`4.0×` squared weight — a `6.25×` reduction). With `open_frac.sqrt()`, the single open pane gets $4.0 \times 6 = 24.0\times$ per-point weight (`4.0×` row-mean weight).
  * Wait: on `single_window2_mu0.3`, the target velocity on the open pane is proportional to $\mu_2 = 0.30$ (not $\mu_{\text{mean}} = 0.05$!), so a `5%` relative error on $\mu_2 = 0.30$ has raw magnitude $(0.30 / 0.50)^2 = 0.36\times$ of a $\mu = 0.50$ error. Multiplied by the `4.0×` row-mean weight, a `5%` single-window delivery error actually carries **$0.36 \times 4.0 = 1.44\times$** *more* squared loss than a `5%` delivery error on `all_open_mu0.5` ($1.0 \times 1.0 = 1.0\times$)!
  * What about `all_open_mu0.1` ($\mu_k = 0.10$, $\mu_{\text{mean}} = 0.10$, $f_{\text{open}} = 1$)? A `5%` relative error has raw magnitude $(0.10 / 0.50)^2 = 0.04\times$; multiplied by `4.0×` (`floor = 0.25`), it gets $0.04 \times 4.0 = 0.16\times$ (`6.25×` weaker than $\mu = 0.50$, vs `1.0×` when `floor = 0.10`), while `flux_scale` (`Q_RATIO_FLOOR = 0.08`, `39×` squared) and `door_flux` still hold total `all_open_mu0.1` inflow tightly!
  * **Tweak to protect `all_open_mu0.1` delivery (`0.991` in `ft4`, `0.715` in Gen-1!):**
    Remember why Gen-1 failed `all_open_mu0.1` (`win/imp = 0.715`, `door/win = 1.349`): at $\mu = 0.1$, raw `windows` squared residual is `25×` smaller than at $\mu = 0.5$! If `window_velocity_scale` raises its floor from `0.10` to `0.25` alongside `interior_continuity_scale`, `all_open_mu0.1` loses **`6.25×`** of its inlet velocity BC weight (`25× → 4×`), risking a slide back toward `< 0.85` delivery while `door_flux` (`39×`) pulls `door/win > 1.15`!
  * **Simple 1-line safeguard:** Cap `interior_continuity_scale` at `[0.25, 0.50]` (`4×` max boost on interior PDE continuity, stopping sparse rows from eating `58%` of `L_continuity`), **while keeping `WINDOW_MU_MEAN_FLOOR = 0.15` (or `clamp(mu_max, 0.10, 0.50) / 0.5 * open_frac.sqrt()`) on `window_velocity_scale`!**
    Let's check `clamp(mu_max, 0.10, 0.50) / 0.5 * open_frac.sqrt()` on `window_velocity_scale`:
    * Every open window's target speed scales with **its own $\mu_k \sim \mu_{\max}$**, *not* $\mu_{\text{mean}}$!
    * At `all_open_mu0.1` ($\mu_{\max} = 0.10$, $f_{\text{open}} = 1$): scale $= 0.20$ (`25×` squared) $\implies$ a `5%` error has weight $0.04 \times 25 = \mathbf{1.0\times}$ (exact parity with $\mu = 0.5$, zero risk of `all_open_mu0.1` delivery regressing!).
    * At `all_open_mu0.5, 0.6, 1.0` ($\mu_{\max} \ge 0.50$, $f_{\text{open}} = 1$): scale $= 1.0$ (`1.0×` squared) — **4× stronger at $\mu = 1.0$**, fixing `window_2` at `all_open_mu1.0` (`0.924` $\to$ back into `0.95+`)!
    * At `single_window2_mu0.3` ($\mu_{\max} = 0.30$, $f_{\text{open}} = 1/6$): scale $= (0.30 / 0.50) \sqrt{1/6} = 0.60 \sqrt{1/6} = 0.245$ (`16.7×` per-point, `2.78×` row-mean) $\implies$ a `5%` error on $\mu_2 = 0.30$ has weight $0.36 \times 2.78 = \mathbf{1.0\times}$ (exact unit relative error parity with every other row, instead of `ft3`'s `150×` over-boost or `0.25`-floor mismatch!).
    * At `half_open_mu0.6` ($\mu_{\max} = 0.60 \to 0.50$, $f_{\text{open}} = 3/6$): scale $= 1.0 \sqrt{0.5} = 0.707$ (`2.0×` per-point, `1.0×` row-mean) — clean `1:1` parity!
    * **And it is STILL a 5-line function with `LOW_SPEED_SHUT_FLOOR` and `drive` deleted:**
      ```python
      WINDOW_SPEED_FLOOR = 0.10

      def window_velocity_scale(features: torch.Tensor) -> torch.Tensor:
          mu_block = features[:, 3:9]
          mu_max = mu_block.amax(dim=1, keepdim=True)
          open_frac = (
              (mu_block > 0.0).to(features.dtype).mean(dim=1, keepdim=True).clamp(min=1.0 / 6.0)
          )
          scale = (
              torch.clamp(mu_max, min=WINDOW_SPEED_FLOOR, max=MOMENTUM_FORCE_SCALE_REF_MU)
              / MOMENTUM_FORCE_SCALE_REF_MU
          ) * open_frac.sqrt()
          return torch.where(mu_max > 0.0, scale, torch.ones_like(scale)).detach()
      ```
    Compare the two: `L_windows` was only `14.0%` of total loss at the end of `ft4` (not the `57.7%` problem — `L_continuity` was!), and keeping `WINDOW_SPEED_FLOOR = 0.10` on `mu_max` guarantees `all_open_mu0.1` (`0.991`), `single_window2_mu0.3` (`0.983`), and `all_open_mu1.0` (`0.924 → ~0.96`, boosted `4×` by the `max=0.50` cap!) all stay rock-solid while `interior_continuity_scale` (`clamp(mu_mean, 0.25, 0.50) / 0.5`) frees bulk continuity!

### Fix 3 — Also Cap `mass_balance_scale` at `max = 1.0` ($\mu \ge 0.5$)
* Look at `mass_balance_scale()` (`line 1806` of `train_rans_temperature.py`):
  ```python
  ratio = torch.clamp(q_ratio.detach(), min=float(floor)) / MOMENTUM_FORCE_SCALE_REF_MU
  ```
* At `all_open_mu1.0`, $q_{\text{in}} / q_{\text{ref}} \approx 0.87$, so `ratio = 0.87 / 0.50 = 1.74` — weakening `flux`, `door_flux`, and `slab_flux` by **`3.0×`** at $\mu = 1.0$ (which is why `window_2` at `all_open_mu1.0` was the single pane out of all 39 to slip to `0.9240`!).
* Clamping `max=MOMENTUM_FORCE_SCALE_REF_MU` (`0.50`) in `mass_balance_scale` (`torch.clamp(q_ratio.detach(), min=float(floor), max=MOMENTUM_FORCE_SCALE_REF_MU) / MOMENTUM_FORCE_SCALE_REF_MU`) gives `scale = 1.0` for all $q_{\text{ratio}} \ge 0.50$, matching `interior_continuity_scale` and `window_velocity_scale` so high-speed rows ($\mu \in [0.6, 1.0]$) are never penalized relative to v7.

### Fix 4 — Dead Helper Cleanup (`rar_scoring_cases`) & Step-2 Warm-Start Rate
1. **Do not break `rar_scoring_cases` tests:** Turning off `rar=False` in `plan_stages()` for `cfg.fine_only` leaves `rar=True` for from-scratch Stages 2 & 3, so `rar_scoring_cases()` stays tested and functional without dead code, while `--fine-only` skips all 16 RAR refreshes cleanly.
2. **Step-2 Warm-Start Rate If Continuing From `ft5_calib`:**
   * In `Step 1`, `ft5_calib` runs `4,000` steps of a single cosine from `1e-4 → 1.5e-5`.
   * In `Step 2`, if `ft5` (`16,000` steps) warm-starts from `ft5_calib/model_final.pth` at `1e-4`, `1e-4` is gentle enough that it will not cause the `2e-4` shock seen in `ft4` Stage 1 — **or** even cleaner, once `ft5_calib` (`4k` steps from `ft4/model_final.pth`) passes the Go gate, **warm-start the full `16,000`-step `ft5` run directly from `ft4/model_final.pth`** (`1e-4 → 1.5e-5` in one unbroken 16k cosine, instead of `4k` rapid cosine + `16k` reheated cosine!).
   * Look at why warm-starting `ft5` (`16k`) from `ft4/model_final.pth` (or `--lr 8e-5` if starting from `ft5_calib/model_final.pth`) is better: `ft4/model_final.pth` *already* has the adapted structural shut-window mask (unlike `ft3_calib -> ft4_calib`), so `ft5_calib` (`4k`) is purely an objective test, and running one unbroken `16,000`-step cosine from `ft4/model_final.pth` (or `12,000` steps at `--lr 8e-5` from `ft5_calib`) avoids a second cosine restart and balancer `L_init` reset!

---

## 3. Summary of Recommended Changes for `ft5`

| Component | Proposed in Simplification Plan | Recommended Refinement | Why |
| --- | --- | --- | --- |
| **`interior_continuity_scale`** | `clamp(mu_mean, 0.25, 0.50) / 0.5` | **Adopt as written** | Restores `1.0×` v7 weight on all $\mu \ge 0.5$ (`4×` lift at $\mu = 1.0$, `1.96×` at audit $\mu = 0.7$) and caps sparse continuity boost at `4×` instead of `25×`. |
| **`window_velocity_scale`** | Reuse `interior_continuity_scale * sqrt(open_frac)` (`mu_mean` floor `0.25`) | Use **`clamp(mu_max, 0.10, 0.50) / 0.5 * sqrt(open_frac)`** (still 5 lines, `drive` & `LOW_SPEED_SHUT_FLOOR` deleted) | Open-window speed scales with $\mu_{\max}$, not $\mu_{\text{mean}}$; floor `0.10` protects `all_open_mu0.1` (`0.991` delivery) from losing `6.25×` BC weight, while cap `0.50` lifts `all_open_mu1.0` (`0.924` pane) by `4×`. |
| **`mass_balance_scale`** | Unchanged (`clamp(q_ratio, min=floor) / 0.5`) | Add upper cap **`max=0.50`** (`scale <= 1.0`) | Stops `flux`, `door_flux`, and `slab_flux` from weakening `3×` at `all_open_mu1.0` (`q_ratio ≈ 0.87`). |
| **Shut-window ghost cold plumes (`iter_015000.jpg`)** | Not addressed | Add 6-line **shut-inlet thermal gate** on `(theta - theta_room)` in `evaluate()` *(recommended)* | Eliminates unphysical `16 °C` cold plumes protruding from shut windows `3–6` in `window 2 only 0.80` and frees `L_windows_t`'s `8.5%` loss share. |
| **Single-stage RAR-free `--fine-only`** | 1 stage, `16,000` steps, `1e-4 → 1.5e-5`, `rar=False`, `audit_every=4000` | **Adopt**, plus guard `stage_polish`/`lr_stage3` inside `if not saved_fine_only:` in `validate_resume_schedule()` | Removes the mid-run reheat spike (`1.65e-2 → 2.38e-2`), removes RAR shut-rind outlier packing (`3.1e-3 → 9.9e-3`), and keeps `--resume` bug-free. |
| **Balancer floors (`2.0`)** | Keep `floor_continuity = 2.0`, `floor_windows = 2.0` | **Agree — keep at `2.0`** | Bounded continuity + `rar=False` will drop `continuity` share below `50%` naturally without starving $\mu \ge 0.5$ divergence. |

---

## 4. Exact Code Snippets for the Three Refinements

### A. Bounded Scales (`interior_continuity_scale`, `window_velocity_scale`, `mass_balance_scale`)

```python
CONTINUITY_MU_MEAN_FLOOR = 0.25  # [0.25, 0.50] -> 1.0x for mu_mean >= 0.5, max 4.0x squared at low flow
WINDOW_SPEED_FLOOR = 0.10  # [0.10, 0.50] on mu_max -> 1.0x for mu_max >= 0.5, 25x at all_open mu 0.1


def interior_continuity_scale(features: torch.Tensor) -> torch.Tensor:
    """(N, 1) detached per-row continuity divisor on mu_mean in [0.25, 0.50], 1.0 at mu >= 0.5 and mu = 0."""
    mu_max = features[:, 3:9].amax(dim=1, keepdim=True)
    mu_mean = features[:, 3:9].mean(dim=1, keepdim=True)
    scale = (
        torch.clamp(
            mu_mean, min=CONTINUITY_MU_MEAN_FLOOR, max=MOMENTUM_FORCE_SCALE_REF_MU
        )
        / MOMENTUM_FORCE_SCALE_REF_MU
    )
    return torch.where(mu_max > 0.0, scale, torch.ones_like(scale)).detach()


def window_velocity_scale(features: torch.Tensor) -> torch.Tensor:
    """(N, 1) detached divisor for open-window velocity BC (shut panes are structurally 0 in FluidMask)."""
    mu_block = features[:, 3:9]
    mu_max = mu_block.amax(dim=1, keepdim=True)
    open_frac = (
        (mu_block > 0.0)
        .to(features.dtype)
        .mean(dim=1, keepdim=True)
        .clamp(min=1.0 / 6.0)
    )
    scale = (
        torch.clamp(mu_max, min=WINDOW_SPEED_FLOOR, max=MOMENTUM_FORCE_SCALE_REF_MU)
        / MOMENTUM_FORCE_SCALE_REF_MU
    ) * open_frac.sqrt()
    return torch.where(mu_max > 0.0, scale, torch.ones_like(scale)).detach()


def mass_balance_scale(
    q_ratio: torch.Tensor, active: torch.Tensor, floor: float
) -> torch.Tensor:
    """(B,) detached per-row divisor for mass-balance residuals: clamp(q_in/q_ref, floor, 0.5)/0.5."""
    ratio = (
        torch.clamp(
            q_ratio.detach(), min=float(floor), max=MOMENTUM_FORCE_SCALE_REF_MU
        )
        / MOMENTUM_FORCE_SCALE_REF_MU
    )
    return torch.where(active, ratio, torch.ones_like(ratio))
```

### B. Optional Shut-Inlet Thermal Seal in `FluidMask` / `evaluate()` (Fixes Ghost Cold Plumes in `iter_015000.jpg`)

If you want `theta == theta_room` structurally on shut windows (`1, 3, 4, 5, 6` in the middle progress column) without affecting interior walls, doors, or `MODEL_ARCH`:

```python
    def shut_inlet_mask(
        self, coords: torch.Tensor, mu: torch.Tensor | None
    ) -> torch.Tensor:
        """(N, 1) smooth factor: 0 on any shut active inlet (mu_k = 0), 1 elsewhere and on open inlets."""
        inlet_low = _buffer(self, "inlet_low")
        n_inlets = int(inlet_low.shape[0])
        if n_inlets == 0 or mu is None:
            return torch.ones((coords.shape[0], 1), dtype=coords.dtype, device=coords.device)
        mu_rows = mu.to(device=coords.device, dtype=coords.dtype).reshape(-1, n_inlets)
        low = inlet_low.to(coords.dtype).unsqueeze(0)
        high = _buffer(self, "inlet_high").to(coords.dtype).unsqueeze(0)
        diff = coords.unsqueeze(1) - torch.minimum(
            torch.maximum(coords.unsqueeze(1), low), high
        )
        squared = (diff * diff).sum(dim=-1)
        each = torch.where(
            squared > 0.0, squared.clamp_min(1e-24).sqrt(), torch.zeros_like(squared)
        )
        gate = torch.tanh(mu_rows / INLET_MASK_DELTA)
        # At mu_k = 0: tanh(d_rect / delta_wall); at mu_k >= 0.01: 1.0 everywhere.
        per_inlet = (1.0 - gate) * torch.tanh(each / self.delta_wall) + gate
        return per_inlet.amin(dim=1, keepdim=True)
```
And in `evaluate()` (`1` line):
```python
    theta_room = linked[:, 10:11]
    theta = theta_room + mask_module.shut_inlet_mask(coords_m, linked[:, 3:9]) * (
        theta - theta_room
    )
```
* Preserves `A11 = 0` (convex interpolation toward `theta_room`, never overshoots bounds) and `A12 = 0` (`theta - theta_room == 0` identically when isothermal).
* Makes `window_thermal_residual` identically `0.0` on shut windows (just like `window_residual`), eliminating the `16 °C` ghost plumes on shut windows `3–6` and returning `L_windows_t`'s `8.5%` loss share to the flow equations.
* Requires zero changes to `FourierMLP` weights (`warm_start_from` loads `rans_v11_ft4/model_final.pth` directly).

### C. `validate_resume_schedule` Guard for Single-Stage `--fine-only`

```python
    checked: List[Tuple[str, type]] = [
        ("tag", str),
        ("stage_fine", int),
        ("max_iters", int),
        ("lr", float),
        ("points_per_slab", int),
    ]
    if not saved_fine_only:
        checked += [
            ("stage_coarse", int),
            ("stage_polish", int),
            ("lr_stage1", float),
            ("lr_stage3", float),
        ]
```

---

## 5. Recommended Execution Protocol

1. **4,000-Step Screen (`rans_v11_ft5_calib`, `~1.6 h` on M5):**
   ```bash
   caffeinate -i .venv/bin/python training/train_rans_temperature.py \
     --tag rans_v11_ft5_calib --device mps --no-terminal-images \
     --warm-start outputs/2026-12-24/rans_v11_ft4/model_final.pth \
     --fine-only --max-iters 4000 --audit-every 2000
   ```
   *(Use `outputs/2026-12-25/rans_v11_ft4/model_final.pth` on the M5 producing machine.)*
2. **Go / No-Go Check at `4,000` Steps:**
   * Audit `A4` ($\mu = 0.7$): **`≤ 0.515`** and strictly decreasing `0 → 2k → 4k` (broken out of the `0.546–0.558` plateau).
   * `all_open_mu0.5` / `mu0.6` `A4`: **`≤ 0.51`**.
   * `single_window2_mu0.3` / `half_open` `A4`: hold **`≤ 1.50`** / **`≤ 0.90`**.
   * `shut_abs_ratio`: **`0.000%`**, `inlet delivery range`: **`0.93–1.04`** (including `all_open_mu0.1` and `all_open_mu1.0`).
   * `continuity` weighted CSV share: **`< 50%`**.
   * Visual check on `progress/` (or `eval_rans_thermal.py` thermal sweep): if `shut_inlet_mask` is included, confirm the ghost cold lobes on shut windows `1, 3–6` in `window 2 only 0.80` are gone.
3. **Full `16,000`-Step Run (`rans_v11_ft5`, `~6.5 h`):**
   * If `ft5_calib` passes, launch the unbroken `16,000`-step single-stage cosine **directly from `rans_v11_ft4/model_final.pth`** (or `12,000` steps at `--lr 7.5e-5` from `rans_v11_ft5_calib/model_final.pth`) so you don't introduce a second cosine/balancer reset at step `4,000`.
4. **Escalation Rule (`v12` vs. Handing Off to `train_scalars_pinn.py`):**
   * Agree with Section 5 of the simplification plan: if `A4` drops into `0.42–0.46` and plateaus there while the `500`-point FD divergence sits around `~0.40–0.43`, the remaining `~0.06` autograd gap to v7 (`0.362`) is high-frequency $\sigma = 4.0$ RFF ringing in `du/dx`, **not** mass loss (`A1 = 0.988`, `A9 = 1.001`, `shut = 0.000%`). At that point, **hand `rans_v11_ft5/model_final.pth` straight to `train_scalars_pinn.py`** rather than spending another 12+ hours training `v12` from scratch unless `train_scalars_pinn.py`'s `S1–S6` audit exposes an advection issue.