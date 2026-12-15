# Technical Review & Final Pre-Execution Check: `2026-12-13_085235-rans-throat-doorflux-a4-v3.md`

Reviewed against `training/rans_train.py` (`rans_train_7.py`) and the 20,000-step diagnostic ledger.

---

## 1. Executive Summary & Sign-Off Verdict

**Verdict: APPROVED FOR EXECUTION — with 2 small code/typing fixes in `Task A3` & `Task B3` and 3 minor test/logging cleanups.**

`v3` is exceptionally crisp, disciplined, and physically well-founded:
* **No wasted exploratory churn:** Dropping `v2`'s `flux_report` hunt after proving analytically that $\sqrt{L_{\text{flux}}} \cdot U_{\text{ref}} L_{\text{ref}}^2 = 5.70\text{ m}^3/\text{s} \approx 5.78\text{ m}^3/\text{s}$ keeps the codebase clean and focused on the real defect.
* **Named-constant discipline (§ Quantities):** Defining every physical scale once from geometry (`L_REF`, `U_REF`, `FLUX_SCALE`, `Q_REF`, `DOOR_PLANE_Y`, `THROAT_DEPTH`, `INLET_PLANE_Y`, `JET_REACH`) eliminates magic numbers and rounding drift across docstrings, losses, and tests.
* **Exact root-cause targeting:** Combining `door_throughflow` (closing the $1 / Q_{\text{REF}}^2 = 199\times$ gradient gap at the doors), the 6th slab plane at `y = 0.2446 m` (`j = 9` inside the doorway contraction), full-room jet reach (`8.751 m`), `25%` door-throat interior PDE points (`(0.30, 0.35, 0.25, 0.10)`), and the corrected dimensionless `A4_FROM_JACOBIAN` directly attacks the $6.8\text{ m}^3/\text{s}$ near-door mass sink from both the boundary and the volume.
* **Evidence-gated Stage 4 budget (`Part D`):** Waiting for the in-flight run's `audit_030000.json` to choose between `10k/5k/5k/10k` (`A6_min < 0.85`) and `12k/5k/5k/8k` (`A6_min >= 0.85`) is the exact right call.

Below is the mathematical verification check, followed by **five concrete items** to catch while implementing `Parts A–C` so `uvx ty check` and `pytest` pass immediately without surprises.

---

## 2. Mathematical Soundness Audit

| Equation / Mechanism in `v3` | Math Verdict | Verification Notes |
| :--- | :--- | :--- |
| **`A4_FROM_JACOBIAN` (`Task A1`)** | **Exact** | `jacobian` is $\partial\tilde{u}_i/\partial\tilde{x}_j = \frac{L_{\text{ref}}}{U_{\text{ref}}}\frac{\partial u_i}{\partial x_j}$ and `uvw` is $\tilde{\mathbf{u}} = \mathbf{u}/U_{\text{ref}}$. Thus $\frac{\text{mean}|\text{tr}(J)|}{\text{mean}\|\tilde{\mathbf{u}}\|} = \frac{L_{\text{ref}}\,\text{mean}|\nabla\cdot\mathbf{u}|}{\text{mean}\|\mathbf{u}\|}$ is already dimensionless. On the test field $\tilde{\mathbf{u}} = (2, 0, 0)$ with artificially injected $J_{00} = 2$, $2 / 2 = 1.0$ pins the absence of `L_REF`. |
| **`A9_door_throughflow_ratio` (`Task A3`)** | **Exact** | Both `outflow` ($\sum_j A_{\text{door},j}\,\overline{\tilde{\mathbf{u}}\cdot\hat{\mathbf{n}}_{\text{out},j}}$) and `imposed` ($\sum_k A_{\text{win},k}\cdot 0.5\cdot \frac{U_{\max}}{U_{\text{ref}}}\,\overline{w}_{\text{frame},k}$) use dimensionless velocity $\tilde{\mathbf{u}}$ times physical $\text{m}^2$ area; the missing $U_{\text{ref}}$ cancels identically in `outflow / imposed`. Also satisfies the exact identity $A_9 = A_1 \cdot \overline{A}_7$ when all inlets have equal area (`0.7326 * 0.9490 = 0.6952`). |
| **`window_inflow` & `door_throughflow` (`Tasks B1–B2`)** | **Exact** | `q_in` has shape `(B,)`, `net_out` has shape `(B, 1)`, and `(net_out - q_in.reshape(-1, 1)) / float(q_ref)` produces `(B, 1)` dimensionless error in units of max plug inflow (`Q_REF = 0.07048`, $1/Q_{\text{REF}}^2 \approx 201$, or $0.07079$ depending on rounded vs exact `U_REF`—since `U_MAX / U_REF = A_OUT / A_IN`, notice the neat exact identity $Q_{\text{REF}} = \frac{A_{\text{OUT}}}{L_{\text{REF}}^2} = \frac{4.2176}{7.7355^2} = \mathbf{0.070484}$!). At $\boldsymbol{\mu} = \mathbf{0}$, `net_out = 0` and `q_in = 0`, so `0 / q_ref = 0` with no singularity. |
| **6th Throat Slab (`y = 0.2446 m`, `Task C1`)** | **Exact** | `0.0946 + 0.15 = 0.2446 m` snaps to grid index `j = 9` (`-0.471 + 9 * 0.0794 = 0.2436 m`), which lies strictly between the interior room and the door plane (`0.0946 m`). By the Divergence Theorem on the sub-volume bounded by $y = 0.2436\text{ m}$, solid walls ($\mathbf{u}=\mathbf{0}$), and the two doors ($y = 0.0946\text{ m}$), net $-v_y$ volume flux through $y = 0.2436\text{ m}$ equals net door outflow identically. |
| **Full-Room Jet Reach & Time Warp (`Tasks C2–C3`)** | **Exact** | Measuring `reach = inlet_y - ys[occupied].min()` from `patch.centre[1]` (`8.836 m`) prevents the `22 cm` reveal overshoot; warping `tau_interior`, `tau_window`, **and** `closed_tau` via `u ** power` keeps all transient terms synchronized in time while leaving $\frac{1}{\Delta\tau}\frac{\partial\tilde{\mathbf{u}}}{\partial\tau}$ unchanged because `tau` is detached as the autograd leaf in `evaluate()`. |

---

## 3. Five Concrete Items to Catch During Implementation

### 1. `Task B3` Missed Updating `LossKey` (`Literal[...]`) — Will Fail `uvx ty check`
In `Task B3` (`v3` steps 1–9), the plan updates `Residuals`, `ScalarLosses`, `LOSS_KEYS`, and `StepRow`, **but omits `LossKey = Literal[...]`** (defined right above `LOSS_KEYS` in `rans_train.py`, lines 1732–1743):
```python
LossKey = Literal[
    "momentum_x",
    "momentum_y",
    "momentum_z",
    "continuity",
    "windows",
    "doors",
    "flux",
    "slab_flux",
    "door_flux",   # <-- MUST add here too!
    "sealed",
    "ic",
]
```
Because `LOSS_KEYS: Tuple[LossKey, ...]` and `floors: Dict[LossKey, float]` are strictly checked against `LossKey`, omitting `"door_flux"` from `LossKey` will immediately fail `uvx ty check training/rans_train.py`.

---

### 2. `Task A3` Needs `summarise_audit()` Updated (Not Just `AuditNumbers`)
In `Task A3`, the plan says:
> *"Add `A9_door_throughflow_ratio: float` to `AuditNumbers`, to the `AuditNumbers(...)` constructor and to the compact writer."*

In `rans_train.py` (lines 2852–2874), the compact dictionary logged at every audit is **`summarise_audit(numbers: AuditNumbers) -> Dict[str, float]`** (while `_write_audit` dumps `dict(numbers)` to JSON). Make sure `"A9_door_throughflow_ratio": round(numbers["A9_door_throughflow_ratio"], 4)` is added inside **`summarise_audit()`** so `A9` prints in `launch.log` alongside `A1`–`A8` during the 30,000-step run.

---

### 3. `Task B3` Step 9 Log Label Clash (`door %.1e` Already Exists!)
Look at `Task B3` Step 9:
> *"9. The 10-step `log.info` line: add `door %.1e` beside `flux %.1e`."*

Check the existing 10-step `log.info` format string in `rans_train.py` (lines 3199–3203):
```python
"cont %.1e | win %.1e door %.1e seal %.1e flux %.1e slab %.1e ic %.1e | "
```
**`door %.1e` is ALREADY the label for `row.get("doors", 0.0)`** (the doorway traction BC loss)! Printing `door %.1e` twice in the same log line will make console logs ambiguous.
* **Recommendation:** Name the new log token **`dflux %.1e`** (passing `row.get("door_flux", 0.0)`) right after `slab %.1e`:
  ```python
  "cont %.1e | win %.1e door %.1e seal %.1e flux %.1e slab %.1e dflux %.1e ic %.1e | "
  ```
  (And check for `dflux` in `Task E3`'s smoke verification.)

---

### 4. Anchor All Edits by Function/Class Name, Not `v3` Line Numbers
Just as in `v2`, the line numbers cited in `v3` (e.g., `:2446`, `:2839`, `:3692`, `:3821`, `:4343`) are ~700–1,100 lines higher than the actual line numbers in `rans_train_7.py` (which is `3,310` lines total; e.g., `LOSS_KEYS` is at `:1746`, `boundary_residuals` is at `:2023`, `audit_field` is at `:2667`, `floors` is at `:3113`).
* **Recommendation:** Have the implementer locate every edit strictly by **symbol name** (`def audit_field`, `def boundary_residuals`, `def scalar_losses`, `LossKey`, `SLAB_POSITIONS_Y`, `def sample_interior`, `def make_batch`) rather than line offsets.

---

### 5. Two Small Naming & Test-Count Details (`A4_FROM_JACOBIAN` & Expected Test Count)
1. **Python Naming Style (`Task A1`):** `def A4_FROM_JACOBIAN(...)` uses `UPPER_SNAKE_CASE` (which Python/Ruff `N802` reserves for constants, whereas every other helper in `rans_train.py` uses `lower_snake_case` like `slab_flux_residual`, `wall_band_indices`, `quiescent_gate`). Even though `--select E4,E7,E9,F` won't flag `N802`, naming it `a4_from_jacobian` matches the rest of the file cleanly.
2. **Inconsistent Test Total in `v3` (`169` vs `165`):** `Task E2` states **`169 passed`** (159 + 10 new), while the `Tests / validation` section 30 lines below states **`165 passed`**. Trust `pytest`'s actual collected count (`>= 168`) and check `git diff tests/` to confirm every new test function starts with `test_`.
3. **Existing `A4` Unit Tests Check:** Search `tests/` (`grep -rn "A4_divergence_ratio" tests/`) before committing `Task A2`—if an older test in `tests/test_rans_audit_fixes.py` asserted `A4` with the old `scales.l_ref *` factor, update that expectation by `/ scales.l_ref` in the same commit.

---

## 4. Quick Implementation Checklist (For Today's Coding Pass)

- [ ] **Part A:** Add `a4_from_jacobian` (removing `scales.l_ref *`), wire into `audit_field`, and add `A9_door_throughflow_ratio` to `AuditNumbers`, `audit_field` (`return AuditNumbers(...)`), and `summarise_audit()`.
- [ ] **Part B:** Add `window_inflow` (passing 1D `ramp_b` of shape `(B,)`) and `door_throughflow`; add `"door_flux"` to **`LossKey`**, `LOSS_KEYS`, `Residuals`, `ScalarLosses`, `StepRow`, **`scalar_losses()`**, `RunConfig` (`floor_door_flux = 3.0`, `floor_flux = 0.0`), `floors`, and `log.info` (`dflux %.1e`).
- [ ] **Part C:** Add `0.2446` (`DOOR_PLANE_Y + THROAT_DEPTH`) to `SLAB_POSITIONS_Y` (updating the 5-plane shape assertion in `tests/` to 6); measure `reach` in `sample_interior` from `max(patch.centre[1])`; update `mix` default to `(0.30, 0.35, 0.25, 0.10)` (updating the 4 mix assertions in `tests/test_rans_sampling.py`); wire `warped_tau` into `tau_interior`, `tau_window`, **and** `closed_tau`.
- [ ] **Part D (Late Afternoon):** Wait for PID 95654 to write `audit_030000.json`, check `A6_sensitivity_min` against `0.85`, set `10k/5k/5k/10k` or `12k/5k/5k/8k`, run `Task E2`–`E3` gates, and launch `--tag rans_ns2`.