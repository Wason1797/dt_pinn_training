# Do We Still Need Plan v2? — Real Physics Defects vs. Audit Artifacts

Prepared 2026-12-13 against `training/rans_train.py` (`rans_train_7.py`) and the 20,000-step snapshot of `outputs/2026-12-12/rans_ns/`.

---

## 1. Direct Answer: Is the Plan Still Needed?

**Part A ("find the broken instrument") is NO LONGER NEEDED, because the boundary flux instrument is not broken — the 27% near-door mass loss is REAL.**

It is crucial to separate the **two** dimensional findings from our check:

1. **What WAS just a dimensional bug / unit illusion (No Physics Bug):**
   * **`L_flux = 5.8e-05` vs. `A1 = 0.7326`:** These two numbers do **not** contradict each other. `A1` is a dimensionless ratio ($Q_{\text{out}} / Q_{\text{in}} = 15.82 / 21.60 = 0.7326$), whereas `flux_residual` divides missing volume flow ($\Delta Q = 5.78\text{ m}^3/\text{s}$) by $U_{\text{ref}} L_{\text{ref}}^2 = 748.58\text{ m}^3/\text{s}$ and squares it: $(5.78 / 748.58)^2 = \mathbf{5.96 \times 10^{-5}}$. Both instruments measure the exact same **$5.8\text{ m}^3/\text{s}$ mass loss**!
   * **`A4_divergence_ratio = 31.40`:** `audit_field` multiplied an already-dimensionless divergence (`trace(jacobian)`) by `scales.l_ref` ($7.7355\text{ m}$) a second time. Dividing out that extra $7.7355$ gives **`A4_true = 4.06`**.

2. **What is STILL a genuine physical defect in the trained model (Why we still need fixes!):**
   * Even after dividing `31.40` by `7.7355`, **`A4_true = 4.06` is still ~40x–80x too high** (a truly divergence-free indoor flow should have `A4_true < 0.05–0.10`).
   * Your independent `.vtu` slice table (`Q(y)`) has **no dimensional bug at all**: it is measured directly in physical $\text{m}^3/\text{s}$, and it proves that while the bulk room ($y \in [2.07, 8.42]\text{ m}$) conserves $22.6\text{ m}^3/\text{s}$ to within $0.6\%$, **$6.8\text{ m}^3/\text{s}$ (30% of the air entering the windows) physically vanishes into negative divergence ($\nabla\cdot\mathbf{u} < 0$) in the final $2\text{ m}$ in front of the doors** ($22.65\text{ m}^3/\text{s}$ at $y = 2.07\text{ m} \to 19.43\text{ m}^3/\text{s}$ at $y = 0.32\text{ m} \to 15.82\text{ m}^3/\text{s}$ at the doors).

### Verdict on Plan v2 Components

| Plan v2 Section | Still Needed? | Why |
| :--- | :--- | :--- |
| **Part A (`flux_report` reconciliation)** | **DROP** (Optional debug tool only) | We already solved the reconciliation analytically: $(5.78 / 748.58)^2 = 5.96 \times 10^{-5} \approx 5.8 \times 10^{-5}$. Neither `A1` nor `flux_residual` has a measurement bug. |
| **Part B (`door_flux` normalized by `q_ref`)** | **YES — HIGHEST PRIORITY** | Because `L_flux` was not divided by `q_ref = 0.07048`, its gradient was **$201\times$ weaker** than `slab_flux` ($1 / 0.07048^2 = 201.3$). Normalizing door throughflow by `q_ref` is what forces the missing $5.8\text{ m}^3/\text{s}$ out through the doors! |
| **Part D (Full-room jet reach + throat slab)** | **YES — HIGH PRIORITY** | Currently `JET_REACH = 5.0 m` stops at $y = 3.84\text{ m}$ and the last slab stops at $y = 0.45\text{ m}$ — leaving the exact $y \in [0.095, 2.0]\text{ m}$ doorway contraction zone starved of collocation and flux supervision. |
| **Audit `A4` & `A9` fix** | **YES — REQUIRED** | Remove the duplicate `scales.l_ref *` in `A4_divergence_ratio` so your thesis reports true dimensionless divergence (`4.06` $\to$ target `< 0.5`), and add `A9` (`Q_out / Q_imposed`). |
| **Part C (Time warp + `12k/5k/5k/8k` budget)** | **OPTIONAL / LOW PRIORITY** | The current run *already* achieved flat $22.6\text{ m}^3/\text{s}$ bulk flow and `A7 = 0.95` without time-warping. Only keep `TAU_WARP` if you care about transient accuracy during the first $15\text{ s}$ after a window opens; otherwise keep the schedule simple (or give extra steps to Stage 4's 6D $\boldsymbol{\mu}$ sweep!). |

---

## 2. The 4 Areas We Actually Need to Fix

Instead of a 4-part exploratory plan, you only need **four targeted, surgical fixes** in `training/rans_train.py` (wait until your current `PID 95654` run finishes its remaining ~6,500 steps so you have a complete 30,000-step archive first!).

### Fix 1: Fix the `201x` Door-Flux Gradient Weakness (Normalize `flux` by `q_ref`, or Add `door_flux`)

**Why the last 2 meters lost 27% of the air:**
At the doors, the cross-section contracts $11:1$ (from $46.72\text{ m}^2$ room cross-section down to $4.22\text{ m}^2$ total doorway area), requiring air to accelerate from $0.48\text{ m/s}$ to $5.36\text{ m/s}$.
* Up to $y = 0.45\text{ m}$, `slab_flux` enforced conservation divided by `q_ref = 0.07048` (weight `3.0`, effective scale $3.0 / 0.07048^2 \approx \mathbf{604}$).
* At the doors ($y = 0.095\text{ m}$), `flux_residual` was **unnormalized** (weight `3.0`, effective scale $\mathbf{3.0}$ — **$201\times$ weaker**!). So between $y = 0.45\text{ m}$ and $y = 0.095\text{ m}$, the optimizer let $27\%$ of the mass vanish into divergence rather than pay the momentum/traction cost of accelerating through the doors.

**Cleanest Implementation (No redundant loss keys):**
* Keep `flux_residual()`'s standalone function signature unchanged so existing unit tests (`Test 6`) stay green, **and** add `door_throughflow` (`door_flux`, normalized by `q_ref`, with `floor_door_flux = 3.0` and `floor_flux = 0.0`):
  $$R_{\text{door\_flux}}^{(b)} = \frac{\sum_{j=1}^2 \tilde{A}_{\text{door},j}\,\overline{(\tilde{\mathbf{u}}\cdot\hat{\mathbf{n}}_{\text{out},j})}_b - q_{\text{in}}^{(b)}}{q_{\text{ref}}}$$
* **Checklist so `door_flux` actually trains (catching the 2 bugs in Plan v2 Task B3):**
  1. Hoist `tau_b = batch.windows[:, 0, 0, 3]` and `ramp_b` (`(B,)` shape!) above `door_flux` and pass `ramp_b` (NOT `(N, 1)` `ramp`) to `window_inflow(batch, scales, frame, ramp_b)`.
  2. Add `if "door_flux" in residuals: losses["door_flux"] = residuals["door_flux"].pow(2).mean()` inside **`scalar_losses()`** (omitting this leaves `door_flux` with zero gradient!).
  3. Add `"door_flux"` to `LossKey`, `LOSS_KEYS`, `Residuals`, `ScalarLosses`, `StepRow`, `floors` (`floor_door_flux = 3.0`, `floor_flux = 0.0`), and the 10-step `log.info` line.

---

### Fix 2: Pin the Final 45 cm Throat (`y = 0.24 m` Slab + Full-Room Collocation Reach)

**Why:**
Your `Q(y)` table pinpoints exactly where mass disappears:
* `y = 2.07 m -> 0.48 m`: loses $2.28\text{ m}^3/\text{s}$ (where `JET_REACH = 5.0 m` had zero jet points, because $8.836 - 5.0 = 3.836\text{ m}$).
* `y = 0.48 m -> 0.095 m`: loses **$4.55\text{ m}^3/\text{s}$** (downstream of the last slab at `y = 0.45 m`!).

**Two small edits:**
1. **Add a 6th slab plane at `y = 0.24 m`:**
   Change `SLAB_POSITIONS_Y` from `(7.5, 5.5, 3.5, 1.5, 0.45)` to:
   ```python
   SLAB_POSITIONS_Y: Tuple[float, ...] = (7.5, 5.5, 3.5, 1.5, 0.45, 0.24)
   ```
   On the `192x128x64` grid (`origin_y = -0.471 m`, `dy = 0.0794 m`), `y = 0.24 m` snaps cleanly to grid plane `j = 9` (`y = 0.244 m`), putting an $\mathcal{O}(1)$ conservation plane right inside the final $35\text{ cm}$ doorway acceleration throat.
2. **Extend `jets()` reach to the door wall & boost door-throat collocation:**
   * Measure `reach` from the actual window plane (`inlet_y = max(p.plane for p in geometry.inlets)` = `8.836 m`) down to `ys[occupied].min()` (`0.085 m`) $\implies$ `reach = 8.75 m` (measuring from `ys[occupied].max() = 9.058 m` overshoots the $-y$ wall by $14\text{ cm}$).
   * Shift `sample_interior` `mix` from `(0.45, 0.30, 0.15, 0.10)` to **`(0.30, 0.35, 0.25, 0.10)`** (`bulk, jet, door, edge`). Giving `door` (`r = 3 m` hemisphere around both doors) **25%** of interior PDE points directly concentrates `continuity` ($\nabla\cdot\mathbf{u} = 0$, weight floor `5.0`) in the $y < 3\text{ m}$ contraction zone where all $6.8\text{ m}^3/\text{s}$ of divergence loss occurred!

---

### Fix 3: Fix the Double-`L_ref` Dimensional Bug in Audit `A4` (and Add `A9`)

**Why:**
In `audit_field()` (`:2769-2775`), `busy.jacobian` is **already** $\partial \tilde{u}_i / \partial \tilde{x}_j = \frac{L_{\text{ref}}}{U_{\text{ref}}} \frac{\partial u_i}{\partial x_j}$, and `speed` is $\Vert\tilde{\mathbf{u}}\Vert = \frac{\Vert\mathbf{u}\Vert}{U_{\text{ref}}}$. Multiplying their ratio by `scales.l_ref` multiplied by $7.7355\text{ m}$ twice!

**Edit in `audit_field()`:**
```python
    # ---- A4 divergence, normalised by ||u|| / L_ref (dimensionless)
    busy = field_at(
        interior_points, np.full((samples, 6), 0.7), 1.0, need_jacobian=True
    )
    divergence = busy.jacobian.diagonal(dim1=1, dim2=2).sum(dim=1).abs().mean()
    speed = busy.uvw.norm(dim=1).mean()
    # Both `divergence` (d u_tilde / d x_tilde) and `speed` (u_tilde) are already non-dimensionalised
    # by U_ref and L_ref, so their ratio IS L_ref * mean|div u| / mean||u|| with no extra l_ref factor.
    numbers["A4_divergence_ratio"] = float(
        (divergence / speed.clamp(min=1e-12)).detach().cpu()
    )
```
And add `A9_door_throughflow_ratio` (`outflow / imposed_inflow` at $\mu = 0.5$) to `audit_field`, `AuditNumbers`, `return AuditNumbers(...)`, and `summarise_audit()` so you track both `Q_out / Q_in_measured` (`A1`) and `Q_out / Q_in_imposed` (`A9`).

---

### Fix 4: Stage Budget & Time Sampling — Wait for the 30,000-Step Audit of `rans_ns` First!

Before changing `10k/6k/6k/8k` to `12k/5k/5k/8k`:
* Look at what your in-flight run (`PID 95654`) already accomplished by step `20,000` (end of transient stages):
  * Window inlets reached **`A7 = 0.949`** (within 5% of target).
  * Bulk room throughflow (`y = 2.07 .. 8.42 m`) reached **`22.65 m³/s`**, flat to **`0.6%`**.
* That proves **Window 1 (`10,000` steps) did NOT fail to spin up the room!** The room filled properly; the only reason air disappeared near `y = 0` was the $201\times$ weaker door flux loss (Fix 1) and sparse near-door collocation (Fix 2).
* Meanwhile, **Stage 4 (`8,000` steps)** is the *only* stage that teaches the network the 6D parameter space $\boldsymbol{\mu} \in [0, 1]^6$ (`A6` sensitivity and `A8` door split). When `PID 95654` finishes step `30,000` in ~8 hours, inspect `audit_030000.json`:
  * If `A6_sensitivity_min` is `< 0.85` at step `30,000`, **do not move steps into Window 1** — keep `10k/5k/5k/10k` (moving 2,000 steps into **Stage 4**, not Window 1!).
  * Adding `warped_tau` (`TAU_WARP = (1.0, 2.0, 3.0)`, applied to `tau_interior`, `tau_window`, **and** `closed_tau`) is safe, zero-cost, and mathematically sound (no PDE chain-rule change needed because `tau` is the autograd leaf), so you can keep `warped_tau` while deciding the stage split from `audit_030000.json`.

---

## 3. Recommended Execution Order

1. **Let `PID 95654` finish step `30,000` untouched** (~8 hours remaining) and read `audit_030000.json` (remembering to divide its reported `A4` by `7.7355` when reading it).
2. **Apply Fix 1 (`door_flux` + `scalar_losses` + `ramp_b`)**, **Fix 2 (`y = 0.24 m` slab + `8.75 m` jet reach + `25%` door mix)**, and **Fix 3 (`A4` dimensional fix + `A9`)**.
3. **Apply `warped_tau` (Part C1–C2)** including `closed_tau`, and set Stage 4's step count (`8k` vs `10k`) based on whether `A6` converged in `audit_030000.json`.
4. Run `pytest`, `--smoke`, and launch `--tag rans_ns2`.