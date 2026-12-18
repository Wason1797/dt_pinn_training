# Implementation Plan Review & Recommendations

Review of `2026-12-17_140828-low-complexity-pinn-fixes.md` against `training/rans_train.py`, `training/train_rans_temperature.py`, and `training/train_scalars_pinn.py`.

Overall, the TDD structure, commit scoping, and named-constant discipline are solid. Address the **three high-priority physics/math bugs** and **five code/test gaps** below before starting Task 1.

---

## 1. High-Priority Math & Physics Fixes

### 1.1 Task 3: Fix `momentum_force_scale` reference scaling and floor

**Issue:** In `train_rans_temperature.py`, $u_{\max}/U_{\text{ref}} = 5.0 / 12.510 = 0.3997$, so peak inertia at $\mu = 1.0$ is $(0.3997)^2 = 0.160$. With `MOMENTUM_FORCE_SCALE_FLOOR = 0.04`:
- At $\mu = 0.5$, `inertia = 0.040` (already at the floor).
- At the A13 buoyancy probe ($\mu = 0.08$, $|\Delta\theta| = 0.5$), `inertia = 0.0010` and `buoyancy = 0.0488 * 0.5 = 0.0244`—**below the `0.04` floor**. Every row with $\mu \le 0.5$ gets the same divisor, giving the buoyancy row zero relative boost over a $\mu = 0.5$ jet.
- Dividing raw `mom` by `0.04..0.16` inflates `L_momentum_x/y/z` by **39× to 625×** relative to `continuity`, `windows`, `flux`, and `energy` (including a 625× boost on closed-room $\nabla p$ where $\mathbf{u} \equiv 0$).

**Fix:** Normalize relative to `ref_inertia = (scales.u_max / scales.u_ref) ** 2` ($\approx 0.160$) and lower the raw floor to `0.008` (relative floor `0.05`, max 20× residual boost):

```python
MOMENTUM_FORCE_SCALE_FLOOR = 0.008  # raw force units (~0.05 * ref_inertia)


def momentum_force_scale(
    features: torch.Tensor,
    scales: Scales,
    min_scale: float = MOMENTUM_FORCE_SCALE_FLOOR,
) -> torch.Tensor:
    """(N, 1) detached per-row force scale normalized to 1.0 at mu=1.0."""
    ref_inertia = (float(scales.u_max) / float(scales.u_ref)) ** 2
    mu_max = features[:, 4:10].amax(dim=1, keepdim=True)
    inertia = (mu_max**2) * ref_inertia
    buoyancy = float(scales.ri_0) * (features[:, 10:11] - features[:, 11:12]).abs()
    raw = torch.maximum(
        torch.maximum(inertia, buoyancy),
        torch.full_like(inertia, float(min_scale)),
    )
    return (raw / ref_inertia).detach()
```

- At $\mu = 1.0$: `scale = 1.0` (preserves existing loss balance).
- At $\mu = 0.5$: `scale = 0.25`.
- At A13 probe ($\mu = 0.08, |\Delta\theta| = 0.5$): `buoyancy = 0.0244 > 0.008`, giving `scale = 0.153` (6.5× residual / 43× squared boost over $\mu = 1.0$, and 2.7× over $\mu = 0.5$).
- **Update test:** In `test_momentum_force_scale_amplifies_low_speed_buoyancy`, assert `scale[0] > scale[1] > scale[2]` and `scale[2] == MOMENTUM_FORCE_SCALE_FLOOR / ref_inertia`.

---

### 1.2 Task 3 + Task 4: Ensure `isothermal_residual` supervises open-window flows

**Issue:** `sample_parameters` only sets `theta_in == theta_room` on the **all-closed anchor ($\mu = 0$)**. Open-window rows (`sobol`, `sparse`, `high`) sample `theta_in` and `theta_room` independently, so `|theta_in - theta_room| < 1e-6` practically never triggers on open windows. Audit **A12** measures isothermal deviation at **$\mu = 0.5$ (all windows open)**, where drift was 2× worse than in closed rooms.

**Fix:** In `sample_parameters()` (Task 4), make one open-window Sobol row isothermal whenever `n_sobol >= 2`:

```python
    if n_sobol >= 2:
        # Open-window isothermal anchor so isothermal_residual supervises A12 (mu > 0)
        sobol[0, 6] = sobol[0, 7]
```

- **Update test:** Add an assertion in `tests/test_equation_fixes.py` verifying that `sample_parameters(8, rng)` produces at least one row with `mu.sum() > 0` and `theta_in == theta_room`.

---

### 1.3 Task 7: Apply empty-room overshoot penalty to the room mean, and only when windows are open

**Issue:** Applying `F.relu(phi_lo - pred_bulk[:, field]) + F.relu(pred_bulk[:, field] - phi_hi)` pointwise against `phi0_mean = setup.coefficients[index, field, 0]` has two flaws:
1. Spatially non-uniform ICs (gradients + Gaussian blobs up to ±80 ppm / ±0.8 °C) legitimately lie on both sides of `phi0_mean` at $\tau \approx 0$. Pointwise clipping chops off one side of the distribution and biases the conserved room mean.
2. On the closed empty-room anchor (row 0, $\mu = 0$), `phi_in` is physically decoupled from the room and should not define the bound.

**Fix:** Penalize `room_mean_phi[field]` (already computed in `compute_loss_terms`) and guard with `float(q_in_g) > 0.0`:

```python
            penalty = residual_glob.abs().mean()
            if float(setup.n_people[index]) == EMPTY_ROOM_PEOPLE and float(q_in_g) > 0.0:
                phi0_mean = setup.coefficients[index, field, 0]
                phi_lo = torch.minimum(phi0_mean, phi_in_all[field][index])
                phi_hi = torch.maximum(phi0_mean, phi_in_all[field][index])
                penalty = penalty + (
                    F.relu(phi_lo - room_mean_phi[field])
                    + F.relu(room_mean_phi[field] - phi_hi)
                ) / float(FIELD_DELTAS[field])
            collected[key].append(penalty)
```

---

## 2. Code & Test Gaps

1. **Task 1 — Also shuffle `ic_points` in both `make_batch()` functions:**
   In both `rans_train.py` and `train_rans_temperature.py`, `ic_points = sample_interior(...).points` is tiled with `_tile_mu` / `_tile_rows` without shuffling. Add `rng.shuffle(ic_points, axis=0)` inside the IC block of both scripts so Stages 1–3 initial conditions do not retain per-parameter stratum bias.

2. **Task 5 / Task 7 — Missing `train_scalars_pinn` import in `tests/test_equation_fixes.py`:**
   Task 1 only imports `rans_train, train_rans_temperature`, while Tasks 5 and 7 reference `train_scalars_pinn`. Add `train_scalars_pinn` to the top-level import in `tests/test_equation_fixes.py`.

3. **Task 5 — Relax lower bounds in `test_sampled_initial_fields_stay_physical`:**
   At the new cold/dry corner ($16\ ^\circ\text{C}, 25\%\text{ RH}$), `x_mean = 0.00448` and worst-case spatial perturbations (`~0.0024`) can approach `0.0020`; similarly `400 ppm` minus spatial perturbations (`~150 ppm`) can dip below `300 ppm`. Use `> 220.0` ppm for CO2 and `> 0.0015` for `x_H2O`.

4. **Task 7 — Check `tests/test_scalars_physics.py` for non-zero `global_conservation_residual` assertions:**
   Rescaling `global_conservation_residual` by `t_ref / volume_m3` changes its non-zero output by $300 / V \approx 0.72\times$ even when `q_in_m3_s=None`. Inspect `tests/test_scalars_physics.py` in Task 7.1 and update any hardcoded non-zero residual checks before implementing Task 7.2.

5. **Task 2 + Task 3 — Lower RANS balancer floors so ReLoBraLo is not pinned:**
   Task 7 lowers scalar floors to `sum = 9.0 < 12`, but Task 3 leaves thermal RANS floors summing to `37.0 > 17` (`35.0 > 15` in steady), pinning 11 of 17 terms static and making Task 2's warmup mostly inert on RANS. Scaling the thermal RANS floors down by ~4× preserves relative priorities while letting ReLoBraLo adapt:
   - `windows = 2.0`, `continuity = 1.25`, `windows_t = 1.0`
   - `flux = 0.75`, `slab_flux = 0.75`
   - `momentum = 0.5` (×3), `energy = 0.5`, `thermal_bounds = 0.5`, `isothermal = 0.5`
   - `walls_t = 0.25`, `door_flux = 0.25`
   - Total = **9.25 < 15** (steady) / **17** (transient).

---

## 3. Minor Cleanups

- **Task 4 (`LOW_SPEED_BUOYANT_MIN_ROWS = 5`):** Because `n_sparse = round(0.20 * n)` is `1` for $n \in \{5, 6, 7\}$ and only reaches `2` at $n \ge 8$, the `n >= 5` guard is dead code for $5..7$. Either drop `LOW_SPEED_BUOYANT_MIN_ROWS` (rely on `n_sparse >= 2`) or set `n_sparse = max(2, n_sparse)` when `n >= 5`.
- **Task 3.2 (console logging & existing tests):** Add `tbnd` and `iso` to the `log.info(...)` line in `train_rans_temperature.py` so both new terms are visible during training. Also check if any existing test in `tests/test_rans_temperature_training.py` asserts exact equality between `interior_residuals(...)["momentum"]` and `momentum_residual(...)` (since Task 3.2 divides by `force_scale`).
- **Task 4 (`QUIESCENT_DELTA` test impact):** Changing `QUIESCENT_DELTA` from `0.02` to `0.004` may break any existing test in `tests/test_rans_temperature_training.py` that checks `quiescent_gate` against a hardcoded `tanh(x / 0.02)` value.
- **Task 8 (evaluation script order):** `.hermes/scratch/eval_rans_latest.py` and `eval_scalars_latest.py` evaluate the `2026-12-16` checkpoints unless retrained and pointed at new outputs. Treat those two commands as post-retraining verification rather than part of Task 8's pre-commit check.

---

## 4. Pre-Implementation Checklist

- [ ] Update Task 3 `momentum_force_scale` to normalize by `ref_inertia` with `MOMENTUM_FORCE_SCALE_FLOOR = 0.008` and update its test assertion.
- [ ] Add open-window isothermal Sobol row (`sobol[0, 6] = sobol[0, 7]`) to Task 4 and its test.
- [ ] Change Task 7 empty-room overshoot penalty to use `room_mean_phi[field]` guarded by `float(q_in_g) > 0.0`.
- [ ] Add `rng.shuffle(ic_points, axis=0)` to Task 1 in both `rans_train.py` and `train_rans_temperature.py`.
- [ ] Add `train_scalars_pinn` to the imports in `tests/test_equation_fixes.py`.
- [ ] Relax lower bounds in `test_sampled_initial_fields_stay_physical` (`> 220.0` ppm, `> 0.0015` `x_H2O`).
- [ ] Check `tests/test_scalars_physics.py` and `tests/test_rans_temperature_training.py` for hardcoded `global_conservation_residual`, `interior_residuals`, or `QUIESCENT_DELTA` assertions.
- [ ] (Optional, recommended) Scale thermal RANS balancer floors down by ~4× so `sum(floors) < 15`.