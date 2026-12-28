# Post-Screen Update Plan (`scalars_v5_screen` $\to$ `scalars_v5` 25,000-Step Run)

**Prepared:** 2026-12-27 (post-evaluation of `outputs/2026-12-26/scalars_v5_screen` at commit `38e98d8`)  
**Source Evaluation:** `EVAL_2026-12-27_SCALARS_V5_5K_SCREEN.md`  
**Constraint:** **Zero PDE reformulation and no architecture bump** (stays `scalars_rff_mlp_v5`, keeping all 3D CDR PDEs, Robin walls, `FrozenFlowBackbone`, room-mean global budget, `shut_accumulation_scale`, and isotropic `1.5` RFF intact).

---

## 1. Screen Diagnosis Summary (`scalars_v5_screen` @ 5,000 Steps)

The 5,000-step screen (`1.26 h`, `0.900 s/step`, `0` errors) validated every major `v5` physics change:

* **Solved:** `S1` $\Delta T = 0.821\text{ K}$ (`+5.10%` vs. `0.781 K` slab — first time passing `< 10%`), `S1` $\Delta\text{CO}_2 = 2.47\%$ (passes `< 4%`), `S2` flush $= 455.5\text{ ppm} / 17.39\,^\circ\text{C}$ (beating the `<= 485 ppm` gate and `v4 @25k`'s `524.6 ppm`), and Stage-2 `pde_temp` `max/median = 2.10×` (down from `458×` in `v4`).
* **Two Remaining Gaps Caught by the Screen:**
  1. **`S7` Room-Wide Sub-Floor Excursions (T10a Stop Trigger):** On the progress scenario at $\tau = 1$, temperature mean is already at equilibrium (`16.469 °C` vs. `16.419 °C`), so the `16.0 °C` floor sits only `0.42 K` below the mean while the spatial spread is `±0.75 K`. As a result, `75/256` audit points (`31.5%` dense) drop below `16.0 °C` (`min 15.285 °C`, `-0.715 K`) and `62/256` (`17.6%` dense) drop below `420 ppm` (`min 400.82 ppm`, `-19.18 ppm`). At `EXTREMUM_PENALTY_WEIGHT = 1.0`, the pure quadratic penalty evaluates to **`2.09e-5` ($\text{CO}_2$)** and **`3.43e-5` ($T$)** — **`700×–6,700×` below** `pde_co2` (`0.143`) and `pde_temp` (`0.023`), making it completely inert.
  2. **`S4` Low-Occupancy Closed-Room Slope (`-35.4%`):** `S4_slopes_co2 = 25.80` (vs. `39.91` analytic), `S4_slopes_h2o = 0.811e-4` (`-40.7%`), and `S4_slopes_temp = 0.200 K` (`-19.3%`). Because `S4` reports the *minimum* slope across `N = 0 -> 10 -> 20 -> 40`, and `sample_scenario_setup` pins Row 1 (`closed-room occupied anchor`) to `N in [15, 40]` (`CROWDED_PEOPLE_MIN = 15`), closed rooms with `N in [1, 14]` are almost never sampled.

---

## 2. Targeted Code Updates (2 Small Commits, Zero PDE Changes)

### Commit 1 — Make `extremum_principle_penalty` Bite (`u + u^2`, `EXTREMUM_PENALTY_WEIGHT = 5.0`)

**Why `u + u^2` instead of a huge weight on `u^2`:**  
Under pure $L^2$ (`u^2`), the gradient $2u$ vanishes as violations shrink from `100 ppm` to `10 ppm` (or `2 K` to `0.5 K`), forcing a weight of `~1,000+` that risks destabilizing early Stage-1 warmup. Adding a linear hinge `u` inside `extremum_principle_penalty` keeps a constant restoring gradient (`-W / delta_phi`) all the way down to `0` violation while remaining well-behaved at step `1,000`:

| Regime | Pure `u^2` (`W = 1.0`, current) | **`u + u^2` (`W = 5.0`, proposed)** | Share vs. `pde_*` |
| --- | ---: | ---: | --- |
| Early Stage-1 (`step 1k`, `-93 ppm` on 20% pts) | `1.7e-3` | **`~4.7e-2`** | `~9%` of `pde_co2 ≈ 0.50` (safe) |
| Screen endpoint (`step 5k`, `-19 ppm` on 24% pts) | `2.1e-5` (`6,700×` below) | **`~9.5e-3`** | `~6.6%` of `pde_co2 ≈ 0.143` (bites cleanly) |
| Screen endpoint (`step 5k`, `-0.72 K` on 29% pts) | `3.4e-5` (`700×` below) | **`~1.5e-2`** | `~65%` of `pde_temp ≈ 0.023` (strong pull to `16.0 °C`) |
| Near-zero (`-3 ppm` / `-0.05 K` on 5% pts) | `~1e-7` (dead) | **`~7.5e-4` / `4.2e-4`** | Still actively pulling to `0.0` |

**Exact edit in `training/train_scalars_pinn.py`:**

1. Update `EXTREMUM_PENALTY_WEIGHT = 5.0` (replacing `1.0` and updating the comment above `extremum_principle_penalty`).
2. Inside `extremum_principle_penalty`, replace `.pow(2).mean(dim=0)` with the linear + quadratic hinge:
   ```python
   under_u = F.relu(floor.unsqueeze(0) - flat_pred) / scale.unsqueeze(0)
   under = (under_u + under_u.pow(2)).mean(dim=0)

   if float(n_people) == 0.0:
       base_ceil = torch.maximum(p0_max, phi_in_vec) if windows_open else p0_max
       ceil = torch.stack(
           [base_ceil[0], base_ceil[1], torch.maximum(base_ceil[2], t_room_val)]
       )
       over_u = F.relu(flat_pred - ceil.unsqueeze(0)) / scale.unsqueeze(0)
       over = (over_u + over_u.pow(2)).mean(dim=0)
       return under + over
   return under
   ```
3. **Update unit tests (`tests/test_scalars_physics.py`):**
   * Update `test_extremum_principle_penalty_flattens_3d_input_and_gates_windows_open` to assert `((u + u**2) / 2.0)` for both `shut` and `opened`.
   * Check `test_extremum_principle_penalty_is_zero_at_tau0_and_flags_a_trough` (and any other test referencing `EXTREMUM_PENALTY_WEIGHT`) to ensure all assertions match `(u + u**2)` and `5.0`.

---

### Commit 2 — Cover Low-Occupancy Closed Rooms in `sample_scenario_setup` (`S4` Fix)

**Exact edit in `training/train_scalars_pinn.py`:**

1. Change `CROWDED_PEOPLE_MIN = 15` to **`CROWDED_PEOPLE_MIN = 5`** (line ~1431).
   * Row 0 remains `N = 0` (empty closed room), and Row 1 now samples `N in [5, 40]` uniformly on every step, directly covering the `N = 10` regime that drives `S4`'s minimum slope without reducing high-occupancy `S1` (`N = 30`) coverage.
2. **Check tests (`tests/test_scalars_training.py` / `tests/test_scalars_physics.py`):**
   * `grep -rn "CROWDED_PEOPLE_MIN\|>= 15" tests/` and update any test that pins `people[1] >= 15` to `>= 5`.

---

### Commit 3 — Sync Model Docs & Verify

1. Update `docs/build_model_docs.py` (`coupled-scalars` page) to document `EXTREMUM_PENALTY_WEIGHT = 5.0` with the linear+quadratic hinge `u + u^2` and `CROWDED_PEOPLE_MIN = 5`.
2. Rebuild `docs/coupled-scalars.html` and run the full verification gate:
   ```bash
   .venv/bin/python docs/build_model_docs.py
   .venv/bin/ruff format training/train_scalars_pinn.py tests/ docs/build_model_docs.py
   .venv/bin/ruff check training/train_scalars_pinn.py inference/14_inference_scalars.py tests/ docs/build_model_docs.py --select E4,E7,E9,F
   PYTHONPATH= .venv/bin/python -m pytest -q
   ```
3. Run the 4-step CPU smoke test into the scratch directory (`--output-root /Users/wb/.hermes/cache/scratch/smoke_v5_ext`) and confirm `EXIT 0`.

---

## 3. Launch Strategy & Early-Check Gate (No Wasted Screen)

Instead of running another throwaway `--max-iters 2500` compressed screen, **launch the full `25,000`-step run (`~6.3 h` at `0.90 s/step`) with the default `--audit-every 5000`**, and inspect `audit_005000.json` at `~1.25 h`:

```bash
cd /Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training
caffeinate -i .venv/bin/python training/train_scalars_pinn.py \
  --flow-checkpoint outputs/2026-12-26/rans_v12_base/model_final.pth \
  --tag scalars_v5_full --device mps --no-terminal-images \
  > outputs/launch_scalars_v5_full.log 2>&1
```

* **At `1.25 h` (`audit_005000.json`, end of Stage 1):**
  * **Let it continue to `25,000`** if `max_under_temp_c <= 0.15 K` and `max_under_co2_ppm <= 10 ppm` (showing clear reduction from `0.715 K / 19.2 ppm` even before Stage-2 refinement) while `S2` flush stays `<= 490 ppm`.
  * **Stop early (`SIGINT`)** only if `max_under_temp_c` is still `> 0.30 K` or if `S2` flush regressed above `520 ppm` (which would indicate `W = 5.0` is either too weak or over-damping the flush).

### Final `25,000`-Step Promotion Targets

| Gate / Metric | `v5_screen @5k` | **`v5_full @25k` Promotion Target** |
| --- | ---: | ---: |
| **`all_passed` (`S1–S6`)** | `False` (`S1` $\Delta x$ only) | **`True` (all 6 green)** |
| **`S1` $\Delta\text{CO}_2$ / $\Delta x_{\text{H}_2\text{O}}$ / $\Delta T$ (slab)** | `2.47% / 10.76% / 5.10%` | **`< 4.0% / < 4.0% / < 10.0%`** |
| **`S2` flush $\text{CO}_2$ / $T$ at $\tau = 1$** | `455.5 ppm / 17.39 °C` | **`<= 440 ppm / <= 16.8 °C`** |
| **`S4` $\text{CO}_2$ min slope / 10p** | `25.80` (`-35.4%`) | **`>= 36.0` (within `10%` of `39.91`)** |
| **`S7` `max_under_co2_ppm` / `max_under_temp_c`** | `19.18 ppm / 0.715 K` | **`<= 3.0 ppm / <= 0.01 K`** |
| **Stage-2 `pde_temp` `max / median`** | `2.10×` | **`< 10×`** |