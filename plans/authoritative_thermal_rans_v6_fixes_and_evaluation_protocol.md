# Thermal RANS v6 — Simplest Authoritative Fixes & Evaluation Protocol

This document consolidates the **four minimal, high-leverage fixes** required to clear every failing gate from `EVAL_2026-12-18_RANS_THERMAL.md` (`A4`, `A11`, `A12`, `A13`, `L_windows_t`, and low-$\mu$ aperture error) in `training/train_rans_temperature.py`, followed by the authoritative verification checklist before retraining `training/train_scalars_pinn.py`.

---

## 1. The Four Authoritative Fixes (`training/train_rans_temperature.py`)

### Fix 1 — Mixing-fraction thermal head (guarantees `A11 = 0.0 °C` and `A12_theta_dev = 0.0`)

Because `train_rans_temperature.py` is strictly source-free, the exact maximum principle is $\theta \in [\min(\theta_{\text{in}}, \theta_{\text{room}}), \max(\theta_{\text{in}}, \theta_{\text{room}})]$. Soft MSE penalties (`L_thermal_bounds = 2.9e-6`) cannot control the $L^\infty$ max (`2.55 °C`).

1. Bump `MODEL_ARCH = "fourier_mlp_v6_thermal_mixing"`.
2. In `FourierMLP.__init__()`, initialize the final layer of `self.temperature` with **zero weights and bias `-3.0`** (starts at $\sigma(-3.0) = 0.047$ with healthy gradient $\sigma'(-3.0) = 0.045$, avoiding both a step-0 thermal shock and the `1e-19` zero-init balancer trap):
   ```python
   nn.init.zeros_(self.temperature[-1].weight)
   nn.init.constant_(self.temperature[-1].bias, -3.0)
   ```
3. In `FourierMLP.forward()`, replace the `bounded_theta(theta_logit(...) + ...)` path with:
   ```python
   mu = features[:, 4:10]
   theta_in = features[:, 10:11]
   theta_room = features[:, 11:12]
   dtheta_in = theta_in - theta_room
   mix = quiescent_gate(mu) * torch.sigmoid(self.temperature(thermal_input))
   theta = theta_room + dtheta_in * mix
   ```
   *(Do **not** multiply by the velocity wall mask `ell`, which is only `0.951` at `window_3`’s center.)*
4. Remove `"thermal_bounds"` and `"isothermal"` from `LossKey`, `LOSS_KEYS`, `Residuals`, `ScalarLosses`, `StepRow`, `interior_residuals()`, `scalar_losses()`, `floors`, and `log.info` (`17 -> 15` keys; steady `13` keys).
5. In `warm_start_from()`, accept `"fourier_mlp_v5_thermal_branch"`, `"fourier_mlp_v4_thermal"`, and `"fourier_mlp_v3"` via `load_airflow_into_thermal()` (which skips `temperature.*` and `buoyancy_vel.*`). **Warm-start the next production run from the `2026-12-14` `v3` airflow parent** (`outputs/2026-12-14/rans_ns_finetune/model_final.pth`).

---

### Fix 2 — Fix the low-$\mu$ window thermal BC (`10.1 °C` error at `mu = 0.01`)

Two causes produced the $10.1\ ^\circ\text{C}$ low-$\mu$ error:
- `window_thermal_residual` uses `tanh(mu / 0.004)` (a slope of $-1{,}277\ ^\circ\text{C}$ per unit $\mu$), which a smooth `SiLU` head fed raw linear `mu` cannot represent.
- On a single-window sparse row, 5 of 6 patches are closed (`theta_room`), diluting the 1 open patch by $6\times$.

1. **Feed `mu_gate = torch.tanh(mu / QUIESCENT_DELTA)` into `thermal_input`** (`width + self.param_dims + 6` input features to `self.temperature[0]`), giving the thermal head the exact switching basis.
2. **Keep closed windows supervised** (`wall_surface_pool` excludes all 6 inlets, so never mask closed windows out of `windows_t`), but **weight open vs. closed patches 50/50** in `scalar_losses()` or `boundary_residuals()`:
   ```python
   # Inside boundary_residuals(), after computing raw_win_t = window_thermal_residual(...)
   is_open = (drive > 0.0).to(raw_win_t.dtype)
   open_frac = is_open.mean().clamp(min=1e-4)
   closed_frac = (1.0 - is_open).mean().clamp(min=1e-4)
   win_t_weight = torch.where(
       drive > 0.0, 0.5 / open_frac, 0.5 / closed_frac
   ).detach()
   residuals["windows_t"] = raw_win_t * win_t_weight.sqrt()
   ```
   *(Every open low-speed patch now carries equal total weight to closed patches regardless of how many windows are open.)*

---

### Fix 3 — Parallel zero-init buoyancy velocity branch (clears `A13 > +0.02 m/s` and guarantees `A12_drift = 0.0`)

Because `self.velocity` reads only the 6th layer of the warm-started airflow trunk, the $O(10^{-6})$ buoyancy gradient cannot bend low-speed plumes (`A13 = +0.00138 m/s`).

1. In `FourierMLP.__init__()`, add a lightweight parallel branch with zero-initialized output:
   ```python
   self.buoyancy_vel = nn.Sequential(
       nn.Linear(width + self.param_dims + 6 + 1, 128),
       nn.SiLU(),
       nn.Linear(128, 128),
       nn.SiLU(),
       nn.Linear(128, 3),
   )
   nn.init.zeros_(self.buoyancy_vel[-1].weight)
   nn.init.zeros_(self.buoyancy_vel[-1].bias)
   ```
2. In `FourierMLP.forward()`, gate the branch by `dtheta_in = theta_in - theta_room` and pass the predicted mixing fraction `mix`:
   ```python
   buoy_input = torch.cat([thermal_input, mix], dim=-1)
   uvw_raw = self.velocity(hidden) + dtheta_in * self.buoyancy_vel(buoy_input)
   return torch.cat([uvw_raw, self.pressure(hidden), theta], dim=-1)
   ```
   - **Step 0:** Warm-started airflow is preserved **bit-for-bit**.
   - **Isothermal ($\theta_{\text{in}} = \theta_{\text{room}}$):** `A12_isothermal_drift = 0.0000` identically.
   - **Buoyant ($\theta_{\text{in}} \neq \theta_{\text{room}}$):** `momentum_z` gets a direct 2-layer gradient path to lift warm plumes and sink cold plumes.
3. In `load_airflow_into_thermal()`, skip `buoyancy_vel.*` alongside `temperature.*`.

---

### Fix 4 — Per-row $\mu$ scaling on `continuity` + `FLOOR_CONTINUITY = 2.0` (clears `A4 <= 0.40`)

`L_continuity` is unscaled by $\mu$, making it $100\times$ weaker at $\mu = 0.1$ than at $\mu = 1.0$ (producing `A4 = 2.35` at `mu = 0.1` and `3.47` for a single window).

1. Add a detached linear velocity scale matching `MOMENTUM_FORCE_SCALE_REF_MU = 0.5`:
   ```python
   CONTINUITY_SCALE_FLOOR = 0.10  # max 5x residual (25x squared) boost at low mu

   def continuity_velocity_scale(features: torch.Tensor) -> torch.Tensor:
       """(N, 1) detached per-row speed scale normalized to 1.0 at mu=0.5 and mu=0."""
       mu_max = features[:, 4:10].amax(dim=1, keepdim=True)
       scale = torch.clamp(mu_max, min=CONTINUITY_SCALE_FLOOR) / MOMENTUM_FORCE_SCALE_REF_MU
       return torch.where(mu_max > 0.0, scale, torch.ones_like(scale)).detach()
   ```
2. In `interior_residuals()`, return `"continuity": continuity(interior) / continuity_velocity_scale(features)`.
3. Raise `FLOOR_CONTINUITY = 2.0` (steady floor sum with `thermal_bounds`/`isothermal` removed is `10.0 < 13`, transient `10.0 < 15`).

---

## 2. Authoritative Evaluation & Verification Protocol

### 2.1 Fix two discrepancies in `.hermes/scratch/eval_rans_2026-12-18.py`

Before trusting the next eval report, check these two items in the eval script:
1. **Single-window flux math (Section 5.1):** `single window2 mu 0.3` reported `Q_win = 2.336` (`win/imp = 1.023`) and `leak = 0.144 m³/s`, while the bullet reported `window_2` delivery `0.792` ($1.808\text{ m}^3/\text{s}$), leaving $0.528\text{ m}^3/\text{s}$ unaccounted for. Verify `Q_win`, `leak`, and per-window delivery use the same sign/aperture integration.
2. **Buoyant `.vtu` vs. A13 probe (Sections 5.2–5.3):** Confirm `buoyant cold/hot window2 mu 0.08` `.vtu` snapshots use the exact same single-window `mu` vector as the A13 ring probe.

### 2.2 Pre-launch unit tests (`pytest -q`)

Add and pass these unit tests before starting any training run:
1. **Hard maximum principle & isothermal invariance:** On an untrained `FourierMLP`, assert `A11 == 0.0`, `A12_isothermal_theta_dev == 0.0`, `A12_isothermal_drift == 0.0`, and `theta == theta_room` when `mu == 0`.
2. **Warm-start preservation:** Loading a `v3` checkpoint via `warm_start_from()` reproduces `v3`'s `uvw` and `pressure` to `< 1e-6` at step 0 for any `(theta_in, theta_room)`.
3. **50/50 `windows_t` weighting:** On a batch with 1 open window and 5 closed windows, verify the open patch contributes `50%` of `L_windows_t`.
4. **`continuity_velocity_scale`:** Assert `scale == 1.0` at `mu = 0.5` and `mu = 0.0`, `scale == 2.0` at `mu = 1.0`, and `scale == 0.2` at `mu <= 0.1`.

### 2.3 Pre-launch 200-step sanity run (CPU / reduced grid)

Run 200 steps warm-started from `outputs/2026-12-14/rans_ns_finetune/model_final.pth` and require:
- Step-200 thermal health gate passes (`theta_deviation_noniso > 0.01`, no collapse).
- Low-$\mu$ aperture residual at `mu = 0.01` drops below `4 °C` (down from `10.1 °C`).
- Airflow preserved (`A1` within `0.95–1.05`, `A7` within `0.95–1.05`).

### 2.4 Final 20,000-step acceptance gates (before training `train_scalars_pinn.py`)

Run `.hermes/scratch/eval_rans_2026-12-18.py --run outputs/<date>/<tag>` and accept the checkpoint **only when all gates pass**:

| Gate | Target | Expected with v6 Fixes |
| --- | --- | --- |
| `A1_flux_ratio` / `A9_door_throughflow_ratio` | `1.0 ± 0.05` | `~0.99` |
| `A2_sealed_max_speed_ms` / `A3_quiescent_max_speed` | `0.0 m/s` | `0.0 m/s` (exact) |
| `A4_divergence_ratio` (audit `mu = 0.7`, FD cross-check) | `<= 0.40` | `< 0.38` (warm-started + $\mu$-scaled) |
| `A7_jet_ratio_mean` | `1.0 ± 0.05` | `~0.99` |
| `A11_thermal_bounds_violation` | `< 0.3 °C` | **`0.000 °C` (exact)** |
| `A12_isothermal_theta_dev` | `< 0.02` (`0.6 °C`) | **`0.0000` (exact)** |
| `A12_isothermal_drift` | `< 0.03` | **`0.0000` (exact)** |
| `A13_buoyancy_delta_w_ms` (`window_2`, `mu = 0.08`) | `> +0.02 m/s` | Positive, `> +0.02 m/s` |
| `A14_thermal_response` | `> 0.02` | `~0.09–0.12` |
| Low-$\mu$ aperture RMS (`mu = 0.01–0.08`, single window) | `< 3.0 °C` | `< 2.5 °C` |
| `L_windows_t` drop (step 1 → 20,000) | `>= 10×` | `>= 10×` |
| `L_walls_t` final | `< 1e-3` | `< 5e-4` |

Once all gates pass, launch `training/train_scalars_pinn.py --flow-checkpoint outputs/<date>/<tag>/model_final.pth` (all scalar fixes from Tasks 5–7 are already in place).