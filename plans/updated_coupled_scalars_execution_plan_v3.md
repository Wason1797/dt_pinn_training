# Coupled Scalars Execution Plan (`scalars_rff_mlp_v3`): Uniform $L^2$, Difference-Form Door-Outflow Conservation & Early-Transient Temp Prior

Prepared 2026-12-27 (v2, incorporating review fixes) after comparing `progress/iter_006001.png` and `progress/iter_008001.png` alongside Stage 2 logs (`steps 1211-1711`) of `training/train_scalars_pinn.py`.

Target files:
* `training/train_scalars_pinn.py`
* `inference/14_inference_scalars.py` (if present in checkout)
* `tests/test_scalars_physics.py`, `tests/test_scalars_training.py`, `tests/test_scalar_fixes.py` (verify exact test filenames in repo)
* `docs/build_model_docs.py` (+ rebuilt `docs/coupled-scalars.html`)

---

## 1. Evidence from `step 6001` to `step 8001` & Four Root Causes

In the progress scenario (`15` occupants, all 6 windows at $\mu = 0.5$, initial $900\text{ ppm}$ dry $\text{CO}_2$ / $50\%\text{ RH}$ / $22.0\ ^\circ\text{C}$, outdoor $420\text{ ppm}$ / $45\%\text{ RH}$ / $16.0\ ^\circ\text{C}$), every physical value at $t = 300\text{ s}$ must satisfy $\text{CO}_{2,\text{dry}} \ge 420.0\text{ ppm}$ and $T \ge 16.0\ ^\circ\text{C}$ (true Robin steady mean $\bar{T} \approx 16.43\ ^\circ\text{C}$, $\overline{\text{CO}}_2 \approx 423.6\text{ ppm}$). Instead, unphysical jet-core troughs worsened:

| Metric at $t = 300\text{ s}$ ($z = 1.56\text{ m}$) | Physical Lower Bound | `step 6001` (`total 1.29`) | `step 8001` (`total 1.12`) | Trend (`6001 -> 8001`) |
| --- | ---: | ---: | ---: | --- |
| **Dry $\text{CO}_2$ min / mean / max (ppm)** | **`>= 420.0`** (mean `~423.6`) | `329.5` / `412.0` / `857.8` | **`321.5`** / `421.4` / `776.0` | **Min worsened `-8.0 ppm`** (`-98.5 ppm` below outdoor) |
| **Wet $\text{CO}_2$ min / mean / max (ppm)** | **`>= 416.6`** | `327.1` / `408.7` / `847.0` | **`319.3`** / `418.2` / `767.0` | **Min worsened `-7.8 ppm`** |
| **Temperature min / mean / max ($^\circ\text{C}$)** | **`>= 16.0`** (mean `~16.43`) | `14.9` / `16.5` / `21.4` | **`14.2`** / `16.0` / `20.4` | **Min worsened `-0.7 °C`** (`-1.8 °C` below outdoor) |
| **Relative Humidity min / mean / max (%)** | `~42-50%` | `38.0` / `42.4` / `50.1` | `39.0` / `42.6` / `49.3` | Bounded (`0-100%` holds) |

**Compounding root causes:**
1. **Dirichlet (`v12`) vs. Neumann (`CO2`/`H2O`) wall conflict:** `m_v12` vanishes on solid walls ($T = T_{\text{room}}$ Dirichlet), injecting steep wall-normal gradients that fight zero-flux Neumann BCs (`bc_co2 = 0.228`, `bc_h2o = 0.223` vs. `bc_temp = 0.019`).
2. **Late-time Dirichlet-vs-Robin double-counting on Temperature:** Keeping `m_v12` at $100\%$ weight at $t = 300\text{ s}$ forces `head_temp` to learn a $-4\ ^\circ\text{C}$ bulk cooling offset that adds onto $m_{v12} \approx 1$ in the jet cores (`14.2 °C`).
3. **CSTR global-conservation approximation (`room_mean_phi` instead of door exhaust):** Because stagnant corners hold `776 ppm` / `20.4 °C`, $\bar{\phi}_{\text{room}} > \bar{\phi}_{\text{doors}}$, so CSTR global conservation demands unphysically fast room-mean decay and carves sub-outdoor trenches in the fast interior.
4. **Pure $L^1$ loss under-weights localized troughs and mismatches ReLoBraLo's squared-loss design.**

---

## 2. Pre-Implementation Verification Checks (Working Agent)

Before editing code, run these quick checks against the checkout and record any discrepancies:

1. **Confirm `m_v12` is time-independent ($s = 1$):** Verify that the `v12` temperature prior queries the frozen flow at steady $s = 1$. If it queries `m_v12` at $\tilde{\tau}$, then $\partial_{\tilde{\tau}} m_{v12} \ne 0$ and the analytical $g'_{\text{prior}}(\tilde{\tau})$ below would be incomplete—pin the prior query to $s = 1$ if it is not already.
2. **Confirm door Neumann BC ($\partial_n \phi = 0$) is active:** Verify that `bc_co2`, `bc_h2o`, and `bc_temp` enforce zero normal gradient on `geometry.doors` as well as solid walls. Without $\partial_n \phi = 0$ on doors, Step 2's door-outflow conservation can be satisfied by a thin artificial boundary layer at the door plane.
3. **Check `LossBalancer` `ref_floor` and floors under $L^2$:** Verify whether `LossBalancer` in `train_scalars_pinn.py` uses a `ref_floor` (e.g., `1e-4`), since well-converged $L^2$ losses drop to $10^{-5}\text{–}10^{-6}$. Confirm `grad_clip` is active for $L^2$ outlier spikes.
4. **Confirm psychrometric & $\text{CO}_2$ units:** Verify `pred[:, 1]` is water-vapor **mole fraction** $x = e / P_{\text{atm}}$ (matching `magnus_psat_hpa / P_ATM_HPA`) and that `phi_in[0]` and `pred[:, 0]` use the same dry vs. wet $\text{CO}_2$ basis.
5. **Find existing `v2` / $L^1$ test assertions:**
   ```bash
   grep -rn "scalars_rff_mlp_v2\|\.abs()\.mean()" training/ inference/ tests/
   ```

---

## 3. Detailed Code Changes

### Step 1 — Bump `SCALAR_MODEL_ARCH`, Restrict `v12` Prior to Temperature Only, and Add Transient Handoff Decay

1. **Architecture bump (`training/train_scalars_pinn.py`):**
   * Bump `SCALAR_MODEL_ARCH = "scalars_rff_mlp_v3"` (and verify `load_scalar_checkpoint` refuses `"scalars_rff_mlp_v2"` by name).
   * Add `PRIOR_HANDOFF_GAIN = 3.0` as a module constant (and record `"prior_handoff_gain": float(PRIOR_HANDOFF_GAIN)` in checkpoint metadata / `run_config.json`).

2. **Shared prior time-gate helpers (`training/train_scalars_pinn.py`):**
   Keep the trainable network's time gate $g(\tilde{\tau}) = 1 - e^{-r\tilde{\tau}}$ ($r = 2 + 30 Q^*$) unchanged inside `ConditionedScalarsRFFMLP.forward()`. For the additive `v12` temperature prior $\hat{\phi}_{\text{prior}}(\tilde{\mathbf{x}}, \tilde{\tau}) = g_{\text{prior}}(\tilde{\tau})\,m_{v12}(\tilde{\mathbf{x}}, \boldsymbol{\mu})\,\Delta\phi_{\text{vent}}$, use:

   $$g_{\text{prior}}(\tilde{\tau}) = \big(1 - e^{-r\tilde{\tau}}\big)\,e^{-k_h Q^*\tilde{\tau}} = e^{-k_h Q^*\tilde{\tau}} - e^{-(r + k_h Q^*)\tilde{\tau}}$$
   $$g'_{\text{prior}}(\tilde{\tau}) = -k_h Q^*\,e^{-k_h Q^*\tilde{\tau}} + (r + k_h Q^*)\,e^{-(r + k_h Q^*)\tilde{\tau}}$$

   ```python
   SCALAR_MODEL_ARCH = "scalars_rff_mlp_v3"
   PRIOR_HANDOFF_GAIN = 3.0


   def prior_time_gate(
       tau: torch.Tensor,
       q_star: torch.Tensor,
       handoff_gain: float = PRIOR_HANDOFF_GAIN,
   ) -> torch.Tensor:
       """(N, 1) -> (N, 1): early-transient ventilation prior gate g_prior(tau).

       Equals 0 at tau = 0 (exact IC), ~0.95*g(tau) at t = 10 s (Q* = 0.5), 0.67 at t = 300 s
       for a single window (Q* = 0.133), and 0.22 at t = 300 s for multi-window flush (Q* = 0.5).
       """
       rate = 2.0 + 30.0 * q_star
       decay = float(handoff_gain) * q_star
       return torch.exp(-decay * tau) - torch.exp(-(rate + decay) * tau)


   def prior_time_gate_prime(
       tau: torch.Tensor,
       q_star: torch.Tensor,
       handoff_gain: float = PRIOR_HANDOFF_GAIN,
   ) -> torch.Tensor:
       """(N, 1) -> (N, 1): exact analytical d/dtau of prior_time_gate(tau, q_star)."""
       rate = 2.0 + 30.0 * q_star
       decay = float(handoff_gain) * q_star
       return -decay * torch.exp(-decay * tau) + (rate + decay) * torch.exp(
           -(rate + decay) * tau
       )
   ```

3. **Zero $\text{CO}_2$ and $x_{\text{H}_2\text{O}}$ in `delta_vent` (`training/train_scalars_pinn.py`):**
   ```python
   # In scenario_prior_inputs (training/train_scalars_pinn.py):
   zeros = torch.zeros_like(setup.t_in_c[index])
   delta_vent = torch.stack(
       [zeros, zeros, setup.t_in_c[index] - coefficients[2, 0]]
   ).reshape(1, 3)
   ```

4. **Strict Training / Inference Parity (`inference/14_inference_scalars.py`, `predict_at_points`, `audit_scalars_field`):**
   * Wire `prior_time_gate` (and `prior_time_gate_prime` where $\partial_{\tilde{\tau}}\hat{\phi}$ is computed) in **every** place that adds the `v12` prior—including `ConditionedScalarsRFFMLP.forward`, `predict_at_points`, `audit_scalars_field`, and `inference/14_inference_scalars.py`.
   * In `inference/14_inference_scalars.py`, set `delta_vent` columns `0` and `1` to `0.0` and column `2` to `float(outdoor["temp_c"]) - float(coefficients[2, 0])`, and import/call `prior_time_gate` from `training.train_scalars_pinn` so training and inference cannot drift.

---

### Step 2 — Replace CSTR `window_exchange` with Difference-Form Gauss-Divergence Door Outflow

Using difference form $Q_{\text{in}}(\phi_{\text{in}} - \bar{\phi}_{\text{door}})$ with a clean fallback when $Q_{\text{out}} \le 10^{-4}$ avoids both the $Q_{\text{out}} \le 10^{-4}$ discontinuity cliff and float32 catastrophic cancellation on $Q_{\text{in}} \cdot 420 - Q_{\text{out}} \cdot 420$:

1. **Sample `door_global_points` in `ScalarBatch` / `make_scalar_batch()`:**
   * Sample `door_global_points` of shape `(B, 2, cfg.global_patch_points, 3)` (`2 x 24 = 48` points per scenario) on `geometry.doors`, matching `window_global_points`.

2. **Compute exact net ventilation flux in `compute_loss_terms()`:**
   * Query `flow.query(..., tau_tilde=batch.bulk_tau[index], need_shear=False)` on **both** `window_global_points[index]` and `door_global_points[index]` at the exact same `batch.bulk_tau[index]`.
   * Evaluate `pred_doors_g` at `batch.bulk_tau[index]` with `deriv_order=0` (keeping gradients through `pred_doors_g`, with flow velocities detached):

   ```python
   def door_outflow_net_vent_flux(
       u_in_w: torch.Tensor,         # (6, Gp) detached inward normal speed on windows [m/s]
       areas_win: torch.Tensor,      # (6,) window areas [m^2]
       u_out_d: torch.Tensor,        # (2, Gp) detached outward normal speed on doors [m/s]
       areas_door: torch.Tensor,     # (2,) door areas [m^2]
       pred_doors_g: torch.Tensor,   # (2, Gp, 3) predicted [CO2, x_H2O, T] on doors (live grad)
       phi_in: torch.Tensor,         # (3,) outdoor [CO2, x_H2O, T]
       q_out_floor: float = 1e-4,
   ) -> torch.Tensor:
       """(3,) exact Gauss-divergence net ventilation flux Q_in * (phi_in - phi_door_bar).

       Uses flux-weighted door exhaust when Q_out > q_out_floor and area-weighted door mean
       when Q_out <= q_out_floor. Guarantees exact 0.0 net flux on any uniform field
       pred_doors_g == phi_in across all flow regimes and is shift-invariant in Celsius/Kelvin.
       """
       u_in = u_in_w.detach().clamp(min=0.0)
       u_out = u_out_d.detach().clamp(min=0.0)
       a_win = areas_win.detach().reshape(-1)
       a_door = areas_door.detach().reshape(-1)

       q_in = (a_win * u_in.mean(dim=1)).sum()
       q_out = (a_door * u_out.mean(dim=1)).sum()

       if float(q_out.item()) > float(q_out_floor):
           # Flux-weighted mean scalar leaving through the two doors
           weighted_num = (
               a_door[:, None] * (u_out.unsqueeze(-1) * pred_doors_g).mean(dim=1)
           ).sum(dim=0)  # (3,)
           phi_door_bar = weighted_num / q_out
       else:
           # Area-weighted mean scalar on doors (avoids 0/0 and cliff at early t or mu ~ 0)
           area_total = a_door.sum().clamp(min=1e-12)
           phi_door_bar = (a_door[:, None] * pred_doors_g.mean(dim=1)).sum(dim=0) / area_total

       return q_in * (phi_in.reshape(3) - phi_door_bar)
   ```

   * Pass `net_vent_flux[field]` as `window_exchange` into `global_conservation_residual(...)`.

---

### Step 3 — Switch All 12 `SCALAR_LOSS_KEYS` Uniformly to Normalized $L^2$ (`.pow(2).mean()`)

In `compute_loss_terms()`, replace `.abs().mean()` with `.pow(2).mean()` on every single key so all 12 terms share uniform $L^2$ scaling inside `LossBalancer`:
1. `pde_co2`, `pde_h2o`, `pde_temp`: `residuals[:, field].pow(2).mean()`
2. `win_co2`, `win_h2o`, `win_temp`: `residual_w.pow(2).mean()`
3. `bc_co2`, `bc_h2o`, `bc_temp`: `.pow(2)` on `neumann_residual(...)` and `robin_temp_residual(...)`, then `combined.mean()`
4. `mass_co2`, `mass_h2o`, `energy_glob`: `residual_glob.pow(2).mean()`
   * *(Note: Verify any legacy empty-room bulk range guard on `room_mean_phi` uses `p0_min`/`p0_max` rather than `coefficients[:, 0]`, or remove it once pointwise `extremum_principle_penalty` on `pred_bulk` is active, since pointwise bounds imply the mean bound by convexity.)*
5. In `refresh_rar_bank()` / `pde_scores_for_points()`, keep `.abs().mean(dim=1)` (or `.pow(2).mean(dim=1)`) for point ranking.

---

### Step 4 — Add Squared Psychrometric & Two-Sided Extremum-Principle Guards

Include `phi0_bulk` in `phi0_samples` so `pred_bulk` is never falsely penalized at $\tau = 0$ on non-uniform $\Phi_0(\mathbf{x})$:

```python
EXTREMUM_PENALTY_WEIGHT = 1.0  # configurable; log raw ext_pen / psych_pen to verify activity


def psychrometric_penalty(pred: torch.Tensor) -> torch.Tensor:
    """(N, 3) -> scalar squared RH in [0, 100%] violation in DELTA_X^2 units (T detached)."""
    t_detached = pred[:, 2:3].detach().clamp(-20.0, 60.0)
    x_sat = (magnus_psat_hpa(t_detached) / float(P_ATM_HPA)).detach()
    violation = (F.relu(-pred[:, 1:2]) + F.relu(pred[:, 1:2] - x_sat)) / float(DELTA_X)
    return violation.pow(2).mean()


def extremum_principle_penalty(
    pred: torch.Tensor,
    phi0_samples: torch.Tensor,
    phi_in: torch.Tensor,
    t_room_c: torch.Tensor,
    n_people: float,
) -> torch.Tensor:
    """(N, 3) -> (3,) squared pointwise extremum-principle violation per field.

    ``phi0_samples`` must include ALL evaluated point sets (interior, bulk, anchors) so a
    spatial pocket in Phi_0(x) is never falsely penalized at tau = 0.
    """
    dtype, device = pred.dtype, pred.device
    p0_min = phi0_samples.detach().amin(dim=0)  # (3,)
    p0_max = phi0_samples.detach().amax(dim=0)  # (3,)
    phi_in_vec = phi_in.detach().to(device=device, dtype=dtype).reshape(3)
    t_room_val = t_room_c.detach().to(device=device, dtype=dtype).reshape(())

    floor = torch.minimum(p0_min, phi_in_vec)
    floor = torch.stack([floor[0], floor[1], torch.minimum(floor[2], t_room_val)])
    scale = torch.as_tensor(FIELD_DELTAS, dtype=dtype, device=device)
    under = (F.relu(floor.unsqueeze(0) - pred) / scale.unsqueeze(0)).pow(2).mean(dim=0)

    if float(n_people) == 0.0:
        ceil = torch.maximum(p0_max, phi_in_vec)
        ceil = torch.stack([ceil[0], ceil[1], torch.maximum(ceil[2], t_room_val)])
        over = (F.relu(pred - ceil.unsqueeze(0)) / scale.unsqueeze(0)).pow(2).mean(dim=0)
        return under + over
    return under
```

In `compute_loss_terms()`:
* Build `phi0_all = torch.cat([phi0_interior, phi0_bulk, phi0_anchors], dim=0)` (detached).
* Add `EXTREMUM_PENALTY_WEIGHT * ext_pen[field]` to `pde_{field}` (on `pred`) and to `mass_co2` / `mass_h2o` / `energy_glob` (on `pred_bulk`).
* Add `psychrometric_penalty(pred)` to `pde_h2o` and `psychrometric_penalty(pred_bulk)` to `mass_h2o`.

---

### Step 5 — Machine-Readable Bound Metrics in `audit_scalars.json`

In `audit_scalars_field()`, record three additional scalar diagnostics on the $t = 300\text{ s}$ audit slice so the 1k/5k/25k Go Gates can be checked programmatically:
* `max_under_co2_ppm`: `float(np.maximum(0.0, co2_lower_bound - co2_dry).max())`
* `max_under_temp_c`: `float(np.maximum(0.0, temp_lower_bound - temp_c).max())`
* `max_rh_violation_pct`: `float(np.maximum(0.0, np.maximum(-rh_pct, rh_pct - 100.0)).max())`

---

## 4. Required Unit Tests (TDD)

Add/update tests in `tests/test_scalars_physics.py` / `tests/test_scalars_training.py`:

1. **`test_prior_only_touches_temperature_and_g_prior_prime_matches_fd`:**
   ```python
   def test_prior_time_gate_and_derivative_match_finite_difference():
       for q_val in (0.0, 0.133, 0.5):
           q_star = torch.tensor([[q_val]], dtype=torch.float64)
           assert float(prior_time_gate(torch.tensor([[0.0]], dtype=torch.float64), q_star)) == 0.0
           for t_val in (0.01, 0.0333, 0.5, 1.0):
               tau = torch.tensor([[t_val]], dtype=torch.float64)
               h = 1e-6
               fd = (
                   prior_time_gate(tau + h, q_star) - prior_time_gate(tau - h, q_star)
               ) / (2.0 * h)
               analytic = prior_time_gate_prime(tau, q_star)
               assert torch.allclose(analytic, fd, atol=1e-6, rtol=1e-5)
   ```
   Also assert `scenario_prior_inputs` zeroes `delta_vent[:, :2]`.
2. **`test_door_outflow_net_vent_flux_is_zero_on_uniform_field_and_safe_at_zero_flow`:**
   ```python
   def test_door_outflow_net_vent_flux_is_zero_on_uniform_field_and_safe_at_zero_flow():
       areas_win = torch.full((6,), 1.75, dtype=torch.float64)
       areas_door = torch.full((2,), 2.10, dtype=torch.float64)
       phi_in = torch.tensor([420.0, 0.008, 16.0], dtype=torch.float64)
       pred_doors = phi_in.view(1, 1, 3).expand(2, 24, 3).clone().requires_grad_(True)

       # Active flow (Q_out > 1e-4) with mismatched Monte Carlo Q_in != Q_out
       u_in = torch.full((6, 24), 1.5, dtype=torch.float64)
       u_out = torch.full((2, 24), 3.6, dtype=torch.float64)  # intentionally slightly off
       flux = door_outflow_net_vent_flux(u_in, areas_win, u_out, areas_door, pred_doors, phi_in)
       assert torch.allclose(flux, torch.zeros(3, dtype=torch.float64), atol=1e-12)

       # Zero/early-transient outflow (Q_out == 0) must still give exact 0.0 and finite grad
       u_out_zero = torch.zeros((2, 24), dtype=torch.float64)
       flux_zero = door_outflow_net_vent_flux(
           u_in, areas_win, u_out_zero, areas_door, pred_doors, phi_in
       )
       assert torch.allclose(flux_zero, torch.zeros(3, dtype=torch.float64), atol=1e-12)
       flux_zero.sum().backward()
       assert torch.isfinite(pred_doors.grad).all()
   ```
3. **`test_extremum_principle_penalty_is_zero_at_tau0_on_nonuniform_phi0_and_flags_troughs`:**
   Verify `extremum_principle_penalty` is `0.0` at $\tau = 0$ on non-uniform $\Phi_0 + \text{blobs}$ (including `phi0_bulk`) and strictly positive when any point drops below $\min(\phi_{0,\min}, \phi_{\text{in}}, T_{\text{room}})$ (and above $\max$ when $N_{\text{people}} = 0$).
4. **`test_all_twelve_loss_keys_scale_quadratically`:**
   Verify all 12 loss terms scale $4\times$ when residuals double.
5. **`test_training_and_inference_prior_parity`:**
   Verify `predict_at_points` and `inference/14_inference_scalars.py` agree within `1e-6` at $t \in \{0, 10, 300\}\text{ s}$ on a non-isothermal scenario.
6. **`test_load_scalar_checkpoint_refuses_v2_arch`:**
   Verify `load_scalar_checkpoint` raises `ValueError` naming `"scalars_rff_mlp_v2"` and `"scalars_rff_mlp_v3"`.

---

## 5. Execution Sequence (Stop -> Patch -> Test -> Relaunch)

### Step A — Stop the Active Run Cleanly
Send `SIGINT` (`Ctrl-C` or `kill -INT <pid>`) to the running `train_scalars_pinn.py` process so it finishes its current step, writes `model_interrupted.pth`, and releases MPS memory. Confirm it has exited before proceeding:
```bash
ps aux | grep train_scalars_pinn | grep -v grep
# expected: no running training process
```

### Step B — Apply Steps 1–5, Update Existing `v2`/L1 Tests & Add New Unit Tests

### Step C — Docs, Lint, Full Test Suite & CPU Smoke Gate
```bash
.venv/bin/python docs/build_model_docs.py
.venv/bin/python -m ruff format training/train_scalars_pinn.py tests/ docs/build_model_docs.py
.venv/bin/python -m ruff check training/train_scalars_pinn.py tests/ docs/build_model_docs.py --select E4,E7,E9,F
PYTHONPATH=. .venv/bin/python -m pytest -q
PYTHONPATH=. .venv/bin/python training/train_scalars_pinn.py \
  --flow-checkpoint outputs/<date>/rans_v12_base/model_final.pth \
  --smoke --tag smoke_scalars_v3_l2 --device cpu --no-terminal-images
rm -rf outputs/$(date +%Y-%m-%d)/smoke_scalars_v3_l2
```

### Step D — Launch Fresh `25,000`-Step MPS Run & Check Early Gates
```bash
nohup caffeinate -i .venv/bin/python training/train_scalars_pinn.py \
  --flow-checkpoint outputs/<date>/rans_v12_base/model_final.pth \
  --tag scalars_v3_l2 --device mps --no-terminal-images \
  > outputs/launch_scalars_v3_l2.log 2>&1 &
```

| Check Milestone | What to Inspect | Go Gate |
| --- | --- | --- |
| **Step `1,000` (`~16 min`)** | `launch.log` + `progress/iter_001000.png` | `bc_co2` and `bc_h2o` within `1–3x` of `bc_temp` (note: in $L^2$ this is `1–1.7x` in raw residual); `t = 300 s` dry $\text{CO}_2$ min **`>= 415 ppm`**, Temp min **`>= 15.8 °C`** |
| **Step `5,000` (`~1.35 h`)** | `audit_005000.json` + `progress/iter_005000.png` | **`all_passed == True`** (`S1–S6` all green, `S1_temp_rel_err < 10%`), `max_under_co2_ppm == 0.0` (min `>= 420.0 ppm`, mean `~423–435 ppm`), `max_under_temp_c == 0.0` (min `>= 16.0 °C`, mean `~16.4 °C`), `max_rh_violation_pct == 0.0` |
| **Step `25,000` (`~6.8 h`)** | `audit_scalars.json` + `iter_025000.png` | All `S1–S6` green with sharp single-window `S3` plumes across `CO2`, `RH`, and `T`, zero sub-outdoor troughs, and smooth convergence to `lr = 2.5e-5` |