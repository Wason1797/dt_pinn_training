# Coupled Scalar PINN — Training Fixes & Evaluation Plan

Target file: `training/train_scalars_pinn.py` (keeps the existing 390,531-parameter `ConditionedScalarsRFFMLP` architecture intact—no new weights or `MODEL_ARCH` bump required).

These five fixes directly resolve the `S1` moisture collapse (`-2.52e-6` vs. `+4.11e-4`), `S2` flush non-monotonicity, the 100× advection-vs-conservation loss imbalance, and the audit/plotting gaps identified in `EVAL_2026-12-18_SCALARS_READINESS.md`.

---

## 1. Five Targeted Fixes (`training/train_scalars_pinn.py`)

### Fix 1 — Gate outdoor air out of conditioning when windows are shut (fixes `S1` moisture leak)

**Why:** `S4` (`np.diff` across $N \in \{0, 10, 20, 40\}$) already matches the analytic moisture source rate to `0.7%`, proving the source is learned. `S1` fails because $x_{\text{in}} - x_0 = -0.00435$ ($-10.7\times$ the 30-person source) enters `cond` raw even when $\mu = 0$, so a 9.4% spurious leak toward outdoor `x_in` cancels the occupant source.

**Where:** `build_conditioning_vectors()` in `training/train_scalars_pinn.py`.

```python
SCALAR_QUIESCENT_DELTA = 0.004
```

Inside `build_conditioning_vectors()`, before `return torch.cat(...)`:

```python
    q_gate = torch.tanh(window_mus.sum(dim=1) / SCALAR_QUIESCENT_DELTA)
    c_mean = phi0_anchors_phys[..., 0].mean(dim=1)
    x_mean = phi0_anchors_phys[..., 1].mean(dim=1)
    t_mean = phi0_anchors_phys[..., 2].mean(dim=1)
    c_in_eff = c_mean + q_gate * (c_amb_ppm - c_mean)
    x_in_eff = x_mean + q_gate * (x_in - x_mean)
    t_in_eff = t_mean + q_gate * (t_in_c - t_mean)
```

Replace `c_amb_ppm`, `x_in`, and `t_in_c` in the `torch.cat([...])` return with `c_in_eff`, `x_in_eff`, and `t_in_eff`. At $\mu = 0$, the network is mathematically blind to outdoor air.

---

### Fix 2 — Flow-adapted `time_gate` (fixes `S2` flush rebound, zero new parameters)

**Why:** At $\mu = 0.5$ ($Q_{\text{in}} \approx 22.8\text{ m}^3/\text{s}$), the room flushes with time constant $V/Q_{\text{in}} = 18.1\text{ s}$ ($\exp(-16.6\,\tau)$), while the fixed `time_gate = 1 - exp(-2 * tau)` has a $150\text{ s}$ time constant ($8.3\times$ too slow). Forcing `delta_net` to drop steeply to cancel `time_gate`'s rise causes the `tau = 0.5` undershoot and `tau = 1.0` rebound.

**Where:** `ConditionedScalarsRFFMLP.forward()` in `training/train_scalars_pinn.py`.

```python
TIME_GATE_BASE_RATE = 2.0
TIME_GATE_FLOW_GAIN = 30.0
```

Replace the `time_gate = ...` line in `ConditionedScalarsRFFMLP.forward()` with:

```python
        q_star = cond[:, 7:8].clamp(min=0.0)
        decay_rate = TIME_GATE_BASE_RATE + TIME_GATE_FLOW_GAIN * q_star
        time_gate = 1.0 - torch.exp(-decay_rate * tau_tilde.to(dtype=x_tilde.dtype))
```

* At `q_star = 0` (closed room): `decay_rate = 2.0` (unchanged).
* At `q_star = 0.5` (`S2` flush): `decay_rate = 17.0` (matches the `16.6` physical turnover rate).
* At `tau = 0`: `time_gate == 0.0` identically (`S6` exact).

---

### Fix 3 — Normalize `window_scalar_residual` and `cdr_residual` by advection scale + damp $t = 0$ window jump

**Why:** At $\mu = 0.5$, $(t_{\text{ref}} / L_{\text{ref}}) u_{\text{in}} \approx 97$, and at $\tau \to 0$ the hard IC ($\hat{\phi} = \phi_0 \neq \phi_{\text{in}}$) creates an irreducible discontinuity floor in `win_*` (`~1.0–1.6`). This starves `mass_*` (`~0.014`) to ~0.5% of total loss.

**Where:** `cdr_residual()`, `window_scalar_residual()`, and the window BC loop in `compute_loss_terms()`.

```python
WINDOW_STARTUP_TAU = 0.02
```

1. In `cdr_residual()`, normalize by detached local advection scale:
   ```python
   adv_scale = torch.clamp(
       (t_ref / l_ref) * u_total.norm(dim=1, keepdim=True), min=1.0
   ).detach()
   return (
       dphi_dtau
       + (t_ref / l_ref) * advection
       - (t_ref / l_ref**2) * diffusion
       - t_ref * source
   ) / (float(delta_phi) * adv_scale)
   ```
2. In `window_scalar_residual()`, normalize by detached inflow advection scale and accept an optional `tau_tilde` to smoothly damp the incompatible $t = 0$ jump:
   ```python
   def window_scalar_residual(
       phi_hat: torch.Tensor,
       phi_in: torch.Tensor,
       normal_grad_phi: torch.Tensor,
       u_normal_in: torch.Tensor,
       d_parallel: torch.Tensor,
       delta_phi: float,
       l_ref: float,
       t_ref: float = HORIZON_S,
       tau_tilde: torch.Tensor | None = None,
   ) -> torch.Tensor:
       adv_scale = torch.clamp((t_ref / l_ref) * u_normal_in, min=1.0).detach()
       res = (
           (t_ref / l_ref) * u_normal_in * (phi_hat - phi_in)
           - (t_ref / l_ref**2) * d_parallel * normal_grad_phi
       ) / (float(delta_phi) * adv_scale)
       if tau_tilde is not None:
           res = res * torch.tanh(tau_tilde / WINDOW_STARTUP_TAU).detach()
       return res
   ```
3. In `compute_loss_terms()`, pass `tau_tilde=tau_w` into `window_scalar_residual(...)`.

---

### Fix 4 — Rebalance `floor_global` (without memorizing audit states)

**Why:** Do **not** hardcode the exact `S1`/`S2`/`S4` audit states into training—that invalidates them as held-out generalization gates. Instead, once Fix 3 brings `pde_*` and `win_*` onto the same scale as `mass_*`, raise `DEFAULT_SCALAR_FLOOR_GLOBAL` while keeping the floor sum strictly below $K = 12$.

**Where:** `DEFAULT_SCALAR_FLOOR_*` constants in `training/train_scalars_pinn.py`.

```python
DEFAULT_SCALAR_FLOOR_PDE = 0.5
DEFAULT_SCALAR_FLOOR_WINDOW = 0.75
DEFAULT_SCALAR_FLOOR_BC = 0.5
DEFAULT_SCALAR_FLOOR_GLOBAL = 1.75
```

Total floor sum = $3 \times (0.5 + 0.75 + 0.5 + 1.75) = \mathbf{10.5 < 12}$, giving global conservation a `3.5:1` floor priority over `pde`/`bc` while leaving ReLoBraLo free to adapt.

---

### Fix 5 — Fix `S1` Robin expectation, `S2` timestamps, periodic audits, progress plots & provenance

**Where:** `ScalarConfig`, `closed_room_expected_delta`, `plot_scalars_progress`, `audit_scalars_field`, and `main()` in `training/train_scalars_pinn.py`.

1. **Add `S1` Robin temperature expectation:**
   ```python
   def closed_room_expected_delta_robin(
       n_people: int, seconds: float, volume_m3: float, wall_area_m2: float
   ) -> dict[str, float]:
       """Closed-room accumulation including Robin wall heat loss for temperature."""
       base = closed_room_expected_delta(n_people, seconds, volume_m3)
       k_wall = wall_area_m2 * GAMMA_WALL / volume_m3
       if k_wall > 0.0:
           base["temp_c"] = (
               float(n_people)
               * SOURCE_HEAT
               / (wall_area_m2 * GAMMA_WALL)
               * (1.0 - math.exp(-k_wall * seconds))
           )
       return base
   ```
   Use this in `audit_scalars_field()` to record `S1_expected_temp_c` (`~0.743 K` for 30 people, 300 s) alongside `S1_delta_temp_c`.

2. **Fix `S2` flush timestamps and save the means:**
   At $\mu = 0.5$, `tau = 0.5` ($150\text{ s}$) is already 8.3 air changes past $t = 0$ (only `0.25 ppm` from steady state). Evaluate `S2` at physically observable flush points `tau = (0.0, 0.05, 0.20, 1.0)` (`0, 15, 60, 300 s`) and save all three field means at each `tau` in `audit_scalars.json`:
   ```python
   s2_taus = (0.0, 0.05, 0.20, 1.0)
   s2_means = [value(flush, t).mean(axis=0) for t in s2_taus]
   numbers["S2_taus"] = list(s2_taus)
   numbers["S2_co2_means"] = [float(m[0]) for m in s2_means]
   numbers["S2_x_means"] = [float(m[1]) for m in s2_means]
   numbers["S2_temp_means"] = [float(m[2]) for m in s2_means]
   numbers["S2_pass"] = bool(
       all(
           s2_means[i][f] > s2_means[i + 1][f]
           for f in range(3)
           for i in range(len(s2_means) - 1)
       )
   )
   ```

3. **Periodic audits & provenance:**
   * Add `audit_every: int = 5000` and `data_free: bool = True` to `ScalarConfig` (set `audit_every=0` in `--smoke`).
   * In `main()`, run `audit_scalars_field()` every `cfg.audit_every` steps and write both `audit_<global_step:06d>.json` and `audit_scalars.json`.

4. **Fixed progress-plot colour ranges (`plot_scalars_progress()`):**
   Replace auto-scaled `co2_lo/hi` and `temp_lo/hi` with fixed ranges (`380.0 .. 1500.0` ppm for dry/wet CO₂, `10.0 .. 35.0` °C for temperature, `0.0 .. 100.0` % for RH) so iterations are directly comparable by eye.

---

## 2. Unit Tests (`tests/test_scalar_fixes.py`)

Run with `uv run pytest -q tests/test_scalar_fixes.py` before launching training:

```python
"""Regression tests for the coupled scalar PINN fixes."""

from __future__ import annotations

import math
import torch

from training.train_scalars_pinn import (
    DELTA_C_PPM,
    DELTA_T_C,
    DELTA_X,
    GAMMA_WALL,
    HORIZON_S,
    SCALAR_LOSS_KEYS,
    SOURCE_HEAT,
    ConditionedScalarsRFFMLP,
    ScalarConfig,
    balancer_floors,
    build_conditioning_vectors,
    cdr_residual,
    closed_room_expected_delta_robin,
    window_scalar_residual,
)


def test_conditioning_blinds_outdoor_air_when_windows_are_shut():
    anchors = torch.zeros((2, 25, 3))
    anchors[..., 0] = 420.0
    anchors[..., 1] = 0.0115
    anchors[..., 2] = 20.0
    areas = torch.ones(6)
    mus_shut = torch.zeros((2, 6))
    cond = build_conditioning_vectors(
        n_people=torch.tensor([30.0, 30.0]),
        window_mus=mus_shut,
        c_amb_ppm=torch.tensor([420.0, 1200.0]),
        t_in_c=torch.tensor([16.0, 32.0]),
        x_in=torch.tensor([0.004, 0.020]),
        phi0_anchors_phys=anchors,
        window_areas_m2=areas,
    )
    assert torch.allclose(cond[0], cond[1], atol=1e-6)


def test_flow_adapted_time_gate_is_exact_at_t0_and_faster_when_open():
    torch.manual_seed(0)
    net = ConditionedScalarsRFFMLP()
    x = torch.zeros((2, 3))
    phi0 = torch.tensor([[800.0, 0.010, 22.0], [800.0, 0.010, 22.0]])
    cond = torch.zeros((2, net.cond_dim))
    cond[0, 7] = 0.0  # closed
    cond[1, 7] = 0.5  # half open
    # Hard t=0 exactness (S6)
    pred0 = net(x, torch.zeros((2, 1)), cond, phi0)
    assert torch.allclose(pred0, phi0, atol=1e-6)
    # Faster response at tau=0.05 when open vs closed
    with torch.no_grad():
        net.head_co2[-1].weight.zero_()
        net.head_co2[-1].bias.fill_(1.0)
        pred_early = net(x, torch.full((2, 1), 0.05), cond, phi0)
    assert float(pred_early[1, 0] - phi0[1, 0]) > 4.0 * float(pred_early[0, 0] - phi0[0, 0])


def test_window_and_cdr_advection_normalization_bounds_high_speed_residuals():
    u_fast = torch.tensor([[0.0, -5.0, 0.0]])
    grad = torch.tensor([[0.0, 100.0, 0.0]])
    zeros1 = torch.zeros((1, 1))
    zeros3 = torch.zeros((1, 3))
    r_cdr = cdr_residual(
        zeros1, grad, zeros3, u_fast, torch.tensor([[1e-3]]), torch.tensor([[1e-3]]),
        zeros1, DELTA_C_PPM, l_ref=7.7355,
    )
    assert abs(float(r_cdr)) < 1.0  # O(0.1), not O(20)
    r_win_t0 = window_scalar_residual(
        torch.tensor([[1400.0]]), torch.tensor([[420.0]]), zeros1,
        torch.tensor([[5.0]]), torch.tensor([[1e-3]]), DELTA_C_PPM,
        l_ref=7.7355, tau_tilde=torch.tensor([[0.0]]),
    )
    assert float(r_win_t0) == 0.0


def test_robin_closed_room_temperature_matches_analytic_solution():
    vol, area = 413.4378, 486.8
    exp = closed_room_expected_delta_robin(30, HORIZON_S, vol, area)
    k = area * GAMMA_WALL / vol
    analytic = (30 * SOURCE_HEAT / (area * GAMMA_WALL)) * (1.0 - math.exp(-k * HORIZON_S))
    assert math.isclose(exp["temp_c"], analytic, rel_tol=1e-6)
    assert 0.70 < exp["temp_c"] < 0.78


def test_rebalanced_scalar_floors_sum_below_term_count():
    floors = balancer_floors(ScalarConfig())
    assert sum(floors.values()) < len(SCALAR_LOSS_KEYS)
    assert floors["mass_h2o"] == 1.75
```

---

## 3. Execution & Acceptance Checklist

1. **Wait for v6 flow checkpoint** to finish and pass its acceptance gates (`A1/A9`, `A4 <= 0.40`, `A11/A12`, `A13 > +0.02 m/s`, `L_windows_t` drop `>= 10×`, `L_walls_t < 1e-3`).
2. **Apply Fixes 1–5** to `training/train_scalars_pinn.py` and run `uv run pytest -q`.
3. **Smoke check:**
   ```bash
   uv run python training/train_scalars_pinn.py \
     --flow-checkpoint outputs/<date>/<v6-flow-tag>/model_final.pth \
     --smoke --no-terminal-images --tag scalars_v2_smoke
   ```
4. **Full training run** (always use a fresh `--tag` so no prior run is overwritten):
   ```bash
   caffeinate -i uv run python training/train_scalars_pinn.py \
     --flow-checkpoint outputs/<date>/<v6-flow-tag>/model_final.pth \
     --tag scalars_pinn_v2 --run-date <YYYY-MM-DD> --no-terminal-images
   ```
5. **Accept only when:**
   * `audit_scalars.json` reports `all_passed: true` (`S1` CO₂ and moisture `< 4%` error, `S1` temperature within `~10%` of `S1_expected_temp_c`, `S2` strictly decreasing across `tau = (0.0, 0.05, 0.20, 1.0)`, `S3–S6` pass).
   * Periodic `audit_005000.json .. audit_025000.json` show steady convergence.
   * Re-running `scripts/eval_scalars.py` at 256 and 1,024 interior points confirms all gates hold without sample noise.