# Assessment & Low-Complexity Fixes: Thermal RANS and Coupled Scalars PINNs

This document audits `EVAL_2026-12-16_RANS_V5_AND_SCALARS.md` against `rans_train.py`, `train_rans_temperature.py`, and `train_scalars_pinn.py`. All recommendations keep the existing network architectures intact and focus strictly on **lowest-complexity fixes** in equations, sampling, boundary/initial conditions, and loss functions.

---

## 1. Evaluation Report Merit Summary

* **Verdicts are solid:** Neither checkpoint should be accepted yet. Thermal RANS v5 fails A11 (2.42 °C overshoot), A12 (isothermal drift), A13 (no buoyancy response), and boundary loss targets; the scalar model fails S1 (closed-room conservation) and S2 (non-monotone flush).
* **RANS root causes in the report were partially off-target:** The buoyancy sign (`residual - Ri_0 * (theta - theta_room) * e_z`), `Ri_0 = 0.0488`, and `theta_room` plumbing are all mathematically correct. Tightening `THETA_HEAD_MIN/MAX` to `[0, 1]` alone will not fix A11 (Table 1.3 shows a +1.6 °C overshoot at mid-range 28 °C -> 29.6 °C).
* **Scalar root causes in the report were on-target:** Out-of-distribution initial conditions and weak closed-room conservation signal are the primary drivers of S1 and S2 failures.

---

## 2. Math & Code Verification

### 2.1 Verified Correct (Do Not Change)

* **RANS non-dimensionalization:** $L_{\text{ref}} = 7.7355\text{ m}$, $U_{\text{ref}} = 12.510\text{ m/s}$, $Re_0 = U_{\text{ref}} L_{\text{ref}} / \nu = 6.4085 \times 10^6$, $\Delta\tau = (24.26, 97.03, 363.87)$, and $Ri_0 = g\beta\Delta T_{\text{span}} L_{\text{ref}} / U_{\text{ref}}^2 = 0.04879$.
* **RANS PDEs:** Skew-symmetric momentum advection, variable-viscosity stress $-2 S_{ij}\partial_j \tilde{\nu}_{\text{eff}} - \tilde{\nu}_{\text{eff}}(\tilde{\nabla}^2\tilde{u}_i + \partial_i(\tilde{\nabla}\cdot\tilde{\mathbf{u}}))$, buoyancy sign (`- Ri_0 (theta - theta_room) e_z`), and skew-symmetric energy PDE are all exact.
* **Scalar constants & PDEs:** `SOURCE_CO2 = 5.5`, `SOURCE_HEAT = 0.05785`, `SOURCE_H2O = 1.886e-5`, `GAMMA_WALL = 3.306e-3`, `cdr_residual`, `window_scalar_residual` (Danckwerts BC), `robin_temp_residual`, and `wall_normals` (`-grad(|d|)/|grad(|d|)|`) are all dimensionally consistent and sign-correct.

### 2.2 Bugs & Bottlenecks Found

| Script(s) | Issue | Impact |
| --- | --- | --- |
| `rans_train.py`, `train_rans_temperature.py` | **Unshuffled interior strata in Stages 1–2:** `sample_interior` concatenates `[bulk, jet, door, edge]` in order, and `make_batch` only shuffles when RAR `anchors` are present (Stages 3–4). | In Stages 1–2, `_tile_rows` assigns each $\mu$ vector to a single geometric region (e.g., row 0 gets 100% bulk, row 7 gets 80% edge). |
| `train_rans_temperature.py` | **Buoyancy drowned out by $10^3\text{–}10^4\times$ in `L_momentum_z`:** Momentum is scaled by $U_{\text{ref}} = 12.51\text{ m/s}$. On a low-speed buoyant row ($\mu = 0.08$), $(Ri_0\Delta\theta)^2 \sim 10^{-5}$ vs $O(10^{-1})$ on high-speed rows. | Adam ignores buoyancy completely (`A13 = -0.00073 m/s`). |
| `train_rans_temperature.py` | **ReLoBraLo zero-init hijack + floor saturation:** Zero-init makes `L_walls_t(0) = L_energy(0) = L_ic_t(0) = 0`, so `ratios_initial` hits `ratio_cap = 10` ($e^{10}/e^1 \approx 8100$) on lookback steps. Floors also sum to `33.0 > K=15` (`26.0 > K=11` in `rans_train.py`). | Starves `windows_t` and `ic_t`; pins most weights static. |
| `train_rans_temperature.py` | **`QUIESCENT_DELTA = 0.02` vs sparse `mu = 0.01`:** `tanh(0.01/0.02) = 0.462` attenuates low-speed inlets by 54%. | Forces raw velocity to inflate $2.16\times$ and damps inlet temperature at low speed. |
| `train_scalars_pinn.py` | **Out-of-distribution initial fields:** `sample_scenario_coefficients` samples `C_dry` in `[900, 1500]` ppm, `x_H2O` in `[0.009, 0.014]`, `T` in `[18, 26]` °C. Gates S1/S2 test `420 ppm`, `28 °C`, and `70% RH` (`x_H2O = 0.0261`). | Explains why S1 has negative $\Delta T$ and $\Delta x_{\text{H2O}}$ and 2.32× $\Delta\text{CO}_2$, while the in-distribution occupancy sweep (800 ppm, 22 °C) has the right signs. |
| `train_scalars_pinn.py` | **Open-window scenarios drown out closed-room conservation by ~50–200×:** `global_conservation_residual` is not normalized by the exchange rate $Q_{\text{in}}$. Open-window terms are $O(8)$, while closed-room source terms are $O(0.04\text{–}0.17)$. | Row 1 (closed room) contributes $<1\%$ to `mass_co2`, `mass_h2o`, `energy_glob`. Missing 0-person closed anchor causes `+19.5 ppm` / `-4.4% RH` drift at $N=0$. |
| `train_scalars_pinn.py` | **ReLoBraLo floor saturation & S2 flush rebound:** Floors sum to `31.5 > K=12`. At $\mu = 0.5$, the room flushes in $\sim 41\text{ s}$ ($\tau \approx 0.14$), while `time_gate = 1 - exp(-2*tau)` keeps rising, causing `411.7 -> 414.9 ppm` rebound. | Fails S2 monotonicity check and disables adaptive balancing. |

---

## 3. Pinpointed Code Fixes & Examples

### 3.1 Shared Fixes (`rans_train.py` & `train_rans_temperature.py`)

#### Fix 1: Always shuffle interior points before tiling parameters
* **Where:** `make_batch()` in both `rans_train.py` and `train_rans_temperature.py`.
* **Change:** Move `rng.shuffle(points, axis=0)` outside the `if extra > 0 and anchors is not None:` block.

```python
    if extra > 0 and anchors is not None:
        points = np.concatenate([sampled.points, anchors], axis=0)[
            : int(config.n_interior)
        ]
    else:
        points = sampled.points.copy()
    # Always shuffle so every mu/param row in Stages 1-4 sees all strata (bulk/jet/door/edge)
    rng.shuffle(points, axis=0)
```

#### Fix 2: Delay ReLoBraLo baseline recording & fix `--static-weights`
* **Where:** `LossBalancer.__init__()` and `LossBalancer.update()` in `rans_train.py` and `train_rans_temperature.py`.
* **Change:** Add `warmup_steps: int = 100` so zero-initialized terms (`walls_t`, `energy`, `ic_t`) are not locked in as `self.initial = 0.0` on step 0, and return consistent weights when `enabled=False`.

```python
class LossBalancer(Generic[BalancerKey]):
    def __init__(
        self,
        keys: Sequence[BalancerKey],
        alpha: float = 0.95,
        beta: float = 0.99,
        temperature: float = 1.0,
        eps: float = 1e-12,
        ref_floor: float = 1e-4,
        ratio_cap: float = 10.0,
        warmup_steps: int = 100,
        enabled: bool = True,
        generator: torch.Generator | None = None,
        floors: Mapping[BalancerKey, float] | None = None,
    ) -> None:
        # ... existing assignments ...
        self.warmup_steps = int(warmup_steps)
        self.steps = 0

    def update(
        self, terms: Mapping[BalancerKey, torch.Tensor]
    ) -> Dict[BalancerKey, float]:
        if not self.enabled:
            return dict(self.weights)
        values = {
            key: max(float(value), 0.0)
            for key, value in terms.items()
            if key in self.weights
        }
        if not values:
            return dict(self.weights)
        self.steps += 1
        if self.steps <= self.warmup_steps:
            self.previous = dict(values)
            return dict(self.weights)
        if self.initial is None:
            self.initial = dict(values)
            self.previous = dict(values)
            return dict(self.weights)
        # ... rest of update() unchanged ...
```

---

### 3.2 Thermal RANS Fixes (`train_rans_temperature.py`)

#### Fix 3: Keep current head; add maximum-principle & isothermal penalties + momentum force-scale normalization
* **Where:** `LOSS_KEYS`, `LossKey`, `Residuals`, `ScalarLosses`, `StepRow`, `interior_residuals()`, `scalar_losses()`, and `RunConfig` / `floors` in `train_rans_temperature.py`.
* **Change:**
  1. Add `"thermal_bounds"` and `"isothermal"` to `LossKey` / `LOSS_KEYS` / `Residuals` / `ScalarLosses` / `StepRow`.
  2. Add `floor_thermal_bounds: float = 2.0` and `floor_isothermal: float = 2.0` to `RunConfig` (and pass them into `floors` in `main()`).
  3. Normalize `momentum` per row by its detached characteristic force scale $s = \max(\max_k \mu_k^2 (u_{\max}/U_{\text{ref}})^2,\; Ri_0 |\theta_{\text{in}} - \theta_{\text{room}}|,\; 0.04)$ (capping amplification at $1/0.04 = 25\times$) so low-speed buoyancy rows are $O(1)$.
  4. Compute `thermal_bounds` and `isothermal` penalties directly on `interior.theta`.

```python
def momentum_force_scale(
    features: torch.Tensor, scales: Scales, min_scale: float = 0.04
) -> torch.Tensor:
    """(N, 1) detached per-row force scale so low-speed buoyant rows are O(1)."""
    mu_max = features[:, 4:10].amax(dim=1, keepdim=True)
    inertia = (mu_max * (float(scales.u_max) / float(scales.u_ref))) ** 2
    buoyancy = float(scales.ri_0) * (features[:, 10:11] - features[:, 11:12]).abs()
    return torch.maximum(
        torch.maximum(inertia, buoyancy),
        torch.full_like(inertia, float(min_scale)),
    ).detach()


def thermal_bounds_residual(
    theta: torch.Tensor, theta_in: torch.Tensor, theta_room: torch.Tensor
) -> torch.Tensor:
    """(N, 1) maximum-principle violation outside [min(theta_in, theta_room), max(...)]."""
    low = torch.minimum(theta_in, theta_room)
    high = torch.maximum(theta_in, theta_room)
    return F.relu(low - theta) + F.relu(theta - high)


def isothermal_residual(
    theta: torch.Tensor, theta_in: torch.Tensor, theta_room: torch.Tensor
) -> torch.Tensor:
    """(K, 1) deviation (theta - theta_room) on isothermal rows where theta_in == theta_room."""
    iso_mask = (theta_in - theta_room).abs().reshape(-1) < 1e-6
    if not iso_mask.any():
        return torch.zeros((1, 1), dtype=theta.dtype, device=theta.device)
    return theta[iso_mask] - theta_room[iso_mask]
```

In `interior_residuals()`:

```python
    mom = momentum_residual(
        interior.uvw,
        interior.pressure,
        interior.coords,
        _effective_viscosity(interior, scales, stage.nu_floor),
        dt_tau=dt_tau,
        du_dtau=interior.du_dtau,
        jac=interior.jacobian,
        lap=interior.laplacian,
        theta=interior.theta,
        theta_room=interior.theta_room,
        ri_0=scales.ri_0,
    )
    force_scale = momentum_force_scale(features, scales)
    theta_in = features[:, 10:11]
    return {
        "momentum": mom / force_scale,
        "continuity": continuity(interior),
        "energy": energy_residual(
            interior.uvw,
            interior.theta,
            interior.theta_room,
            interior.coords,
            alpha_eff,
            dt_tau=dt_tau,
            dtheta_dtau=interior.dtheta_dtau,
            jac=interior.jacobian,
            grad_theta=interior.grad_theta,
            lap_theta=interior.lap_theta,
        ),
        "thermal_bounds": thermal_bounds_residual(
            interior.theta, theta_in, interior.theta_room
        ),
        "isothermal": isothermal_residual(
            interior.theta, theta_in, interior.theta_room
        ),
    }
```

In `scalar_losses()`:

```python
    if "thermal_bounds" in residuals:
        losses["thermal_bounds"] = residuals["thermal_bounds"].pow(2).mean()
    if "isothermal" in residuals:
        losses["isothermal"] = residuals["isothermal"].pow(2).mean()
```

#### Fix 4: Smaller `QUIESCENT_DELTA` & explicit low-speed buoyant row
* **Where:** `QUIESCENT_DELTA` constant and `sample_parameters()` in `train_rans_temperature.py`.
* **Change:**
  1. Set `QUIESCENT_DELTA = 0.004` (so `tanh(0.01 / 0.004) = 0.987`, eliminating the 54% low-speed attenuation while keeping exact `0.0` at $\mu = 0$).
  2. In `sample_parameters()`, dedicate 1 row (when `n >= 5`) to a low-speed buoyant jet ($\mu_k \in [0.03, 0.15]$, $|\theta_{\text{in}} - \theta_{\text{room}}| \ge 0.3$).

```python
    # Inside sample_parameters(n, rng), after building sparse/anchor/high:
    if n >= 5 and n_sparse >= 2:
        # Force the first sparse row to be low-speed + strongly buoyant (covers A13 regime)
        sparse[0, :] = 0.0
        chosen = rng.choice(6, size=int(rng.integers(1, 3)), replace=False)
        sparse[0, chosen] = rng.uniform(0.03, 0.15, size=len(chosen))
        t_room = float(rng.uniform(0.2, 0.8))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        t_in = float(np.clip(t_room + sign * rng.uniform(0.3, 0.6), 0.0, 1.0))
        sparse[0, 6] = t_in
        sparse[0, 7] = t_room
```

---

### 3.3 Coupled Scalars Fixes (`train_scalars_pinn.py`)

#### Fix 5: Expand initial-field sampling to 2000 ppm wet & full psychrometric envelope
* **Where:** `sample_scenario_coefficients()` in `train_scalars_pinn.py`.
* **Change:** Sample `T` in `[16, 30]` °C, `RH` in `[25, 80]` %, convert to `x_H2O`, and sample `C_wet` in `[400, 2000]` ppm before converting to `C_dry = C_wet / (1 - x_H2O)`.

```python
def sample_scenario_coefficients(rng: np.random.Generator, count: int) -> np.ndarray:
    """(count, 3, 12) physical Phi_0 coefficients covering 400..2000 ppm wet, 25..80% RH, 16..30 C."""
    out = np.zeros((count, 3, 12), dtype=np.float64)
    t_mean = rng.uniform(16.0, 30.0, count)
    rh_mean = rng.uniform(25.0, 80.0, count)
    x_mean = rh_to_xh2o_np(t_mean, rh_mean)
    c_wet_mean = rng.uniform(400.0, 2000.0, count)
    c_dry_mean = c_wet_mean / (1.0 - x_mean)

    means = (c_dry_mean, x_mean, t_mean)
    # (beta1_abs, w_abs, alpha0_abs, alpha1_abs, alpha2_abs, az_abs)
    perturb = (
        (25.0, 35.0, 15.0, 15.0, 15.0, 30.0),
        (5e-4, 4e-4, 3e-4, 3e-4, 3e-4, 4e-4),
        (0.5, 0.8, 0.4, 0.4, 0.4, 1.0),
    )
    for field, (b1, w, a0, a1, a2, az) in enumerate(perturb):
        out[:, field, 0] = means[field]
        out[:, field, 1] = rng.uniform(-b1, b1, count)
        out[:, field, 2:8] = rng.uniform(-w, w, (count, 6))
        out[:, field, 8] = rng.uniform(-a0, a0, count)
        out[:, field, 9] = rng.uniform(-a1, a1, count)
        out[:, field, 10] = rng.uniform(-a2, a2, count)
        out[:, field, 11] = rng.uniform(-az, az, count)
    return out
```

#### Fix 6: Add 0-person closed-room anchor & empty-room flush row
* **Where:** `sample_scenario_setup()` in `train_scalars_pinn.py`.
* **Change:** Dedicate row 0 to an empty closed room (kills zero-occupancy drift), row 1 to a crowded closed room (S1), and row 2 to an empty open-window flush (S2).

```python
    params = sample_parameters(batch, rng)
    params[0, :6] = 0.0  # row 0: empty closed-room anchor (must stay flat)
    if batch > 1:
        params[1, :6] = 0.0  # row 1: crowded closed-room accumulation (S1)
    if batch > 2 and params[2, :6].sum() < 0.5:
        params[2, :6] = rng.uniform(0.2, 0.8, size=6)  # row 2: empty-room flush (S2)
    mus = params[:, :6].copy()
    t_in = T_MIN_C + DELTA_T_C * params[:, 6]
    people = np.zeros(batch, dtype=np.int64)
    people[0] = 0
    if batch > 1:
        people[1] = int(rng.integers(15, N_MAX + 1))
    if batch > 2:
        people[2] = 0
    for index in range(3, batch):
        people[index] = int(rng.integers(0, N_MAX + 1))
```

#### Fix 7: Normalize `global_conservation_residual` by exchange rate & add empty-room flush bound
* **Where:** `global_conservation_residual()`, `compute_loss_terms()`, and `ScalarConfig` in `train_scalars_pinn.py`.
* **Change:**
  1. Make `global_conservation_residual` dimensionless and divide by `max(1.0, (HORIZON_S / volume_m3) * q_in)` so closed-room conservation ($Q_{\text{in}} = 0$) is $O(1)$ alongside open-window flushing.
  2. Add a soft bound penalty on `pred_bulk` when `n_people == 0` so empty-room flushing cannot dip below ambient and rebound (S2).
  3. Lower ReLoBraLo floors in `ScalarConfig` so $\sum \text{floors} = 9.0 < K = 12$: `floor_pde=0.5`, `floor_window=1.0`, `floor_bc=0.5`, `floor_global=1.0`.

```python
def global_conservation_residual(
    mean_dphi_dt: torch.Tensor,
    n_people: torch.Tensor,
    source_rate: float,
    window_exchange: torch.Tensor,
    wall_loss: torch.Tensor,
    volume_m3: float,
    delta_phi: float,
    q_in_m3_s: torch.Tensor | None = None,
    t_ref: float = HORIZON_S,
) -> torch.Tensor:
    """(B,) dimensionless room-mean balance, normalized by max(1, t_ref * Q_in / V)."""
    raw = (
        t_ref * mean_dphi_dt
        - (t_ref / volume_m3)
        * (n_people * float(source_rate) + window_exchange - wall_loss)
    ) / float(delta_phi)
    if q_in_m3_s is not None:
        scale = torch.clamp((t_ref / volume_m3) * q_in_m3_s, min=1.0).detach()
        raw = raw / scale
    return raw
```

In `compute_loss_terms()` (inside the global conservation block):

```python
        q_in_g = (window_areas_t * u_in_g[:, 0]).sum().reshape(1)
        # ... inside `for field in range(3):` ...
        residual_glob = global_conservation_residual(
            mean_dphi_dt[field].reshape(1),
            setup.n_people[index].reshape(1),
            SOURCE_CO2 if field == 0 else SOURCE_H2O if field == 1 else SOURCE_HEAT,
            window_exchange[field].reshape(1),
            wall_loss.reshape(1),
            volume,
            FIELD_DELTAS[field],
            q_in_m3_s=q_in_g,
        )
        # Empty-room maximum-principle bound (prevents S2 overshoot below ambient)
        if float(setup.n_people[index]) == 0.0:
            phi0_mean = setup.coefficients[index, field, 0]
            phi_lo = torch.minimum(phi0_mean, phi_in_all[field][index])
            phi_hi = torch.maximum(phi0_mean, phi_in_all[field][index])
            overshoot = (
                F.relu(phi_lo - pred_bulk[:, field])
                + F.relu(pred_bulk[:, field] - phi_hi)
            ).mean() / float(FIELD_DELTAS[field])
            residual_glob = residual_glob.abs().mean() + overshoot
        else:
            residual_glob = residual_glob.abs().mean()
        collected[key].append(residual_glob)
```

---

## 4. Unit Tests for the Equation Fixes

Add these tests (e.g., in `tests/test_equation_fixes.py`) and run with `pytest` before launching training.

```python
"""Unit tests for RANS thermal penalties, momentum scaling, and scalar conservation fixes."""

import math
import torch
import numpy as np

from training.train_rans_temperature import (
    Scales,
    momentum_force_scale,
    thermal_bounds_residual,
    isothermal_residual,
)
from training.train_scalars_pinn import (
    DELTA_C_PPM,
    DELTA_T_C,
    DELTA_X,
    HORIZON_S,
    SOURCE_CO2,
    SOURCE_H2O,
    SOURCE_HEAT,
    cdr_residual,
    closed_room_expected_delta,
    global_conservation_residual,
    sample_scenario_coefficients,
)


def _dummy_scales() -> Scales:
    return Scales(
        centre=np.zeros(3),
        l_ref=7.7355,
        u_ref=12.510,
        re_0=6.4e6,
        u_max=5.0,
        window_edges=(0.0, 15.0, 75.0, 300.0),
        d_tau=(24.26, 97.03, 363.87),
        ri_0=0.0488,
    )


def test_momentum_force_scale_amplifies_low_speed_buoyancy():
    scales = _dummy_scales()
    # Row 0: high speed (mu=0.9), Row 1: low speed + buoyant (mu=0.08, dtheta=0.5), Row 2: quiescent
    features = torch.zeros((3, 12), dtype=torch.float64)
    features[0, 4:10] = 0.9
    features[1, 4] = 0.08
    features[1, 10] = 1.0
    features[1, 11] = 0.5
    s = momentum_force_scale(features, scales, min_scale=0.04)
    assert math.isclose(float(s[0]), (0.9 * 5.0 / 12.510) ** 2, rel_tol=1e-5)
    assert math.isclose(float(s[1]), 0.04, rel_tol=1e-5)  # floor caps 1/s at 25x
    assert math.isclose(float(s[2]), 0.04, rel_tol=1e-5)
    assert not s.requires_grad


def test_thermal_bounds_and_isothermal_penalties():
    theta_in = torch.tensor([[0.2], [0.6], [0.5], [0.8]])
    theta_room = torch.tensor([[0.4], [0.4], [0.5], [0.8]])
    # Row 0: inside [0.2, 0.4]; Row 1: overshoots 0.6 by +0.1; Row 2: iso exact; Row 3: iso off by -0.05
    theta = torch.tensor([[0.3], [0.7], [0.5], [0.75]])

    bounds = thermal_bounds_residual(theta, theta_in, theta_room)
    assert torch.allclose(bounds, torch.tensor([[0.0], [0.1], [0.0], [0.05]]), atol=1e-6)

    iso = isothermal_residual(theta, theta_in, theta_room)
    assert iso.shape == (2, 1)
    assert torch.allclose(iso, torch.tensor([[0.0], [-0.05]]), atol=1e-6)


def test_scalar_closed_room_analytic_conservation():
    """Uniform linear ramp phi(t) = phi0 + (N*q/V)*t with mu=0 must give ~0 CDR & global residuals."""
    volume = 415.0
    n_people = 30.0
    l_ref = 7.7355
    expected = closed_room_expected_delta(int(n_people), HORIZON_S, volume)

    sources = (SOURCE_CO2, SOURCE_H2O, SOURCE_HEAT)
    deltas = (DELTA_C_PPM, DELTA_X, DELTA_T_C)
    exp_vals = (expected["co2_ppm"], expected["x_h2o"], expected["temp_c"])

    for src, delta, dphi in zip(sources, deltas, exp_vals):
        # Uniform field: grad = 0, hess = 0, u = 0, dphi/dtau = dphi
        dphi_dtau = torch.tensor([[dphi]], dtype=torch.float64)
        zeros3 = torch.zeros((1, 3), dtype=torch.float64)
        d_eff = torch.tensor([[1e-3]], dtype=torch.float64)
        src_density = torch.tensor([[n_people * src / volume]], dtype=torch.float64)

        r_cdr = cdr_residual(dphi_dtau, zeros3, zeros3, zeros3, d_eff, d_eff, src_density, delta, l_ref)
        assert float(r_cdr.abs()) < 1e-12

        mean_dphi_dt = torch.tensor([dphi / HORIZON_S], dtype=torch.float64)
        r_glob = global_conservation_residual(
            mean_dphi_dt=mean_dphi_dt,
            n_people=torch.tensor([n_people], dtype=torch.float64),
            source_rate=src,
            window_exchange=torch.tensor([0.0], dtype=torch.float64),
            wall_loss=torch.tensor([0.0], dtype=torch.float64),
            volume_m3=volume,
            delta_phi=delta,
            q_in_m3_s=torch.tensor([0.0], dtype=torch.float64),
        )
        assert float(r_glob.abs()) < 1e-12


def test_global_conservation_normalization_balances_open_and_closed():
    """Open-window exchange error and closed-room source error should both be O(1)."""
    volume = 415.0
    # Closed room with 0 predicted dphi/dt and 30 people -> raw error is ~0.12 in CO2
    r_closed = global_conservation_residual(
        mean_dphi_dt=torch.tensor([0.0]),
        n_people=torch.tensor([30.0]),
        source_rate=SOURCE_CO2,
        window_exchange=torch.tensor([0.0]),
        wall_loss=torch.tensor([0.0]),
        volume_m3=volume,
        delta_phi=DELTA_C_PPM,
        q_in_m3_s=torch.tensor([0.0]),
    )
    # Open room (Q_in = 10 m^3/s, exchange = -10000 ppm m^3/s) with 0 predicted dphi/dt
    r_open = global_conservation_residual(
        mean_dphi_dt=torch.tensor([0.0]),
        n_people=torch.tensor([0.0]),
        source_rate=SOURCE_CO2,
        window_exchange=torch.tensor([-10_000.0]),
        wall_loss=torch.tensor([0.0]),
        volume_m3=volume,
        delta_phi=DELTA_C_PPM,
        q_in_m3_s=torch.tensor([10.0]),
    )
    # Without normalization r_open / r_closed ~ 60x; with normalization it is < 10x
    assert abs(float(r_open)) / abs(float(r_closed)) < 10.0


def test_scalar_initial_sampling_covers_2000_ppm_wet():
    rng = np.random.default_rng(0)
    coeffs = sample_scenario_coefficients(rng, 2000)
    c_dry = coeffs[:, 0, 0]
    x_h2o = coeffs[:, 1, 0]
    c_wet = c_dry * (1.0 - x_h2o)
    assert c_wet.min() < 420.0
    assert c_wet.max() > 1980.0
    assert coeffs[:, 2, 0].min() < 16.5 and coeffs[:, 2, 0].max() > 29.5
```