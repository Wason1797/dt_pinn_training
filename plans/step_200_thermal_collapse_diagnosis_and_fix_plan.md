# Step-200 Thermal Collapse & Airflow Regression: Diagnosis and Minimal Fix Plan

Diagnosis of the 200-step run failure (`theta_in response 0.00010 < 0.00200`, `A4 = 2.99`, `A1 = 0.8268`, `A10 = 0.0`) in `training/train_rans_temperature.py`, with three minimal fixes to resolve both regressions without changing the network architecture.

---

## 1. Root Causes

### 1.1 Thermal Collapse (`A14 = 0.00010`): L1 `ic_t` Kink Overpowers L2 `windows_t`
* **`ic_t` is L1 (`abs().mean()`) while `windows_t` is L2 (`pow(2).mean()`).** Because the temperature head is zero-initialized at $\theta \equiv \theta_{\text{room}}$, `windows_t` is the only term pulling $\theta$ away from $\theta_{\text{room}}$.
* **`max(1.0, floor)` in `LossBalancer.__init__` collapsed the warmup weight ratios.** After scaling floors down by $4\times$ (`FLOOR_WINDOWS_T = 1.0`, `FLOOR_WALLS_T = 0.25`, `FLOOR_ENERGY = 0.5`), `max(1.0, floor)` clamped `ic_t`, `walls_t`, `energy`, `thermal_bounds`, and `isothermal` all back up to `1.0`. The `windows_t : ic_t` ratio dropped from **4:1** (previous v5 run) to **1:1** for the entire 100-step warmup.
* **Quantitative match:** Across an 8-row batch (2 isothermal rows, 2 sparse rows, Window 1 ramp/frame taper), the batch-averaged gradient of `w_windows_t * L_windows_t` near $\theta = \theta_{\text{room}}$ is $\sim 0.29$. The instant step 1 nudges $\theta$ off $\theta_{\text{room}}$, the L1 subgradient of `w_ic_t * L_ic_t` snaps on at magnitude **`1.00`** across 100% of IC points ($3.4\times$ stronger), pinning the head at one Adam step ($\approx 0.0001$).
* **Step-101 lock-in:** At the end of warmup, `balancer.initial` records `L_windows_t ≈ 0.09` while `L_ic_t ≈ 1e-4` and `L_walls_t / L_energy / L_thermal_bounds / L_isothermal ≈ 1e-8`, so ReLoBraLo never rescues `windows_t` in steps 101–200.

### 1.2 Airflow Regression (`A4 = 2.99`, `A1 = 0.83`, `A10 = 0.0`): 400× Momentum Amplification + Weakened Airflow Floors
* **`momentum_force_scale` inflates `L_momentum` by 16×–400×.** With `ref_inertia = (u_max / u_ref)^2 = 0.160` and `MOMENTUM_FORCE_SCALE_FLOOR = 0.008`, `force_scale` drops to `0.05` on the closed-room anchor ($\mu = 0$) and low-speed rows, and `0.25` at $\mu = 0.5$. Squaring `mom / force_scale` amplifies `L_momentum` by:
  * **400×** on the closed-room anchor ($\mu = 0$), where $\mathbf{u} \equiv 0$ identically via `quiescent_gate` so `mom = grad(p)` (pressure is ungated and non-zero on a warm-started model),
  * **43×–400×** on low-speed rows, and **16×** on mid-speed rows.
* **Airflow constraints were weakened 3×–4× relative to `ic` during warmup.** `w_continuity` dropped `5.0 -> 1.25` and `w_windows` dropped `8.0 -> 2.0`, while L1 `w_ic` stayed at `1.0`. Combined with the 40–400× momentum spike and global `grad_clip = 10.0`, the warm-started airflow destabilizes immediately and starves the shared `self.first` / thermal gradients.

---

## 2. Minimal Fixes (`training/train_rans_temperature.py`)

### Fix A — Switch `ic_t` from L1 to L2 in `scalar_losses()`
Removes the non-smooth kink at $\theta = \theta_{\text{room}}$ so `ic_t` gradient vanishes at zero deviation just like `windows_t`, `walls_t`, and `energy`.

In `scalar_losses()`:
```python
    if stage.transient and "ic_t" in residuals:
        losses["ic_t"] = residuals["ic_t"].pow(2).mean()
```

*(Recommended: also raise `FLOOR_WINDOWS_T` from `1.0` to `2.0` so thermal inlet forcing leads the other thermal terms from step 0; total steady floors become `10.25 < 15`.)*

### Fix B — Preserve sub-1.0 floors and unfloored ratios during warmup in `LossBalancer`
Add `base_weight: float = 1.0` to `LossBalancer.__init__()` (keeping default `1.0` for backward compatibility with existing tests) and remove the `max(1.0, ...)` clamp:

```python
class LossBalancer(Generic[BalancerKey]):
    def __init__(
        self,
        keys: Sequence[BalancerKey],
        alpha: float = 0.95,
        beta: float = 0.99,
        temperature: float = 1.0,
        eps: float = 1e-12,
        warmup_steps: int = BALANCER_WARMUP_STEPS,
        ref_floor: float = 1e-4,
        ratio_cap: float = 10.0,
        base_weight: float = 1.0,
        enabled: bool = True,
        generator: torch.Generator | None = None,
        floors: Mapping[BalancerKey, float] | None = None,
    ) -> None:
        # ... existing assignments ...
        self.floors: Dict[BalancerKey, float] = dict(floors or {})
        self.weights: Dict[BalancerKey, float] = {
            key: float(self.floors.get(key, base_weight)) for key in self.keys
        }
```

In `main()` of `training/train_rans_temperature.py`, pass `base_weight=0.25` when constructing `LossBalancer`:
```python
        balancer = LossBalancer(
            keys,
            alpha=cfg.balance_alpha,
            beta=cfg.balance_beta,
            floors=floors,
            temperature=cfg.balance_temperature,
            base_weight=0.25,
            enabled=cfg.balance_enabled,
            generator=torch.Generator().manual_seed(cfg.seed + index),
        )
```
This restores the exact v5 relative hierarchy during warmup (`windows=2.0`, `continuity=1.25`, `windows_t=1.0–2.0`, `flux/slab=0.75`, `momentum/energy/tbnd/iso=0.5`, `walls_t/door_flux/doors/sealed/ic/ic_t=0.25`).

### Fix C — Re-center `momentum_force_scale` at `mu = 0.5` and skip closed ($\mu = 0$) rows
Keeps overall `L_momentum` at $\sim 1\times$ relative to `continuity` and `windows`, stops the 400× closed-room pressure spike, and still gives the A13 low-speed buoyancy row a $43\times$ squared boost over $\mu = 1.0$ and $2.7\times$ over $\mu = 0.5$.

Replace `MOMENTUM_FORCE_SCALE_FLOOR` and `momentum_force_scale()` in `training/train_rans_temperature.py`:
```python
MOMENTUM_FORCE_SCALE_REF_MU = 0.5
MOMENTUM_FORCE_SCALE_FLOOR = 0.012  # raw force units (~0.30 * ref_scale; max ~11x squared weight)


def momentum_force_scale(
    features: torch.Tensor,
    scales: Scales,
    min_scale: float = MOMENTUM_FORCE_SCALE_FLOOR,
) -> torch.Tensor:
    """(N, 1) detached per-row force scale normalized to 1.0 at mu=0.5 and mu=0."""
    u_ratio = float(scales.u_max) / float(scales.u_ref)
    mu_max = features[:, 4:10].amax(dim=1, keepdim=True)
    inertia = (mu_max * u_ratio) ** 2
    buoyancy = float(scales.ri_0) * (features[:, 10:11] - features[:, 11:12]).abs()
    ref_scale = (MOMENTUM_FORCE_SCALE_REF_MU * u_ratio) ** 2
    raw = torch.maximum(
        torch.maximum(inertia, buoyancy),
        torch.full_like(inertia, float(min_scale)),
    )
    scale = raw / ref_scale
    # Do not amplify closed-room (mu == 0) rows where u == 0 identically.
    return torch.where(mu_max > 0.0, scale, torch.ones_like(scale)).detach()
```

---

## 3. Unit Test Updates

### 3.1 Update `tests/test_equation_fixes.py`
Update `test_momentum_force_scale_amplifies_low_speed_buoyancy` for the `mu = 0.5` reference and closed-room guard:
```python
def test_momentum_force_scale_amplifies_low_speed_buoyancy():
    module = train_rans_temperature
    scales = _dummy_scales()
    features = torch.zeros((4, 12), dtype=torch.float64)
    features[0, 4:10] = 0.9   # high speed
    features[1, 4:10] = 0.5   # reference speed -> scale == 1.0
    features[2, 4] = 0.08     # low-speed buoyant (A13 regime)
    features[2, 10] = 1.0
    features[2, 11] = 0.5
    # row 3: closed room (mu == 0) -> scale == 1.0 (no amplification)
    scale = module.momentum_force_scale(features, scales)
    assert torch.isclose(scale[1], torch.tensor(1.0, dtype=torch.float64))
    assert torch.isclose(scale[3], torch.tensor(1.0, dtype=torch.float64))
    assert float(scale[0]) > float(scale[1]) > float(scale[2])
    assert not scale.requires_grad
```

### 3.2 Add a regression test for `LossBalancer(base_weight=...)` and L2 `ic_t`
Append to `tests/test_rans_temperature_training.py`:
```python
def test_balancer_preserves_sub_unit_floors_and_base_weight():
    balancer = LossBalancer(
        ["windows", "walls_t", "ic_t"],
        floors={"windows": 2.0, "walls_t": 0.25},
        base_weight=0.25,
    )
    assert balancer.initial_weights() == {
        "windows": 2.0,
        "walls_t": 0.25,
        "ic_t": 0.25,
    }


def test_ic_t_uses_squared_loss():
    stage = Stage("w1", 1, 1, 5e-4, True, True, SampleConfig(1, 1, 1, 1))
    ic_t = torch.tensor([[0.1], [-0.1]], dtype=torch.float64)
    losses = scalar_losses({"ic_t": ic_t}, stage)
    assert torch.isclose(losses["ic_t"], torch.tensor(0.01, dtype=torch.float64))
```

---

## 4. Verification Before Long Run

1. Run `.venv/bin/python -m pytest -q` and confirm all tests pass.
2. Run a 250-step check on `train_rans_temperature.py` (with `--warm-start` from the parent checkpoint) and verify:
   * Step 200 thermal gate **passes** (`theta_deviation_noniso > 0.002`, typically `0.02–0.05`),
   * Airflow stays intact (`A1 ~ 0.98`, `A4 < 0.6`, `A7 ~ 0.98`, `A10 = 1.0`).