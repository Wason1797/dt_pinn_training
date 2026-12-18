# Review of `2026-12-18_134649-thermal-rans-v6-fixes.md`

The plan is well-structured, TDD-clean, and its five corrections to the source document—especially excluding `theta_in`/`theta_room` from `FourierMLP.encode`—are solid. All parameter counts (`434,245` after Task 2, `486,088` after Task 6), `continuity_velocity_scale` values, and floor sums (`10.0 < 13` steady) check out.

Address the **three math/logic bugs** below before starting Task 1.

---

## 1. Three Bugs to Fix Before Implementing

### 1.1 Task 4 (`balanced_window_weights`): Global 50/50 weighting down-weights low-$\mu$ open windows

**Issue:** Computing `open_frac = is_open.mean()` across the flattened `(B * 6 * M, 1)` tensor backfires on `batch_mu = 8`:
- Across a real batch (`4` Sobol all-open + `1` high all-open + `1` all-closed anchor + `2` sparse rows), `~34/48` (`70.8%`) of window patches are **open** and `~14/48` (`29.2%`) are **closed**.
- Global `0.5 / open_frac` multiplies open windows by **`0.706`** and closed windows by **`1.718`**, shrinking the forced low-speed buoyant open-patch share of `L_windows_t` from `3.12%` down to **`2.19%`**—worse than unweighted.

**Fix:** Balance open vs. closed **per parameter row** on mixed rows only (reshaping `drive` to `(batch_mu, n_windows, per_window, 1)`), leaving all-open and all-closed rows at weight `1.0`. On a 1-open / 5-closed sparse row, this boosts the open window by `3.0×`, doubles the low-speed buoyant open-patch share from `3.12%` to **`6.25%`**, and preserves `mean(weight**2) == 1.0`:

```python
def balanced_window_weights(drive: torch.Tensor) -> torch.Tensor:
    """(B, W, M) or (B, W, M, 1) -> detached sqrt weights, 50/50 per mixed row."""
    orig_shape = drive.shape
    d = drive.squeeze(-1) if (drive.ndim == 4 and drive.shape[-1] == 1) else drive
    if d.ndim != 3:
        raise ValueError(
            f"Expected (B, W, M) or (B, W, M, 1), got {tuple(orig_shape)}"
        )
    is_open = (d > 0.0).to(d.dtype)
    open_frac = is_open.mean(dim=(1, 2), keepdim=True)
    closed_frac = 1.0 - open_frac
    mixed = (open_frac > 0.0) & (closed_frac > 0.0)
    w_mixed = torch.where(
        d > 0.0,
        0.5 / open_frac.clamp(min=1e-4),
        0.5 / closed_frac.clamp(min=1e-4),
    )
    weight = torch.where(mixed, w_mixed, torch.ones_like(d))
    return weight.sqrt().reshape(orig_shape).detach()
```

Call in `boundary_residuals()`:

```python
win_t_weights = balanced_window_weights(
    drive.reshape(batch_mu, n_windows, per_window, 1)
).reshape(-1, 1)
residuals["windows_t"] = (
    window_thermal_residual(
        window_field.theta, drive, theta_in_win, theta_room_win, ramp, frame
    )
    * win_t_weights
)
```

---

### 1.2 Task 3 (`test_window_thermal_weights_...`): Test assertions fail on its own implementation

**Issue:** In Task 3's test, `drive` has two open entries (`[0.3, 0.3, 0, 0, 0, 0]`), giving `weights**2 = [1.5, 1.5, 0.75, 0.75, 0.75, 0.75]`:
- `open_only[0] = 1.0` activates only one of the two open entries $\implies$ mean square = `0.25` (fails `== 0.5`).
- `closed_only[1:] = 1.0` includes index `1` (which is open) $\implies$ mean square = `0.75` (fails `== 0.5`).

**Fix:** Replace the Task 3 test with a `(B=3, W=6, M=2, 1)` test covering one mixed row (1 open, 5 closed), one all-open row, and one all-closed row:

```python
def test_window_thermal_weights_give_open_and_closed_points_equal_50_percent():
    drive = torch.zeros((3, 6, 2, 1), dtype=torch.float64)
    drive[0, 0, :, :] = 0.3   # mixed row: 1 open, 5 closed
    drive[1, :, :, :] = 0.5   # all-open row -> weight 1.0
    # row 2: all-closed row -> weight 1.0
    weights = train_rans_temperature.balanced_window_weights(drive)
    assert not weights.requires_grad
    assert torch.isfinite(weights).all()
    assert torch.allclose(weights[1], torch.ones_like(weights[1]))
    assert torch.allclose(weights[2], torch.ones_like(weights[2]))
    assert abs(float(weights.pow(2).mean()) - 1.0) < 1e-12

    stage = train_rans_temperature.Stage(
        "w1", 1, 1, 5e-4, True, True, train_rans_temperature.SampleConfig(1, 1, 1, 1)
    )
    w_mixed = weights[0].reshape(-1, 1)
    d_mixed = drive[0].reshape(-1, 1)
    open_mask = (d_mixed > 0.0).to(torch.float64)
    closed_mask = (d_mixed == 0.0).to(torch.float64)
    loss_open = train_rans_temperature.scalar_losses(
        {"windows_t": open_mask * w_mixed}, stage
    )["windows_t"]
    loss_closed = train_rans_temperature.scalar_losses(
        {"windows_t": closed_mask * w_mixed}, stage
    )["windows_t"]
    assert abs(float(loss_open) - 0.5) < 1e-12
    assert abs(float(loss_closed) - 0.5) < 1e-12
```

---

### 1.3 Task 2 + Task 13: `TEMPERATURE_HEAD_BIAS_INIT = -3.0` defeats the step-200 collapse gate

**Issue:** With `bias = -3.0`, an **untrained** step-0 model outputs `mix = sigmoid(-3.0) = 0.04743` uniformly everywhere when `mu > 0`. On `thermal_response()`'s query (`mu = 0.5`, `theta_in = 0.0`, `theta_room = 0.5`):
- `theta = 0.5 - 0.5 * 0.04743 = 0.47629` uniformly across all 512 points.
- `theta_deviation_noniso` at step 0 is already **`0.02371`**—automatically passing both the `0.002` trainer gate and Task 13's `> 0.01` preflight check even if the thermal head is completely frozen.
- By contrast, **`theta_std_noniso` is `0.00000` at step 0** (spatially flat) and rises cleanly as plumes form (`0.0451` at step 200 in the 2026-12-18 run).

**Fix:**
1. In `train_rans_temperature.py` (`main()`, Task 2), gate thermal collapse on `health["theta_std_noniso"] < THERMAL_COLLAPSE_DEVIATION_FLOOR` instead of `health["theta_deviation_noniso"]`.
2. In Task 13 step 2, require `theta_std_noniso > 0.01` on the step-200 health line.

---

## 2. Minor Notes (Non-Blocking)

- **Task 13 (`--max-iters 50` preflight):** 4 stages × 50 steps gives Stage 4 only 50 steady steps with a full cosine LR decay to `1.5e-5`. Compare `rows[0.01]` against `rows[1.0]` as well as `< 4.0 °C`—they should track closely, unlike the `4×` gap in v5.
- **Optional 1-line plot cleanup:** In `plot_losses()`, change `> 0.0` to `> 1e-10` so `L_energy` at step 1 (`~1e-19` since `grad_theta == 0` for a uniform step-0 field) does not skew the live `loss.png` y-axis.

---

## 3. Pre-Execution Checklist

- [ ] Replace Task 4 `balanced_window_weights` with the per-mixed-row `(B, W, M, 1)` implementation.
- [ ] Replace Task 3 test with the 3-row `(3, 6, 2, 1)` test.
- [ ] Switch the step-200 collapse gate (Task 2) and Task 13 preflight check from `theta_deviation_noniso` to `theta_std_noniso`.
- [ ] (Optional) Mask `<= 1e-10` in `plot_losses()`.