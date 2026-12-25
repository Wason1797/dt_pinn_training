# Transient RANS v8 (`global_time`) & Coupled Scalars — Handover Plan

## 1. Design Decisions (Ramp Speed & First-15-Second Priority)

### Why 3.0 s was used before — and why **1.0 s** is better
* **Why 3.0 s existed:** The old Window-1 ramp `tanh(5 * tau)` over `15 s` happened to have time constant $15 / 5 = 3.0\text{ s}$. Its only advantage is a gentler initial time derivative:
  $$\max\left|\frac{dg_t}{d\tilde{t}}\right| = \frac{L_{\text{ref}}}{t_{\text{ramp}}\,U_{\text{ref}}} = \frac{1}{1.6172\,t_{\text{ramp}}}$$
  * At $t_{\text{ramp}} = 3.0\text{ s}$: $\max|dg_t/d\tilde{t}| = 0.206$, but the window is only $76\%$ open at $3\text{ s}$ and takes $9\text{ s}$ to reach $99.5\%$—eating over half of the first $15\text{ s}$.
  * At **$t_{\text{ramp}} = 1.0\text{ s}$**: $\max|dg_t/d\tilde{t}| = 0.618$ (still $O(1)$ and smooth for the MLP, with no stiff shock), while matching a realistic physical window opening ($76\%$ at $1\text{ s}$, $96\%$ at $2\text{ s}$, $99.5\%$ at $3\text{ s}$). Going much faster (e.g. $0.2\text{ s}$) pushes the derivative above $3.0$ and creates a stiff impulse at $t = 0$.
* **Choice:** Set `RAMP_TIME_S = 1.0` globally ($g_t(t) = \tanh(t / 1.0\text{ s})$).

### Giving the first 15 seconds maximum priority
1. **Log-compressed global time with $t_0 = 5.0\text{ s}$:**
   $$s(t) = \frac{\ln(1 + t / 5.0)}{\ln(1 + 300.0 / 5.0)} = \frac{\ln(1 + t / 5.0)}{\ln(61)}, \qquad s \in [0, 1]$$
   This gives an almost exact **1/3 – 1/3 – 1/3** split of the network's time input across the three physical regimes (instead of `5% / 20% / 75%` for linear time):
   * `[0, 15] s` $\to$ $s \in [0.000, 0.337]$ (**33.7%** of input space)
   * `[15, 75] s` $\to$ $s \in [0.337, 0.674]$ (**33.7%** of input space)
   * `[75, 300] s` $\to$ $s \in [0.674, 1.000]$ (**32.6%** of input space)
2. **Stage-1-heavy schedule (20k default):** `8,000` steps on Stage 1 (`[0, 15] s`, 40% of total compute), then `4,000 / 4,000 / 4,000` on Stages 2–4.
3. **Continuous `[0, 15] s` replay in Stages 2–4:** Every later stage keeps a dedicated share of `[0, 15] s` samples so the early transient can never be overwritten or forgotten:
   * Stage 1: `100%` in `[0, 15] s`
   * Stage 2: `60%` in `[15, 75] s` + **`40%` in `[0, 15] s`**
   * Stage 3: `55%` in `[75, 300] s` + `15%` in `[15, 75] s` + **`30%` in `[0, 15] s`**
   * Stage 4: `65%` at steady $t = 300\text{ s}$ (`s = 1.0`) + `10%` in `[15, 300) s` + **`25%` in `[0, 15] s`** (transient PDE active on all rows so Stage 4 preserves the propagating front).

---

## 2. Part A — Transient RANS v8 (`training/train_rans_temperature.py`)

### 2.1 Global-time helpers & constants

Add near `HORIZON_S` / `TAU_WARP`:

```python
GLOBAL_TIME_HORIZON_S = 300.0
LOG_TIME_T0_S = 5.0
RAMP_TIME_S = 1.0
_LOG_TIME_DENOM = math.log(1.0 + GLOBAL_TIME_HORIZON_S / LOG_TIME_T0_S)  # ln(61)


def global_time_s(t_seconds: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Physical time t in [0, 300] s -> log-compressed s in [0, 1]."""
    if isinstance(t_seconds, torch.Tensor):
        return torch.log1p(t_seconds / LOG_TIME_T0_S) / _LOG_TIME_DENOM
    return np.log1p(np.asarray(t_seconds, dtype=np.float64) / LOG_TIME_T0_S) / _LOG_TIME_DENOM


def physical_time_from_s(s: torch.Tensor) -> torch.Tensor:
    """Log-compressed s in [0, 1] -> physical time t in [0, 300] s."""
    return LOG_TIME_T0_S * torch.expm1(s * _LOG_TIME_DENOM)


def startup_ramp_from_s(s: torch.Tensor) -> torch.Tensor:
    """Smooth startup gate g_t(t) = tanh(t / RAMP_TIME_S): 0 at t=0, 1 at t>=5 s."""
    return torch.tanh(physical_time_from_s(s) / RAMP_TIME_S)


def ds_dt_tilde(s: torch.Tensor, scales: Scales) -> torch.Tensor:
    """Chain-rule factor ds / d(t_tilde) so d/d(t_tilde) = (d/ds) * ds_dt_tilde."""
    t0_tilde = LOG_TIME_T0_S * float(scales.u_ref) / float(scales.l_ref)
    return 1.0 / (_LOG_TIME_DENOM * t0_tilde * torch.exp(s * _LOG_TIME_DENOM))
```

### 2.2 Bump `MODEL_ARCH` and apply hard $t = 0$ gate in `FourierMLP`

1. Set `MODEL_ARCH = "fourier_mlp_v8_global_time"` (parameter count stays **`486,217`**).
2. In `FourierMLP.forward_fields()`, gate `mix`, `uvw`, and `p'` by `g_t = startup_ramp_from_s(s)` so $\mathbf{u}(\mathbf{x}, 0) \equiv \mathbf{0}$ and $\theta(\mathbf{x}, 0) \equiv \theta_{\text{room}}$ identically:

```python
        s = features[:, 3:4]
        g_t = startup_ramp_from_s(s)
        mu = features[:, 4:10]
        theta_in = features[:, 10:11]
        theta_room = features[:, 11:12]
        dtheta_in = theta_in - theta_room
        mu_gate = torch.tanh(mu / QUIESCENT_DELTA)
        thermal_input = torch.cat(
            [hidden_first, features[:, self.spatial_dims :], mu_gate], dim=-1
        )
        q_gate = quiescent_gate(mu)
        mix = q_gate * g_t * torch.sigmoid(self.temperature(thermal_input))
        theta = theta_room + dtheta_in * mix
        buoyancy_input = torch.cat([thermal_input, mix.detach()], dim=-1)
        buoy = self.buoyancy_vel(buoyancy_input)
        uvw = g_t * (self.velocity(hidden) + dtheta_in * buoy[:, :3])
        pressure = self.pressure(hidden) + q_gate * g_t * dtheta_in * buoy[:, 3:4]
        return uvw, pressure, theta
```

### 2.3 Chain-rule time derivative in `evaluate()` and `interior_residuals()`

In `evaluate()`, compute `du_dt_tilde` and `dtheta_dt_tilde` via `ds_dt_tilde(tau, scales)` (note `tau` column now holds `s`):

```python
    du_dtau = None
    dtheta_dtau = None
    if transient:
        chain = ds_dt_tilde(tau, scales)
        du_ds = torch.stack(
            [
                torch.autograd.grad(
                    uvw[:, i].sum(), tau, create_graph=True, retain_graph=True
                )[0][:, 0]
                for i in range(3)
            ],
            dim=1,
        )
        du_dtau = du_ds * chain
        dtheta_ds = torch.autograd.grad(
            theta, tau, torch.ones_like(theta), create_graph=True, retain_graph=True
        )[0]
        dtheta_dtau = dtheta_ds * chain
```

In `interior_residuals()`:
* Pass `dt_tau = 1.0 if stage.transient else None` into `momentum_residual()` and `energy_residual()` (because `du_dtau` and `dtheta_dtau` are already $\partial/\partial\tilde{t}$). **No change to `momentum_residual()` or `energy_residual()`.**

### 2.4 Window ramp & thermal BC consistency

In `boundary_residuals()`:
* Replace the `if stage.window == 1:` ramp branch with one global expression for all stages:
  ```python
  ramp = startup_ramp_from_s(batch.windows[..., 3:4].reshape(-1, 1))
  ramp_b = startup_ramp_from_s(batch.windows[:, 0, 0, 3])
  ```
* In `window_thermal_residual()`, change `gate = torch.tanh(drive * ramp / float(delta)) * frame` to:
  ```python
  gate = torch.tanh(drive / float(delta)) * ramp * frame
  ```
  This keeps aperture temperature synchronized with the `1.0 s` startup gate $g_t(t)$ without a sharp step at $t \approx 0.01\text{ s}$.

### 2.5 Remove `ic` / `ic_t` and add `[0, 15] s` replay in `make_batch()`

1. Remove `"ic"` and `"ic_t"` from `LossKey`, `LOSS_KEYS` (now **13 keys** in every stage), `Residuals`, `ScalarLosses`, `StepRow`, `scalar_losses()`, `boundary_residuals()`, and the `log.info` format string.
2. In `RunConfig`, update default stage lengths to prioritize Stage 1:
   ```python
   stage1_w1: int = 8_000
   stage1_w2: int = 4_000
   stage2_w3: int = 4_000
   stage3: int = 4_000
   ```
3. In `plan_stages()`, set `transient=True` for **all 4 stages** (including Stage 4, so replayed `t < 300 s` rows keep the transient PDE active; steady `s = 1.0` rows have $ds/d\tilde{t} = 1 / (\ln(61)\cdot 8.086 \cdot 61) \approx 5\times 10^{-4}$, naturally negligible at steady state).
4. Add a replay time sampler helper used by `make_batch()`:

```python
def sample_stage_time_s(
    stage_window: int, count: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample global log-time s in [0, 1] with Stage-1 [0, 15] s replay in all stages."""
    u = rng.random((count, 1))
    if stage_window == 1:
        t = 15.0 * (u ** 1.5)  # dense near 0..5 s ramp and jet entry
    elif stage_window == 2:
        t = np.where(rng.random((count, 1)) < 0.40, 15.0 * u, 15.0 + 60.0 * (u ** 1.5))
    elif stage_window == 3:
        r = rng.random((count, 1))
        t = np.where(r < 0.30, 15.0 * u, np.where(r < 0.45, 15.0 + 60.0 * u, 75.0 + 225.0 * (u ** 2.0)))
    else:  # stage 4: 65% steady 300 s, 25% [0, 15] s replay, 10% [15, 300) s replay
        r = rng.random((count, 1))
        t = np.where(r < 0.65, 300.0, np.where(r < 0.90, 15.0 * u, 15.0 + 285.0 * u))
    return global_time_s(t)
```

### 2.6 Exact `v7 -> v8` warm start from `rans_finetune_5`

In `warm_start_from()`, add `"fourier_mlp_v7_buoyancy_pressure"` to the accepted architectures and load its state dict directly (`model.load_state_dict(payload["model"])`) since all layer shapes are identical (`486,217` parameters). At $t = 300\text{ s}$ ($s = 1, g_t = 1$), step 0 reproduces `rans_finetune_5` bit-for-bit.

---

## 3. Part B — Transient Flow Coupling & `--resume` (`training/train_scalars_pinn.py`)

### 3.1 Pass `tau_tilde` into `FrozenFlowBackbone.query()`

Update `FrozenFlowBackbone.query()` so it evaluates the frozen `v8` flow at the scalar batch's actual time $t = 300\,\tau_{\text{tilde}}$ instead of hardcoded `tau = 1`:

```python
    def query(
        self,
        x_tilde: torch.Tensor,
        mu: torch.Tensor,
        theta_in: torch.Tensor,
        theta_room: torch.Tensor,
        tau_tilde: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = x_tilde.shape[0]
        dtype, device = x_tilde.dtype, x_tilde.device
        if tau_tilde is None:
            s_flow = torch.ones((n, 1), device=device, dtype=dtype)
        else:
            t_phys = (HORIZON_S * tau_tilde.detach().to(device=device, dtype=dtype)).clamp(0.0, HORIZON_S)
            s_flow = global_time_s(t_phys)
        features = torch.cat(
            [x_tilde.detach(), s_flow, mu.to(device=device, dtype=dtype),
             theta_in.to(device=device, dtype=dtype), theta_room.to(device=device, dtype=dtype)],
            dim=-1,
        )
        ...
```

Import `global_time_s` from `training.train_rans_temperature` and pass `tau_tilde=` at all 4 call sites in `train_scalars_pinn.py`:
1. `interior_residuals_for_scenario()`: `flow.query(x_tilde, mu, theta_in, theta_room, tau_tilde=tau_leaf)`
2. `compute_loss_terms()` (window BC): `flow.query(x_w, mu_w, ..., tau_tilde=tau_w)`
3. `compute_loss_terms()` (wall BC): `flow.query(x_wall, ..., tau_tilde=tau_wall)`
4. `compute_loss_terms()` (global conservation): `flow.query(x_g, mu_g, ..., tau_tilde=batch.bulk_tau[index].expand(n_wg, 1))`

### 3.2 Implement `--resume` in `train_scalars_pinn.py`

1. In `save_scalar_checkpoint()`, add optional `stage_step: int = 0`, `optimiser: torch.optim.Optimizer | None = None`, and `balancer_weights: Mapping[str, float] | None = None` to the saved dict.
2. In `main()`, replace `if cfg.resume: raise NotImplementedError(...)` with:
   * Load `model_latest.pth` via `load_scalar_checkpoint(cfg.resume, device=device)`.
   * Restore `global_step = payload["iteration"]`, `resume_stage = payload["stage_index"]`, `resume_stage_step = payload.get("stage_step", 0)`.
   * Restore `optimiser.load_state_dict(payload["optimiser"])` and `balancer.weights` (re-applying floors) if present.
   * Append to `loss_history.csv` instead of overwriting it, and skip completed stages/steps in the main loop.

---

## 4. Part C — Verification Tests & Run Checklist

### Unit Tests to Add (`tests/`)
1. `test_v8_global_time_mapping_and_chain_rule`: verify `global_time_s(0) == 0`, `global_time_s(300) == 1`, `global_time_s(15) ≈ 0.337`, and `d/d(t_tilde)` via `ds_dt_tilde` matches finite differences to `< 1e-6`.
2. `test_v8_hard_t0_gate_enforces_rest_and_room_temperature`: with randomized weights, assert `u(t=0) == 0`, `theta(t=0) == theta_room`, and `p'(t=0) == 0`.
3. `test_v7_to_v8_warm_start_matches_steady_state`: load a `v7` state dict into `v8` and assert outputs at `s = 1.0` match `v7` to `< 1e-6`.
4. `test_scalars_backbone_query_respects_tau_tilde`: query `FrozenFlowBackbone` on a `v8` checkpoint at `tau_tilde = 0.0` vs. `1.0` and assert `u_flow(0.0) == 0` while `u_flow(1.0) != 0`.
5. `test_scalars_resume_continues_step_count`: run 2 steps with `--smoke`, resume from `model_latest.pth`, and verify `loss_history.csv` appends without resetting.

### Execution Order
1. Implement Part A + tests $\to$ `uv run pytest -q`.
2. **100-step MPS probe** (`--warm-start outputs/2026-12-21/rans_finetune_5/model_final.pth --max-iters 25 --tag v8_probe --device mps --no-terminal-images`): confirm finite loss, `t = 0` at rest, and `s = 1.0` preserves `A4 <= 0.40`.
3. **Full `v8` RANS run** (20k steps: 8k / 4k / 4k / 4k, warm-started from `rans_finetune_5`, `--tag rans_v8_transient`).
4. **Transient animation check** on `rans_v8_transient`: evaluate `t ∈ {0, 1, 3, 5, 10, 15, 30, 75, 300} s` at `mu = 0.3`, `16 °C` in / `22 °C` room; verify smooth front propagation from the window wall (`y ≈ 8.5 m`) into the room and steady gates passing at `t = 300 s`.
5. Implement Part B + tests $\to$ launch `train_scalars_pinn.py` against `outputs/<date>/rans_v8_transient/model_final.pth` with `--tag scalars_v2_transient`.