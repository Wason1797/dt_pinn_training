# Review & Execution Patches: `2026-12-15_145806-coupled-scalars-pinn.md`

**Overall Verdict:** Ready for execution once the four blocking issues below are patched. The empirical measurements against `training/train_rans_temperature.py`, the 186-input width fix, the $1000\times$ $\text{H}_2\text{O}$ molar-mass fix, the surface wall-normal helper, and the SHA-256 checkpoint guards are all accurate.

---

## 1. Must-Fix Issues Before Execution

### 1.1 CPU/MPS Device Mismatch in `_basis_columns_torch` (Task T2.1)
* **Location:** `_basis_columns_torch` in `training/train_scalars_pinn.py`.
* **Issue:** `torch.tensor(math.pi * z_w, dtype=dtype)` and `torch.tensor(math.pi, dtype=dtype)` are created without `device=x_tilde.device`. CPU unit tests pass, but the first MPS/CUDA training step will crash with a device-mismatch error.
* **Patch:** Use plain scalar floats (or pass `device=x_tilde.device`) so PyTorch broadcasts directly on the target device:

```python
    cols.append(
        math.cos(math.pi * z_w) - torch.cos(math.pi * (z_off + l_over_h * z))
    )
```

### 1.2 Danckwerts Cancellation in Global Conservation `window_exchange` (Task T6.1)
* **Location:** `compute_loss_terms` in `training/train_scalars_pinn.py` (global conservation block).
* **Issue:** `window_exchange` currently computes:
  ```python
  contribution = (
      window_areas_t
      * u_in_g[:, 0]
      * (phi_in_all[field][index] - phi_w[:, :, field].mean(dim=1))
  ).sum()
  ```
  Because the self-switching Danckwerts BC (`window_scalar_residual`) drives the window-aperture value `phi_w` toward `phi_in` whenever a window is open, `(phi_in - phi_w)` collapses toward `0` as `win_*` converges. This tells `mass_co2`, `mass_h2o`, and `energy_glob` that near-zero mass or heat is exchanged even when outdoor air is actively flushing a polluted or warm room.
* **Patch:** Evaluate the net room exchange against the room-mean concentration (`pred_bulk[:, field].mean()`, already computed immediately above in the same loop), matching the divergence-theorem balance $Q_{\text{in}}\phi_{\text{in}} - Q_{\text{out}}\bar{\phi}_{\text{room}} \approx Q_{\text{in}}(\phi_{\text{in}} - \bar{\phi}_{\text{room}})$:

```python
        room_mean_phi = pred_bulk.mean(dim=0)  # (3,)
        window_exchange = []
        for field in range(3):
            contribution = (
                window_areas_t
                * u_in_g[:, 0]
                * (phi_in_all[field][index] - room_mean_phi[field])
            ).sum()
            window_exchange.append(contribution)
```
  *(Note: `wg_points` / `phi_w` evaluation in that block can then be removed, saving one redundant forward pass per scenario.)*

### 1.3 Empty `PYTHONPATH` in Step Memory Probe (Task T9.1)
* **Location:** Step 2 of Task T9.1 (`/tmp/scalar_step_probe.py` invocation).
* **Issue:** `PYTHONPATH= .venv/bin/python /tmp/scalar_step_probe.py` sets `PYTHONPATH` to an empty string while executing from `/tmp`, leaving the repository root off `sys.path` and raising `ModuleNotFoundError: No module named 'training'`.
* **Patch:**

```bash
PYTHONPATH=. .venv/bin/python /tmp/scalar_step_probe.py
```

### 1.4 Test-Count Ledger Typo in Plan Header
* **Location:** Requirement → task map footer in `2026-12-15_145806-coupled-scalars-pinn.md`.
* **Issue:** States `14 + 9 + 6 = 29 new tests, cumulative 243`, whereas the actual test functions defined in Phases 1–8 (and listed in Phase 8 / Tests summary) are `20 + 13 + 4 = 37` new tests (`251 passed`).
* **Patch:** Update the ledger text to `20 + 13 + 4 = 37` new tests (`251 passed`) so an automated agent verifying test counts after each phase does not halt on a false mismatch.

---

## 2. Recommended Refinements

### 2.1 Bounded Gate Activation in `ConditionedScalarsRFFMLP` (Task T3.1)
* **Location:** `ConditionedScalarsRFFMLP.forward` in `training/train_scalars_pinn.py`.
* **Rationale:** In Wang et al.'s Modified MLP architecture, the skip gate $\mathbf{g}^{(\ell)}$ is intended to interpolate between $\mathbf{U}$ and $\mathbf{V}$ via $(1 - \mathbf{g}^{(\ell)}) \odot \mathbf{U} + \mathbf{g}^{(\ell)} \odot \mathbf{V}$. Using `F.silu` allows $g > 1$ (extrapolating outside $[\mathbf{U}, \mathbf{V}]$), whereas `torch.sigmoid` keeps $g \in (0, 1)$ with zero change to parameter count (`390,531`).
* **Patch:**

```python
        for gate_layer in self.gates:
            g = torch.sigmoid(gate_layer(h))
            h = (1.0 - g) * u_gate + g * v_gate
```

### 2.2 Dynamic `theta_room` Across Multi-Step Autoregressive Rollouts (Task T8.1)
* **Location:** `predict_room_horizon` in `inference/14_inference_scalars.py`.
* **Rationale:** Currently `theta_room` is computed once at $t = 0$ and held fixed across all 5-minute rollout blocks. Updating `theta_room` from the current step's mean anchor temperature keeps the frozen airflow backbone's ambient-temperature conditioning consistent as the room warms or cools over 15+ minute horizons.
* **Patch:** Move `theta_room` inside the `for step_index, n_people in enumerate(people_schedule):` loop:

```python
        theta_room = (float(phi0_a[:, 2].mean()) - T_MIN_C) / DELTA_T_C
```

---

## 3. Summary Checklist for the Implementing Agent
1. Apply patches **1.1–1.4** and **2.1–2.2** to `2026-12-15_145806-coupled-scalars-pinn.md` (or directly while writing `training/train_scalars_pinn.py` and `inference/14_inference_scalars.py`).
2. Execute Phases 1–8 sequentially, verifying `pytest` and `ruff` gates at each commit.
3. Run Task T9.1 step probe (`PYTHONPATH=.`) on MPS before launching the 25,000-step run; if `peak_gb > 26.8`, lower `stage2_interior` from `8192` to `6144`.