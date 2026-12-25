# Thermal RANS v7 (Option B) — Implementation Plan

Target file: `training/train_rans_temperature.py`  
Parent checkpoint for warm start: `outputs/2026-12-20/rans_finetune_4/model_final.pth` (`fourier_mlp_v6_thermal_mixing`, `486,088` parameters, iter `48,000`).  
Goal: Add the missing thermal pressure perturbation $p'$, fix the single-window sampling bug, fix the `A10_monotone` false negative, and raise **only** `floor_momentum_z` so `A13 > +0.02 m/s`, `A4 <= 0.40`, single-window `door/win` passes, and `A10` passes.

---

## 1. How Velocity, Pressure, and Thermal Transfer Couple in Option B

* **Velocity (`uvw`):** `uvw = self.velocity(hidden) + dtheta_in * buoy[:, :3]` (already in `v6`).
* **Thermal pressure (`p`):** `pressure = self.pressure(hidden) + dtheta_in * buoy[:, 3:4]` (new in `v7`). Supplies the hydrostatic $\partial p'/\partial z$ and horizontal entrainment gradients $\partial p'/\partial x, \partial p'/\partial y$ needed so $\nabla \cdot \mathbf{u} = 0$ can hold alongside buoyancy.
* **Thermal transfer (`energy_residual`):** Because `evaluate()` passes the coupled `uvw` into `eddy_viscosity()` and `energy_residual()`, buoyant velocity automatically affects both thermal advection ($\mathbf{u} \cdot \nabla \theta$) and turbulent diffusivity ($\nu_t(|\mathbf{u}|)$).
* **Isothermal invariance (`A12`):** `dtheta_in = theta_in - theta_room` gates both `buoy[:, :3]` and `buoy[:, 3:4]`, so `A12_isothermal_drift == 0.0` and `A12_isothermal_theta_dev == 0.0` remain exact by construction.
* **Parameter count:** `486,088 + 129 = 486,217` (`buoyancy_vel[-1]` changes from `Linear(128, 3)` to `Linear(128, 4)`).

---

## 2. Exact Changes (`training/train_rans_temperature.py`)

### 2.1 Bump `MODEL_ARCH` and add the 4th thermal-pressure output

1. **Symbol:** `MODEL_ARCH`  
   Change:
   ```python
   MODEL_ARCH = "fourier_mlp_v7_buoyancy_pressure"
   ```
   Update its docstring to note `v7_buoyancy_pressure` adds the 4th zero-init thermal pressure output `p'` to `buoyancy_vel` and accepts `v6` (preserving all trained weights) plus `v5/v4/v3` via `warm_start_from()`.

2. **Symbol:** `FourierMLP.__init__` (`self.buoyancy_vel`)  
   Change `nn.Linear(BUOYANCY_HEAD_WIDTH, 3)` to `nn.Linear(BUOYANCY_HEAD_WIDTH, 4)`:
   ```python
   self.buoyancy_vel = nn.Sequential(
       nn.Linear(width + self.temperature_input_dims + 1, BUOYANCY_HEAD_WIDTH),
       nn.SiLU(),
       nn.Linear(BUOYANCY_HEAD_WIDTH, BUOYANCY_HEAD_WIDTH),
       nn.SiLU(),
       nn.Linear(BUOYANCY_HEAD_WIDTH, 4),
   )
   ```
   Keep `nn.init.zeros_(buoyancy_out.weight)` and `nn.init.zeros_(buoyancy_out.bias)` so step 0 matches `ft4` bit-for-bit.

3. **Symbol:** `FourierMLP.forward_fields`  
   Replace the `uvw = ...` and `return ...` lines with:
   ```python
   buoyancy_input = torch.cat([thermal_input, mix.detach()], dim=-1)
   buoy = self.buoyancy_vel(buoyancy_input)
   uvw = self.velocity(hidden) + dtheta_in * buoy[:, :3]
   pressure = self.pressure(hidden) + dtheta_in * buoy[:, 3:4]
   return uvw, pressure, theta
   ```

### 2.2 Warm-start adapter (`v6 -> v7` exact weight preservation)

**Symbols:** `load_v6_into_v7()` (new helper), `warm_start_from()`  
When loading `fourier_mlp_v6_thermal_mixing` (`ft4`), copy **every** matching tensor (trunk, `velocity`, `pressure`, `temperature`, and `buoyancy_vel` hidden layers), copy rows `:3` of `buoyancy_vel.4.weight` and `buoyancy_vel.4.bias`, and leave row `3` (the new thermal pressure `p'`) at `0.0`:

```python
def load_v6_into_v7(
    model: FourierMLP, old_state: Mapping[str, torch.Tensor]
) -> None:
    """Copy all v6 weights verbatim; zero-init the new 4th (thermal pressure) row."""
    own = model.state_dict()
    for key, tensor in old_state.items():
        if key not in own:
            continue
        target = own[key]
        if tuple(target.shape) == tuple(tensor.shape):
            target.copy_(tensor.to(dtype=target.dtype))
        elif key in ("buoyancy_vel.4.weight", "buoyancy_vel.4.bias"):
            target.zero_()
            target[:3].copy_(tensor[:3].to(dtype=target.dtype))
        else:
            raise ValueError(
                f"unexpected shape mismatch for {key}: "
                f"checkpoint {tuple(tensor.shape)} vs model {tuple(target.shape)}"
            )
    model.load_state_dict(own)
```

In `warm_start_from()`:
* Add `"fourier_mlp_v6_thermal_mixing"` to the accepted `saved_arch` tuple (alongside `MODEL_ARCH`, `v5`, `v4`, `v3`).
* Route the load call:
  ```python
  if saved_arch == MODEL_ARCH:
      model.load_state_dict(payload["model"])
  elif saved_arch == "fourier_mlp_v6_thermal_mixing":
      load_v6_into_v7(model, payload["model"])
  else:
      load_airflow_into_thermal(model, payload["model"])
  ```

### 2.3 Raise **only** `floor_momentum_z` to `1.5` (keeps floor sum `< 13`)

**Symbols:** `FLOOR_MOMENTUM_Z` (new constant), `RunConfig`, `main()` (`floors` dict)
* Add `FLOOR_MOMENTUM_Z = 1.5` next to `FLOOR_MOMENTUM = 0.5`.
* Add `floor_momentum_z: float = FLOOR_MOMENTUM_Z` to `RunConfig`.
* In `main()`'s `floors` dict, change `"momentum_z": cfg.floor_momentum` to `"momentum_z": cfg.floor_momentum_z`.
* Steady floor sum becomes `10.0 + 1.0 = 11.0 < 13` (leaves ReLoBraLo headroom intact).

### 2.4 Fix the single-window sampling bug

**Symbol:** `sample_parameters()`  
Currently, with `batch_mu = 8`, `n_sparse = 2`, `sparse[0]` is overwritten with the low-speed buoyant row (`mu in [0.03, 0.15]`), while `sparse[1]` always gets `active = 2..3` windows — so **0% of batches ever train a single open window above `mu = 0.15`**.

Fix the `sparse[row]` loop so `sparse[1]` alternates between 1 and 2–3 open windows (or forces `1` open window in `[0.2, 1.0]`):
```python
    for row in range(n_sparse):
        # row 0 is overwritten by the low-speed buoyant anchor below when n_sparse >= 2,
        # so sample 1 open window at moderate/high mu on row 1.
        active = 1 if row == 1 else (1 if row % 2 == 0 else int(rng.integers(2, 4)))
        chosen = rng.choice(6, size=active, replace=False)
        if row == 1 and active == 1:
            sparse[row, chosen] = rng.uniform(0.2, 1.0, size=active)
        else:
            sparse[row, chosen] = np.exp(
                rng.uniform(np.log(LOW_SPEED_MU_RANGE[0]), 0.0, size=active)
            )
        sparse[row, 6:8] = rng.random(2)
```

### 2.5 Fix the `A10_monotone` false negative

**Symbol:** `a10_monotone()`  
Change the default `spread: float = 0.30` to `spread: float = 0.15` (with 5 windows at `0.7` and 1 swept `0 -> 1`, exact linear flow has `span / mean = 0.250 < 0.30`).

### 2.6 Do **not** change Stage 4

Leave `stage_points`, `make_batch`, `boundary_residuals`, `scalar_losses`, and `stage_keys` untouched. Stage 4's `previous_model` is the end of Window 3 (`t = 300 s`), so keeping `ic` there would cement a flat field and waste compute on 3,200 IC points. Every downstream consumer (`train_scalars_pinn.py`, `audit_field`, `export_snapshot`) queries `tau = 1.0`.

---

## 3. Evaluator Cleanup (`.hermes/scratch/eval_rans_2026-12-18.py`)

1. Report **total shut-window inflow / `Q_imp`** (`sum(q_shut) / Q_imp`) alongside max single-window leak, and gate total shut-window inflow `<= 5%` of `Q_imp`.
2. Record `A11` and `A12` as structural guarantees (exact by construction) rather than learned-physics gates.
3. Drop any "`tau = 0` at rest" requirement from the final steady checkpoint verdict.

---

## 4. Unit Tests (`tests/`)

Run `uv run pytest -q` after editing:
1. Update the pinned parameter count in `tests/test_rans_temperature_physics.py` from `486_088` to **`486_217`**.
2. Add `test_v6_to_v7_warm_start_preserves_outputs_exactly`: load a `v6` state dict into `v7` via `load_v6_into_v7()`, assert `uvw`, `pressure`, and `theta` match to `1e-6`, and assert `buoyancy_vel.4.weight[3]` and `bias[3]` are `0.0`.
3. Add `test_v7_thermal_pressure_is_isothermal_invariant`: randomize `buoyancy_vel[-1]` and assert `pressure(iso_cold) == pressure(iso_hot)` while `pressure(noniso)` differs.
4. Add `test_sample_parameters_includes_single_open_window_above_0_15`: across 50 draws with `n=8`, verify `mu` includes single-open rows with `mu > 0.15`.
5. Add `test_a10_monotone_passes_linear_one_window_ladder`: pass a linear ladder with 5 windows at `0.7` and 1 swept `0..1` (`span/mean = 0.25`) and assert `passed is True`.

---

## 5. Pre-Launch Probe & Full Run

1. **100-step buoyancy probe** (production grid, warm-started from `ft4`, `--max-iters 25 --device mps --tag v7_probe`): confirm `A13` trends positive and `p'` gradients are non-zero with finite loss and memory `< 26.8 GB`.
2. **Full warm-start run** (always use a fresh `--tag`):
   ```bash
   caffeinate -i uv run python training/train_rans_temperature.py \
     --warm-start outputs/2026-12-20/rans_finetune_4/model_final.pth \
     --tag rans_v7_ft5 --run-date <YYYY-MM-DD> \
     --device mps --no-terminal-images
   ```
3. **Acceptance gates on `rans_v7_ft5`:**
   * `A1` / `A7` / `A9`: `1.0 ± 0.05`
   * `A4_divergence_ratio`: `<= 0.40` (audit `mu = 0.7`)
   * `A10_monotone`: `1.0`
   * `A11` / `A12`: `0.0` (structural)
   * `A13_buoyancy_delta_w_ms`: `> +0.02 m/s` (and hot plume centroid > window centre > cold plume centroid)
   * `A14_thermal_response`: `> 0.02`
   * Single-window (`window_2`, `mu = 0.3`): `door/win` in `0.85–1.15`, total shut-window inflow `<= 5%` of `Q_imp`
   * Once accepted, launch `training/train_scalars_pinn.py` against `outputs/<YYYY-MM-DD>/rans_v7_ft5/model_final.pth`.