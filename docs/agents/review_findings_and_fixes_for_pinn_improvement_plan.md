# Review Findings & Blocking Fixes — PINN Improvement Plan (`2026-12-10_203303`)

**Target Plan:** `2026-12-10_203303-pinn-improvement-plan-review-and-hard-bc.md`
**Codebase Reference:** `pinn_training` (`HEAD 265e4b4`) & `dt_monitoring_server`
**Verdict:** **Approved to execute starting at `P0`**, provided the four blocking defects in `P2.2`–`P2.4` below are patched before wiring `WallOpeningProjection`.

---

## 1. Blocking Bugs in the Review Plan (Must Fix Before `P2`)

### 1.1 Inverted Offset Sign and Wrong Variable Names in `P2.3` Feature Unscaling
- **Defect:** In `P2.3`, the proposed `forward()` wrapper attempts to recover physical coordinates and velocities via:
  ```python
  features[:, layout.index(name)] / input_scale[layout.index(name)] + input_offset[layout.index(name)]
  ```
  In `assemble_features()` (`training/11_train_parametric_openings_ventilation.py:809`) and `feature_scaling()` (`training/openings_physics.py:287`), features are normalized forward as:
  $$f_{\text{scaled}} = f_{\text{raw}} \cdot \text{scale} + \text{offset}$$
  where $\text{offset} = -\text{mid} / \text{half}$. Inverting this transform requires **subtracting** `offset` before dividing by `scale`:
  $$f_{\text{raw}} = \frac{f_{\text{scaled}} - \text{offset}}{\text{scale}}$$
  Using `+ offset` maps the room center ($f_{\text{scaled}} = 0.0$) to $-1.0\text{ m}$ instead of $5.0\text{ m}$, shifting every point outside the bounding box and silently disabling `WallOpeningProjection`. Furthermore, the tensors in scope inside `train_stage()` are `feature_scale` and `feature_offset` (not `input_scale` / `input_offset`, which exist only as Python lists inside `build_extra_meta()`).
- **Exact Fix for `P2.3`:**
  ```python
  def _unscale(col_name: str) -> torch.Tensor:
      idx = layout.index(col_name)
      return (features[:, idx] - feature_offset[idx]) / feature_scale[idx]

  coords = torch.stack([_unscale(name) for name in ("x", "y", "z")], dim=1)
  win = torch.stack([_unscale(f"window_{k + 1}_velocity") for k in range(num_windows)], dim=1)
  door = torch.stack([_unscale(f"door_{k + 1}_velocity") for k in range(num_doors)], dim=1)
  time_col = _unscale("t").unsqueeze(1)
  win_t = opening_target(win, time_col, tau_ramp, inlet_floor)
  door_t = opening_target(door, time_col, tau_ramp, inlet_floor)
  out = torch.cat([hard_bc(coords, out[:, 0:3], win_t, door_t), out[:, 3:]], dim=1)
  ```

### 1.2 Hydra CLI Composition Crash in `P2.4` (`+output_subdir`)
- **Defect:** The smoke command in `P2.4` passes `+output_subdir=hardbc11`. As noted in `training/13_train_decoupled.py:92`, `output_subdir` is already declared in the YAML schema (`config_openings_ventilation.yaml`), whereas `run_date` is dynamically injected. Prefixing an already-declared key with `+` causes Hydra to abort immediately with `ConfigCompositionException`.
- **Exact Fix for `P2.4`:** Pass `output_subdir=hardbc11` without the `+` prefix, while keeping `+run_date=smoke`:
  ```bash
  PYTHONPATH= uv run python training/11_train_parametric_openings_ventilation.py \
    physics.hard_wall_bc=true max_iters=2 snapshot_every=2 evaluation.every=2 \
    +run_date=smoke output_subdir=hardbc11 hydra.run.dir=outputs/smoke/hardbc11
  ```

### 1.3 `layer_m` vs. Probe `standoff` Conflict (`loss_ic` Contradiction)
- **Defect:** The "Risks, tradeoffs and open questions" section proposes testing `layer_m = 1.0 m` as a comparison arm. In `training/openings_physics.py:131–132`, the six window probes and two door probes sit at `standoff = 0.70 m` inside the glass.
  - Whenever `layer_m >= 0.70 m`, `WallOpeningProjection` imposes a non-zero normal velocity at the window/door probe coordinates at $t = 0$ (via `inlet_floor = 1e-3 m/s` or `tau_ramp == 0`).
  - This directly contradicts `loss_ic` (`out_ic[:, 0:3] == 0`), which constrains all 9 probe positions to be at rest at $t = 0$.
- **Exact Fix for `P2.2` / `P2.3`:** Enforce `layer_m < float(probes_cfg.get("standoff", 0.70))` at initialization so the boundary projection strictly vanishes at all 9 probe coordinates (`0.15 m` and `0.30 m` are valid; `1.0 m` is invalid without relocating the probes).

### 1.4 Hardcoded `axis = 1` in `WallOpeningProjection.forward()`
- **Defect:** `WallOpeningProjection` states in its docstring that *"a door on any wall works and no geometry is hard-coded"*, yet `forward()` hardcodes `axis = 1` (`# this room's openings lie on the y faces`).
- **Exact Fix for `P2.2`:** Derive `axis` dynamically from each opening's thin bounding-box span (matching `opening_footprints()` in `training/geometry_utils.py:114`):
  ```python
  spans = torch.tensor(
      [box[1] - box[0], box[3] - box[2], box[5] - box[4]],
      device=box.device,
      dtype=box.dtype,
  )
  axis = int(torch.argmin(spans).item())
  ```

---

## 2. Refinements for `P1`–`P5`

### 2.1 Expand `P1.1` (`tests/test_residual_soundness.py`) to Cover Energy and Humidity
- **Issue:** The review's test suite verifies `continuity`, `momentum_x`, `momentum_z`, and `transport` ($\text{CO}_2$), leaving `energy` and `humidity` untested. Because sign inversions in ventilation exchange previously occurred across scalar channels (`TRAINING_FAILURE_MODES.md` §2.2), `energy` and `humidity` require explicit sign and source-rate verification.
- **Action:** Add assertions on `residuals["energy"]` (verifying `temperature_source_k_s` and `(Q/V)*(T_in - T)` with `scalar_exchange=True` vs. `False`) and `residuals["humidity"]` (verifying `(m_gen - m_cond)/(rho * V) + (Q/V)*(W_out - W)`).

### 2.2 Apply `WallOpeningProjection` Inside Frozen Flow Inference for Family 13 (`P2.6` / `P4`)
- **Issue:** In Family 13, `training/13b_train_passive_scalars.py` loads Stage 1's frozen flow checkpoint (`flow_checkpoint`) and queries its velocity field to advect $\text{CO}_2$ and humidity. If `hard_wall_bc=true` is enabled in `13a`, the shared loader used by `13b` and `inference/13_inference_decoupled.py` must also wrap the flow output with `WallOpeningProjection`. Otherwise, Stage 2 will train scalar transport on an unprojected, wall-leaking velocity field.
- **Action:** Ensure the flow loader inspects `metadata.get("hard_wall_bc")` and reconstructs `WallOpeningProjection` from `bounds`, `window_bounds`, `door_bounds`, and `layer_m` stored in checkpoint metadata.

### 2.3 Monitor Second-Order Laplacian Smoothness at Opening Margins (`P2.3` / `P2.4`)
- **Issue:** `WallOpeningProjection` is differentiated twice inside `compute_mass_balance_residuals()` ($\nabla \mathbf{u}$ and $\nabla^2 \mathbf{u}$). The `torch.clamp(..., min=0.0)` and `torch.minimum` operations in `_patch_weight()` have piecewise-constant first derivatives and Dirac-delta second derivatives along the `margin_m` perimeter.
- **Action:** Inspect `r_momentum` during the `P2.4` smoke test. If `nu * laplace_u` spikes near opening edges, replace linear `clamp` ramps in `_patch_weight()` with a $C^2$-smooth quintic Hermite step $s^3(6s^2 - 15s + 10)$ for $s \in [0, 1]$.

---

## 3. Pre-Execution Checklist for the Coding Agent

- [ ] **P0:** Update `TRAINING_FAILURE_MODES.md` §2.1 status to **Reverted** (`bee84c3`); configure `[dependency-groups] dev = ["pytest>=8.3"]` and `[tool.pytest.ini_options]` in `pyproject.toml`.
- [ ] **P1:** Create `tests/test_residual_soundness.py` including `energy` and `humidity` residual checks alongside `continuity`, `momentum`, and `transport`.
- [ ] **P2:** Implement `training/hard_bc.py` (`WallOpeningProjection`) with dynamic `axis = argmin(spans)`, `layer_m < standoff` validation, `(features - feature_offset) / feature_scale` unscaling in `forward()`, and `output_subdir=hardbc11` in the P2.4 smoke test.
- [ ] **P3–P5:** Execute box-model detrending (`P3`), RFF + Adaptive GELU serving contract updates (`P4`), and `scripts/validate_pipeline.py` (`P5`) strictly as isolated, single-lever stages after grading `P2`.