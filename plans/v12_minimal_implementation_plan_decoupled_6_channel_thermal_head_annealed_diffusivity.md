# v12 Minimal Implementation Plan: Decoupled 6-Channel Thermal Head & Stage-Annealed Diffusivity

Prepared 2026-12-26 against `training/train_rans_temperature.py` (`fourier_scales = (1.0, 2.0)`, `uses_rar = [False, False, False]`, `rans_v11_fresh` baseline: `A4 = 0.2935`, `FD = 0.2991`, `A1 = 0.9927`, `A9 = 0.9990`, `0.000%` shut-window velocity leak) and **He et al. (2025)** (*Int. Commun. Heat Mass Transf.* 165, 109085).

Target files:
* `training/train_rans_temperature.py`
* `tests/test_equation_fixes.py`
* `tests/test_rans_v11_architecture.py`
* `tests/test_rans_v11_engine.py`
* `tests/test_rans_temperature_physics.py`
* `tests/test_rans_temperature_training.py`
* `docs/build_model_docs.py` (+ rebuilt `docs/rans-thermal.html`)

---

## 1. What We Keep vs. What We Drop (Minimal Scope)

To keep code changes as small and physically clean as possible, we **drop** two unnecessary/buggy additions from the previous draft and **keep** only the four minimal levers that directly fix single-window temperature without risking `A4 = 0.2935`:

* **Dropped (keeps code simpler and physically sound):**
  1. **Keep `buoyancy_vel` untouched (`4` outputs `[u', v', w', p']`):** Hydrostatic $\partial p' / \partial z$ is physically required near horizontal walls ($w = 0$) and in stagnant stratified air. Removing $p'$ makes `L_momentum_z` unsolvable on non-isothermal rows and risks corrupting `self.pressure(hidden)` and `A4`. Leaving `buoyancy_vel` alone also eliminates unnecessary edits.
  2. **Drop the hardcoded lateral Gaussian envelope $E_k(\tilde{x}, \tilde{y})$:** It introduced a non-$C^1$ cusp at $x = x_k$, clipped open panes, hardcoded `-y`-only geometry, and added new model buffers. The 6-channel per-window gate + restored soft shut-pane `windows_t` already zeroes shut channels everywhere in 3D space.
  3. **Drop `A13 > +0.005 m/s` from the Go/No-Go gate** (standing check across the family; not targeted here).

* **Kept (4 minimal, independently revertible commits):**
  1. **Phase 1 — Remove `shut_inlet_mask`, restore soft shut-pane `windows_t`:** Deletes net code and eliminates the `0.06–0.30 m` near-pane cold band (`16.8–18.6` $^\circ\text{C}$).
  2. **Phase 2 — Stage-annealed `energy_eps_u` (`0.05 -> 0.025 -> 0.015`) + `FLOOR_ENERGY = 1.5`:** Adopts He et al. (2025)'s diffusion curriculum so Stage 1 clears dead zones and Stage 3 recovers crisp plumes (`A14 >= 0.155`).
  3. **Phase 3 — `SplitLossBalancer` (`9` airflow + `3` thermal keys):** Prevents thermal and airflow losses from stealing softmax budget from each other, with zero signature churn.
  4. **Phase 4 — Minimal `v12` decoupled 6-channel thermal head + `theta.detach()` in momentum:** Cuts the `self.first` gradient path from temperature into airflow (`-7,547` params, `628,622` total), prevents `L_momentum_z` from erasing cold plumes, and keeps `v11` checkpoints loadable via `load_checkpoint()`.

All winning airflow settings from `rans_v11_fresh` stay **100% untouched**: `fourier_scales = (1.0, 2.0)`, `uses_rar = [False, False, False]`, structural velocity seal (`0.000%` leak), bounded divisors (`[0.25, 0.50]` continuity, `[0.10, 0.50]` window velocity, `0.50` mass cap), and `17` spatial `autograd.grad` passes (zero memory increase).

---

## 2. Four Minimal Commits (Anchored to Current `train_rans_temperature.py`)

Verify anchors with `grep -n` before editing; line numbers below match current HEAD (`6,852` lines).

### Commit 1 (Phase 1) — Remove `shut_inlet_mask`, Restore Soft Shut-Pane `windows_t`
* **`training/train_rans_temperature.py`:**
  * `FluidMask` (`~L965–1160`): Delete `INLET_THERMAL_DELTA_M`, `shut_inlet_mask()`, and `wall_distance_and_thermal_gate()`. Keep `wall_distance(coords, mu=None)` and the structural **velocity** seal (`inlet_low`/`inlet_high`, `_inlet_box_and_gate`) intact.
  * `evaluate()` (`~L2853`): Call `distance = mask_module.wall_distance(coords_m, mu=linked[:, 3:9])` for `FluidMask` (no `thermal_gate` on `theta`).
  * `window_thermal_scale` (`~L3992`) & `boundary_residuals()` (`~L4214`): Replace `window_thermal_scale(window_rows)` with `balanced_window_weights(drive)` (`50/50` open/shut squared weight on mixed rows) so `windows_t` actively holds shut panes at $\theta_{\text{room}}$ (`22.0` $^\circ\text{C}$):
    ```python
    def balanced_window_weights(drive: torch.Tensor) -> torch.Tensor:
        """(B, W, M, 1) -> detached sqrt weights splitting mixed rows 50/50 open vs. shut."""
        d = drive.squeeze(-1) if (drive.ndim == 4 and drive.shape[-1] == 1) else drive
        is_open = (d > 0.0).to(d.dtype)
        open_frac = is_open.mean(dim=(1, 2), keepdim=True)
        closed_frac = 1.0 - open_frac
        mixed = (open_frac > 0.0) & (closed_frac > 0.0)
        w_mixed = torch.where(
            d > 0.0,
            0.5 / open_frac.clamp(min=1e-4),
            0.5 / closed_frac.clamp(min=1e-4),
        )
        return torch.where(mixed, w_mixed, torch.ones_like(d)).sqrt().reshape(drive.shape).detach()
    ```
* **Tests:** Replace `test_shut_inlet_thermal_gate_*` and `test_window_thermal_scale_*` in `tests/test_equation_fixes.py` with `balanced_window_weights` parity tests; verify `tests/test_rans_temperature_physics.py` and `tests/test_rans_v11_engine.py`.

---

### Commit 2 (Phase 2) — Stage-Annealed Thermal Diffusivity (`0.05 -> 0.025 -> 0.015`) & `FLOOR_ENERGY = 1.5`
* **`training/train_rans_temperature.py`:**
  * `~L50`: Set `FLOOR_ENERGY = 1.5` (safe once `SplitLossBalancer` lands in Commit 3).
  * `~L4052`: Keep `ENERGY_EPS_U = 0.02` as the default, and add:
    ```python
    ENERGY_EPS_U_STAGES: Tuple[float, float, float] = (0.05, 0.025, 0.015)
    FINE_ONLY_ENERGY_EPS_U = 0.015
    ENERGY_TRANSPORT_RATIO = 3.5  # standstill divisor = 1 / 3.5 (~12.25x squared dead-zone boost)
    ```
  * `Stage` (`~L3416`): Add `energy_eps_u: float = ENERGY_EPS_U`.
  * `plan_stages()` (`~L4526`): Pass `energy_eps_u = FINE_ONLY_ENERGY_EPS_U` (`0.015`) for `--fine-only` and `list(ENERGY_EPS_U_STAGES)` (`[0.05, 0.025, 0.015]`) for the 3-stage from-scratch plan.
  * `energy_transport_scale()` (`~L4072`) & `interior_residuals()` (`~L4092`):
    ```python
    def energy_transport_scale(
        features: torch.Tensor, uvw: torch.Tensor, eps_u: float = ENERGY_EPS_U
    ) -> torch.Tensor:
        ref_u = ENERGY_TRANSPORT_RATIO * float(eps_u)
        speed = torch.sqrt((uvw.detach() ** 2).sum(dim=1, keepdim=True) + float(eps_u) ** 2)
        mu_active = features[:, 3:9].amax(dim=1, keepdim=True) > 0.0
        return torch.where(
            mu_active,
            torch.clamp(speed / ref_u, max=1.0),
            torch.ones_like(speed),
        ).detach()
    ```
    Pass `eps_u=stage.energy_eps_u` into `_effective_diffusivity(...)` and `energy_transport_scale(...)`.
* **Tests:** Update `tests/test_equation_fixes.py`, `tests/test_rans_v11_engine.py` (`_reference_interior_residuals`), and `tests/test_rans_temperature_training.py` (`plan_stages` `energy_eps_u` assertions).

---

### Commit 3 (Phase 3) — `SplitLossBalancer` (`9` Airflow + `3` Thermal Keys)
* **`training/train_rans_temperature.py`:**
  * Add `AIRFLOW_BALANCED_KEYS` (`9` keys), `THERMAL_BALANCED_KEYS` (`energy`, `windows_t`, `walls_t`), and `SplitLossBalancer` wrapping two `LossBalancer` instances with the same `initial_weights()` / `update()` interface plus `restore_weight(key, value, floor)`.
  * In `main()`, instantiate `balancer = SplitLossBalancer(...)`, use `balancer.restore_weight(...)` on `--resume`, and widen the type hint on `training_step()` / `accumulate_step()` to `LossBalancer[LossKey] | SplitLossBalancer`.
  * Checkpoint `balancer_weights` stays a flat `Dict[LossKey, float]` (zero format change).
* **Tests:** Add a unit test in `tests/test_equation_fixes.py` verifying that spiking `energy` `100`$\times$ leaves all `9` airflow weights bit-identical.

---

### Commit 4 (Phase 4) — Minimal `v12` Decoupled 6-Channel Thermal Head + `theta.detach()` in Momentum
* **`training/train_rans_temperature.py`:**
  * Architecture constants (`~L2590`):
    ```python
    MODEL_ARCH_V11 = "fourier_mlp_v11_steady_msrff"
    MODEL_ARCH = "fourier_mlp_v12_steady_msrff"
    SUPPORTED_MODEL_ARCHS = (MODEL_ARCH_V11, MODEL_ARCH)
    TEMPERATURE_V12_BIAS_INIT = -4.0  # 1 - (1 - sigmoid(-4))^6 ~= 0.103 initial all-open mix
    ```
  * `FourierMLP.__init__` (`~L2621`): Add `arch: str = MODEL_ARCH` and store `self.arch = str(arch)`.
    * If `self.arch == MODEL_ARCH_V11`: keep the exact `v11` `self.temperature` (`width + temperature_input_dims -> 128 -> 128 -> 1`) so `load_checkpoint()` continues loading `rans_v11_fresh` in `eval_rans_thermal.py` and `train_scalars_pinn.py`.
    * If `self.arch == MODEL_ARCH` (`v12`): wire `self.temperature` directly to `encoded` + `[theta_in, theta_room, mu_gate]` (`encoded_width + 2 + MU_GATE_DIMS = 270` dims, **zero shared weights with `self.first`**) and output **`6` channels** (`nn.Linear(TEMPERATURE_HEAD_WIDTH, 6)`, zero weight, bias `-4.0`). Leave `self.buoyancy_vel` **100% untouched** (`628,622` total trainable params, `-7,547` vs. `v11`).
  * `FourierMLP.forward_fields()` (`~L2700`): For `v12`:
    ```python
    thermal_input_v12 = torch.cat([encoded, theta_in, theta_room, mu_gate], dim=-1)
    per_win_mix = mu_gate * torch.sigmoid(self.temperature(thermal_input_v12))  # (N, 6)
    mix = q_gate * (1.0 - torch.prod(1.0 - per_win_mix, dim=-1, keepdim=True))
    ```
    (Preserves exact `A11` bounds $\text{mix} \in [0, 1]$, `A12` isothermal invariance, and all-shut quiescence, while guaranteeing shut channel $k$ contributes $m_k \equiv 0$ everywhere.)
  * `interior_residuals()` (`~L4092`): Pass `theta=interior.theta.detach()` into `momentum_residual(...)` so `L_momentum_z` cannot erase cold plumes.
  * `save_checkpoint()` (`~L5050`) & `load_checkpoint()` (`~L5130`): Write `"model_arch": getattr(model, "arch", MODEL_ARCH)` on save; accept `saved_arch in SUPPORTED_MODEL_ARCHS` and pass `arch=saved_arch` into `FourierMLP(...)` on load. Keep `warm_start_from()` strict (`saved_arch == model.arch`).
* **`docs/build_model_docs.py`:** Update `rans-thermal` page for `fourier_mlp_v12_steady_msrff` (`628,622` params), soft shut-pane `windows_t`, `SplitLossBalancer`, and the `(0.05, 0.025, 0.015)` diffusivity curriculum; rebuild `docs/rans-thermal.html`.
* **Tests:**
  * `tests/test_rans_v11_architecture.py`: Verify `rans_parameter_count(FourierMLP()) == 628_622`, `FourierMLP(arch=MODEL_ARCH_V11)` == `636_169`, zero thermal grad into `first`/`hidden`/`velocity`/`pressure`/`buoyancy_vel`, zero `L_momentum_z` grad into `temperature`, and `load_checkpoint()` round-trip for both `v11` and `v12`.
  * `tests/test_rans_v11_engine.py`: Sync `_reference_interior_residuals` with `theta=interior.theta.detach()`.

---

## 3. Pre-Launch Gate & 13-Hour Production Run

1. **Docs, Lint & Full Test Suite:**
   ```bash
   .venv/bin/python docs/build_model_docs.py
   .venv/bin/python -m ruff format training/train_rans_temperature.py tests/ docs/build_model_docs.py
   .venv/bin/python -m ruff check training/train_rans_temperature.py tests/ docs/build_model_docs.py --select E4,E7,E9,F
   PYTHONPATH=. .venv/bin/python -m pytest -q
   ```
2. **30-Step MPS Memory & Speed Check (`< 3 min` on M5):**
   ```bash
   /usr/bin/time -l .venv/bin/python training/train_rans_temperature.py \
     --tag rans_v12_mem_bench --device mps --no-terminal-images --max-iters 30
   rm -rf outputs/$(date +%Y-%m-%d)/rans_v12_mem_bench
   ```
   Verify peak memory `< 22 GB` (`0` swap) and fine-stage speed `<= 1.55 s/step`.
3. **Launch `rans_v12_base` (`36,000` steps, `~13.0 h` on M5):**
   ```bash
   caffeinate -i .venv/bin/python training/train_rans_temperature.py \
     --tag rans_v12_base --device mps --no-terminal-images --audit-every 6000
   ```

| Milestone | Wall Clock | What to Check | Target / Go Gate |
| --- | ---: | --- | --- |
| **Step `200`** | `~3 min` | `launch.log` (`thermal health at 200`) | `theta_std_noniso >= 0.02`, finite losses |
| **Step `5,000`** | `~1.2 h` | `progress/iter_005000.png` (`window 2 only 0.80`) | Clean `22` $^\circ\text{C}$ red behind shut windows `3–6`; only `window 2` plume blue |
| **Step `12,000`** (`eps_u=0.05`) | `~3.0 h` | `audit_012000.json` | `A4 <= 0.46`, `A1/A9` in `0.95–1.05`, `A14 >= 0.135` |
| **Step `24,000`** (`eps_u=0.025`) | `~8.0 h` | `audit_024000.json` + `iter_020000.png` | `A4 <= 0.34`, `A14 >= 0.150` |
| **Step `36,000`** (`eps_u=0.015`) | `~13.0 h` | `scripts/eval_rans_thermal.py` + `probe_ft5_lobes.py` | **`A4 <= 0.30`**, **`FD <= 0.30`**, **`0.000%` shut leak**, **`A14 >= 0.155`**, shut `w1,3–6` **`>= 21.5` $^\circ\text{C}$** at `0.06–0.30 m` and **`>= 20.0` $^\circ\text{C}$** at `1.0–2.0 m`, open `w2` **`<= 17.0` $^\circ\text{C}$** |

Once `rans_v12_base` finishes, all future refinements use `--warm-start outputs/<date>/rans_v12_base/model_final.pth --fine-only` with zero freezing and zero risk of thermal edits breaking airflow.