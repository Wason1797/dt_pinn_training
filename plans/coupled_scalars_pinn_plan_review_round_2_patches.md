# Round 2 Review & Execution Patches: `2026-12-15_145806-coupled-scalars-pinn_2.md`

**Overall Verdict:** Round 1's patches landed cleanly, but six blocking defects remain that will crash tests, stall `--smoke`, corrupt thermal energy conservation, or generate out-of-domain inference grids. Apply the patches below before handing the plan to an implementing agent.

---

## 1. Critical Blockers (Must Fix Before Execution)

### 1.1 Shape Mismatch Crash in `mu_w` and `mu_g` (`compute_loss_terms`, Task T6.1)
* **Location:** `compute_loss_terms` in `training/train_scalars_pinn.py` (window BC block and global conservation block).
* **Issue:** `setup.window_mus[index]` has shape `(6,)`. Calling `.unsqueeze(1)` produces `(6, 1)`, so `.expand(6, per_window, 6)` immediately raises `RuntimeError: The expanded size of the tensor (16) must match the existing size (6) at non-singleton dimension 1`.
* **Patch:** Match the `(n, 6)` expansion already used for interior and wall points:

```python
# In window inflow BC block:
mu_w = setup.window_mus[index].unsqueeze(0).expand(n_w, -1)

# In global conservation block:
mu_g = setup.window_mus[index].unsqueeze(0).expand(n_wg, -1)
```

### 1.2 `--smoke` Still Runs Full 4,096 / 8,192 Interior Points on CPU (Tasks T5.1 & T6.2)
* **Location:** `parse_args` (`if args.smoke:`) in `training/train_scalars_pinn.py`.
* **Issue:** `--smoke` overrides `points_interior=256`, but leaves `stage1_interior=4096` and `stage2_interior=8192` untouched. Because `main()` passes `interior_points=stage.interior` into `make_scalar_batch()`, both `test_smoke_run_writes_artifacts` and the T9.1 CPU smoke run silently execute full production interior clouds with 15 backward passes per scenario.
* **Patch:** Add `stage1_interior` and `stage2_interior` to the `--smoke` `replace(...)` call:

```python
    if args.smoke:
        cfg = replace(
            cfg,
            max_iters=cfg.max_iters or 2,
            grid_dims=(96, 64, 32),
            points_interior=256,
            stage1_interior=256,
            stage2_interior=256,
            points_per_window=16,
            points_per_door=8,
            points_walls=32,
            global_bulk_points=16,
            global_patch_points=8,
            rar_pool=64,
            rar_every=1,
            save_every=1,
            log_every=1,
            stage1_ramp_steps=1,
        )
```

### 1.3 `NaN` Backward Gradient Singularity in `buoyancy_velocity` (Tasks T4.1 & T6.1)
* **Location:** `buoyancy_velocity` and `interior_residuals_for_scenario` in `training/train_scalars_pinn.py`.
* **Issue:** `buoyancy_velocity` computes `torch.sqrt(... * delta.abs() / tv_mean_kelvin) * torch.sign(delta)` on live network predictions `pred[:, 2:3]` and `pred[:, 1:2]`. At any point where `delta == 0` (uniform fields or zero-crossings of $T_v - \bar{T}_v$), $\frac{d}{d\delta}\sqrt{|\delta|} \to \infty$ and PyTorch backpropagates `NaN` into the model weights.
* **Patch:** Guard the square root at `delta == 0` with `torch.where` (matching `FluidMask.wall_distance` in `train_rans_temperature.py`) and detach `pred` when computing `w_buoy` inside `interior_residuals_for_scenario`:

```python
# In buoyancy_velocity (T4.1):
def buoyancy_velocity(
    temp_c: torch.Tensor,
    x_h2o: torch.Tensor,
    tv_mean_kelvin: torch.Tensor,
    coupling: float = 1.0,
) -> torch.Tensor:
    """(N, 1) vertical buoyancy speed (m/s) from one scenario's virtual-temperature excess."""
    tv = virtual_temp_kelvin(temp_c, x_h2o)
    delta = tv - tv_mean_kelvin
    ratio = (delta.abs() / tv_mean_kelvin).clamp(min=0.0)
    strength = torch.where(
        ratio > 0.0,
        C_BUOYANCY * torch.sqrt(GRAVITY * L_BUOYANCY * ratio.clamp(min=1e-24)),
        torch.zeros_like(ratio),
    )
    return float(coupling) * strength * torch.sign(delta)

# In interior_residuals_for_scenario (T6.1):
w_buoy = buoyancy_velocity(
    pred[:, 2:3].detach(), pred[:, 1:2].detach(), tv_mean, coupling
)
```

### 1.4 3.15× Wall-Area Overcount in `energy_glob` (`make_scalar_batch`, Task T5.2)
* **Location:** `make_scalar_batch` in `training/train_scalars_pinn.py`.
* **Issue:** `wall_area=float(geometry.walls.area)` uses `RoomVolume_Walls.stl` ($1{,}367.9\text{ m}^2$), which is a thick 10-body solid CAD shell including exterior faces and wall thicknesses. The actual interior fluid-facing surface of a $15.47 \times 9.17 \times 3.14\text{ m}$ room is $\approx 430\text{ m}^2$. Using $1{,}367.9\text{ m}^2$ triples the wall heat-loss term in `energy_glob`, directly fighting `pde_temp` and `bc_temp`.
* **Patch:** Use the cut fluid envelope plus sealed window caps (`geometry.mask_surface`):

```python
wall_area=float(geometry.mask_surface.area),
```

### 1.5 Out-of-Domain Cube in `room_lattice` (`inference/14_inference_scalars.py`, Task T8.1)
* **Location:** `room_lattice` and `write_outputs` in `inference/14_inference_scalars.py`.
* **Issue:** `room_lattice` builds a cube spanning $\pm 0.45\,L_{\text{ref}} = \pm 3.48\text{ m}$ around the room centre $(7.79, 4.57, 1.56)\text{ m}$. That places $z \in [-1.92\text{ m}, +5.04\text{ m}]$ (over 55% of points underground or above the ceiling) and clips $x \in [4.31, 11.27]\text{ m}$, cutting off `probe_door_1` ($x=2.12$), `probe_door_2` ($x=12.85$), and `probe_window_6` ($x=13.20$).
* **Patch:** Build `room_lattice` from `geometry.bounds` with a small inward inset, and evaluate `SENSOR_COORDS_M` directly (or append them to the query batch) for `predictions.csv`:

```python
def room_lattice(bounds: Sequence[float], resolution: int, inset: float = 0.05) -> np.ndarray:
    """Uniform 3-D lattice inside the room bounding box (x0,x1,y0,y1,z0,z1)."""
    xs = np.linspace(float(bounds[0]) + inset, float(bounds[1]) - inset, int(resolution))
    ys = np.linspace(float(bounds[2]) + inset, float(bounds[3]) - inset, int(resolution))
    zs = np.linspace(float(bounds[4]) + inset, float(bounds[5]) - inset, int(resolution))
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.stack([gx, gy, gz], axis=-1).reshape(-1, 3).astype(np.float64)
```

*(Update `test_predict_room_horizon_steps_and_outputs` in T8.2 to pass `geometry.bounds` instead of `basis.centre, basis.l_ref`.)*

### 1.6 `ModuleNotFoundError: No module named 'training'` on Direct CLI Invocations (Tasks T6.4, T7.2, T8.1, T9.1)
* **Location:** Top of `training/train_scalars_pinn.py`, `scripts/eval_scalars.py`, and `inference/14_inference_scalars.py`.
* **Issue:** Running `.venv/bin/python scripts/eval_scalars.py --help` or `.venv/bin/python training/train_scalars_pinn.py ...` directly puts the script's own subdirectory on `sys.path`, not the repository root, causing `from training.train_rans_temperature import ...` to fail with `ModuleNotFoundError`.
* **Patch:** Add a repo-root `sys.path` guard before the `from training...` imports in all three entry-point scripts (or prefix every CLI command in T7.2, T8.1, and T9.1 with `PYTHONPATH=.`):

```python
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
```

---

## 2. Secondary Fixes (Clean Execution & Safety)

1. **Silent No-Op `--resume` Flag (Tasks T5.1 & T6.4):** `parse_args` accepts `--resume`, but `main()` never reads `cfg.resume` and unconditionally overwrites `loss_history.csv`. Either remove `--resume` from `parse_args` for v1, or raise `NotImplementedError("--resume is not implemented yet")` if `cfg.resume` is non-empty so an interrupted 25,000-step run is never accidentally wiped.
2. **Missing Imports in Phase Notes (Tasks T6.3 & T6.4):** Add `asdict` to `from dataclasses import asdict, dataclass, replace` (used by `save_scalar_checkpoint` and `main`) and add `import json` (used by `main`).
3. **Guard `batch_scenarios == 1` (Task T5.1):** In `sample_scenario_setup`, wrap `params[1, :6] = 0.0` in `if batch > 1:` to match `if batch > 1: people[1] = ...` two lines below.
4. **T1.1 / T1.2 Test Split & T6.2 Markdown Fence:**
   * T1.1's `tests/test_scalars_physics.py` imports `OccupancySpotField` and `spot_coords_m` before T1.2 defines them—execute T1.1 and T1.2 together in one commit or defer those two imports to T1.2.
   * T6.2 is missing a closing ```` ``` ```` fence before `test_select_top_pool_picks_the_highest_residuals`.