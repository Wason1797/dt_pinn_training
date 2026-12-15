# Audit & Recommendations for `rans_train_2.py`

All core physics refactors (`FourierMLP`, skew-symmetric advection, linear door outflow BC, scaled MSE `windows`, `q_ref`-normalized `flux`, analytic `NaN`-safe sealed panes, all-stage $\mu$ sampling, chunked RAR, and single-sync `accumulate_step`) are implemented and mathematically sound.

Apply the **two bug fixes** below before launching a full run; the **Phase B performance hoists** are optional follow-ups.

---

## 1. Bug #1 (Runtime Crash on `--resume` on MPS/CUDA): `sealed_low`/`sealed_high` Stay on CPU

In `load_checkpoint`, `mask_module` is moved to `device`, and then `sealed_low` and `sealed_high` are overwritten with CPU tensors:

```python
    mask_module = FluidMask(grid, delta_wall=float(mask_data["delta_wall"])).to(
        device=device, dtype=run_dtype
    )
    sealed_low = mask_data.get("sealed_low")
    if sealed_low is not None and sealed_low.numel():
        mask_module.sealed_low = sealed_low.to(dtype=torch.float32)          # <-- stays on CPU!
        mask_module.sealed_high = mask_data["sealed_high"].to(dtype=torch.float32)
```

On the first forward pass after resuming on `mps` or `cuda`, `coords.unsqueeze(1)` (on `mps`) meets `low` (on `cpu`) inside `FluidMask.wall_distance` and raises `RuntimeError: Expected all tensors to be on the same device`.

### Fix

Pass `device=device` and `dtype=run_dtype`:

```python
    if sealed_low is not None and sealed_low.numel():
        mask_module.sealed_low = sealed_low.to(device=device, dtype=run_dtype)
        mask_module.sealed_high = mask_data["sealed_high"].to(
            device=device, dtype=run_dtype
        )
```

---

## 2. Bug #2 (Math/Logic): `a10_monotone` Is Sign-Blind to Reversed Flow

In `a10_monotone`, the slope is fitted on `values**2` against `column**2`:

```python
slope = float(np.polyfit(column**2, values**2, 1)[0])
```

Because `values` (door discharge) is squared:

1. If a door reverses (`values < 0`) and pulls *more* air in as $\mu_j$ increases (e.g., `-0.1 -> -0.5`), `values**2` rises (`0.01 -> 0.25`) and `a10_monotone` reports a **positive slope (`passed = True`)** for a backwards-flowing door.
2. Physically, the inlet BC is linear in $\mu_k$ ($u_{\text{in}} \propto \mu_k$), so mass discharge $Q$ scales **linearly** with $\mu_k$, not quadratically.

### Fix

Fit `values` directly against `column` (and update the docstring to state $dQ / d\mu_j > 0$):

```python
slope = float(np.polyfit(column, values, 1)[0])
```

This preserves the sign of the discharge (worsening reversed flow produces a negative slope and fails) and matches the linear scaling of $Q(\mu)$.

---

## 3. Remaining Phase B Performance Hoists (Optional)

The jet-basis hoist in `sample_interior` is already implemented. Three Phase B hoists from the speedup plan are not yet in `rans_train_2.py`:

| Hoist | Current Behavior in `rans_train_2.py` | Action |
| --- | --- | --- |
| **`InteriorPool`** | `sample_interior` runs `np.argwhere(fluid)` over ~413k voxels twice per step (batch draw + IC draw) and twice per RAR refresh. | Precompute `voxels` and `centres` once at startup and pass `pool=pool` into `make_batch` and RAR `sample_interior` calls. |
| **`DeviceDomain`** | `make_batch` calls `batch_geometry(geometry)` on CPU and uploads 6 static tensors every step. | Upload once at startup (preserving `in_plane` as `torch.bool` and typing `device: torch.device | str`). |
| **`evaluate_uvw_fused`** | `boundary_residuals` runs 4 separate `evaluate(..., need_jacobian=False)` calls (`windows`, `slabs`, `closed`, `ic`). | Fuse non-`None` zero-derivative groups into one batched `model` + `mask_module` pass and unpack via `torch.split`. |

---

## 4. Verified Sound (No Changes Needed)

* **Skew-symmetric advection:** `(jac * uvw.unsqueeze(1)).sum(dim=-1) + 0.5 * uvw * divergence` is exact, with `jac[:, i, j]` $= \partial \tilde{u}_i / \partial \tilde{x}_j$.
* **Linear door outflow:** `[p~, 0.05 * (grad u~) . n_out]` cleanly decouples the pressure gauge from the normal velocity gradient and removes `theta0`.
* **Window & flux scaling:** `window_scale = (u_ref / u_max)**2` ($\approx 6.26$) and `q_ref`-normalized `flux` put all boundary/mass terms at $O(1)$ with `floor_windows = 8.0 > floor_door_flux = 1.0`.
* **Analytic sealed panes:** `torch.where(squared > 0.0, squared.clamp_min(1e-24).sqrt(), 0.0)` gives exact `0.0` forward and finite `0.0` backward on `window_0` and `window_7`.
* **Grid smoothing:** Retaining `grid_smooth_voxels = 1.0` preserves the `> 0.95` aperture-centre mask requirement at `192×128×64`.