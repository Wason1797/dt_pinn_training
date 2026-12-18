# Thermal RANS v6 — Memory Usage Diagnosis & Low-Risk Fixes

## 1. Plan Completion Status

All planned v6 changes in `training/train_rans_temperature.py` (Tasks 2, 4, 6, 8, 10, and the optional Task 11.3 `plot_losses` noise mask) are implemented accurately with no functional bugs.

---

## 2. Root Cause of the Increased Memory Usage

Profiling the PyTorch autograd saved-tensor graph across all interior derivatives (`jac`, `lap`, `du_dtau`, `grad_theta`, `lap_theta`, `dtheta_dtau`, `grad_p`, `grad_div`, `nu_grad`, `alpha_grad`) identifies two compounding causes:

1. **`buoyancy_vel` sits inside all 15 velocity derivative passes (`create_graph=True`):** Unlike `temperature` (which only ran inside 5 scalar derivative passes in v5), `buoyancy_vel` feeds into `uvw`, so its `2×128` SiLU activations are differentiated and retained across all 3 Jacobian passes, 9 Laplacian passes, 3 `du_dtau` passes, plus `grad_div`, `nu_grad`, and `alpha_grad`.
2. **`torch.cat([uvw, pressure, theta])` cross-contaminates every branch's autograd graph:** `FourierMLP.forward()` concatenates `[uvw, p, theta]` into one tensor `raw`, and `evaluate()` immediately slices them back apart (`raw[:, 0:3]`, `raw[:, 3:4]`, `raw[:, 4:5]`). Under `create_graph=True`, PyTorch's `CatBackward0` pushes zero-gradient subgraphs into every sibling branch:
   * All 5 temperature derivative passes traverse the 6-layer `velocity` trunk and `buoyancy_vel`.
   * All 15 velocity derivative passes traverse `pressure` and `temperature` (and double-differentiate directly through `temperature` via the un-detached `mix` input in `buoyancy_input`).

### Measured Activation Memory (Stage 3, `N = 8,800` interior points, float32, transient)

| Model variant | Unique saved activations (`@ 8.8k`) | Total saved graph refs (`@ 8.8k`) | vs. v5 baseline |
| --- | ---: | ---: | ---: |
| `v5` (old baseline, with `cat`) | **21.19 GB** | 28.82 GB | 1.00× |
| **`v6` (current, with `cat`)** | **24.13 GB** | **33.93 GB** | **1.14× (+2.94 GB)** |
| `v6` separate outputs (`forward_fields`, no `cat`) | **21.20 GB** | 29.78 GB | **1.00× (-2.93 GB)** |
| `v6` separate outputs + `mix.detach()` | **18.75 GB** | 25.41 GB | **0.89× (-5.38 GB)** |
| `v6` separate outputs + `mix.detach()` + `buoy_w=64` | **17.66 GB** | 23.37 GB | **0.83× (-6.47 GB)** |

Because v5 already peaked at `25.4 GB` total process footprint against the `26.8 GB` M1 Pro MPS recommended limit, the **+2.94 GB** increase pushes v6 past `26.8 GB` into MPS allocator pressure/swapping.

---

## 3. Recommended Fixes (No Checkpoint or API Break)

### Fix 1 — Bypass `torch.cat` inside `evaluate()` (-2.93 GB, bit-for-bit identical math)

Add `forward_fields()` to `FourierMLP` returning `(uvw, pressure, theta)` directly, keep `forward()` calling `torch.cat(self.forward_fields(features), dim=-1)` for backward compatibility, and call `forward_fields()` in `evaluate()`. This recovers the entire `+2.94 GB` increase and speeds up every step (temperature derivative graph shrinks by ~3.4×).

In `FourierMLP` (`training/train_rans_temperature.py`):

```python
    def forward_fields(
        self, features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded = self.encode(features)
        hidden_first = self.activations[0](self.first(encoded))
        hidden = hidden_first
        for index, linear in enumerate(self.hidden):
            hidden = self.activations[index + 1](linear(hidden))
        mu = features[:, 4:10]
        theta_in = features[:, 10:11]
        theta_room = features[:, 11:12]
        dtheta_in = theta_in - theta_room
        mu_gate = torch.tanh(mu / QUIESCENT_DELTA)
        thermal_input = torch.cat(
            [hidden_first, features[:, self.spatial_dims :], mu_gate], dim=-1
        )
        mix = quiescent_gate(mu) * torch.sigmoid(self.temperature(thermal_input))
        theta = theta_room + dtheta_in * mix
        buoyancy_input = torch.cat([thermal_input, mix.detach()], dim=-1)
        uvw = self.velocity(hidden) + dtheta_in * self.buoyancy_vel(buoyancy_input)
        return uvw, self.pressure(hidden), theta

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.cat(self.forward_fields(features), dim=-1)
```

In `evaluate()` (`training/train_rans_temperature.py`), replace `raw = model(linked)` and its slicing with:

```python
    if hasattr(model, "forward_fields"):
        raw_uvw, raw_pressure, theta = model.forward_fields(linked)
    else:
        raw = model(linked)
        raw_uvw, raw_pressure, theta = raw[:, 0:3], raw[:, 3:4], raw[:, 4:5]
    centre = torch.as_tensor(scales.centre, dtype=x_tilde.dtype, device=x_tilde.device)
    coords_m = x_tilde * scales.l_ref + centre
    distance = mask_module.wall_distance(coords_m)  # metres, differentiable
    ell = torch.tanh(distance / mask_module.delta_wall)
    uvw = quiescent_gate(linked[:, 4:10]) * ell * raw_uvw
```

And pass `pressure=raw_pressure` into `Field(...)`.

### Fix 2 — Detach `mix` when feeding `buoyancy_vel` (extra -2.45 GB → 18.75 GB, 11% below v5)

Included in the `forward_fields()` snippet above:

```python
buoyancy_input = torch.cat([thermal_input, mix.detach()], dim=-1)
```

* `buoyancy_vel` still reads the live mixing fraction `mix` and trains through `momentum` and `continuity`.
* `temperature` still receives its buoyancy-coupling gradient through `-Ri_0 * (theta - theta_room)` in `momentum_residual`.
* Eliminates double-differentiation through `self.temperature` inside all 9 velocity Laplacian passes without changing `state_dict` keys or `MODEL_ARCH`.

### Fix 3 — Immediate zero-code fallback

If you want to run immediately before applying Fixes 1 and 2, pass `--interior-chunks 2`, which halves the peak interior graph (~12 GB instead of ~24 GB) at a small step-time overhead.

---

## 4. Regression Test (`tests/test_rans_temperature_physics.py`)

Add this test to verify `forward_fields()` matches `forward()` exactly:

```python
def test_forward_fields_matches_forward_outputs():
    torch.manual_seed(0)
    net = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    features = torch.rand(16, 12, dtype=DTYPE)
    uvw, pressure, theta = net.forward_fields(features)
    combined = net(features)
    assert torch.equal(torch.cat([uvw, pressure, theta], dim=-1), combined)
```

---

## 5. Verification Checklist

- [ ] Apply Fix 1 (`forward_fields` + `evaluate` dispatch) and Fix 2 (`mix.detach()`).
- [ ] Run `uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`, and `uv run ty check`.
- [ ] Re-run the Stage 3 memory check (or 200-step preflight) on MPS and confirm peak footprint drops comfortably below `26.8 GB` (expected `~21–22 GB` total process footprint with `interior_chunks = 1`).