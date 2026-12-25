# Thermal RANS v10 (`5 × 320` MS-RFF + Causal Fix + M5 Optimization) — Implementation Plan

Target files: `training/train_rans_temperature.py`, `scripts/probe_v9_dynamics.py`, `tests/test_rans_v9_causal.py`
Hardware target: MacBook Pro M5 (42 GB unified memory, MPS `float32`).

---

## 1. Goal & Summary of Changes

Upgrade `v9_potential_causal` to `fourier_mlp_v10_msrff_silu` by fixing the causal-weighting collapse diagnosed in `rans_dynamic_1` (`EVAL_2026-12-23_RANS_V9_POTENTIAL_CAUSAL.md`) and pairing it with a faster, better-conditioned architecture for the 42 GB M5:

1. **Fix Causal Weighting Collapse (Blocking — from `rans_dynamic_1`):** Remove causal weighting from `continuity` (instantaneous elliptic constraint), raise `CAUSAL_LOSS_REF` to `5e-3`, soften `CAUSAL_EPSILON_BY_STAGE` to `(0.5, 1.0, 1.5, 1.0)`, add a hard weight floor `CAUSAL_WEIGHT_FLOOR = 0.15`, and log per-term last-bin weights.
2. **Fixed Multi-Scale Gaussian RFF (`n_f = 128`, `256` Fourier features):** Replace the trainable single-scale `Uniform[-3, 3]` (`n_f = 64`) layer with a **non-trainable** (`register_buffer`) two-band Gaussian RFF split evenly between $\sigma = 1.0$ (bulk circulation) and $\sigma = 4.0$ (inlet jets, door throat, and vertical shear across $\Delta\tilde{z} = 0.405$).
3. **`5 × 320` `SiLU` Trunk (`636,745` trainable params):** Cleanly `64`-aligned for Metal/MPS GEMM tiles (`320 = 5 × 64`), cutting forward MACs by `~1.50×` vs. `6 × 384` while removing `AdaptiveGELU`'s extra per-unit slope nodes from every second-order backward pass.
4. **Zero-Math-Change Autograd Reductions (`24 → 18` `autograd.grad` calls/step):** Combine `[x̃, ỹ, z̃, s]` into one `(N, 4)` leaf, extract $\nabla(\nabla \cdot \mathbf{u})$ for free inside the Laplacian loop, and share `eddy_viscosity` + $\nabla\nu_{\text{eff}} / \mathrm{Pr}_t$ with `energy_residual`.
5. **Single-Chunk Training (`interior_chunks = 1`) + Fused Boundary Pass:** Fits at `~21–22 GB` peak on the 42 GB M5, restoring exact full-batch causal weights and cutting MPS kernel-launch overhead.
6. **Probe & Script Hygiene Fixes:** Filter `probe_v9_dynamics.py` by `fluid_voxels`, remove dead `sealed` weight from ReLoBraLo, and add cross-machine `geometry_dir` fallback in `load_checkpoint()`.

---

## 2. Part A — Causal Weighting Fixes (From `rans_dynamic_1` Evaluation)

In `rans_dynamic_1`, `min_w_causal` sat at `0.0000` on all 1,772 logged lines starting at step 10 because `CAUSAL_LOSS_REF = 1e-3` was `20–120×` smaller than actual `continuity` (`6.5e-2–1.2e-1`) and `momentum_y` (`1e-2–2e-2`) MSEs. Interior PDE training froze on bin 0 (`t < 1.46 s`), driving `A4` to `4.34` (`11×` worse than v8) and leaving velocity stuck at the potential-flow IC.

### 2.1 Do Not Causally Weight `continuity`

Incompressibility ($\nabla \cdot \mathbf{u} = 0$) is an instantaneous elliptic constraint, not a time-marching equation. In `scalar_losses()`:
* Keep `losses["continuity"] = residuals["continuity"].pow(2).mean()` **unweighted** across all time bins.
* Apply `interior_mean(...)` (causal weighting) only to the four time-derivative PDE terms: `momentum_x`, `momentum_y`, `momentum_z`, and `energy`.

### 2.2 Recalibrate `CAUSAL_LOSS_REF`, `CAUSAL_EPSILON_BY_STAGE`, and Add a Hard Floor

```python
CAUSAL_BINS = 16
CAUSAL_LOSS_REF = 5e-3  # calibrated to actual momentum/energy training MSE (1e-3..2e-2)
CAUSAL_WEIGHT_FLOOR = 0.15  # no populated bin can ever be starved to zero gradient
CAUSAL_EPSILON_BY_STAGE: Tuple[float, ...] = (0.5, 1.0, 1.5, 1.0)


def causal_bin_weights(
    bin_losses: torch.Tensor, epsilon: float, populated: torch.Tensor | None = None
) -> torch.Tensor:
    """(M,) detached w_m = max(CAUSAL_WEIGHT_FLOOR, exp(-eps * sum_{k < m} L_k / (M_pop * ref)))."""
    detached = bin_losses.detach()
    if populated is None:
        n_pop = max(1, int(detached.numel()))
    else:
        present = populated.to(detached.device).bool()
        n_pop = max(1, int(present.sum().item()))
    shifted = torch.zeros_like(detached)
    shifted[1:] = torch.cumsum(detached[:-1], dim=0)
    raw = torch.exp(-float(epsilon) * shifted / (float(n_pop) * CAUSAL_LOSS_REF))
    return raw.clamp_min(CAUSAL_WEIGHT_FLOOR).detach()
```

Expected behavior across training regimes:
* **Unsolved early bins ($L = 2\times 10^{-2}$):** late bins hit the floor `0.15` (`6.7×` preference for early times without silencing late times).
* **Mid-training ($L = 2\times 10^{-3}$):** late bins unlock to `0.57–0.85`.
* **Converged ($L = 2\times 10^{-4}$):** late bins unlock to `0.95–0.98`, making `min_w_causal > 0.5` an honest convergence gate.

### 2.3 Per-Term Causal Logging & Collapse Warning

* Update `causal_min_weight()` to ignore `continuity` (matching `scalar_losses()`) and return a dict of per-term minimum weights (`momentum_x/y/z`, `energy`) alongside the overall minimum.
* Log the per-term weights every `log_every` steps (or log `minw` + the binding term name) so one term cannot silently hide the others.
* Add a runtime warning if `min_w_causal <= CAUSAL_WEIGHT_FLOOR + 1e-4` for more than `200` consecutive steps.

---

## 3. Part B — Architecture Changes (`FourierMLP` & `RunConfig`)

### 3.1 `RunConfig` & `MODEL_ARCH`

* Bump `MODEL_ARCH = "fourier_mlp_v10_msrff_silu"`.
* Update `RunConfig` defaults (and `parse_args` `--interior-chunks` default to `1`):

```python
n_f: int = 128
width: int = 320
layers: int = 5
fourier_scales: Tuple[float, ...] = (1.0, 4.0)
interior_chunks: int = 1
```

### 3.2 Fixed Multi-Scale RFF + `SiLU` Trunk (`FourierMLP`)

In `FourierMLP.__init__()`:
* Replace `self.frequencies = nn.Parameter(...)` with a fixed multi-scale Gaussian buffer:

```python
n_bands = len(fourier_scales)
per_band = int(n_f) // n_bands
bands = []
for idx, sigma in enumerate(fourier_scales):
    count = per_band if idx < n_bands - 1 else int(n_f) - per_band * (n_bands - 1)
    bands.append(
        torch.randn(self.spatial_dims, count, generator=generator) * float(sigma)
    )
self.register_buffer("frequencies", torch.cat(bands, dim=1))
```

* Replace `self.activations = nn.ModuleList(AdaptiveGELU(width) for _ in range(layers))` with `F.silu(...)` in `forward_fields()` (and delete `AdaptiveGELU` if unused elsewhere).
* Keep `temperature` (`128 × 128`), `buoyancy_vel` (`128 × 128 → 4`), `velocity` (zero-init), `pressure`, and `quiescent_gate` / `correction_gate` unchanged.
* Record `fourier_scales` in `save_checkpoint()` and `write_manifest()`, and validate it in `warm_start_from()`.

---

## 4. Part C — Zero-Math-Change MPS / Autograd Optimizations

### 4.1 Single `(N, 4)` Leaf `xt` in `evaluate()` (`-4` backward passes)

When `transient=True`, differentiate `uvw` and `theta` once w.r.t. `xt = [x̃, ỹ, z̃, s]` instead of separately w.r.t. `x_tilde` and `tau`:

```python
if transient:
    xt = features[:, :4].detach().clone().requires_grad_(True)
    x_tilde = xt[:, :3]
    tau = xt[:, 3:4]
    linked = torch.cat([xt, features[:, 4:]], dim=-1)
else:
    x_tilde = features[:, :3].detach().clone().requires_grad_(True)
    tau = features[:, 3:4].detach().clone()
    linked = torch.cat([x_tilde, tau, features[:, 4:]], dim=-1)
```

* One 3-call pass on `uvw` w.r.t. `xt` yields `jac = full_jac[:, :, :3]` and `du_dtau = full_jac[:, :, 3] * ds_dt_tilde(tau.detach(), scales)`.
* One 1-call pass on `theta` w.r.t. `xt` yields `grad_theta = g_t[:, :3]` and `dtheta_dtau = g_t[:, 3:4] * chain`.

### 4.2 Extract $\nabla(\nabla \cdot \mathbf{u})$ Inside `laplacian_from_jacobian()` (`-1` 2nd-order pass)

Return both `lap` and `div_grad` from the existing 9-pass loop:

```python
def laplacian_and_div_grad(
    jac: torch.Tensor, coords: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(N, 3, 3) -> (laplacian (N, 3), grad(div u) (N, 3)) in 9 passes total."""
    lap_rows = []
    div_grad = torch.zeros_like(coords[:, :3])
    for i in range(3):
        lap_i = torch.zeros_like(coords[:, 0])
        for j in range(3):
            g_ij = torch.autograd.grad(
                jac[:, i, j].sum(), coords, create_graph=True, retain_graph=True
            )[0][:, :3]
            lap_i = lap_i + g_ij[:, j]
            if i == j:
                div_grad = div_grad + g_ij
        lap_rows.append(lap_i)
    return torch.stack(lap_rows, dim=1), div_grad
```

Pass `div_grad=interior.div_grad` into `momentum_residual()` (skipping the extra `torch.autograd.grad(divergence.sum(), coords)` call when provided).

### 4.3 Share `nu_t` and `nu_gradient` with `energy_residual()` (`-1` forward & `-1` 2nd-order pass)

In `interior_residuals()`:
* Compute `nu_t = eddy_viscosity(interior.uvw, interior.wall_distance, scales.h_room, scales.l_ref)` **once**.
* Compute `nu_eff = laminar_nu + nu_t` and `alpha_eff = laminar_nu / scales.pr_laminar + nu_t / scales.pr_turbulent`.
* Compute `nu_grad = torch.autograd.grad(nu_eff.sum(), interior.coords, create_graph=True, retain_graph=True)[0]` **once**, pass `nu_grad=nu_grad` into `momentum_residual()`, and pass `alpha_grad=nu_grad / float(scales.pr_turbulent)` into `energy_residual()`.

### 4.4 Fuse Derivative-Free Boundary Passes in `boundary_residuals()`

Concatenate `windows`, `walls`, `slabs`, and `closed` into a single `(N_total, 12)` tensor, call `evaluate(..., transient=False, need_jacobian=False, need_laplacian=False)` once, and slice `uvw` / `theta` back out by length. Keep `doors` separate since it requires `need_jacobian=True`.

---

## 5. Re-Evaluation of `train_rans_temperature.py` & Remaining Issues Spotted

Re-evaluating `train_rans_temperature_5.py` against the `rans_dynamic_1` metrics surfaces five additional issues to fix alongside Parts A–C:

| # | Issue in `train_rans_temperature.py` / Probe | Evidence from `rans_dynamic_1` | Fix |
| --- | --- | --- | --- |
| **1** | **Out-of-domain probe leak (`scripts/probe_v9_dynamics.py`)** | `_interior_points` filtered `mask.values > 0.4` without intersecting `fluid_voxels`, leaking `305 / 2000` points outside the room (`40–103 m/s`) that produced a fake `0.886` shape distance (real fluid-only: `0.174 → 0.126`). | Intersect probe points with `fluid_voxels`, add a unit test that all probe points lie inside the fluid, and assert `max |u| < 2 * u_max` on probe points. |
| **2** | **Dead `sealed` key in ReLoBraLo balancer** | `sealed` is identically `0.0e+00` on every step (enforced structurally by the exact-pane cap in `FluidMask.wall_distance`), yet still consumes `0.11–0.31` of the balancer weight budget. | Exclude `"sealed"` from `LossBalancer` keys (or drop the redundant `sealed` forward term from `boundary_residuals()` while keeping `A2` in `audit_field()`). |
| **3** | **High-`mu` `continuity` spikes (`total` jumping to `9–33`)** | Because `continuity` was causally restricted to bin 0 (`~220` pts), a single high-`mu` draw hitting near-wall points spiked the batch loss by `100×`. | Removing causal weighting from `continuity` (§2.1) averages over all `8,800` points instead of `~220`, cutting batch variance by `~40×`. |
| **4** | **`--max-iters` silently overrides `8k/4k/4k/4k` to `32k`** | Passing `--max-iters 8000` triggered `lengths = [cfg.max_iters] * 4`, silently turning a 20k run into 32k steps. | Log a loud warning when `cfg.max_iters > 0` overrides `stage1_w1..stage3`, and omit `--max-iters` on production launches. |
| **5** | **Hardcoded cross-machine `geometry_dir` in checkpoints** | Checkpoints saved `/Users/wb/Documents/Personal/experiments/.../geometries`, which breaks `load_geometry()` when resumed/probed on another machine. | In `load_checkpoint()`, if `Path(config_values["geometry_dir"])` does not exist, fall back to `GEOMETRY_DIR` with a warning. |

*(Note on `A15_t0_inlet_ratio = 0.7483`: this is the expected lattice discretization of the `5 cm` `delta_frame` taper on the `7–8 cm` grid; once causal weights unlock `s > 0`, the correction head absorbs it cleanly—re-verify at `10k` audit.)*

---

## 6. Verification & Launch Sequence

1. **Unit tests (`pytest -q`):**
   * **Causal scale test:** Feed `rans_dynamic_1`-scale residuals (`momentum_y = 0.02`, `eps = 1.5`, `16` bins) and assert `w[-1] >= CAUSAL_WEIGHT_FLOOR`, while `continuity` remains unweighted.
   * **AD equivalence test (`float64`):** Assert 18-pass `interior_residuals()` matches the reference 24-pass path to `< 1e-12` (`float64`) and `< 1e-6` (`float32`).
   * **Fixed MS-RFF test:** Assert `model.frequencies.requires_grad is False`, shape `(3, 128)`, and `rans_parameter_count(model) == 636_745`.
   * **Fused boundary & probe tests:** Assert fused `boundary_residuals()` matches unfused to `< 1e-6`, and every `probe_v9_dynamics.py` point passes `_in_fluid`.
2. **M5 30-step benchmark (`--max-iters 30 --interior-chunks 1 --device mps`):** Verify `s/step` and peak RSS via `/usr/bin/time -l` (expect `~21–22 GB`, well under the 42 GB M5 budget).
3. **2,000-step Stage-1 calibration (`--max-iters 2000` or stop after Stage 1):** Confirm `min_w_causal` rises smoothly above `0.15` toward `> 0.5`, fluid-only `shape_distance` at `0.5–2 s` clears `0.25`, interior `curl_rms` rises monotonically, and bulk divergence `A4` stays near `~0.4–0.6`.
4. **Full 20,000-step launch (no `--max-iters`):**
   ```bash
   nohup caffeinate -i uv run python training/train_rans_temperature.py \
     --tag rans_v10_m5 --device mps > outputs/launch_v10.log 2>&1 &
   ```