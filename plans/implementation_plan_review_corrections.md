# Technical Review: `2026-12-11_113318-rans-ns-pinn.md`

Overall, this is an exceptionally strong engineering plan. Probing the actual `.stl` meshes beforehand (catching the inconsistent triangle winding, the `0.148 m` window sash recess, the unsigned VTK distance behavior, and the Apple Silicon MPS `float64` limitation) and setting up `physicsnemo.sym` as an independent symbolic oracle (`T-31b`) are best-in-class practices that prevent weeks of silent debugging.

However, a line-by-line audit of the code snippets and mathematical definitions reveals **5 critical bugs** (two of which will break PDE scaling or silently choke all 6 window inlets) and **5 high-leverage improvements** for Apple Silicon MPS training.

---

## 1. Critical Corrections (Must-Fix Before Coding)

### C-01: `grid_sample` Axis-Ordering Bug in `FluidMask` (T-16) — *Silent Geometry Corruption*
In PyTorch, a 5D volume tensor has shape `(N, C, D, H, W)`, and `F.grid_sample` expects the last dimension of `grid` to be ordered **`(x_W, y_H, z_D)`** — i.e., **reversed** relative to the tensor's spatial axes `(D, H, W)`!
* **What happens in T-16 right now:** `DistanceGrid.values` has shape `(nx, ny, nz) = (192, 128, 64)`. In `FluidMask.__init__`, `values[None, None]` sets `D = nx (192)`, `H = ny (128)`, `W = nz (64)`. Then `wall_distance` passes `unit` in `(x, y, z)` order into `grid[..., 3]`. PyTorch maps `x` onto the `nz` axis and `z` onto the `nx` axis, scrambling the room's walls in 3D!
* **Why your T-16 unit test missed it:** Your test used a plane through the origin with symmetric `x, y` extents and tested `[0, 0, z]`, or needs asymmetric coordinates `(x != y != z)` to fail.
* **Correction:** Either permute the volume buffer to `(1, 1, nz, ny, nx)` so `(W, H, D) = (nx, ny, nz)`, or flip the last axis of `grid`:
  ```python
  # Inside FluidMask.__init__: store as (1, 1, nz, ny, nx) so W=nx, H=ny, D=nz
  vol = torch.as_tensor(grid.values, dtype=torch.float32).permute(2, 1, 0)[None, None]
  self.register_buffer("values", vol)
  # Now unit[..., (0, 1, 2)] -> (x, y, z) maps directly to (W, H, D) = (nx, ny, nz)!
  ```
  *Add a test with an asymmetric box `(15m x 9m x 3m)` probing `(12.0, 1.0, 0.2)` to verify `FluidMask.wall_distance` matches exact analytical point-to-wall distance.*

### C-02: Physical vs. Dimensionless Derivative Scaling Mismatch in `T-22` — *Breaks Reynolds & Pressure Scaling by $L_{\text{ref}} = 7.74\times$*
In `T-22`, the specification states:
> *"Autograd runs on the physical coordinates... `evaluate` builds `coords` from the dimensionless features by un-scaling to metres (`x = x̃·L_ref + x_c`)... The mask must be evaluated at the physical coordinates so `∂ν_eff/∂x` and `∂ℓ/∂x` are physical gradients."*

* **Why this breaks the dimensionless PDE (`T-24`):** Your governing equations in `T-24` use dimensionless velocity $\tilde{\mathbf{u}}$, dimensionless pressure $\tilde{p}$, and dimensionless viscosity $\tilde{\nu}_{\text{eff}} = Re_0^{-1} + \tilde{\nu}_t$ (where $Re_0 = U_{\text{ref}}L_{\text{ref}}/\nu$ and $\tilde{\nu}_t$ in `T-23` divides by `l_ref`). Those dimensionless equations require **dimensionless derivatives** $\frac{\partial}{\partial \tilde{x}_j} = L_{\text{ref}} \frac{\partial}{\partial x_j}$ and $\tilde{\nabla}^2 = L_{\text{ref}}^2 \nabla^2$! If `jacobian` and `laplacian` differentiate with respect to physical meters `x` instead of dimensionless `x_tilde`, advection is off by $1/L_{\text{ref}}$ and viscous diffusion is off by $1/L_{\text{ref}}^2$ ($\approx 60\times$).
* **Correction:** Differentiate with respect to **dimensionless** `x_tilde` (`features[:, 0:3]`), while passing `coords_m = x_tilde * scales.l_ref + scales.centre` inside the forward graph to `mask_module(coords_m)`:
  ```python
  x_tilde = features[:, 0:3].requires_grad_(True)
  features_linked = torch.cat([x_tilde, features[:, 3:]], dim=-1)
  coords_m = x_tilde * scales.l_ref + scales.centre  # stays in autograd graph!
  ell = mask_module(coords_m)                        # evaluated in meters
  uvw = ell * raw[:, 0:3]                            # d(uvw)/d(x_tilde) automatically gets L_ref via chain rule!
  ```
  Because `coords_m` is an affine function of `x_tilde`, PyTorch's chain rule automatically computes exact $\partial \ell / \partial \tilde{x}_j = L_{\text{ref}} (\partial \ell / \partial x_j)$.

### C-03: Window Recess (`0.148 m`) vs. `solid_surface` Cut Leaves Inlets Choked by the Mask (`T-11` / `T-12` / `T-18`)
Look closely at the geometry numbers you uncovered in `§2.3` and `T-12`:
* The room envelope's `+y` wall sits at **`y = 9.155 m`**.
* The window bodies in `Windows.stl` sit at **`y ∈ [8.836, 9.007] m`** (`mid = 8.9215 m`, recessed `0.148–0.319 m` inside the room).
* **Two coupled bugs happen here:**
  1. In `T-12`, `solid_surface` uses `recess = 0.15` measured from `y = 9.155`. If `RoomVolume.stl` has recessed window-reveal pocket triangles (side jambs/lintels spanning `y ∈ [8.836, 9.155]` or pane triangles at `y = 8.836`), `|9.155 - 8.836| = 0.319 m > 0.15 m`! Those triangles will **not** be cut out, or the side-reveal walls right next to the sash will remain in `solid_surface`.
  2. In `T-18`, `sample_patch` samples the window rectangle on `patch`'s plane (`y ≈ 8.836` or `8.92`), or if sampled at `y = 9.155`, it doesn't match the reveal. Worse: anywhere within `0.12 m` of remaining reveal/sill triangles, `FluidMask` forces `ell(x) -> 0`, fighting `window_residual` (`R_win`), which demands `u = U_in * frame_weight > 0`!
* **Correction:**
  1. Increase `recess` in `solid_surface` to `0.38 m` (covering the entire `0.319 m` window pocket from `y = 8.836` to `9.155`, plus a small margin) so the entire window reveal + pane is excised from `solid_surface`.
  2. Explicitly place the sampling plane of `Patch` at the **inner fluid-entry plane** (`y = patch.low[1] = 8.836 m` for `+y` windows, `y = patch.high[1] = 0.095 m` for `-y` doors — verify against `fluid_voxels` so 100% of patch points lie strictly inside `fluid` with `mask(x_patch) >= frame_weight(x_patch)`).
  3. Add an assertion in `T-28` (`Test 0`): on all 6 active window patches, `mask(x_win)` at every sampled point must exceed `0.85` in the window interior, and **multiply `target_u` or `ell` consistently** (even better: ensure `d_wall` on the active window plane is simply the distance to the surrounding uncut wall frame, which naturally matches `frame_weight`!).

### C-04: Jet-Cone Sign Error in `sample_interior` (`T-17`) — *Samples Jets Outside the Building*
In `T-11`, `Patch` defines:
* `normal`: outward normal of the room (`+y = [0, +1, 0]` for windows).
* `into_room`: inward normal (`-normal = [0, -1, 0]` for windows).
Then in `T-17` (implementation note bullet 2), the plan writes:
> *"then `x = centre - n_in * s` (windows admit air)"*
* **Bug:** Since `n_in` (`into_room`) is `[0, -1, 0]`, `centre - n_in * s` evaluates to `y = 8.92 - (-1)*s = 8.92 + s`, shooting **outward into the street (`y > 9.155`)**! Every single jet-cone point will be rejected by `inside_fluid`, triggering your 20× fallback to uniform bulk points.
* **Correction:** Use **`x = centre + patch.into_room * s`** (add `into_room * s`, or subtract `patch.normal * s`).

### C-05: Missing Multi-Resolution Point Scaling in Stage 1 (`T-09` / `T-36`) & MPS Second-Order Autograd Cost
* **Inconsistency in plan:** `T-36` comments say *"stage2: window 3 ... 32k points"*, implying Stage 1 (`w1`, `w2`) uses the spec's `8,000` coarse point budget (`4,400` interior), whereas `RunConfig` (`T-09`) only defines a single `points_interior = 19200` (`32,000` total).
* **Hardware reality check on Apple MPS:** Computing 3D RANS residuals requires 1st derivatives (`3` `autograd.grad` calls) + 3D Laplacians and $\nabla(\nabla\cdot\mathbf{u})$ (`9` second-derivative `autograd.grad` calls) + $\nabla\nu_{\text{eff}}$ (`1` call) = **13 backward passes through the 6×256 MFN per training step**, with `create_graph=True`, followed by `loss.backward()` through that entire second-order graph. On Apple M-series MPS at `19,200` interior points, a single step will take **2.5–6.0 seconds** (not `0.4–0.8 s`), making `290,000` steps take **10–20 days**!
* **Correction:**
  1. Explicitly add `coarse_scale: float = 0.25` to `RunConfig` so Stage 1 (`w1`, `w2`, `120,000` steps) runs at `4,800` interior points (`8,000` total), cutting Stage 1 wall-clock time by $4\times$ (Botarelli et al.'s Case B multi-resolution speedup).
  2. In Stage 3, resample random mini-batches of `4,096–8,192` interior points per step from your `500,000`-point pool (`B_mu = 4` or `8` $\times$ `1,024` spatial points) rather than forcing `19,200` second-order autograd points into every single step. Stochastic mini-batching over a large pool gives identical spatial coverage in $3\times$ less wall time.

---

## 2. Important Mathematical & Algorithmic Suggestions

### S-01: Fix `Patch.into_room` Definition (`T-11`) so It Means What Its Name Says
In `T-11`, `Patch.into_room` has docstring:
> `"""Unit normal pointing into the fluid: -normal for an inlet, normal for an outlet."""`
Wait: `normal` is the **outward** normal of the room envelope (`+y` on windows, `-y` on doors). Therefore, **`-normal` points into the room on BOTH inlets AND outlets** (`-y` on windows, `+y` on doors), whereas `+normal` points **out of** the room on outlets! Calling an outward vector `into_room` on doors will confuse whoever implements `door_residual` and `flux_residual`.
* **Suggestion:** Rename the two properties explicitly:
  * `patch.outward_normal` $\rightarrow$ `e_axis * side` (points out of the room everywhere; used for doors and Divergence Theorem Test 6).
  * `patch.inward_normal` $\rightarrow$ `-e_axis * side` (points into the room everywhere; used for window inlets and jet/door interior sampling offsets).

### S-02: Answer Open Question 2 — Use Geometric Time Windows `[0, 15], [15, 75], [75, 300] s`
You rightly noted in `§15` (Risk 1 & Open Question 2) that with equal `100 s` windows, `1 / Δτ = 1 / 165.62 ≈ 0.006`, making $\frac{1}{\Delta\tau}\frac{\partial \tilde{\mathbf{u}}}{\partial \tau}$ tiny compared to $\mathcal{O}(1)$ advection right at $t = 0$ when the jets first enter the quiescent room!
* **Physics calculation:** At $U_{\text{in}} = 2.5\text{ m/s}$, a window jet crosses the $9.15\text{ m}$ room width in **$\sim 3.7\text{ s}$** (and decelerated room turnover takes $\sim 12\text{–}20\text{ s}$). By $t = 100\text{ s}$, the startup transient is completely over.
* **Recommendation:** Adopt a geometric 3-window split:
  * **Window 1 (`[0, 15] s`, $\Delta\tilde{t}_1 \approx 24.8$):** Resolves jet entry, ceiling attachment, and doorway breakthrough with $6.7\times$ stronger temporal derivative coupling! Set inlet ramp $g(\tau) = \tanh(5\tau)$ ($\approx 0.99$ by $t = 9\text{ s}$).
  * **Window 2 (`[15, 75] s`, $\Delta\tilde{t}_2 \approx 99.4$):** Resolves room-wide vortex spin-up and recirculation stabilization.
  * **Window 3 (`[75, 300] s`, $\Delta\tilde{t}_3 \approx 372.6$):** Relaxes cleanly into the quasi-steady equilibrium state before Stage 3 unlocks the 6D parameter space.

### S-03: Check MPS Fallback / Second-Derivative Support for `F.grid_sample` (`T-16` / `T-41`)
You verified in `§2.2` that `F.grid_sample` is twice-differentiable — double-check that you tested the **double backward pass on `device="mps"`**, not just on `device="cpu"`!
* **Why:** PyTorch's MPS backend implements `grid_sample_3d` forward and first-backward, *(and in several PyTorch 2.x builds, `grid_sample_3d_backward_backward` for `create_graph=True` either falls back to CPU or raises a runtime `NotImplementedError` unless `PYTORCH_ENABLE_MPS_FALLBACK=1` is set).*
* **Suggestion:** Run a 5-line probe on `device="mps"` computing `laplacian(mask(coords), coords)` followed by `.sum().backward()` right now. If MPS lacks the 3D second-backward kernel or triggers slow CPU copies, write a **15-line pure-PyTorch trilinear interpolation function** using tensor indexing (`values[ix0, iy0, iz0] * wx * wy * wz + ...`). Pure-tensor trilinear indexing has native, fast, exact second derivatives on MPS, CPU, and CUDA with zero kernel limitations!

### S-04: Implement Exact ReLoBraLo Instead of Inverse-EMA (`T-26`) — It's Only 12 Lines
In `T-26`, your `LossBalancer` implements inverse-magnitude weighting (`w_s = exp(-beta * log(m_s / geom_mean))`), which gives **smaller** losses **larger** weights!
* **DANGER:** In PINNs, inverse-loss weighting (`w_s ~ 1 / L_s`) is an anti-pattern! As soon as `flux` or `ic` drops to `1e-6` while `momentum` sits at `1e-2`, inverse weighting gives `flux` a $100\times$ clamped multiplier and **starves `momentum` (`0.01x` weight)** — rewarding already-solved terms and ignoring unsolved PDE residuals!
* **What ReLoBraLo (Bischof & Kraus, 2021) actually does:** It weights by **relative progress ratio** $\mathcal{L}_s^{(t)} / \mathcal{L}_s^{(t-1)}$ (and random lookback $\mathcal{L}_s^{(t)} / \mathcal{L}_s^{(0)}$), so a term whose loss **stagnates or spikes relative to its own initial/previous value** gets *up-weighted*, not down-weighted:
  ```python
  # True ReLoBraLo (scale-invariant AND prioritizes lagging terms):
  r_prev = [L_s / (T * L_prev_s + 1e-12) for L_s, L_prev_s in zip(L_curr, self.L_prev)]
  r_init = [L_s / (T * L_init_s + 1e-12) for L_s, L_init_s in zip(L_curr, self.L_init)]
  lam_prev = K * softmax(r_prev)
  lam_init = K * softmax(r_init)
  rho = 1.0 if rng.random() < beta else 0.0   # Bern(0.99) random lookback
  self.w = alpha * (rho * self.w + (1 - rho) * lam_init) + (1 - alpha) * lam_prev
  ```
  Notice this still satisfies `test_equal_terms_get_equal_weights`, `test_weights_are_scale_invariant` (multiplying any loss by a constant $c$ cancels out in $L_s^{(t)} / L_s^{(t-1)}$!), and `test_weights_sum_to_the_number_of_terms`, while pushing gradient effort *toward* terms that are failing to decrease rather than away from them.

### S-05: Reuse First-Pass Gradients Inside `evaluate` & `momentum_residual` (`T-22` / `T-24`)
Right now:
* `evaluate` (`T-22`) calls `jacobian(uvw, coords)` (3 `autograd.grad` calls) and then `laplacian(uvw, coords)`, which internally calls `jacobian(uvw, coords)` **a second time** (3 redundant `autograd.grad` calls + 9 second-order calls = 15 calls).
* Then `momentum_residual` (`T-24`) takes `(uvw, p, coords, nu_eff)` without `Field` and recomputes `jacobian` and `laplacian` again!
* **Suggestion:** Compute `jac = jacobian(uvw, x_tilde)` **once** (`3` calls), pass `jac` into `laplacian_from_jacobian(jac, x_tilde)` (`9` calls), and compute `R_cont = jac.diagonal(dim1=1, dim2=2).sum(-1, keepdim=True)` + `grad_R_cont` (`1` call), `grad_p` (`1` call), and `grad_nu` (`1` call). Even better: since you need $\nabla^2 u_i + \frac{\partial R_{\text{cont}}}{\partial x_i}$ and all three diagonal second derivatives $\frac{\partial^2 u_i}{\partial x_j^2}$, you can fuse `grad_p`, `grad_nu`, and `grad_R_cont` or pass optional precomputed `(jac, lap)` into `momentum_residual` so training runs 20–25% faster while `T-31` gates still call `momentum_residual(uvw, p, x_tilde, nu_eff)` directly.

---

## 3. Minor Cleanups & Checklist Additions

1. **Scheduler Reset Across Stages (`T-36` / `T-40`):** With `lr_decay = 0.999947`, after `80,000` steps in Stage 1 Window 1, $0.999947^{80000} = 0.0144$ (`lr` drops from `1e-3` to `1.4e-5`). Make sure `plan_stages` **re-initializes the scheduler** (and fresh Adam second-moment buffers or reset LR to `stage.lr = 5e-4`) at the start of `w2`, `w3`, and `stage3`; otherwise Stages 2 and 3 will start with a dead learning rate (`~1e-6`).
2. **Physical Pressure Reporting in `inference/rans_inference.py` (`Phase 9`):** In `predict()`, alongside dimensionless `p_tilde`, also export `p_gauge_pa = p_tilde * (1.204 * scales.u_ref ** 2)` (`Pa`, where $\rho U_{\text{ref}}^2 \approx 197.6\text{ Pa}$) and `nu_t_m2s = nu_t_tilde * (scales.u_ref * scales.l_ref)` (`m²/s`) into the `.vtu` snapshot. Visualizing eddy viscosity $\nu_t$ in ParaView is tremendously informative for checking turbulent jet spreading in a thesis!
3. **Quiescent Anchor Test (`T-29` / `Test 1`) Wording:** In `T-29` table, clarify that `Test 1` evaluates the *exact zero field* $(\tilde{\mathbf{u}} \equiv \mathbf{0}, \tilde{p} \equiv 0)$ at $\tilde{\boldsymbol{\mu}} = \mathbf{0}$ (not an untrained random-weight network at $\tilde{\boldsymbol{\mu}} = \mathbf{0}$, which only approaches $\mathbf{0}$ *after* Stage 3 training and is checked by `T-42 A3`).
4. **`RoomVolume_Walls.stl` vs. `RoomVolume.stl` Obstacles (`T-12`):** Double-check visually in `geometry_and_conditions.png` (`T-13`) that any internal columns/obstacles inside `RoomVolume_Walls.stl` are indeed present as internal cavities in `RoomVolume.stl`. Your note in `T-12` (*"its area is 953 m² against a 438 m² bounding box"*) strongly confirms `RoomVolume.stl` wraps internal obstacles/alcoves, and plotting `d_wall < 0.05 m` contours on the `z = 1.5 m` plan view in `plot_training_setup` will make every solid wall, closed end-window, open inlet gap, and internal pillar 100% visually unmistakable before iteration 1!

---

## Summary Verdict on Open Questions (`§15`)

* **Open Question 1 (Point budget vs. wall clock if `T-41` ETA > 24h):** Cut **per-step batch points first** (e.g., `2,400` interior pts/step in Stage 1; `6,000–8,000` interior pts/step in Stages 2–3 drawn freshly every step from the `500,000`-point stratified pool), and keep **iteration count high** (`>= 180k–250k` total steps). Stochastic mini-batching over a dense pool preserves full 3D spatial resolution while giving Adam enough gradient updates to converge 10D Fourier features.
* **Open Question 2 (`Δt` per window):** Switch from `[0, 100], [100, 200], [200, 300] s` to **`[0, 15], [15, 75], [75, 300] s`** so Window 1 captures the actual $3.7\text{–}15\text{ s}$ room-crossing jet transient with an $\mathcal{O}(0.04)$ temporal derivative weight instead of washing it out.