# Third-Pass Technical Review: `2026-12-11_113318-rans-ns-pinn_3.md`

## Executive Summary

Revision 3 is extraordinarily tight. All three critical bugs from Pass 2 (`tau` autograd leaf + MPS device placement, inner fluid-facing door plane `y = +0.095`, and unifying the `2 cm` inset across `Patch` aperture, `clip_box`, `sample_patch`, `frame_weight`, and `U_ref = 12.510 m/s`) are cleanly resolved and backed by empirical probes.

At this stage, the core PDE algebra and geometry pipeline are sound. A final pre-implementation audit turning the microscope onto **runtime performance, dimensional consistency in boundary integrals, and stage-to-stage handoffs** uncovered **2 subtle bugs** (one wastes ~40% of GPU compute on boundary evaluations and risks numerical instability at window corners; the other introduces an $L_{\text{ref}}^4 \approx 3580\times$ scaling factor into `R_flux` and misstates the inlet flow factor $c_k$) plus **5 implementation polish items** that will save your coder hours of debugging.

---

## 1. Remaining Bugs & Mathematical Traps (Fix Before Coding)

### C3-01: Unnecessary Second-Order Laplacian Calls on Windows, Doors, IC, and Flux Batches (`T-22` / `T-24`) — *~40% Wasted Compute & Memory*

Look at `evaluate(model, mask_module, features, scales, transient)` in `T-22` and how `T-24` passes `field: Field` into **every** boundary residual:
* `window_residual(field: Field, ...)` — only needs `field.uvw` (**0** derivatives).
* `initial_condition(field: Field, ...)` — only needs `field.uvw` (**0** derivatives).
* `flux_residual(field: Field, ...)` — only needs `field.uvw` (**0** derivatives).
* `door_residual(field: Field, ...)` — needs `field.uvw`, `field.pressure`, and `field.jacobian` for $\tilde{S}_{ik}$ (**3** first-order derivatives; **0** second-order derivatives, **0** `du_dtau`).
* Only `momentum_residual` + `continuity` on interior points need `laplacian` (**9** second-order derivatives) and `du_dtau` (**3** temporal derivatives).

Look at the point counts per step in Stage 2/3 (`T-19` & `T-36`):
* Interior points: `19,200`
* Boundary + IC + Flux points: `6,400` (windows) + `3,200` (doors) + `3,200` (IC) + `12,800` (flux: `8 * 8 * 200` in `T-19`) = **`25,600` points!**

If the coder calls `evaluate(...)` on all boundary/IC/flux points, PyTorch will run **12–15 `create_graph=True` backward passes (including 9 second-order Laplacians) on 25,600 boundary points where those derivatives are never used!** That more than **doubles** peak MPS VRAM and step time.

* **Correction:**
  Add `need_jacobian: bool = True` and `need_laplacian: bool = True` flags to `evaluate(...)` (or provide a lightweight `evaluate_uvw_p(model, mask_module, features, scales)` helper):
  * Interior batch (`19,200` pts): `need_jacobian=True, need_laplacian=True, transient=stage.transient`
  * Door batch (`3,200` pts): `need_jacobian=True, need_laplacian=False, transient=False`
  * Windows, IC, and Flux batches: `need_jacobian=False, need_laplacian=False, transient=False` (pure forward pass!).
  * **Bonus optimization:** Notice that in Stage 3 (`batch_mu = 8`), `points_per_window = 6,400` (`8 * 6 * 133`) and `points_per_door = 3,200` (`8 * 2 * 200`) can **already** be structured by `(B, n_patches, per_patch)`! If you sample the window and door BC batches in `structured_batch` order, you can compute `flux_residual` **directly from the window and door BC predictions** without evaluating an extra `12,800` flux points at all.

---

### C3-02: Two Subtle Traps in §2.4's `c_k ≈ 0.70` Inlet Discussion & `flux_residual` Area Non-Dimensionalization (`§2.4`, `T-18`, `T-24`, `T-42`)

There are two distinct mathematical issues hiding in the new `§2.4` paragraph and `T-24`'s `flux_residual` signature:

1. **`c_k` Comes from `frame_weight` ($\delta_{\text{frame}} = 0.05\text{ m}$), NOT `FluidMask` ($\delta_{\text{wall}} = 0.12\text{ m}$), AND `raw_u` Must Compensate Between Them:**
   * In `§2.4`, the plan states: *"The mask is `tanh(d_wall/0.12)`... a mean of 0.70. The inlet therefore carries `c_k ≈ 0.7` of the nominal `A_k * U_in`."*
   * Wait: on `window_k`, `window_residual` (`T-24`) drives the **masked** velocity $\tilde{\mathbf{u}} = \ell(\mathbf{x})\,\hat{\mathbf{u}}_{\text{raw}}$ to match the **target**:
     $$\tilde{\mathbf{u}}_{\text{target},k} = \frac{U_{\max}}{U_{\text{ref}}} \tilde{\mu}_k \, w_{\text{frame}}(\mathbf{x}) \, \hat{\mathbf{n}}_{\text{in},k}, \quad w_{\text{frame}}(\mathbf{x}) = \tanh\!\left(\frac{d_{\text{edge}}(\mathbf{x})}{0.05\text{ m}}\right)$$
   * If `window_residual` converges to zero, then $\tilde{\mathbf{u}}$ on the window equals $\tilde{\mathbf{u}}_{\text{target},k}$, whose mean profile factor is $\overline{w}_{\text{frame}}$ (with $\delta_{\text{frame}} = 0.05\text{ m}$, mean $\approx \mathbf{0.84}$ on a $0.572 \times 3.076\text{ m}$ aperture), **not** $\overline{\ell} \approx 0.70$!
   * Even more importantly: near the window edge ($d_{\text{edge}} \to 0$), $\ell(\mathbf{x}) \sim d / 0.12$ while $w_{\text{frame}}(\mathbf{x}) \sim d / 0.05$. For $\ell(\mathbf{x})\,\hat{\mathbf{u}}_{\text{raw}}$ to equal $w_{\text{frame}}(\mathbf{x})$, the raw neural network output $\hat{\mathbf{u}}_{\text{raw}}$ is forced to amplify by $0.12 / 0.05 = \mathbf{2.4\times}$ right along the sharp window frame perimeter (and even higher if `d_wall` on the smoothed voxel grid is slightly smaller than exact `d_edge` at the corner)!
   * **Cleanest Fix:** Either set `delta_frame: float = 0.12` (matching `delta_wall = 0.12` so $\hat{\mathbf{u}}_{\text{raw}}$ stays $\mathcal{O}(1)$ everywhere up to the frame), **or** use `ell(x)` itself as the window profile weight (`w_frame = field.mask.detach()`) so the target profile and hard mask share the exact same $0.70$ mean and zero-set! Whichever you choose, compute `c_k = mean(profile_weight_on_patch_k)` from the **actual target weight** used in `window_residual`, not from `ell` if `window_residual` uses `frame_weight(0.05)`.

2. **Dimensional vs. Dimensionless Areas in `flux_residual` (`T-24`):**
   * Look at `flux_residual` in `T-24`: `areas: torch.Tensor` comes from `patch.area` in $\text{m}^2$ ($\sum A_{\text{win}} = 10.55\text{ m}^2$).
   * In `spec §4.2 (6)`, areas in $R_{\text{flux}}$ are **dimensionless** $\tilde{A}_k = A_k / L_{\text{ref}}^2$ ($\sum \tilde{A}_{\text{win}} = 10.55 / 7.7355^2 = \mathbf{0.176}$).
   * If the coder passes `patch.area` in $\text{m}^2$ instead of `patch.area / scales.l_ref**2`, `R_flux` is multiplied by $L_{\text{ref}}^2 = 59.84$ and `L_flux = mean(R_flux**2)` is inflated by $L_{\text{ref}}^4 = \mathbf{3,580\times}$! (While ReLoBraLo is scale-invariant once running, `--static-weights` and raw `total` loss logging will be completely dominated by `3580 * L_flux`).
   * **Fix:** Explicitly specify `tilde_areas = areas_m2 / (scales.l_ref ** 2)` in `flux_residual`'s docstring in `T-24`.

---

## 2. Five Implementation Polish Items (Catch Before Writing Code)

### P3-01: Window-to-Window Initial Condition (`previous`) Freezing & Storage (`T-24`, `T-27`, `T-36`)
In `T-36`, Window 2 (`[15, 75] s`) takes its IC from Window 1 at $t = 15\text{ s}$ ($\tau = 1$), and Window 3 (`[75, 300] s`) takes its IC from Window 2 at $t = 75\text{ s}$ ($\tau = 1$).
* **Trap:** As soon as Window 2 starts updating `model` weights in place, `model(x, tau=1)` changes! If the coder evaluates the *current* `model` at `tau=1` to get `previous`, Window 2's IC moves every step and collapses to zero!
* **Fix:** State explicitly in `T-27` / `T-40` that at the end of Window $m \in \{1, 2\}$, the trainer deep-copies and freezes `prev_model = copy.deepcopy(model).eval().requires_grad_(False)` so for any freshly sampled IC point batch `x_ic` during Window $m+1$, `previous = evaluate_uvw_only(prev_model, mask, x_ic, tau=1.0)` is exact, mesh-free, and immutable.

### P3-02: RAR (`T-20`) Needs `(x_tilde, mu)` Pairs in Stage 3, Not Spatial Points Alone
Look at `refine_by_residual(model, mask, batch_pool: torch.Tensor, keep: torch.Tensor, fraction: float)` in `T-20`.
* In Stage 3 (where RAR runs every `20,000` steps), residuals depend on **both** spatial coordinates $\tilde{\mathbf{x}} \in \Omega$ and the 6D inlet vector $\tilde{\boldsymbol{\mu}} \in [0, 1]^6$. For example, if $\tilde{\boldsymbol{\mu}} = [1, 0, 0, 0, 0, 0]$, peak residuals sit in front of `window_1`; if $\tilde{\boldsymbol{\mu}} = [0, 0, 0, 0, 0, 1]$, they sit in front of `window_6`.
* Make sure `T-20` specifies whether `keep` is the spatial interior pool `(N_pool, 3)` scored by averaging residuals over `B_mu` random $\tilde{\boldsymbol{\mu}}$ vectors (recommended, since `sample_interior` draws spatial points and pairs them with fresh `sample_parameters` every step), so `keep` stays `(N, 3)` metres rather than locking stale `mu` rows into the spatial pool.

### P3-03: Audit `A5` ("Wall Asymptotics") Log-Slope Singularity Near `d_wall = 0` (`T-42`)
In `T-42`, `A5` proposes:
> `A5 wall asymptotics: u ~ d in the first delta_wall: slope of log|u| vs log d near each patch edge`
* **Trap:** Because `u = tanh(d_wall / delta_wall) * raw_u`, for $0 < d_{\text{wall}} \ll \delta_{\text{wall}}$, $\tanh(d/\delta) = d/\delta - \frac{1}{3}(d/\delta)^3 + \dots$ is linear **only if** `raw_u` is non-zero and constant along the normal ray, *and* `d_wall` is strictly positive. On a trilinear voxel grid (`spacing ≈ 0.08 m` at `192×128×64`), points within `0.04 m` of a wall sit inside the first clamped zero-voxel cell (`on_surface = raw < 0.5 * min(spacing)` in `T-14` clamps `smoothed[on_surface] = 0.0`!). Thus `d_wall` interpolates linearly from `0` at the clamped node, and any point hitting a clamped face gives `log(0) = -inf`!
* **Fix:** Evaluate `A5` strictly over the band `d_wall ∈ [0.05 m, 0.12 m]` (above the `0.5 * min_spacing ≈ 0.026 m` clamp zone and inside `delta_wall = 0.12 m`) with `eps = 1e-8` inside `log(|u| + eps)`, and exclude points where `|raw_u|` happens to cross zero (e.g., stagnation zones).

### P3-04: Leftover Stale Text in `§3.1` Table & `§15` Risk Table
Two minor 1-line text stragglers remain from Revision 2:
* **`§3.1` Contract Table (`Losses` row, line 153):** Still says `(+ IC in windows 1–2) = 8 or 7` $\rightarrow$ change to `(+ IC in windows 1–3) = 8 or 7` (matching `T-24`, `T-25`, and `T-36`).
* **`§2.2` Environment Table (`scipy` row, line 47) & `§2.3` Trap 2 (line 86):** Say `see T-19` and `(T-20)` $\rightarrow$ `scipy` is added in `T-08` and flood fill is `T-15`.

### P3-05: `LossBalancer` State Across the 4 Stages (`T-26` / `T-40`)
`T-40` rightly specifies building a **fresh Adam optimizer and scheduler** at the start of each of the 4 stages, and dropping `ic` when entering Stage 4 (`steady`, 7 losses instead of 8).
* **Clarification to add in `T-40`:** Explicitly state that a **fresh `LossBalancer(keys=stage_keys)`** is also instantiated at the start of each stage! Not only does Stage 4 change `K` from `8` (`with ic`) to `7` (`without ic`), but resetting `L_init` at each stage boundary ensures ReLoBraLo measures relative progress *within that stage* rather than comparing Stage 3's 6D parametric residuals against Window 1's quiescent-startup `L_init`.

---

## 3. Final Verdict

With **C3-01** (skipping second-order autograd on boundary/IC/flux points), **C3-02** (aligning `w_frame` vs. `ell` for `c_k` and dividing `areas` by `L_ref**2` in `flux_residual`), and **P3-01..P3-05** noted, **this plan is ready to execute**. You do not need another architectural revision cycle — proceed directly to Phase 0 and start turning the `pytest` gates green.