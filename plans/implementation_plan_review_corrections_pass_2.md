# Second-Pass Technical Review: `2026-12-11_113318-rans-ns-pinn_2.md`

## Executive Summary

Revision 2 is a massive leap forward. Catching VTK's Fortran-order flat point array (`reshape((nz, ny, nx)).transpose(2, 1, 0)` in `T-14`), splitting `Grids.domain` (intact envelope) from `Grids.mask` (`clip_box` excised openings), verifying MPS `grid_sample` double-backward accuracy (`1.2e-7`), switching to `[0, 15, 75, 300] s` geometric windows, and adopting progress-ratio ReLoBraLo resolve every structural risk from Pass 1.

A surgical pass over the new code in Revision 2 caught **3 remaining critical bugs** (one makes $\partial \tilde{\mathbf{u}} / \partial \tau$ raise a runtime autograd error across Stages 1–2; one places the door outlets outside the room envelope; and one causes the `0.02 m` `clip_box` inset to choke the outer perimeter of the window inlets) plus **5 minor leftover inconsistencies** from Pass 1 edits.

---

## 1. Critical Bugs in Revision 2 (Must-Fix Before Coding)

### C2-01: `tau` Has No Autograd Leaf in `evaluate`, and `momentum_residual` Has No `tau` Tensor (`T-22` / `T-24`) — *Runtime Crash in Transient Windows 1–3*

Look closely at `evaluate()` in `T-22` and `momentum_residual()` in `T-24`:

```python
# T-22 as currently written:
coords = features[:, :3].detach().clone().requires_grad_(True)   # ONLY x, y, z require grad!
linked = torch.cat([coords, features[:, 3:]], dim=-1)            # features[:, 3] (tau) has requires_grad=False!
```
And in `T-24`:
```python
def momentum_residual(uvw: torch.Tensor, p: torch.Tensor, coords: torch.Tensor,
                      nu_eff: torch.Tensor, dt_tau: float | None = None, ...)
```
* **What breaks:**
  1. Because `features[:, 3:4]` (`tau`) is not detached-and-grad-enabled as a leaf tensor, `torch.autograd.grad(uvw[:, i].sum(), tau, create_graph=True)` will immediately crash with `RuntimeError: One of the differentiated Tensors does not require grad`!
  2. `momentum_residual` doesn't accept `tau: torch.Tensor | None` (or precomputed `du_dtau: torch.Tensor | None`), so it has no tensor to differentiate `uvw` against when `dt_tau is not None`!
  3. Notice also in `evaluate()`: `torch.as_tensor(scales.centre, dtype=coords.dtype)` defaults to `device="cpu"`, which will raise a `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, mps:0 and cpu!` on MPS.
* **Correction:**
  1. Enable gradients on `tau` (column `3`) whenever `transient=True` (or always on `features[:, :4]`):
     ```python
     x_tilde = features[:, :3].detach().clone().requires_grad_(True)
     tau = features[:, 3:4].detach().clone().requires_grad_(True)
     linked = torch.cat([x_tilde, tau, features[:, 4:].detach()], dim=-1)
     centre = torch.as_tensor(scales.centre, dtype=x_tilde.dtype, device=x_tilde.device)
     coords_m = x_tilde * scales.l_ref + centre
     ```
  2. Store `tau: torch.Tensor` and `du_dtau: torch.Tensor | None` (`3` first-order `autograd.grad` calls when `transient=True`, `None` in Stage 3 steady) on `Field`, and add `tau: torch.Tensor | None = None` + `du_dtau: torch.Tensor | None = None` to `momentum_residual(...)`.
  3. Add a transient sub-assertion to `T-31` (`test_mms_matches_symbolic_source`): pass `tau.requires_grad_(True)` and `dt_tau=24.84` into `momentum_residual` (the MMS field already has `exp(-0.2 * tau)`!) so the transient term $\frac{1}{\Delta\tau}\frac{\partial \tilde{u}_i}{\partial \tau}$ is verified alongside spatial terms.

---

### C2-02: Door `Patch.plane = low[axis]` Sits Outside/On the Outer Skin Instead of the Inner Fluid Face (`T-11`)

In `T-11`, `patch_from_body` sets `plane = float(low[axis])` unconditionally for **both** `+y` windows and `-y` doors, justifying it with:
> *"and the doors are flush with their low face at y = -0.003, which is the envelope plane."*

Check your measured geometry table in `§2.3`:
* Room `y` bounds: **`[-0.013, 9.155]`**
* Windows (`side = +1`, `+y` wall): `y ∈ [8.836, 9.007]` $\rightarrow$ inner room-facing face is **`low[1] = 8.836`**.
* Doors (`side = -1`, `-y` wall): `y ∈ [-0.003, +0.095]` $\rightarrow$ `low[1] = -0.003` is the **outer** face of the 9.8 cm door prism (within 1 cm of `y_min = -0.013`), whereas **`high[1] = +0.095`** is the inner room-facing face!
* **Why `low[1] = -0.003` is dangerous on `-y` doors:**
  1. Look at `Patch.box(margin=0.05, inset=0.02)` in `T-12`: it clips `y ∈ [low[1] - 0.05, high[1] + 0.05] = [-0.053, +0.145]`, while leaving the unclipped wall jambs/threshold (`inset = 0.02 m`) at `y ≈ -0.003` right around the perimeter!
  2. Even more importantly, in general geometry logic, the **fluid-facing plane** of a boundary prism is **always the inner face** (`low[axis]` when `side > 0`, and `high[axis]` when `side < 0`):
     ```python
     plane = float(low[axis]) if side > 0 else float(high[axis])
     ```
  At `y = +0.095 m` (`high[1]` for `side = -1`), the door patch sits cleanly at the inner threshold where room air enters the doorway frame, safely away from the outer boundary of `DistanceGrid`, and `T-28` (`assert_patch_is_open` on **both** `geo.inlets` AND `geo.doors`) will verify `mask > 0.85` on both! *(Make sure `T-28` calls `assert_patch_is_open` on `geo.doors` too, not just `geo.inlets`.)*

---

### C2-03: `clip_box(..., inset=0.02)` Leaves a `2 cm` Wall Lip Inside the Patch Rectangle That Conflicts with `frame_weight` (`T-12` / `T-18` / `T-28`)

Trace what happens near the edges of an active window (`width = 0.612 m`, `height = 3.117 m`):
1. `Patch` defines the inlet rectangle over `[low, high]` (`0.612 m × 3.117 m`).
2. In `T-12`, `Patch.box(margin=0.05, inset=0.02)` **shrinks** the cut box in-plane by `2 cm` on all four sides (`[low + 0.02, high - 0.02]`) so it doesn't clip the floor/ceiling slab.
3. Consequently, in `geo.mask_surface`, **solid wall triangles remain inside the outer `2 cm` border of the window rectangle `[low, low + 0.02]` and `[high - 0.02, high]`!**
4. Now look at `sample_patch` and `frame_weight` in `T-18`:
   * `sample_patch` samples uniformly over the **full un-inset** `[low, high]` rectangle! Any point landing in that outer `2 cm` rim has `d_wall = 0` $\implies$ `ell(x) = 0` $\implies$ `u_model ≡ 0`, while `frame_weight` (`d_edge` measured from `low`/`high`) demands `u_target = U_in * tanh(0.02 / 0.05) = 0.38 * U_in > 0`! That creates an impossible `0.38 * U_in` $L_1$ error wall around every window that can never reach zero.
   * Worse, in `T-28`, `assert_patch_is_open(patch, points, mask, floor=0.85)`: if `assert_patch_is_open` checks `mask.min() > 0.85` (or even `mean()` near the edges where `delta_wall = 0.12 m` ramps over `12 cm` from the `2 cm`-inset cut edge), points within `16 cm` of `[low, high]` have `d_wall < 0.14 m` $\implies$ `tanh(d_wall / 0.12) < 0.82 < 0.85`!
* **Correction (Clean & Exact):**
  1. Shrink the **sampling and `frame_weight` aperture** of `Patch` by the exact same `inset = 0.02 m` used by `clip_box` (so the opening's active fluid aperture *is* `[low + inset, high - inset]`, where the wall was actually cut!).
  2. Even better: on the window/door aperture `[low_cut, high_cut]`, notice that `ell(x) = tanh(d_wall / 0.12)` is *already* `0` on the cut perimeter and `~0.972` at the window center (`0.286 m` half-width $\implies \tanh(0.286 / 0.12) = 0.983$). If you set `delta_frame = delta_wall = 0.12` (or define the target inlet profile using `ell(x)` itself normalized by patch mean so $\int \tilde{\mathbf{u}}_{\text{target}}\cdot\hat{\mathbf{n}}\,dA = \tilde{U}_{\text{in}} \tilde{A}_k$), then `u_target` and `ell * raw_u` share the **exact same boundary envelope** — zero conflict at the window frame, and raw network output `raw_u` doesn't have to blow up to $\tanh(d/0.05)/\tanh(d/0.12) \approx 2.4\times$ at every window edge!
  3. Clarify `assert_patch_is_open` (`T-18` / `T-28`): assert **`mask(centre) > 0.95`** at each active patch center and **`mask(interior_core) > 0.85`** on points at least `delta_wall` (`0.12 m`) inside the cut perimeter (since `tanh(1.0) = 0.7616`, any point closer than `1.25 * delta_wall = 0.15 m` to a solid wall *must* mathematically have `mask < 0.85`!).

---

## 2. Leftover Pass-1 Inconsistencies to Clean Up

These are small copy-paste remnants where one section was updated in Revision 2 while an adjacent line still holds the Revision 1 text:

1. **Leftover `ic` Exclusion Bug in Window 3 (`T-25` & `T-24` Note 3):**
   * In `T-25` (line 804) and `T-24` bullet 3 (line 788), the text still says: *"and, in windows 1–2 only, `ic`"* and *"α = 1 in windows 1–2 and α = 0 with τ ≡ 1 in stage 3."*
   * **Fix:** Window 3 (`[75, 300] s`, Stage 2 in `T-36`) is **also a transient window** (`transient=True`, `IC from window 2`, `α = 1`, `Δτ = 372.65`)! Both `α = 1` and the `ic` loss term must be active in **Windows 1, 2, AND 3** (i.e. whenever `stage.transient is True`), and dropped only in the 4th stage (`steady`, `window = 0`). Also delete the stale `Δτ = 165.71` number in `T-24` bullet 3.

2. **`RunConfig` Signature Drift vs. `reference_scales` (`T-09` / `T-10` / `T-13`):**
   * `T-13` updated `reference_scales(geometry, u_max, nu, window_edges=(0.0, 15.0, 75.0, 300.0))` to take `window_edges`, whereas `RunConfig` (`T-09`) and `test_defaults_are_the_planned_run` (`T-10`) still have `t_end: float = 300.0` and `windows: int = 3` with no `window_edges: Tuple[float, ...] = (0.0, 15.0, 75.0, 300.0)` field.
   * **Fix:** Replace `t_end` / `windows` (or add `window_edges: Tuple[float, ...] = (0.0, 15.0, 75.0, 300.0)`) on `RunConfig` so `--smoke` and `reference_scales` read `cfg.window_edges` from one place.

3. **`COARSE` / `FINE` Hardcoded Constants vs. `--smoke` (`T-36` vs. `T-10`):**
   * In `T-36`, `COARSE` and `FINE` are module-level constants (`4,400` and `19,200` interior points). If `plan_stages(cfg)` uses those module-level constants directly instead of scaling from `cfg.points_interior`, then running `--smoke` (`cfg.points_interior = 600`) will accidentally run `19,200` points per step!
   * **Fix:** Derive `FINE` from `cfg.points_*` and `COARSE` by scaling `cfg.points_*` by `cfg.coarse_factor = 0.25` (clamped to `>= 4`) inside `plan_stages(cfg)`.

4. **Snapshot Point-Array Count Mismatch in Tests (`T-38` & `Phase 9`):**
   * `T-38` upgraded `export_snapshot` from 5 arrays to **7 point arrays** (`velocity_u`, `velocity_v`, `velocity_w`, `velocity_magnitude`, `pressure`, `pressure_pa`, `eddy_viscosity`), which is great — update line 1044 (`test_snapshot_is_readable_and_masked`) and line 1166 (`test_inference_writes_a_vtu_paraview_can_read`) from *"assert the five point arrays exist"* to *"assert the seven point arrays exist"*, and update `predict()` docstring in `Phase 9` to return all 7 arrays too.

5. **Batch Grouping Shape for `flux_residual` (`T-19` & `T-24`):**
   * In `T-19`, `structured_batch(mu)` has docstring `(B, 6) -> (B*6, 6): each parameter vector repeated once per inlet`. Actually, each of the `B` parameter vectors (`batch_mu = 8`) needs to be evaluated across `n_pts_per_mu` spatial points on **every** inlet (`6` inlets $\times$ `n_per_window // B` points) and **every** door (`2` doors $\times$ `n_per_door // B` points).
   * **Fix:** Make the tensor shape explicit in `T-19` & `T-24`: for boundary flux/BC evaluation, shape inputs as `(B, n_patches, n_pts_per_patch_per_mu, ...)` flattened to `(B * n_patches * M, 10)`. That way `flux_residual` is a 3-line `reshape(B, n_patches, M)` mean over `M`, weighted by `patch.area / L_ref**2`, with zero scatter/index-matching bugs!

---

## 3. Readiness Assessment

Once **C2-01** (`tau` autograd leaf + `device` on `scales.centre`), **C2-02** (`plane` on `-y` doors), **C2-03** (`inset` alignment between `clip_box`, `Patch` sampling rectangle, and `assert_patch_is_open`), and the **5 minor text/config syncs** are applied, this plan is **100% implementation-ready**. The TDD gate progression (`Phase 0` $\rightarrow$ `T-35` + `T-31b` PhysicsNeMo oracle $\rightarrow$ `T-41` throughput probe $\rightarrow$ `T-42` data-free audit) is rock solid.