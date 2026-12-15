# Execution & Math Review Findings for `2026-12-14_094500-rans-pinn-refactor_2.md`

Reviewed against `training/rans_train.py` (commit `222628a`). All core physics and mathematical changes (`T2.1`–`T2.8` and `T3.5`) are now exact. However, a strict line-by-line execution check surfaced **five code-level runtime errors / memory traps** and **three minor consistency cleanups** that should be patched into the plan before handing it to an agent.

---

## 1. Execution-Blocking Bugs & Memory Leaks

### Finding 1 — T2.9: `RuntimeError` & VRAM Graph Leak in `score_points()`
In T2.9, `score_points` converts tensors returned by `interior_residuals(...)` directly to NumPy inside a 20-chunk loop:
```python
residuals = interior_residuals(model, mask_module, block, scales, stage)
scores[start : start + len(sub)] += 0.5 * (
    residuals["continuity"].abs().reshape(-1).cpu().numpy()
    + residuals["momentum"].abs().sum(dim=1).cpu().numpy()
)
```
* **Failure 1 (Immediate Crash):** `residuals["continuity"]` and `residuals["momentum"]` have `requires_grad=True` (built with `create_graph=True` inside `evaluate()`). Calling `.cpu().numpy()` without `.detach()` raises:
  `RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.`
* **Failure 2 (Graph Retention Across Chunks):** Explicitly `.detach()` both tensors before `.cpu().numpy()` and `del residuals, block` at the end of each inner loop iteration so MPS frees the 15-pass higher-order computational graph before allocating the next 1,600-point chunk.
* **Test Suite Check:** Verify whether `tests/test_rans_model.py::test_defaults_are_the_planned_run` asserts the old `rar_every == 20_000` or `rar_pool == 100_000` defaults when updating `RunConfig` to `1_000` and `16_000`.

### Finding 2 — T2.9: `step > 0` Prevents RAR From Ever Firing in `--smoke`
T2.9 triggers RAR with:
```python
if index >= 2 and cfg.rar_every > 0 and step > 0 and step % cfg.rar_every == 0:
```
and its verification step expects `--smoke --tag smoke_rar` to print an `RAR refresh` line (`rar_every = 10` in smoke).
* **Why it silently fails:** In `--smoke`, `max_iters = 10` overrides every stage's length in `plan_stages()`, so `for step in range(0, 10):` runs `step = 0, 1, ..., 9`. Because `step` stops at `9` and `step == 0` is excluded by `step > 0`, `step % 10 == 0` is **never true** during `--smoke` (0 refreshes instead of 2). In the 32,000-step run, it also delays seeding any anchors until step 1,000 of Stage 3 (12 refreshes instead of 14).
* **Fix:** Drop `step > 0` (use `if index >= 2 and cfg.rar_every > 0 and step % cfg.rar_every == 0:`), which seeds RAR anchors at `step = 0` of Stage 3 and fires twice in `--smoke` (`iter 20` and `iter 30`).

### Finding 3 — T3.6: `torch.inference_mode()` Crashes `evaluate()`
T3.6 replaces four `torch.no_grad()` blocks (`export_snapshot`, `make_batch` IC target, `main` progress plot, and `audit_field` non-Jacobian path) with `torch.inference_mode()`.
* **Why it crashes:** Inside `evaluate()` (`rans_train.py`, line 1295), the first line executes:
  ```python
  x_tilde = features[:, :3].detach().clone().requires_grad_(True)
  ```
  Inside `with torch.inference_mode():`, `.clone()` produces an **Inference Tensor**, and calling `.requires_grad_(True)` on an inference tensor raises:
  `RuntimeError: Setting requires_grad=True on inference tensor is not allowed.`
  Furthermore, `batch.previous` (computed in `make_batch`'s IC block) is later subtracted from `ic_field.uvw` inside `initial_condition()` during the training backward pass; saving or differentiating against an inference tensor in autograd also raises a `RuntimeError`.
* **Fix:** Keep `torch.no_grad()` on all four `evaluate()` call sites (zero risk, `< 0.2%` speed difference on a 6-layer MLP). If `inference_mode()` is ever desired, `evaluate()` must first guard `if need_jacobian: x_tilde.requires_grad_(True)` and `batch.previous` must be `.clone()`d outside `inference_mode()`.

### Finding 4 — T3.3: `InteriorPool` Constructor Mismatch & Undefined `openings`
Two bugs appear in T3.3's test and snippet:
1. **Test Constructor Crash:** The test calls `pool = InteriorPool(grids, fluid, geometry)`, passing 3 arguments to `@dataclass(frozen=True) class InteriorPool`, whose generated `__init__` expects 9 array/float fields (`centres, spacing, jet_reach, open_centres, ...`), raising `TypeError: InteriorPool.__init__() missing 6 required positional arguments`. The test must call the builder function `pool = interior_pool(grids.mask, fluid, geometry)` instead.
2. **Undefined Variable in `edges()`:** Line 1 of the vectorised `edges(count)` snippet writes `which = rng.integers(0, len(openings), size=count)`, where `openings` is undefined. Replace `len(openings)` with `len(pool.open_centres)`.

### Finding 5 — T3.4: Optional `None` Tensors in `boundary_residuals` Fused Pass
T3.4 wires `evaluate_uvw_fused` into `boundary_residuals` for the four zero-derivative groups (`windows`, `slabs`, `closed`, `initial`).
* **Why it crashes if hardcoded as a 4-element list:** In `Batch`, `slabs`, `closed`, and `initial` are all `torch.Tensor | None`. Specifically:
  * `batch.initial` is `None` in Stage 4 (`transient=False`).
  * `batch.slabs` is `None` whenever `SampleConfig.n_per_slab == 0` (such as T2.4's unit test `SampleConfig(8, 8, 6, 0)`).
  * `batch.closed` can be `None` in synthetic unit-test `Batch` fixtures.
* **Fix:** Assemble the input list dynamically from non-`None` tensors only:
  ```python
  groups: Dict[str, torch.Tensor] = {"windows": batch.windows.reshape(-1, 10)}
  if batch.slabs is not None and batch.slab_areas is not None:
      groups["slabs"] = batch.slabs.reshape(-1, 10)
  if batch.closed is not None and len(batch.closed) > 0:
      groups["closed"] = batch.closed
  if stage.transient and batch.initial is not None and batch.previous is not None:
      groups["ic"] = batch.initial
  evaluated = dict(zip(groups.keys(), evaluate_uvw_fused(model, mask_module, scales, list(groups.values()))))
  ```

---

## 2. Completeness & Consistency Cleanups

### Cleanup 6 — T3.5: Inline `_forward_primitives` & Guard Door Coordinate Slice
* T3.5 calls `_forward_primitives(model, mask_module, stencils.reshape(-1, 10), scales, nu_floor)` by reference to the companion file; inline its 12-line definition directly in the plan so the plan is self-contained:
  ```python
  def _forward_primitives(
      model: nn.Module,
      mask_module: FluidMask,
      features: torch.Tensor,
      scales: Scales,
      nu_floor: float = 0.0,
  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
      raw = model(features)
      centre = torch.as_tensor(scales.centre, dtype=features.dtype, device=features.device)
      coords_m = features[:, :3] * scales.l_ref + centre
      distance = mask_module.wall_distance(coords_m)
      ell = torch.tanh(distance / mask_module.delta_wall)
      uvw = quiescent_gate(features[:, 4:10]) * ell * raw[:, 0:3]
      p = raw[:, 3:4]
      turbulence = eddy_viscosity(uvw, distance, scales.h_room, scales.l_ref)
      laminar = max(1.0 / scales.re_0, float(nu_floor))
      return uvw, p, turbulence + laminar
  ```
* In T3.5 Wiring item 3 (the 2-point inward door stencil), note explicitly that `- h * outward` shifts **only** the spatial slice `shifted[:, :3] = door_features[:, :3] - h * outward` (the one-sided normal derivative `(uvw_door - uvw_inside) / h` is mathematically exact for $\nabla_{\tilde{\mathbf{x}}}\tilde{\mathbf{u}}\cdot\mathbf{n}_{\text{out}}$).

### Cleanup 7 — Stale `rar_every = 20_000` in Section 7, Risk #7
* Risk #7 still reads: *"`rar_every = 20_000` means a 32 000-step run refreshes twice."* Update this to match T2.9's corrected `rar_every = 1_000` (14 refreshes across Stages 3 and 4: 6 in Stage 3 + 8 in Stage 4).

### Cleanup 8 — T2.1 Commit Message Wording
* T2.1's commit line still reads `Commit: feat(rans): conservative advection, and the oracle that states it`. Change `conservative` to `skew-symmetric` so the git history matches the updated docstring and test name (`+0.5 * u * div u` is skew-symmetric; `+1.0 * u * div u` is conservative).

---

## 3. Quick Patch Checklist

| Task | Issue | One-Line Fix |
| :--- | :--- | :--- |
| **T2.1** | Commit message says "conservative" | Rename to `feat(rans): skew-symmetric advection, and the oracle that states it`. |
| **T2.9** | `.cpu().numpy()` on live grad tensor | Add `.detach()` to `residuals["continuity"]` and `residuals["momentum"]` + `del residuals, block`. |
| **T2.9** | `step > 0` skips `--smoke` (`0..9`) | Remove `step > 0`; trigger on `index >= 2 and cfg.rar_every > 0 and step % cfg.rar_every == 0`. |
| **T3.3** | `InteriorPool(grids, ...)` & `openings` | Call `interior_pool(grids.mask, fluid, geometry)` in test; use `len(pool.open_centres)` in `edges()`. |
| **T3.4** | `None` optional batches in `Batch` | Filter non-`None` tensors via a `groups` dict before calling `evaluate_uvw_fused`. |
| **T3.5** | `_forward_primitives` external ref | Inline `_forward_primitives` and slice `door_features[:, :3]` for `- h * outward`. |
| **T3.6** | `inference_mode()` crashes `evaluate()` | Keep `torch.no_grad()` on `evaluate()` call sites; keep `foreach=True` on Adam & `clip_grad_norm_`. |
| **Risk #7** | Quotes old `rar_every = 20_000` | Update prose to `rar_every = 1_000` (14 refreshes across Stages 3 and 4). |