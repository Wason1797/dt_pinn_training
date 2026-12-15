# Implementation plan (Corrected & Simplified): the `i25996` loss/regime/performance refactor of `training/rans_train.py`

Revised 2026-12-14. Every path below is relative to
`/Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training`.
This plan incorporates all seven mathematical, unit, and runtime fixes identified in review, plus
two model simplifications:

1. **No backflow nonlinear penalty on the doors:** `door_residual` becomes a pure linear Dirichlet
   pressure gauge + homogeneous Neumann outflow (`[p~, 0.05 * du~/dn~]`), removing `theta0` from
   the door residual. Global mass balance (`flux`, `door_flux`) and the throat slab (`y = 0.2446 m`)
   already prevent net inflow through the doors.

2. **No redundant `"sealed"` loss term once analytically masked (optional/automatic):** With T2.6
   forcing `ell(x) == 0` on `window_0` and `window_7` by exact point-to-rectangle distance (with a
   `NaN`-safe zero gradient), velocity on the closed panes is `0.0` by construction. We keep the
   `"sealed"` key in `LOSS_KEYS` only if existing schema tests pin the CSV header, or zero-cost skip
   its evaluation when `batch.closed is None`.

## 1. Summary of Math & Runtime Corrections Applied to the Previous Draft

| Task | Bug in Previous Draft | Correction in This Plan | 
| ----- | ----- | ----- | 
| **T1.2** | `balancer_weights` saved in checkpoint, never restored on `--resume`. | Restore `balancer.weights` and `weights` in `main` when `cfg.resume and index == stage_index`. | 
| **T2.1** | Called $+0.5\,\mathbf{u}(\nabla\cdot\mathbf{u})$ "conservative" instead of "skew-symmetric". | Terminology fixed to **skew-symmetric** (energy-conserving: $\int \mathbf{u}\cdot\mathcal{C}_{\text{skew}}(\mathbf{u})\,dV = \text{boundary flux}$ even when $\nabla\cdot\mathbf{u} \neq 0$). Math (`0.75 * x**3`) confirmed exact. | 
| **T2.3** | \`p + 0.5*Theta0* | u | 
| **T2.6** | `(coords - clamped).norm()` produces `0/0 = NaN` in backward pass on the pane (`d == 0`). | Safe norm `torch.where(sq > 0.0, sq.clamp_min(1e-24).sqrt(), torch.zeros_like(sq))` gives exact `0.0` forward and finite `0.0` gradient on the pane. | 
| **T2.8** | `A10_Qwin` forgot `* scales.u_ref` (off by $12.51\times$, $\text{m}^2$ instead of $\text{m}^3/\text{s}$); falsely assumed `summarise_audit` loops over keys. | Multiply `q_win[level]` by `scales.u_ref` so `A10_Qwin_mu*` is in true $\text{m}^3/\text{s}$, and explicitly add the 4 `A10_*` keys to `summarise_audit`. | 
| **T2.9** | `rar_every=20_000` + `not transient` literally **never fired** in 32,000 steps; `100,000` unchunked points OOMs (\~430 GB); dead `evaluate()` call; undefined `extra`. | Set `rar_every=1_000, rar_pool=16_000`; fire in Stages 3 & 4 (`index >= 2 and step % cfg.rar_every == 0`); chunk `score_points` in slices of `1_600`; remove dead `evaluate()`; define `extra`. | 
| **T3.5** | Passing detached FD arrays into `momentum_residual` crashes `autograd.grad(p, coords)` and `autograd.grad(nu_eff, coords)`. | Compute $\nabla \tilde{p}$ and $\nabla \nu_{\text{eff}}$ directly from the **same 7-point stencil** via pure tensor algebra (`interior_residuals_fd`), using **zero** `autograd.grad` calls; test away from voxel kinks ($d_{\text{wall}} > 0.20\text{ m}$) on an asymmetric field. | 

## 2. Phases and Tasks

Order is unchanged: Phase 1 is bookkeeping with zero physics change, Phase 2 fixes the physics and simplifies the doors, Phase 3 measures and accelerates. Run `ruff check --select E4,E7,E9,F`, `ruff format --check`, and `pytest -q` on touched files after each commit.

### Phase 0 — Baseline (no commit)

```
cd /Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training
.venv/bin/python -m pytest -q
uv run ruff check training/rans_train.py scripts/eval_field_sweep.py --select E4,E7,E9,F
uv run ruff format --check training/rans_train.py scripts/eval_field_sweep.py

```

Expected: `167 passed`, `All checks passed!`, `2 files already formatted`.

### Phase 1 — Bookkeeping with Zero Physics Change

#### T1.1 Refuse a checkpoint written by another architecture

Add `MODEL_ARCH = "fourier_all_v1"` above `ModifiedFourierNet`, save `"model_arch": MODEL_ARCH` in `save_checkpoint`, and check it at the top of `load_checkpoint`:

```
    saved_arch = str(payload.get("model_arch", "fourier_all_v1"))
    if saved_arch != MODEL_ARCH:
        raise ValueError(
            f"{path} was written by model architecture {saved_arch!r}; this trainer builds "
            f"{MODEL_ARCH!r}. Start a new run with a new --tag."
        )

```

Test in `tests/test_rans_artefacts.py`: `test_a_checkpoint_naming_another_architecture_is_refused_by_name`.
Commit: `feat(checkpoint): refuse a state dict from another architecture by name`

#### T1.2 One Adam for the run, saved AND restored with balancer weights

1. Add `optimiser: torch.optim.Optimizer | None = None` and `balancer_weights: Mapping[LossKey, float] | None = None` to `save_checkpoint` and `finish_stage`, saving `"optimiser"` and `"balancer_weights"` in the payload.

2. Instantiate `optimiser = torch.optim.Adam(model.parameters(), lr=first.lr, betas=(cfg.beta1, cfg.beta2))` **once** before the stage loop in `main`. On stage transitions, only update `group["lr"] = stage.lr` (and `group["initial_lr"] = stage.lr` before constructing `CosineAnnealingLR`).

3. **Correction — Restore both on `--resume`:**

   * Before the stage loop, capture `resumed_optimiser = payload.get("optimiser")` and `resumed_weights = payload.get("balancer_weights")` inside `if cfg.resume:`.

   * Load `optimiser.load_state_dict(resumed_optimiser)` once after creating `optimiser`.

   * Inside the stage loop, right after `weights = balancer.initial_weights()`, restore the saved balancer weights when resuming mid-stage:

```
        if cfg.resume and index == stage_index and isinstance(resumed_weights, dict):
            for key in keys:
                if key in resumed_weights:
                    val = max(float(resumed_weights[key]), float(floors.get(key, 0.0)))
                    balancer.weights[key] = val
            weights = balancer.initial_weights()
            log.info("restored balancer weights from %s", cfg.resume)

```

Test in `tests/test_rans_artefacts.py`: `test_a_checkpoint_carries_the_optimizer_and_the_balancer` (verify both `exp_avg` and `balancer_weights` round-trip).
Commit: `feat(training): one optimizer for the run, saved and restored with balancer weights`

#### T1.3 `--run-date`, inherited by a resume

Add `--run-date` to `parse_args` (leaving `cfg.run_date = args.run_date` unresolved in `parse_args`), add `resolve_run_date(given: str, saved: str = "") -> str`, and resolve it at the top of `main` by peeking `payload.get("config", {}).get("run_date", "")` when `cfg.resume` is set.

Test in `tests/test_rans_model.py`: `test_the_run_date_is_a_flag_and_a_resume_inherits_it`.
Commit: `feat(training): a --run-date flag, inherited by a resume`

#### T1.4 Stop `scripts/eval_field_sweep.py` leak check failing on `0/0 = NaN`

In `scripts/eval_field_sweep.py`, exclude the `all shut` (`Q_imp == 0`) row when computing `leaks`:

```
    if closing_rows:
        leaks = [row.leak_ratio for row in closing_rows if row.Q_imp > 0.2]
        checks.append(
            (
                "a shut window carries no flux (< 5 % of Q_imp)",
                bool(leaks) and all(math.isfinite(v) and v < 0.05 for v in leaks),
                "worst %.3f" % max(leaks) if leaks else "no row with an imposed inflow",
            )
        )

```

Commit: `fix(eval): the shut-window leak check no longer scores the all-shut row`

### Phase 2 — Physics Fixes & Door Simplification

#### T2.1 Energy-safe skew-symmetric advection

In `momentum_residual`, compute `divergence` once and use the skew-symmetric convective form:

$$
\mathcal{C}_{\text{skew}}(\tilde{\mathbf{u}}) = (\tilde{\mathbf{u}} \cdot \tilde{\nabla})\tilde{\mathbf{u}} + \frac{1}{2}\tilde{\mathbf{u}}(\tilde{\nabla} \cdot \tilde{\mathbf{u}})
$$


Why: Its volume kinetic-energy integral $\int_\Omega \tilde{\mathbf{u}} \cdot \mathcal{C}_{\text{skew}}(\tilde{\mathbf{u}})\,dV = \oint_{\partial\Omega} \frac{1}{2}\vert{}\tilde{\mathbf{u}}\vert{}^2 (\tilde{\mathbf{u}}\cdot\mathbf{n})\,dA$ produces **zero artificial interior energy** even while $\tilde{\nabla}\cdot\tilde{\mathbf{u}} \neq 0$ mid-training, whereas non-conservative $(\tilde{\mathbf{u}}\cdot\tilde{\nabla})\tilde{\mathbf{u}}$ injects $-\frac{1}{2}\vert{}\tilde{\mathbf{u}}\vert{}^2(\tilde{\nabla}\cdot\tilde{\mathbf{u}})$ wherever flow converges ($\tilde{\nabla}\cdot\tilde{\mathbf{u}} < 0$).

```
    divergence = jac.diagonal(dim1=1, dim2=2).sum(dim=1, keepdim=True)
    # Skew-symmetric advection: (u . grad)u + 0.5 * u * (div u). Identical to (u . grad)u when
    # div u == 0, and eliminates spurious interior kinetic-energy production when div u != 0.
    advection = (jac * uvw.unsqueeze(1)).sum(dim=-1) + 0.5 * uvw * divergence

```

Delete the duplicate `divergence = ...` line below it. Update `tests/test_rans_physics.py:97` (`0.75 * x[:, 0] ** 3`), `tests/test_rans_gates.py::_sympy_momentum` (`+ sp.Rational(1, 2) * u[i] * divergence`), and add `test_the_advection_is_skew_symmetric_when_the_field_is_not_divergence_free`.
Commit: `feat(rans): skew-symmetric advection, and the SymPy oracle that states it`

#### T2.2 Spatial-only Fourier lift; linear $(\tau, \mu_1 \dots \mu_6)$ injection

In `ModifiedFourierNet`, lift only `features[:, :3]` (`self.frequencies` shape `(3, n_f)`), concatenate `features[:, 3:]` raw onto `encoded` (`self.encoded_width = 2 * n_f + (in_features - 3)`), expose `encode(features)`, and bump `MODEL_ARCH = "split_fourier_v2"`.

Test in `tests/test_rans_network.py`: `test_the_parameter_columns_reach_the_network_unwrapped`.
Commit: `feat(rans): the Fourier lift applies to space only, parameters enter linearly`

#### T2.3 Simplified Door Outflow BC (No Backflow Term, Fixed $O(1)$ Gradient Scale)

**Simplification & Math Fix:**

1. Drop `theta0` and `delta_backflow` from `door_residual` completely (keep `delta_backflow` in `RunConfig` / `Scales` marked `# unused by linear door BC; kept for config compatibility` and keep `theta0` helper if any unit test imports it directly, or update Gate 7). Net outflow is already enforced by `flux`, `door_flux`, and the throat `slab_flux` plane at `y = 0.2446 m`.

2. Do **not** multiply `du_dn` by `2.0 * nu_eff`: near the doors $\nu_{\text{eff}} \approx 3 \times 10^{-4}$, so squaring `2 * nu_eff * du_dn` scales the gradient penalty by $4\nu_{\text{eff}}^2 \approx 3.6 \times 10^{-7}$, rendering it million-fold weaker than `p^2`! Instead, use a fixed dimensionless mixing-length scale `DOOR_GRAD_SCALE = 0.05` ($\sim 0.39\text{ m}$ physical relaxation length, matching the throat depth).

```
DOOR_GRAD_SCALE = 0.05  # dimensionless weight on du~/dn~ = 0 relative to p~ = 0 at the doors


def door_residual(
    field: Field,
    nu_eff: torch.Tensor,
    patch_index: torch.Tensor,
    outward: torch.Tensor,
    delta_backflow: float = 0.02,
) -> torch.Tensor:
    """``R_door`` (N, 4) = [p~, DOOR_GRAD_SCALE * (grad u~) . n_out].

    Simplified linear open-outflow condition:
      1. Dirichlet pressure gauge ``p~ = 0`` on the doors (row 0),
      2. Homogeneous Neumann zero-normal-gradient ``du~/dn_out = 0`` (rows 1..3).
    Separated into distinct columns so pressure can never cancel a velocity spike inside door_0,
    and scaled by a fixed O(10^-1) dimensionless length rather than ``nu_eff ~ 3e-4`` (which
    vanished to ~1e-7 under MSE). Backflow stabilization is omitted because ``flux``,
    ``door_flux`` and the throat ``slab_flux`` plane already enforce positive throughflow.
    """
    del nu_eff, patch_index, delta_backflow
    if field.jacobian is None:
        raise ValueError(
            "door_residual needs field.jacobian: call evaluate with need_jacobian=True"
        )
    normal = outward.reshape(-1, 3)
    du_dn = (field.jacobian * normal.unsqueeze(1)).sum(dim=-1)  # (N, 3)
    return torch.cat([field.pressure, DOOR_GRAD_SCALE * du_dn], dim=1)  # (N, 4)

```

In `scalar_losses`:

```
    if "doors" in residuals:
        losses["doors"] = residuals["doors"].pow(2).sum(dim=1).mean()

```

**Gate test updates (`tests/test_rans_gates.py`):**

* **Gate 2 (pressure shift invariance):** `difference = door_shifted - door_plain` has shape `(64, 4)`, `difference[:, 0]` equals `shift` to `1e-12`, and `difference[:, 1:].abs().max() < 1e-12`.

* **Gate 7 (door outflow check):** Replace the old backflow-asymmetry assertion on `door_residual` with a linear outflow check: on a uniform velocity field ($\nabla \tilde{\mathbf{u}} = \mathbf{0}$) with $\tilde{p} = 0$, `door_residual` is identically zero (`< 1e-12`), and on a field with linear normal stretch $\tilde{v} = a \tilde{y}$ at $\tilde{p} = p_0$, column `0` equals $p_0$ and column `2` equals $\pm 0.05 a$ independently (proving $p_0$ cannot cancel $a$).

Commit: `feat(rans): simplify doors to decoupled p=0 gauge and zero-gradient outflow`

#### T2.4 Squared window loss scaled by $(U_{\text{ref}} / u_{\max})^2 = 6.260$

In `scalar_losses(residuals, stage, window_scale: float = 1.0)`:

```
    if "windows" in residuals:
        losses["windows"] = (
            residuals["windows"].pow(2).sum(dim=1).mean() * float(window_scale)
        )

```

Leave `"sealed"` untouched (L1) so no existing `scalar_losses` test breaks (and T2.6 makes `sealed` zero on the mask anyway). Pass `window_scale=(scales.u_ref / scales.u_max) ** 2` in `training_step` and `accumulate_step`.

Test in `tests/test_rans_training.py`: `test_the_window_term_is_a_squared_error_scaled_to_unit_velocity`.
Commit: `feat(rans): the window term is a squared error scaled to one window speed`

#### T2.5 Normalise `flux` by `q_ref`, and set `windows > flux == slab_flux > door_flux` floors

1. Add `q_ref: float` to `flux_residual` and return `(inflow - outflow) / float(q_ref)`. Move `q_in, q_ref = window_inflow(...)` above `flux_residual` in `boundary_residuals`.

2. Update `RunConfig` floors:

   ```
   floor_windows: float = 8.0
   floor_continuity: float = 5.0
   floor_flux: float = 3.0
   floor_slab_flux: float = 3.0
   floor_momentum: float = 2.0
   floor_door_flux: float = 1.0
   
   ```

   Wire all 8 floored keys (`windows`, `continuity`, `flux`, `slab_flux`, `door_flux`, `momentum_x/y/z`) into `floors` in `main`.

Test in `tests/test_rans_audit_fixes.py`: `test_the_flux_statement_is_normalised_by_the_plug_inflow` (note: pass `need_jacobian=True` only if calling `door_residual`, or evaluate `window_field` and `door_field` directly as written).
Commit: `feat(rans): normalise global flux by q_ref and floor windows above door_flux`

#### T2.6 Analytically seal `closed_windows` (`NaN`-safe gradient) & smooth grid at `1.5` voxels

**Math Fix in `FluidMask.wall_distance`:** Avoid `.norm(dim=-1)` directly on `coords - clamped`, which produces `0/0 = NaN` in `autograd` whenever `coords == clamped` (on the sealed pane!). Use `torch.where` on the squared distance:

```
        distance = values.reshape(-1, 1).clamp_min(0.0)
        if self.sealed_low.shape[0] > 0:
            low = self.sealed_low.to(distance.dtype).unsqueeze(0)   # (1, K, 3)
            high = self.sealed_high.to(distance.dtype).unsqueeze(0)
            diff = coords.unsqueeze(1) - torch.minimum(
                torch.maximum(coords.unsqueeze(1), low), high
            )
            sq = (diff * diff).sum(dim=-1)  # (N, K)
            # Exact 0.0 on the pane in forward, and finite 0.0 derivative in backward (no sqrt(0) NaN)
            d_each = torch.where(sq > 0.0, sq.clamp_min(1e-24).sqrt(), torch.zeros_like(sq))
            d_sealed = d_each.min(dim=1, keepdim=True).values
            distance = torch.minimum(distance, d_sealed)
        return distance

```

Set `grid_smooth_voxels: float = 1.5` in `RunConfig`, bump `GRID_CACHE_VERSION = 3`, and save/restore `sealed_low` and `sealed_high` in `save_checkpoint` / `load_checkpoint`.

**Test addition in `test_the_sealed_panes_are_zeroed_without_touching_the_open_inlets`:** Also assert finite gradients right *on* the sealed pane:

```
        pts_grad = torch.as_tensor(points, dtype=torch.float64).requires_grad_(True)
        grad = torch.autograd.grad(sealed(pts_grad).sum(), pts_grad)[0]
        assert torch.isfinite(grad).all(), "sqrt(0) must not NaN on the sealed pane"

```

Commit: `feat(rans): seal closed panes analytically with finite gradients, smooth grid 1.5 voxels`

#### T2.7 Sample `mu` in every stage, with quiescent and high-speed corners guaranteed

Set `parameterised=True` for all 4 stages in `plan_stages`, and reserve 1 high-speed corner row `rng.uniform(0.80, 1.00, size=(1, 6))` plus 1 quiescent `0.0` row when `n >= 4` inside `sample_parameters`. Update `tests/test_rans_artefacts.py:94` and add `test_every_stage_samples_the_parameter_box`.

Commit: `feat(rans): sample the parameter box in every stage, with a high-speed corner`

#### T2.8 Add physical $\text{m}^3/\text{s}$ multi-speed monotonicity (`A10_*`) to `audit_field` and `summarise_audit`

**Unit & Logging Fix:** Multiply dimensionless `field.uvw` by `scales.u_ref` so `A10_Qwin_mu*` is reported in true $\text{m}^3/\text{s}$ (matching `eval_field_sweep.py`), and add all four keys explicitly to `AuditNumbers`, `audit_field`'s return statement, **and** `summarise_audit`:

```
    # ---- A10 physical window delivery (m^3/s) across three speeds + monotonicity check
    q_win: Dict[float, float] = {}
    for level in (0.2, 0.5, 1.0):
        total_m3s = 0.0
        vector = np.full((1, 6), level)
        for patch in geometry.inlets:
            points = sample_patch(patch, samples, rng)
            field = field_at(points, np.repeat(vector, samples, axis=0), 1.0)
            mean_tilde = float((field.uvw.detach().cpu().numpy() @ patch.inward_normal).mean())
            total_m3s += mean_tilde * scales.u_ref * patch.area
        q_win[level] = total_m3s
    numbers["A10_Qwin_mu020"] = q_win[0.2]
    numbers["A10_Qwin_mu050"] = q_win[0.5]
    numbers["A10_Qwin_mu100"] = q_win[1.0]
    numbers["A10_monotone"] = float(q_win[0.2] < q_win[0.5] < q_win[1.0])

```

In `summarise_audit`:

```
        "A10_Qwin_mu020": round(numbers["A10_Qwin_mu020"], 3),
        "A10_Qwin_mu050": round(numbers["A10_Qwin_mu050"], 3),
        "A10_Qwin_mu100": round(numbers["A10_Qwin_mu100"], 3),
        "A10_monotone": round(numbers["A10_monotone"], 1),

```

Test in `tests/test_rans_audit_fixes.py`: `test_the_audit_reports_the_parameter_response_at_three_speeds` (verify `summarise_audit` contains all four `A10_*` keys and that on a unit inward mock field, `A10_Qwin_mu050` scales with `scales.u_ref * sum(p.area)`).
Commit: `feat(audit): report physical m3/s window response at three speeds and monotonicity`

#### T2.9 Wire chunked RAR into Stages 3 & 4 (Fixes Schedule, OOM, and Undefined `extra`)

**Runtime & Schedule Fixes:**

1. Update `RunConfig` defaults:

   ```
   rar_every: int = 1_000   # fires 6x in Stage 3 and 8x in Stage 4 (20_000 never fired!)
   rar_pool: int = 16_000   # scored in 1,600-point chunks so memory stays flat
   rar_fraction: float = 0.15
   
   ```

   (Update `tests/test_rans_model.py` if it asserts the old `20_000` / `100_000` constants.)

2. Chunk `score_points` in slices of `chunk_sz = max(1, stage.points.n_interior // max(1, cfg.interior_chunks))` with **no** redundant `evaluate()` call, freeing each chunk's autograd graph immediately via `.detach()`:

```
        def score_points(points: np.ndarray) -> np.ndarray:
            """Chunked mean |R_cont| + ||R_mom||_1 over mu in (0.3, 0.9) at tau = 1."""
            chunk_sz = max(200, stage.points.n_interior // max(1, cfg.interior_chunks))
            scores = np.zeros(len(points), dtype=np.float64)
            tau_ones = np.ones((chunk_sz, 1))
            for level in (0.3, 0.9):
                for start in range(0, len(points), chunk_sz):
                    sub = points[start : start + chunk_sz]
                    m = len(sub)
                    block = to_features(
                        sub, tau_ones[:m], np.full((m, 6), level), scales
                    ).to(device=device, dtype=dtype)
                    res = interior_residuals(model, mask_module, block, scales, stage)
                    c_mag = res["continuity"].detach().abs().reshape(-1).cpu().numpy()
                    m_mag = res["momentum"].detach().abs().sum(dim=1).cpu().numpy()
                    scores[start : start + m] += 0.5 * (c_mag + m_mag)
                    del res, block
            return scores

```

3. Fire RAR in **Stages 3 and 4** (`index >= 2`) using stage-local `step` (`step > 0 and step % cfg.rar_every == 0`, or `step % cfg.rar_every == 0` starting at `step == 0` of Stage 4):

```
            if index >= 2 and cfg.rar_every > 0 and (step > 0 and step % cfg.rar_every == 0):
                pool = sample_interior(
                    cfg.rar_pool, grids.mask, fluid, geometry, rng, pool=static_pool
                ).points
                n_keep = max(1, int(round(cfg.rar_fraction * stage.points.n_interior)))
                base = (
                    rar_anchors
                    if (rar_anchors is not None and len(rar_anchors) == n_keep)
                    else sample_interior(n_keep, grids.mask, fluid, geometry, rng, pool=static_pool).points
                )
                rar_anchors = refine_by_residual(score_points, pool, base, 1.0, rng)

```

*(Note: Passing `fraction=1.0` on the `n_keep`-sized `rar_anchors` buffer—or keeping `base` at `n_keep` and replacing `0.5` of those anchors each refresh—keeps `len(rar_anchors) == 0.15 * n_interior` cleanly!)*

4. Inside `make_batch(..., anchors: np.ndarray | None = None)`: define `extra` explicitly and shuffle `points` so RAR anchors are distributed evenly across all 4 `accumulate_step` chunks:

```
    extra = len(anchors) if anchors is not None else 0
    fresh_count = max(4, int(config.n_interior) - extra)
    sampled = sample_interior(fresh_count, grids.mask, fluid, geometry, rng)
    if extra > 0 and anchors is not None:
        points = np.concatenate([sampled.points, anchors], axis=0)[: int(config.n_interior)]
        rng.shuffle(points, axis=0)
    else:
        points = sampled.points

```

Commit: `feat(rans): chunked residual-adaptive refinement in stages 3 and 4`

### Phase 3 — Performance, Measured First

#### T3.1 Measure where a step goes

Run `.hermes/probe_step_cost.py` on MPS at production grid/batch sizes (`(192, 128, 64)`, `6_400` interior points chunked by 4, `batch_mu = 8`) as well as smoke sizes, and record `make_batch`, `interior` (forward + backward), and `boundary` (forward + backward) wall times before T3.2.

#### T3.2 Keep the step's loss terms on the device

In `accumulate_step`, accumulate `totals[key]` as detached 0-D GPU tensors across chunks and transfer once per step via `torch.stack(...).cpu().tolist()`.

Commit: `perf(training): one host transfer per step instead of one per term`

#### T3.3 Precompute `InteriorPool` andslab plane node pools, and vectorise `edges()`

Cache `np.argwhere(fluid)` centres, opening arrays, and the 6 slab-plane `(ii, kk)` fluid coordinates once at startup (`InteriorPool`), and replace the Python `for` loop in `edges()` with vectorised NumPy `np.where`.

Test in `tests/test_rans_sampling.py`: `test_the_precomputed_pool_reproduces_the_sampler`.
Commit: `perf(sampling): cache static voxel/slab pools and vectorise the edge stratum`

#### T3.4 Fuse the four zero-derivative boundary forward passes (`evaluate_uvw_fused`)

Evaluate `windows`, `slabs`, `closed`, and `ic` in one concatenated `model` + `mask_module` pass.

Test in `tests/test_rans_audit_fixes.py`: `test_the_fused_boundary_pass_matches_four_separate_ones`.
Commit: `perf(rans): one forward pass for the four zero-derivative boundary groups`

#### T3.5 Pure-Algebra Finite-Difference Stencil Engine (`--fd`, Zero `autograd.grad` Calls)

**Critical Crash Fix:** Do **not** pass detached FD tensors into `momentum_residual`, because `momentum_residual` calls `torch.autograd.grad(p.sum(), coords)` and `torch.autograd.grad(nu_eff.sum(), coords)`! Instead, compute $\nabla\tilde{\mathbf{u}}$, $\tilde{\nabla}^2\tilde{\mathbf{u}}$, $\nabla\tilde{p}$, and $\nabla\nu_{\text{eff}}$ **all from the same 7-point stencil** (or 9-point stencil in transient stages by adding $\tau \pm h_\tau$) in pure tensor arithmetic.

Use default `fd_step: float = 5e-3` ($3.87\text{ cm}$ physical step, half a voxel—avoids stepping across thin walls while matching Tsgoev et al. Fig. A.1's optimal accuracy zone $[5\times 10^{-3}, 10^{-2}]$).

```
def finite_difference_stencil(
    model: nn.Module,
    mask_module: FluidMask,
    features: torch.Tensor,
    scales: Scales,
    h: float = 5e-3,
    nu_floor: float = 0.0,
    transient: bool = False,
    h_tau: float = 1e-2,
) -> Tuple[
    torch.Tensor,  # u0      (N, 3)
    torch.Tensor,  # nu0     (N, 1)
    torch.Tensor,  # jac     (N, 3, 3): jac[:, i, j] = du_i / dx_j
    torch.Tensor,  # lap_u   (N, 3)
    torch.Tensor,  # grad_p  (N, 3)
    torch.Tensor,  # grad_nu (N, 3)
    torch.Tensor | None,  # du_dtau (N, 3) or None
]:
    """All spatial (and optional temporal) derivatives from ONE batched forward pass.

    Zero ``autograd.grad`` calls: gradients flow only once via standard first-order backprop from
    the scalar loss to the network weights.
    """
    n_pts = features.shape[0]
    k_pts = 9 if transient else 7
    stencils = features.unsqueeze(1).repeat(1, k_pts, 1)
    stencils[:, 1, 0] += h
    stencils[:, 2, 0] -= h
    stencils[:, 3, 1] += h
    stencils[:, 4, 1] -= h
    stencils[:, 5, 2] += h
    stencils[:, 6, 2] -= h

    dt_span: torch.Tensor | None = None
    if transient:
        tau0 = features[:, 3]
        t_plus = (tau0 + h_tau).clamp(max=1.0)
        t_minus = (tau0 - h_tau).clamp(min=0.0)
        dt_span = (t_plus - t_minus).clamp_min(1e-6).unsqueeze(-1)
        stencils[:, 7, 3] = t_plus
        stencils[:, 8, 3] = t_minus

    uvw_all, p_all, nu_all = _forward_primitives(
        model, mask_module, stencils.reshape(-1, 10), scales, nu_floor
    )
    u = uvw_all.reshape(n_pts, k_pts, 3)
    p = p_all.reshape(n_pts, k_pts, 1)
    nu = nu_all.reshape(n_pts, k_pts, 1)

    inv_2h = 1.0 / (2.0 * h)
    inv_h2 = 1.0 / (h * h)

    # jac[:, i, j] = d(u_i)/d(x_j) -- matches autograd jacobian() layout
    jac = torch.stack(
        [
            (u[:, 1] - u[:, 2]) * inv_2h,
            (u[:, 3] - u[:, 4]) * inv_2h,
            (u[:, 5] - u[:, 6]) * inv_2h,
        ],
        dim=2,
    )
    lap_u = (
        u[:, 1] + u[:, 2] + u[:, 3] + u[:, 4] + u[:, 5] + u[:, 6] - 6.0 * u[:, 0]
    ) * inv_h2
    grad_p = torch.cat(
        [p[:, 1] - p[:, 2], p[:, 3] - p[:, 4], p[:, 5] - p[:, 6]], dim=1
    ) * inv_2h
    grad_nu = torch.cat(
        [nu[:, 1] - nu[:, 2], nu[:, 3] - nu[:, 4], nu[:, 5] - nu[:, 6]], dim=1
    ) * inv_2h
    du_dtau = ((u[:, 7] - u[:, 8]) / dt_span) if (transient and dt_span is not None) else None
    return u[:, 0], nu[:, 0], jac, lap_u, grad_p, grad_nu, du_dtau


def interior_residuals_fd(
    model: nn.Module,
    mask_module: FluidMask,
    features: torch.Tensor,
    scales: Scales,
    stage: Stage,
    h: float = 5e-3,
) -> Residuals:
    """Skew-symmetric RANS momentum and continuity residuals with zero autograd.grad calls.

    Note: omits ``-nu_eff * grad(div u)`` because a 7-point stencil does not form mixed third-order
    / cross-second derivatives ``d^2 u_j / (dx_i dx_j)``; ``continuity`` directly penalises ``div u``.
    """
    u0, nu0, jac, lap_u, grad_p, grad_nu, du_dtau = finite_difference_stencil(
        model,
        mask_module,
        features,
        scales,
        h=h,
        nu_floor=stage.nu_floor,
        transient=stage.transient,
    )
    div_u = jac.diagonal(dim1=1, dim2=2).sum(dim=1, keepdim=True)
    advection = (jac * u0.unsqueeze(1)).sum(dim=-1) + 0.5 * u0 * div_u
    strain = 0.5 * (jac + jac.transpose(1, 2))
    product_rule = -2.0 * (strain * grad_nu.unsqueeze(1)).sum(dim=-1)
    viscous = -nu0 * lap_u
    mom = advection + grad_p + product_rule + viscous
    if stage.transient and du_dtau is not None:
        mom = mom + du_dtau / float(scales.dt_tau(stage.window - 1))
    return {"momentum": mom, "continuity": div_u}

```

And for the simplified door BC under `--fd`, `du_dn` is a 2-point inward difference (`door_features` and `door_features - h * outward_normal`):

```
    du_dn = (uvw_door - uvw_inward) / h
    door_res = torch.cat([p_door, DOOR_GRAD_SCALE * du_dn], dim=1)

```

When `cfg.use_fd_derivatives` is True, set effective `interior_chunks = 1` so all 6,400 (or 25,600) interior stencil points run in **one** forward/backward pass.

**Corrected Test (`tests/test_rans_gates.py`):**
Filter the 64 random test points to interior bulk points with `mask_module.wall_distance(coords_m) > 0.25` (away from $C^0$ trilinear voxel cell faces where `autograd`'s second derivative jumps across cell planes), and verify **all four** stencil outputs (`jac`, `lap_u`, `grad_p`, `grad_nu`)—including off-diagonal asymmetric entries `jac[:, 0, 1] != jac[:, 1, 0]`—match `autograd` within `< 1e-2` relative error in `float64` at `h = 1e-3` (and `< 3e-2` at `h = 5e-3`).

Commit: `feat(rans): zero-autograd finite-difference stencil engine behind --fd`

#### T3.6 `torch.inference_mode()`, `foreach=True` Adam & `clip_grad_norm_`, and CUDA-gated `compile`

Switch the four graph-free `torch.no_grad()` blocks to `torch.inference_mode()`, pass `foreach=True` to `torch.optim.Adam` and `torch.nn.utils.clip_grad_norm_`, and gate `torch.compile` on `cfg.compile and device == "cuda"`.

Commit: `perf(training): inference_mode for graph-free paths and foreach Adam`