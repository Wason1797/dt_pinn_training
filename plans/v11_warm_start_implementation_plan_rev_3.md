# v11 warm start: apply the four recommended changes — Revision 3

Revision 3 (2026-12-24). Absorbs `v11_warm_start_consolidated_plan_audit.md`,
`v11_warm_start_plan_rev_2_review_fixes.md`, and the four missing items from the Rev 2 evaluation.

Repo: `/Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training`
Documents this plan serves:
`steady_thermal_rans_v11_warm_start_recommendations.md` (the updated recommendations),
`v11_warm_start_consolidated_plan_audit.md` (the audit of revision 1),
`v11_warm_start_plan_rev_2_review_fixes.md` (the audit of revision 2).
Run under review: `outputs/2026-12-23/rans_temperature` (`fourier_mlp_v11_steady_msrff`,
36 000 steps from scratch, `A4 = 0.610`, field sweep `GATES_FAILED`).
Run evaluation: `docs/EVAL_2026-12-24_RANS_V11_FULL_RUN.md`.

Status: plan only. No code has been changed.

What changed from revision 2, in one list:
1. **Phase 0 (`Task 0.1`):** Evaluates an exact **100 % full-plane census** across all `plane_nodes[s]` fluid nodes on all six planes over a fixed 8-vector batch, samples `M = 256..2048` per row without replacement (preventing `M = 2048` from flipping to `replace=True`), and reports **both unscaled and `slab_scale`-weighted (`floor = 0.15`) `L_slab_flux`** so Phase 6's `L_slab_flux` Go gate is calibrated in the new units.
2. **Phase 1 (`Correction 2`):** Fixes the inverted finite-population correction math (`FPC = 0.876` throat / `0.893` mid-room is a **10.7 %–12.4 %** variance reduction vs. with-replacement, not `8–9x`), while retaining Correction 1 (`8 192 < 8 261` was already without replacement at `M = 1024`).
3. **Phase 2 (`Task 2.1`):** Fixes `test_sample_parameters_covers_all_open_low_speed_and_partial_open_rows` to assert via `any(...)` across matching rows instead of indexing `[0]` (which failed on 18 / 50 seeds when `sparse[0]` drew 2 open windows and shuffled ahead of `partial`).
4. **Phase 3 (`Task 3.2`):** Fixes `features[0, 3] = 0.3` (single window open rather than `3:9` all open) in `test_window_velocity_scale_splits_open_and_shut_rows`, and adds a fifth row (`features[4, 3] = 0.06`) that actively exercises both `LOW_SPEED_SCALE_FLOOR = 0.10` and `LOW_SPEED_SHUT_FLOOR = 0.05`.
5. **Phase 4 (`Tasks 4.1, 4.3, 4.4`):** Clamps `eta_mins` with `min(lr, max(lr * 0.05, floor))` so a tiny CLI `--lr` never produces `eta_min > lr`; adds a `--resume` guard in `main()` refusing mismatches on `fine_only` between the checkpoint and CLI (preventing a finished 2-stage run from silently running Stage 3, or an interrupted `--fine-only` Stage 1 from resuming into coarse spin-up) + unit test (`343 passed` total); and runs `scripts/eval_rans_thermal.py` on `smoke_fine_only/model_final.pth` in `Task 4.4` to verify 2-stage compatibility before launching the 1.6 h screen.
6. **Phase 5 & CLI nits:** Uses HTML entities (`<sup>2</sup>`, `&sigma;`) in `docs/build_model_docs.py` and `PYTHONPATH=.` in all shell commands; harmonizes the `shut_abs_ratio` screen gate (`<= 11 %`, target `<= 8 %`) and settles Section 6's open design choices.

---

## Goal

Close the four defects the recommendation document names — the `slab_flux` Monte Carlo floor, the
two sampler blind corners, the low-speed weighting of the velocity window and mass-balance
residuals, and the warm-start learning-rate schedule and cosine tail — then run one 4 000-step
screen (~1.6 h) and, only if it is green, one 16 000-step fine warm start (~6.5 h) from
`outputs/2026-12-23/rans_temperature/model_final.pth`.

---

## 1. Evaluation of the audits and code alignment

Verified against `training/train_rans_temperature.py` and the `192x128x64` grid.

| item | verified | verdict |
| --- | --- | --- |
| Phase 0: compare `M = 256 / 512 / 1024 / 2048` with an **exact 100 % full-plane** `slab_flux`, both unscaled and `slab_scale`-weighted | The six planes hold **9 576 / 9 576 / 9 632 / 9 632** (mid-room) and **8 261 / 8 344** (throat) fluid nodes at 192x128x64 (`fluid[:, j, :].sum()`), areas 46.72–46.99 and 40.30–40.71 m². Evaluating all `55 021` plane nodes across a fixed 8-vector batch (`440 168` derivative-free rows in chunks) gives the exact zero-MC-variance bias floor in both old (unscaled) and new (`slab_scale`, floor `0.15`) units. | **adopt** (Phase 0 Q1) |
| Phase 1: sample `per_slab` indices independently per `mu` row | The current code draws `batch_mu * per_slab` points per plane **once** and partitions them into blocks (`make_batch`: `np.repeat(params, per_slab)` against one `sample_slab_planes(..., batch_mu * per_slab)` call). **Note 1:** at `M = 1024` on the production grid, `8 192 < 8 261` (smallest plane), so today's single draw is *already* without replacement and each 1 024-row block is already a simple random sample of the plane; per-row sampling matters for `M > N / batch_mu` (`M = 2048` -> `16 384 > 8 261`) and on coarse/smoke grids (`1 809` throat nodes). **Note 2:** the finite-population correction is `FPC = 1 - (M - 1)/(N - 1) = 0.876` (throat) and `0.893` (mid-room), which is a **10.7 %–12.4 %** variance reduction (`1.12x–1.14x`) vs. with-replacement at `M = 1024`. | **adopt** (Phase 1) |
| Phase 2: correlated low-speed all-open row, `base ~ U(0.04, 0.30)`, `mu = clip(base * U(0.75, 1.25), 0.03, 0.35)` | Simulated 200 000 draws: `P(max mu <= 0.10) = 17.4 %`, `<= 0.15` 33.7 %, `<= 0.25` 66.5 %, mean max 0.200. Covers the sweep's `all_open_mu0.1` case (17 % of the row's draws) and `mu 0.3` (half of them). | **adopt** |
| Phase 2: partial-open `integers(2, 6)` (2–5 windows) | The 36 000-step histogram has buckets 0/1/2/6 only; the 2-window draws are all from the low-speed buoyant row (0.03–0.15), so 2-open at moderate/high speed is a hole as well as 3–5. Test uses `any(...)` across matching rows so `sparse[0]` shuffling ahead of `partial` never trips `[0]`. | **adopt** |
| Phase 2: `OPEN_ISOTHERMAL_MIN_SOBOL_ROWS = 4` | Currently **2**; with `n_sobol = 2` at `n = 8` it makes `sobol[0]` isothermal, leaving one non-isothermal Sobol row. Amends `tests/test_equation_fixes.py::test_sample_parameters_includes_a_low_speed_buoyant_row` to assert the open-isothermal coverage row at `n = 2 000` (`n_sobol = 1 397 >> 4`; `A12` is structural anyway). | **adopt + amend test** |
| Phase 3a: split the velocity window divisor — open rows `mu_max` (floor 0.10), shut rows `mu_mean` (floor 0.05) | `shut% = sum(abs(q_shut)) / Q_imp` with `Q_imp ∝ sum_k mu_k = 6 * mu_mean`, so `mu_mean` is the right normaliser for shut panes and `mu_max` for open ones. Single-window row at `mu = 0.3`: `mu_mean = 0.05` -> `clamp(0.05)/0.5 = 0.1` -> **100x** squared on the five shut panes. `balanced_window_weights` stays out of velocity `windows` (it downweights shut panes to `0.60x` on a 1-open/5-shut row). | **adopt** (Phase 3) |
| Phase 3b: divide `flux`, `door_flux` and `slab_flux` by `clamp(q_in/q_ref, floor)/0.5` | `q_in` and `q_ref` already exist in `boundary_residuals` (`window_inflow(batch, scales, frame)`), shapes `q_in (B,)`, `flux (B,1)`, `door_flux (B,1)`, `slab_flux (S,B)`. Floor split: `0.08` on `flux`/`door_flux` (up to `6.25x` residual / `39x` squared) and `0.15` on `slab_flux` (up to `3.33x` residual / `11.1x` squared, gentler so `slab_flux` MC variance is not over-amplified). | **adopt with 0.08 / 0.15 floors** |
| Phase 4: `Stage.rar`, `Stage.eta_min` (`3e-4 -> 3e-5`, `1.2e-4 -> 2.5e-5`), `--fine-only`, `--audit-every`, and `--resume` schedule guard | Cosine goes to `eta_min = stage.lr * 0.05` today, so a 2-stage polish at `1.2e-4` would end at `6e-6`; explicit `Stage.eta_min` clamped via `min(lr, max(lr * 0.05, floor))` fixes that while defaulting to `None` (`0.05 * lr`) for existing `Stage(...)` calls. Furthermore, `main()` builds `stages = plan_stages(cfg)` *before* `load_checkpoint()`, so resuming a `fine_only=True` checkpoint without `--fine-only` (or vice versa) would silently mismatch stage indices and budgets; a startup guard in `main()` refuses mismatched `fine_only` resumes. | **adopt** |
| Phase 6: `L_slab_flux` gate & `eval_rans_thermal.py` target | The logged `slab` column is the batch mean over all `(plane, mu)` rows in the **scaled** Phase 3 units (`~4–5x` higher than unscaled at fixed `M`). Phase 6 gates **both** the logged scaled `L_slab_flux` median against Phase 0's scaled `M = 1024` baseline and `eval_rans_thermal.py`'s checkpoint evaluation (`outputs/<date>/rans_v11_ft1_calib/model_final.pth`). | **adopt** |

**Standing decisions this plan does not reopen:** architecture (`MODEL_ARCH = "fourier_mlp_v11_steady_msrff"`, `5 x 320`, `636 169` parameters), `warm_start_from` compatibility checks, every balancer floor (`floor_continuity = 2.0` stays; measured continuity share `27 %`, trigger is `50 %`), and `A13` buoyancy (accepted as a documented hydrostatic `p'` formulation limit for this generation). The sampler and low-speed scaling fixes are unconditional (isolated in their own commits for clean `git revert` bisection without adding dead boolean flags to `RunConfig`).

---

## 2. Current context and assumptions

Paths and line numbers at HEAD `060e08a`. Read these before the first task.

- Trainer: `training/train_rans_temperature.py` (6 213 lines); no other module defines the loss,
  the sampler or the schedule.
- `RunConfig` (`:64`): `points_per_slab: int = 256` (`:124`), `lr/lr_stage1/lr_stage3`
  (`:135-137`), `stage_coarse/stage_fine/stage_polish` (`:159-161`), `audit_every = 10_000`
  (`:176`), `max_iters` (`:200`), `resume` (`:201`), `warm_start` (`:204`).
- `parse_args` (`:223`): `--lr` sets **all three** stage rates (`:307-308`); `if args.smoke:` at
  `:309` overrides budgets (`points_per_slab = 64`, `stage_* = 10`, `audit_every = 40`). Insert
  new CLI overrides **after** `if args.lr is not None:` and **before** `if args.smoke:` (`:309`)
  so `--lr-stage1` / `--lr-stage3` always override `--lr` regardless of argument order on the
  command line, while `--smoke` still wins for smoke tests.
- `sample_slab_planes(fluid, grid, positions_y, per_plane, rng)` (`:1225`): one plane per
  position (nearest grid index), area = node count x cell area, `rng.choice(len(ii), size=count,
  replace=len(ii) < count)`. Called from `make_batch` (`:4175`) with
  `per_plane = batch_mu * per_slab`; `tests/test_rans_sampling.py:172` calls it with `64` and
  asserts shape `(6, 64, 3)` — a new `rows: int = 1` keyword default keeps that test green.
- `sample_parameters(n, rng)` (`:1380`): `round(0.7n)` Sobol + `round(0.2n)` sparse + anchor + one
  high corner; `OPEN_ISOTHERMAL_MIN_SOBOL_ROWS = 2` (`:1377`) makes `sobol[0]` isothermal;
  constants `:1370-1376`. Called once per step as `sample_parameters(batch_mu, rng)` (`:4128`),
  `batch_mu = 8`: today `n_sobol = 4, n_sparse = 2, anchor = 1, high = 1`.
- `Stage` (`:3095`): `label, iterations, lr, parameterised, points, nu_floor`. RAR is gated on
  `index >= 1` at `:5909`. `plan_stages` (`:4012`) always returns three stages;
  `max_iters_notice` (`:4046`) hard-codes `3 x` and the three lengths.
- `main` resume peek (`:5465`): loads `Path(cfg.resume)` on CPU to extract `saved_date` from
  `payload.get("config", {})` before building `stages = plan_stages(cfg)` (`:5566`). Checking
  `saved_cfg.get("fine_only", False)` right there catches any `--resume` / `--fine-only` mismatch
  immediately before creating files or building stages.
- `boundary_residuals` (`:3719`): fused derivative-free forward for windows/walls/slabs/closed;
  `window_rows = batch.windows.reshape(-1, FEATURE_DIM)` (`:3735`);
  `residuals["windows"] = window_residual(...)` (`:3788`); `drive = mu_rows.gather(1,
  window_index.reshape(-1, 1))` at `:3798` (used by `windows_t`, moves above `:3788`);
  `q_in, q_ref = window_inflow(batch, scales, frame)` (`:3830`);
  `residuals["flux"]` (`:3839`), `residuals["door_flux"]` (`:3850`), `residuals["slab_flux"]`
  (`:3861`), shaped `(B,1)`, `(B,1)`, `(S,B)`.
- Scales: `MOMENTUM_FORCE_SCALE_REF_MU = 0.5` (`:3589`), `CONTINUITY_SCALE_FLOOR = 0.10`
  (`:3593`), `continuity_velocity_scale(features)` (`:3596`, used once at `:3667`).
- `CosineAnnealingLR(optimiser, T_max=max(1, stage.iterations), eta_min=stage.lr * 0.05)`
  (`:5842-5844`), rebuilt per stage.
- Model docs: `docs/build_model_docs.py` renders `docs/rans-thermal.html`; stage prose is at
  `:1124-1148`. `tests/test_model_docs.py:89` compares builder output with committed HTML —
  **rebuild and commit the HTML in the same commit as the prose**.
- Gate: `.venv/bin/python -m ruff format <files>`; `.venv/bin/python -m ruff check <files>
  --select E4,E7,E9,F` (baseline: 6 pre-existing E402 — never add one, never a `noqa`);
  `.venv/bin/python -m pytest -q` — **333 passed** in ~2.2 min at HEAD (`343 passed` after Phases 1–4).
- Git: conventional commits, body written to `.hermes/scratch/commit_*.txt`, applied with
  `git commit -F`. Working tree also carries unrelated uncommitted edits to `scripts/show_image.py`
  and `tests/test_show_image.py` — do not stage them.
- One heavy process at a time. Never run a probe while the trainer runs.

---

## 3. Architecture / approach

One offline measurement phase (Phase 0) that settles `slab_flux` Monte Carlo variance vs. exact
100 % full-plane bias (in both old unscaled units and new `slab_scale` units) and records the
open/shut split of `L_windows`; then four small committed changes to
`training/train_rans_temperature.py`:
1. `--points-per-slab` CLI flag + per-row slab sampling (`sample_slab_planes(..., rows=batch_mu)`),
2. Two dedicated parameter rows (correlated low-speed all-open + 2–5 window partial-open) and
   `OPEN_ISOTHERMAL_MIN_SOBOL_ROWS = 4`,
3. Detached low-speed divisors on velocity `windows` (split open `mu_max` / shut `mu_mean`) and on
   `flux`, `door_flux`, and `slab_flux` (`mass_balance_scale`),
4. `Stage.rar`, `Stage.eta_min`, `--fine-only`, `--stage-*`, `--lr-stage*`, `--audit-every`, and
   the `--resume` `fine_only` consistency check.

Each phase lands behind the unit tests that fail without it. Phase 5 rebuilds the model docs;
Phase 6 runs the 4 000-step screen with `--audit-every 2000` and calibrated Go/No-Go gates before
launching the 16 000-step fine warm start.

---

## 4. Tasks

### Phase 0 — measurements that decide the slab budget and calibrate the scaled loss floor (no repo edits)

#### Task 0.1 — write the probe

Create `.hermes/scratch/probe_v11_warm_start_claims.py` (gitignored):

```python
"""Phase 0 probes for the v11 warm-start changes (inference only, no training).

Q1  Is L_slab_flux at 256 points per plane a Monte Carlo floor?
    Evaluates the exact 100 % full-plane mean on all six planes across a fixed 8-vector batch
    (both current sampler and proposed sampler), then compares per-row without-replacement
    draws at M = 256 / 512 / 1024 / 2048 in BOTH unscaled and slab_scale-weighted (floor 0.15)
    units so Phase 6's Go/No-Go gate is calibrated in the exact units launch.log prints.
Q2  Open vs shut split of L_windows, and the divisor each row type gets under the new rules.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from training.train_rans_temperature import (  # noqa: E402
    FEATURE_DIM,
    MOMENTUM_FORCE_SCALE_REF_MU,
    SLAB_POSITIONS_Y,
    SampleConfig,
    Stage,
    batch_geometry,
    boundary_residuals,
    evaluate,
    fluid_seeds,
    fluid_voxels,
    frame_weight,
    load_checkpoint,
    load_geometry,
    load_grids,
    make_batch,
    sample_parameters,
    sample_patch,
    scalar_losses,
    slab_flux_residual,
    to_features,
    wall_surface_pool,
)
from training.train_scalars_pinn import scales_from_payload  # noqa: E402

RUN = REPO / "outputs/2026-12-23/rans_temperature"
Q_RATIO_FLOOR_SLAB = 0.15

model, mask, cfg, payload = load_checkpoint(RUN / "model_final.pth", device="cpu")
model.eval()
scales = scales_from_payload(payload)
geometry = load_geometry(Path(cfg.geometry_dir))
grids = load_grids(RUN / "distance_grids_v3_192x128x64.npz")
fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
wall_pool = wall_surface_pool(grids.mask, fluid, geometry, band=cfg.wall_band)

spacing = np.asarray(grids.domain.spacing, dtype=np.float64)
origin = np.asarray(grids.domain.origin, dtype=np.float64)
ys = origin[1] + np.arange(fluid.shape[1]) * spacing[1]

full_planes: list[np.ndarray] = []
areas_m2: list[float] = []
for position in SLAB_POSITIONS_Y:
    j = int(np.argmin(np.abs(ys - float(position))))
    ii, kk = np.nonzero(fluid[:, j, :])
    pts = np.column_stack(
        [
            origin[0] + ii * spacing[0],
            np.full(len(ii), ys[j]),
            origin[2] + kk * spacing[2],
        ]
    )
    full_planes.append(pts)
    areas_m2.append(float(len(ii)) * spacing[0] * spacing[2])

plane_nodes = [len(p) for p in full_planes]
print("slab plane node counts:", plane_nodes, "total", sum(plane_nodes))

# High-precision taper factor c_k per window for exact imposed q_in / q_ref
rng_ck = np.random.default_rng(0)
c_k = np.array(
    [
        float(frame_weight(sample_patch(p, 4096, rng_ck), p, scales.delta_frame).mean())
        for p in geometry.inlets
    ]
)
geom_arrays = batch_geometry(geometry)
tilde_inlet = (geom_arrays["areas_m2"][:6].numpy() / (scales.l_ref**2))
u_ratio = scales.u_max / scales.u_ref
q_ref = float(tilde_inlet.sum() * u_ratio)


def proposed_eight_params(rng: np.random.Generator) -> np.ndarray:
    """8-vector batch matching Phase 2's distribution for calibrating Phase 6's slab gate."""
    params = sample_parameters(8, rng)
    # Replace 2 of the 4 Sobol rows with 1 correlated low_open and 1 partial (2..5 windows)
    base = rng.uniform(0.04, 0.30, size=(1, 1))
    spread = rng.uniform(0.75, 1.25, size=(1, 6))
    low_row = np.zeros(8, dtype=np.float64)
    low_row[:6] = np.clip(base * spread, 0.03, 0.35).reshape(6)
    low_row[6:8] = rng.random(2)

    part_row = np.zeros(8, dtype=np.float64)
    cnt = int(rng.integers(2, 6))
    chosen = rng.choice(6, size=cnt, replace=False)
    part_row[chosen] = rng.uniform(0.15, 1.0, size=cnt)
    part_row[6:8] = rng.random(2)

    # Overwrite the first two all-open moderate rows with low_open and part_row
    all_open_idx = np.where((params[:, :6] > 0).all(axis=1))[0]
    if len(all_open_idx) >= 2:
        params[all_open_idx[0]] = low_row
        params[all_open_idx[1]] = part_row
    return params


def eval_full_plane_v(params: np.ndarray) -> list[np.ndarray]:
    """Return [v_tilde (B, N_s) for s in 0..5] across all fluid nodes on each plane."""
    out: list[np.ndarray] = []
    with torch.no_grad():
        for pts in full_planes:
            n_pts = len(pts)
            v_rows = np.empty((len(params), n_pts), dtype=np.float32)
            for b, p_row in enumerate(params):
                feats = to_features(
                    pts, np.repeat(p_row[None, :], n_pts, axis=0), scales
                ).to(dtype=torch.float32)
                field = evaluate(
                    model, mask, feats, scales, need_jacobian=False, need_laplacian=False
                )
                v_rows[b] = field.uvw[:, 1].cpu().numpy()
            out.append(v_rows)
    return out


def slab_losses_from_v(
    v_planes: list[np.ndarray],
    params: np.ndarray,
    m_sample: int | None,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Compute (unscaled L_slab_flux, scaled L_slab_flux) from cached full-plane v_tilde."""
    mu = params[:, :6]
    q_in = torch.as_tensor(u_ratio * (mu * c_k[None, :] * tilde_inlet[None, :]).sum(axis=1))
    areas_tilde = torch.as_tensor(areas_m2, dtype=torch.float64).reshape(-1, 1) / (
        scales.l_ref**2
    )
    active = torch.as_tensor(mu.max(axis=1) > 0.0)
    q_ratio = q_in / q_ref
    slab_scale = torch.where(
        active,
        torch.clamp(q_ratio, min=Q_RATIO_FLOOR_SLAB) / MOMENTUM_FORCE_SCALE_REF_MU,
        torch.ones_like(q_ratio),
    ).reshape(1, -1)

    mean_neg_v = np.zeros((len(v_planes), len(params)), dtype=np.float64)
    for s, v_mat in enumerate(v_planes):
        n_nodes = v_mat.shape[1]
        for b in range(len(params)):
            if m_sample is None:
                mean_neg_v[s, b] = float((-v_mat[b]).mean())
            else:
                pick = rng.choice(n_nodes, size=m_sample, replace=n_nodes < m_sample)
                mean_neg_v[s, b] = float((-v_mat[b, pick]).mean())

    flux = areas_tilde * torch.as_tensor(mean_neg_v, dtype=torch.float64)
    res = (flux - q_in.reshape(1, -1)) / q_ref
    unscaled = float(res.pow(2).mean())
    scaled = float((res / slab_scale).pow(2).mean())
    return unscaled, scaled


for label, param_fn in (
    ("current sampler", lambda r: sample_parameters(8, r)),
    ("Phase-2 sampler", proposed_eight_params),
):
    print(f"\n=== Q1 L_slab_flux vs points per plane ({label}, 8 vectors, 20 MC seeds) ===")
    params_batch = param_fn(np.random.default_rng(0))
    v_cached = eval_full_plane_v(params_batch)
    c_unscaled, c_scaled = slab_losses_from_v(
        v_cached, params_batch, None, np.random.default_rng(0)
    )
    print(
        f"exact 100% full-plane census:  unscaled {c_unscaled:.3e}   "
        f"scaled (floor 0.15) {c_scaled:.3e}"
    )
    for m in (256, 512, 1024, 2048):
        runs = [
            slab_losses_from_v(v_cached, params_batch, m, np.random.default_rng(seed))
            for seed in range(20)
        ]
        u_vals = [r[0] for r in runs]
        s_vals = [r[1] for r in runs]
        print(
            f"M={m:5d}  unscaled {np.mean(u_vals):.3e} +/- {np.std(u_vals):.2e}   "
            f"scaled {np.mean(s_vals):.3e} +/- {np.std(s_vals):.2e}"
        )

print("\n=== Q2 L_windows: open vs shut rows (8 vectors, 1600 points per window) ===")
stage = Stage(
    label="probe",
    iterations=1,
    lr=3e-4,
    parameterised=True,
    points=SampleConfig(64, 1600, 32, n_per_slab=256, n_walls=16),
)
batch = make_batch(
    model,
    mask,
    geometry,
    grids,
    fluid,
    scales,
    stage,
    np.random.default_rng(0),
    batch_mu=8,
    wall_pool=wall_pool,
)
with torch.enable_grad():
    terms = boundary_residuals(model, mask, batch, scales, stage)
batch_mu, n_windows, per_window = batch.windows.shape[:3]
index = torch.arange(n_windows).repeat_interleave(per_window).repeat(batch_mu)
mu_rows = batch.mu.repeat_interleave(n_windows * per_window, dim=0)
drive = mu_rows.gather(1, index.reshape(-1, 1)).reshape(-1)
row_sq = terms["windows"].pow(2).sum(dim=1)
open_mask = drive > 0
w_scale = (scales.u_ref / scales.u_max) ** 2
print(
    f"L_windows (x window_scale) = "
    f"{float(scalar_losses(terms, window_scale=w_scale)['windows']):.4e}"
)
print(f"open share of sum r^2 = {float(row_sq[open_mask].sum() / row_sq.sum()):.4f}")
print(f"shut share of sum r^2 = {float(row_sq[~open_mask].sum() / row_sq.sum()):.4f}")

mu_max = batch.mu.amax(dim=1)
mu_mean = batch.mu.mean(dim=1)
print("\nper-vector divisors (open: clamp(mu_max, 0.10)/0.5, shut: clamp(mu_mean, 0.05)/0.5)")
ref = MOMENTUM_FORCE_SCALE_REF_MU
for row in range(batch_mu):
    if float(mu_max[row]) == 0.0:
        open_scale, shut_scale = 1.0, 1.0
    else:
        open_scale = max(float(mu_max[row]), 0.10) / ref
        shut_scale = max(float(mu_mean[row]), 0.05) / ref
    print(
        f"  mu {batch.mu[row, :6].numpy().round(3)}  mu_max {float(mu_max[row]):.3f} "
        f"mu_mean {float(mu_mean[row]):.3f}  open x{1 / open_scale**2:7.1f} squared  "
        f"shut x{1 / shut_scale**2:7.1f} squared"
    )
```

Note: `eval_full_plane_v` evaluates all `55 021` plane nodes once per `mu` vector under
`torch.no_grad()` (`440 168` derivative-free rows total, ~15–25 s on CPU) and then draws 20 exact
per-row without-replacement subsamples in milliseconds; Q2 uses `torch.enable_grad()` because
`boundary_residuals` differentiates the door Jacobian.

#### Task 0.2 — run it and apply the decision rules

```bash
cd /Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training
PYTHONPATH=. .venv/bin/python .hermes/scratch/probe_v11_warm_start_claims.py
```

Decision rules (written before reading):

- **Q1** — adopt `--points-per-slab 1024` in Phase 6 if unscaled `mean(1024) <= 0.50 * mean(256)`
  **and** the exact 100 % full-plane census is clearly below `mean(2048)` (confirming the Stage 3
  `2.8e-3` plateau is Monte Carlo variance, not deterministic mask/throat bias). Record **both**
  the unscaled and `slab_scale`-weighted `M = 1024` numbers on the Phase-2 sampler: the scaled
  `M = 1024` mean is `L_slab_init_scaled`, which calibrates Phase 6's `launch.log` gate
  (`<= 0.85 * L_slab_init_scaled` and not rising, paired with unscaled `< 1.0e-3`). If
  `mean(1024) > 0.80 * mean(256)` (bias-dominated), keep the `--points-per-slab` flag from Phase 1
  but run Phase 6 at `256` and record the census numbers.
- **Q2** — paste the open/shut shares and divisor table into the Phase 3 commit body.

---

### Phase 1 — `slab_flux` budget and per-row slab sampling

#### Task 1.1 — write the failing tests

Append to `tests/test_rans_temperature_training.py` (add `stage_points` to the import list):

```python
def test_points_per_slab_flag_overrides_only_that_budget():
    default = parse_args([])
    assert default.points_per_slab == 256
    assert parse_args(["--points-per-slab", "1024"]).points_per_slab == 1024
    assert parse_args(["--points-per-slab", "0"]).points_per_slab == 4
    coarse, fine = stage_points(parse_args(["--points-per-slab", "1024"]))
    assert fine.n_per_slab == 1024 and coarse.n_per_slab == 1024
    # --smoke keeps its own tiny budget whatever the flag says
    assert parse_args(["--smoke", "--points-per-slab", "1024"]).points_per_slab == 64


def test_slab_planes_are_sampled_independently_per_parameter_row():
    """One block of `per_plane` points per mu row: no duplicates inside a block, blocks overlap."""
    from tests.scalars_support import smoke_room
    from training.train_rans_temperature import SLAB_POSITIONS_Y, sample_slab_planes

    _, grids, fluid = smoke_room()
    rng = np.random.default_rng(0)
    points, areas = sample_slab_planes(
        fluid, grids.domain, SLAB_POSITIONS_Y, 64, rng, rows=4
    )
    assert points.shape == (6, 4 * 64, 3)
    assert areas.shape == (6,)
    plane0 = np.round(points[0], 6)
    blocks = [plane0[i * 64 : (i + 1) * 64] for i in range(4)]
    for block in blocks:
        assert len(np.unique(block, axis=0)) == 64, "a block sampled a node twice"
    assert len(np.unique(plane0, axis=0)) < 256, (
        "four independent blocks of 64 from ~2 184 nodes overlap; a partitioned single draw "
        "would give exactly 256 distinct nodes"
    )
    # the default keeps the one-block behaviour the existing sampling test pins
    one, _ = sample_slab_planes(fluid, grids.domain, SLAB_POSITIONS_Y, 64, rng)
    assert one.shape == (6, 64, 3)
```

Run:

```bash
.venv/bin/python -m pytest tests/test_rans_temperature_training.py -q -k "points_per_slab or independently_per_parameter_row"
```

Expected: both FAIL — `error: unrecognized arguments: --points-per-slab` and
`TypeError: sample_slab_planes() got an unexpected keyword argument 'rows'`.

#### Task 1.2 — add the flag

In `training/train_rans_temperature.py`, `parse_args`, immediately after the `--lr` argument
(`:246-248`):

```python
    parser.add_argument(
        "--points-per-slab",
        type=int,
        default=None,
        help="points per slab plane per mu vector (default 256; 1024 cuts the Var/M floor 4x)",
    )
```

and immediately after the `if args.lr is not None:` block (`:307-308`), **before**
`if args.smoke:` (`:309`):

```python
    if args.points_per_slab is not None:
        cfg = replace(cfg, points_per_slab=max(4, int(args.points_per_slab)))
```

#### Task 1.3 — per-row slab sampling

(a) `sample_slab_planes` (`:1225-1267`): add the `rows` keyword and draw one block per row.

Signature and docstring head:

```python
def sample_slab_planes(
    fluid: np.ndarray,
    grid: "DistanceGrid",
    positions_y: Sequence[float],
    per_plane: int,
    rng: np.random.Generator,
    rows: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """(S, rows*M, 3) metres and (S,) section area in m^2: one grid plane per requested position.

    ``rows`` independent blocks of ``per_plane`` points are drawn per plane -- one block per
    parameter vector in ``make_batch``. Each block is drawn WITHOUT replacement when the plane
    holds at least ``per_plane`` nodes: at 192x128x64 the smallest plane (the near-door plane,
    8 261 nodes) allows M = 1024 without replacement, carrying the finite-population variance
    factor 1 - (M-1)/(N-1) = 0.876 (12.4 % lower variance than with-replacement; 10.7 % mid-room).
    Drawing per row rather than one ``rows * M`` block keeps M > N / rows (e.g. M = 2048 at 8 rows,
    or coarse grids) from flipping to with-replacement.
```

(keep the existing paragraphs on the snapped grid, the node-count area and the with-replacement
budget below it). Inside the loop replace

```python
        count = int(per_plane)
        pick = rng.choice(len(ii), size=count, replace=len(ii) < count)
```

with

```python
        count = int(per_plane)
        pick = np.concatenate(
            [
                rng.choice(len(ii), size=count, replace=len(ii) < count)
                for _ in range(int(rows))
            ]
        )
```

and change `np.full(count, ys[index])` to `np.full(len(pick), ys[index])`.

(b) `make_batch` (`:4174-4178`): pass the per-row budget and the row count:

```python
        per_slab = max(4, int(config.n_per_slab))
        plane_points, plane_areas_m2 = sample_slab_planes(
            fluid,
            grids.domain,
            config.slab_positions_y,
            per_slab,
            rng,
            rows=batch_mu,
        )
```

Run:

```bash
.venv/bin/python -m pytest tests/test_rans_temperature_training.py tests/test_rans_sampling.py tests/test_rans_v11_engine.py -q
```

Expected: all pass (including `test_rans_sampling.py:172`'s `(6, 64, 3)` default shape).

#### Task 1.4 — benchmark the step cost at 1024 (nothing else running)

```bash
cd /Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training
/usr/bin/time -l .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_slab1024_bench --max-iters 30 --points-per-slab 1024 \
  --device mps --no-terminal-images > outputs/bench_slab1024.log 2>&1
grep -E "network:|peak memory footprint| s/step" outputs/bench_slab1024.log | tail -5
```

Baseline (v11, M = 256, `--max-iters 30`): 1.97 s/step coarse, 3.30 / 3.15 s/step fine on M1 Pro
(~1.42 s/step fine on M5), peak footprint 21.37 GB.

Decision: adopt 1024 if fine steps increase by **<= +10 %** and peak footprint stays **<= 26 GB**;
otherwise use 512 in Phase 6 and re-run this task at 512. Delete the benchmark directory
afterwards: `rm -rf outputs/$(date +%Y-%m-%d)/rans_v11_slab1024_bench`.

#### Task 1.5 — commit

```bash
.venv/bin/python -m ruff format training/train_rans_temperature.py tests/test_rans_temperature_training.py
.venv/bin/python -m ruff check training/train_rans_temperature.py --select E4,E7,E9,F
.venv/bin/python -m pytest tests/test_rans_temperature_training.py tests/test_rans_sampling.py -q
```

`.hermes/scratch/commit_points_per_slab.txt`:

```
feat(thermal): --points-per-slab flag and per-row slab sampling

The slab flux is a sampled plane mean redrawn every step (make_batch ->
sample_slab_planes), M = points_per_slab per plane per mu vector, so L_slab_flux
carries a (A~/q_ref)^2 sigma^2 / M floor: measured on the 36 000-step v11
checkpoint (task 0.2 table: M = 256 -> 1024 unscaled mean <paste>, exact 100 %
full-plane census <paste>), which is why the term held 39 % of the weighted
objective at 36 000 and rose.

sample_slab_planes(..., rows=batch_mu) draws one block of per_plane points per
parameter vector without replacement (FPC = 0.876 throat / 0.893 mid-room at
M = 1024, a 10.7-12.4 % variance reduction below with-replacement) and prevents
M > N / batch_mu (e.g. M = 2048 at 8 rows: 16 384 > 8 261 throat nodes, or coarse
grids) from falling back to with-replacement.

Default stays 256 (gen-1 configs reproduce). Benchmark at 1024: <numbers>.
```

```bash
git add training/train_rans_temperature.py tests/test_rans_temperature_training.py
git commit -F .hermes/scratch/commit_points_per_slab.txt
```

---

### Phase 2 — the two sampler corners and the isothermal Sobol threshold

#### Task 2.1 — write the failing test and amend the isothermal assertion

Append to `tests/test_rans_temperature_training.py`:

```python
def test_sample_parameters_covers_all_open_low_speed_and_partial_open_rows():
    """36 000 steps x 8: the run drew 0 all-open vectors with max mu <= 0.1 and 0 with 3-5 open."""
    for seed in range(50):
        params = sample_parameters(8, np.random.default_rng(seed))
        mu = params[:, :6]
        all_open = (mu > 0.0).all(axis=1)
        low_candidates = mu[all_open & (mu.max(axis=1) <= 0.35)]
        assert len(low_candidates) >= 1, seed
        # the low-speed row is correlated: all six windows sit within the 0.75-1.25 spread band
        assert any(
            row.max() / row.min() <= 1.25 / 0.75 + 1e-9 for row in low_candidates
        ), seed
        counts = (mu > 0.0).sum(axis=1)
        partial = (counts >= 2) & (counts <= 5)
        assert partial.any(), seed
        # any(...) across matching rows: sparse[0] (buoyant, 0.03-0.15) can also draw 2 windows
        assert any(row[row > 0].min() >= 0.15 for row in mu[partial]), seed
```

and amend `tests/test_equation_fixes.py::test_sample_parameters_includes_a_low_speed_buoyant_row`:
its last lines assert an open isothermal row at `n = 8`, which only the isothermal Sobol row
provided. Replace

```python
    params = module.sample_parameters(8, np.random.default_rng(0))
    open_rows = params[:, :6].sum(axis=1) > 0.0
    isothermal = params[:, 6] == params[:, 7]
    assert (open_rows & isothermal).any()
```

with

```python
    # at the eight-vector budget the two Sobol rows must both be non-isothermal (n_sobol = 2 <
    # OPEN_ISOTHERMAL_MIN_SOBOL_ROWS = 4), so the open isothermal anchor is asserted at the large
    # budget where it exists -- A12 is structural, the anchor is coverage, not a gate
    params = module.sample_parameters(2_000, np.random.default_rng(0))
    open_rows = params[:, :6].sum(axis=1) > 0.0
    isothermal = params[:, 6] == params[:, 7]
    assert (open_rows & isothermal).any()
```

Run:

```bash
.venv/bin/python -m pytest tests/test_rans_temperature_training.py -q -k all_open_low_speed
.venv/bin/python -m pytest tests/test_equation_fixes.py -q -k low_speed_buoyant
```

Expected: the first FAILS (`AssertionError: 0`); the second passes.

#### Task 2.2 — implement

In `training/train_rans_temperature.py`:

(a) constants (`:1370-1377`): after `LOW_SPEED_BUOYANT_WINDOW_COUNT_BOUNDS` add

```python
LOW_SPEED_OPEN_BASE_RANGE = (0.04, 0.30)
LOW_SPEED_OPEN_SPREAD = (0.75, 1.25)  # per-window factor around the row's base speed
LOW_SPEED_OPEN_MU_BOUNDS = (0.03, 0.35)  # clip after spreading, keeps the six windows in family
PARTIAL_OPEN_WINDOW_COUNT_BOUNDS = (2, 6)  # rng.integers -> 2, 3, 4 or 5 open windows
PARTIAL_OPEN_MU_RANGE = (0.15, 1.0)
```

and change

```python
OPEN_ISOTHERMAL_MIN_SOBOL_ROWS = 2
```

to

```python
# the isothermal Sobol anchor is only worth giving up a row for when there are rows to spare:
# at the eight-vector budget n_sobol = 2, and both Sobol rows must cover the box
OPEN_ISOTHERMAL_MIN_SOBOL_ROWS = 4
```

(b) `sample_parameters` budget arithmetic (`:1387-1394`):

```python
    n_sobol = int(round(0.70 * n))
    n_sparse = int(round(0.20 * n))
    n_anchor = n - n_sobol - n_sparse
    # dedicated rows at the eight-vector budget: the high-speed corner, the all-open low-speed
    # row and the partial-open row. Measured on the 36 000-step run (sample_parameters(8) x 36 000
    # draws): 0 all-open vectors with max mu <= 0.1, 7 at <= 0.2, 120 at <= 0.3, and 0 vectors
    # with 3, 4 or 5 open windows -- the corners the field sweep fails.
    n_high = 1 if n >= 4 else 0
    n_low_open = 1 if n >= 6 else 0
    n_partial = 1 if n >= 6 else 0
    if n >= 3:
        n_anchor = max(1, n_anchor)
        n_sparse = max(1, n_sparse)
        n_sobol = max(0, n - n_sparse - n_anchor - n_high - n_low_open - n_partial)
```

(c) the two new blocks, replacing the final `out = np.concatenate([sobol, sparse, anchor,
high])[:n]` (keep `high`'s own construction above it):

```python
    low_open = np.zeros((n_low_open, 8), dtype=np.float64)
    if n_low_open:
        base = rng.uniform(*LOW_SPEED_OPEN_BASE_RANGE, size=(n_low_open, 1))
        spread = rng.uniform(*LOW_SPEED_OPEN_SPREAD, size=(n_low_open, 6))
        low_open[:, :6] = np.clip(
            base * spread, LOW_SPEED_OPEN_MU_BOUNDS[0], LOW_SPEED_OPEN_MU_BOUNDS[1]
        )
        low_open[:, 6:8] = rng.random((n_low_open, 2))

    partial = np.zeros((n_partial, 8), dtype=np.float64)
    for row in range(n_partial):
        count = int(rng.integers(*PARTIAL_OPEN_WINDOW_COUNT_BOUNDS))
        chosen = rng.choice(6, size=count, replace=False)
        partial[row, chosen] = rng.uniform(*PARTIAL_OPEN_MU_RANGE, size=count)
        partial[row, 6:8] = rng.random(2)

    out = np.concatenate([sobol, sparse, anchor, low_open, partial, high])[:n]
```

(d) docstring first paragraph:

```
    At eight vectors a step: two Sobol rows over the box (non-isothermal since
    OPEN_ISOTHERMAL_MIN_SOBOL_ROWS = 4); a sparse row (one window at 0.2-1.0) and a low-speed
    buoyant row (one to two windows at 0.03-0.15); the all-closed isothermal anchor; the
    all-open high-speed corner (0.80-1.00); one all-open low-speed row (a shared base in 0.04-0.30
    times a per-window factor in 0.75-1.25, clipped to 0.03-0.35: P(max mu <= 0.10) = 17.4 %);
    one partial-open row (2-5 windows, 0.15-1.0).
```

Run:

```bash
.venv/bin/python -m pytest tests/test_rans_temperature_training.py tests/test_equation_fixes.py tests/test_rans_audit_fixes.py -q
```

Expected: all pass (across all 50 seeds, plus anchor, single-window and low-speed-buoyant tests).

#### Task 2.3 — support table with the shipped sampler

```bash
PYTHONPATH=. .venv/bin/python - <<'EOF'
import collections
import numpy as np
from training.train_rans_temperature import sample_parameters

rng = np.random.default_rng(0)
a = np.concatenate([sample_parameters(8, rng)[:, :6] for _ in range(36000)])
all_open = (a > 0).all(axis=1)
print("open-count histogram:", dict(sorted(collections.Counter((a > 0).sum(axis=1).tolist()).items())))
for thr in (0.1, 0.2, 0.25, 0.3, 0.35):
    m = all_open & (a.max(axis=1) <= thr)
    print(f"all six open, max mu <= {thr}: {int(m.sum())} draws ({100 * m.mean():.4f}%)")
EOF
```

Expected: buckets 0, 1, 2, 3, 4, 5, 6 all populated, and `all six open, max mu <= 0.1` in the
thousands (~2.2 % of all draws, ~6 200 in 36k steps / ~2 800 in 16k steps). Paste into the commit
body.

#### Task 2.4 — commit

```bash
.venv/bin/python -m ruff format training/train_rans_temperature.py tests/test_rans_temperature_training.py tests/test_equation_fixes.py
.venv/bin/python -m ruff check training/train_rans_temperature.py --select E4,E7,E9,F
.venv/bin/python -m pytest tests/test_rans_temperature_training.py tests/test_equation_fixes.py -q
```

`.hermes/scratch/commit_sampler_rows.txt`:

```
fix(thermal): sample the all-open low-speed and 2-5 window corners

sample_parameters(8) x 36 000 draws (seed 0) gave 0 all-open vectors with max mu
<= 0.1, 7 at <= 0.2, 120 at <= 0.3, 0 two-window draws above mu 0.15, and no 3, 4
or 5 open windows: a shut window is a measure-zero event for Sobol, so it only
comes from the sparse rows and the anchor. The field sweep fails exactly there
(all_open mu 0.1: delivery 0.715, door/win 1.349, A4 1.309; half_open: A4 1.258).

Two of the four Sobol rows become a correlated all-open row (base U(0.04, 0.30) x
per-window U(0.75, 1.25), clipped 0.03-0.35; P(max <= 0.10) = 17.4 % measured) and
a 2-5 window partial row (0.15-1.0). OPEN_ISOTHERMAL_MIN_SOBOL_ROWS 2 -> 4 so the
two remaining Sobol rows both cover the box; the open isothermal anchor test moves
to n = 2000 (A12 is structural). Support after: <table>.
```

```bash
git add training/train_rans_temperature.py tests/test_rans_temperature_training.py tests/test_equation_fixes.py
git commit -F .hermes/scratch/commit_sampler_rows.txt
```

---

### Phase 3 — low-speed scaling of the window and mass-balance residuals

#### Task 3.1 — rename the helper and its constant, fix the stale fixture

```bash
grep -rn "continuity_velocity_scale\|CONTINUITY_SCALE_FLOOR" training/ tests/ scripts/ docs/
```

Rename `continuity_velocity_scale` -> `low_speed_velocity_scale` and `CONTINUITY_SCALE_FLOOR` ->
`LOW_SPEED_SCALE_FLOOR` at every site, and add the three new floors next to it:

```python
LOW_SPEED_SCALE_FLOOR = 0.10  # max 5x residual (25x squared) boost at low mu
LOW_SPEED_SHUT_FLOOR = 0.05  # shut-pane divisor floor on mu_mean: max 10x residual / 100x squared
Q_RATIO_FLOOR = 0.08  # flux/door_flux divisor floor on q_in/q_ref (6.25x residual, 39x squared)
Q_RATIO_FLOOR_SLAB = 0.15  # slab divisor floor: gentler, its MC floor scales as 1/scale^2
```

Helper docstring:

```python
def low_speed_velocity_scale(features: torch.Tensor) -> torch.Tensor:
    """(N, 1) detached per-row speed scale normalized to 1.0 at mu=0.5 and mu=0.

    Divides the continuity residual and the open-window rows of the velocity window residual: a
    residual linear in mu would otherwise cost (mu/0.5)^2 times less at low speed (1/25 at
    mu = 0.1). Kept as the single mu_max-based scale; the shut-pane rows use mu_mean instead
    (window_velocity_scale).
    """
```

and fix the stale 12-column fixture in `tests/test_equation_fixes.py`:

```python
def test_low_speed_velocity_scale_is_normalized_and_guarded():
    module = train_rans_temperature
    features = torch.zeros((6, 11), dtype=torch.float64)
    features[0, 3:9] = 0.5
    features[1, 3:9] = 0.0
    features[2, 3:9] = 1.0
    features[3, 3:9] = 0.1
    features[4, 3] = 0.05
    features[5, 3:9] = 0.25
    scale = module.low_speed_velocity_scale(features)
    expected = torch.tensor([1.0, 1.0, 2.0, 0.2, 0.2, 0.5], dtype=torch.float64).reshape(-1, 1)
    assert torch.allclose(scale, expected)
    assert not scale.requires_grad
```

Verify (behaviour preserving):

```bash
.venv/bin/python -m pytest tests/test_equation_fixes.py tests/test_rans_v11_engine.py -q
grep -rn "continuity_velocity_scale\|CONTINUITY_SCALE_FLOOR" training/ tests/ scripts/ docs/ || echo "no stale name"
```

Expected: all pass, then `no stale name`.

#### Task 3.2 — the two new helpers and their unit tests

Append to `tests/test_equation_fixes.py` first (RED):

```python
def test_window_velocity_scale_splits_open_and_shut_rows():
    module = train_rans_temperature
    features = torch.zeros((5, 11), dtype=torch.float64)
    features[0, 3] = 0.3  # one window open at 0.3 -> mu_max 0.3, mu_mean 0.05
    features[1, 3] = 1.0  # one fully open window -> mu_max 1.0, mu_mean 1/6
    features[2, 3:9] = 0.0  # the all-shut anchor -> guarded to 1.0
    features[3, 3], features[3, 4] = 0.3, 0.1  # two open -> mu_max 0.3, mu_mean 0.4/6
    features[4, 3] = 0.06  # below BOTH floors -> mu_max 0.06->0.10, mu_mean 0.01->0.05
    open_rows = module.window_velocity_scale(
        features,
        torch.tensor([[0.3], [1.0], [0.0], [0.3], [0.06]], dtype=torch.float64),
    )
    shut_rows = module.window_velocity_scale(
        features, torch.zeros((5, 1), dtype=torch.float64)
    )
    assert abs(float(open_rows[0]) - 0.3 / 0.5) < 1e-12
    assert abs(float(open_rows[1]) - 1.0 / 0.5) < 1e-12
    assert abs(float(open_rows[4]) - 0.10 / 0.5) < 1e-12  # clamped to LOW_SPEED_SCALE_FLOOR
    assert abs(float(shut_rows[0]) - 0.05 / 0.5) < 1e-12
    assert abs(float(shut_rows[3]) - (0.4 / 6) / 0.5) < 1e-12
    assert abs(float(shut_rows[4]) - 0.05 / 0.5) < 1e-12  # clamped to LOW_SPEED_SHUT_FLOOR
    assert torch.allclose(shut_rows[2], torch.ones(1, dtype=torch.float64))
    assert not open_rows.requires_grad and not shut_rows.requires_grad


def test_mass_balance_scale_is_the_relative_inflow_with_floors():
    module = train_rans_temperature
    q_ratio = torch.tensor([0.5, 0.1, 0.05, 0.0], dtype=torch.float64)
    active = torch.tensor([True, True, True, False])
    flux = module.mass_balance_scale(q_ratio, active, module.Q_RATIO_FLOOR)
    slab = module.mass_balance_scale(q_ratio, active, module.Q_RATIO_FLOOR_SLAB)
    assert torch.allclose(
        flux, torch.tensor([1.0, 0.2, 0.16, 1.0], dtype=torch.float64), atol=1e-12
    )
    assert torch.allclose(
        slab, torch.tensor([1.0, 0.3, 0.3, 1.0], dtype=torch.float64), atol=1e-12
    )
```

Verify RED:

```bash
.venv/bin/python -m pytest tests/test_equation_fixes.py -q -k "window_velocity_scale or mass_balance_scale"
```

Then add to `training/train_rans_temperature.py` next to `low_speed_velocity_scale` (after `:3602`):

```python
def window_velocity_scale(features: torch.Tensor, drive: torch.Tensor) -> torch.Tensor:
    """(N, 1) detached divisor for the velocity window residual, split open / shut.

    An open-window row divides by ``low_speed_velocity_scale`` (mu_max). A shut-window row divides
    by ``clamp(mu_mean, LOW_SPEED_SHUT_FLOOR) / 0.5``: the leak the field sweep measures is
    ``sum(|q_shut|) / Q_imp`` and ``Q_imp`` is proportional to ``sum_k mu_k = 6 * mu_mean``, so
    mu_mean is the scale that makes the residual a relative leak. On a single-window row at
    mu <= 0.3 that is a 10x residual (100x squared) on the five shut panes; the mu = 0 anchor is
    guarded to 1.0.
    """
    mu_max = features[:, 3:9].amax(dim=1, keepdim=True)
    mu_mean = features[:, 3:9].mean(dim=1, keepdim=True)
    shut = torch.clamp(mu_mean, min=LOW_SPEED_SHUT_FLOOR) / MOMENTUM_FORCE_SCALE_REF_MU
    scale = torch.where(drive.reshape(-1, 1) > 0.0, low_speed_velocity_scale(features), shut)
    return torch.where(mu_max > 0.0, scale, torch.ones_like(scale)).detach()


def mass_balance_scale(
    q_ratio: torch.Tensor, active: torch.Tensor, floor: float
) -> torch.Tensor:
    """(B,) detached per-row divisor for the mass-balance residuals: clamp(q_in/q_ref, floor)/0.5.

    ``q_ratio`` is the row's imposed inflow as a fraction of the six-fully-open plug inflow, so
    dividing ``flux``, ``door_flux`` and ``slab_flux`` by it turns each into the relative imbalance
    the audit's A1/A9/A7 report; without it a mu = 0.1 row is worth (0.1/0.5)^2 = 1/25 of a
    mu = 0.5 one. ``active`` false (every window shut) returns 1.0: there is no inflow to divide by.
    """
    ratio = torch.clamp(q_ratio.detach(), min=float(floor)) / MOMENTUM_FORCE_SCALE_REF_MU
    return torch.where(active, ratio, torch.ones_like(ratio))
```

#### Task 3.3 — apply the divisors in `boundary_residuals`

First update `tests/test_rans_v11_engine.py::test_a_fused_boundary_pass_reproduces_the_separate_window_and_wall_residuals`
(add `window_velocity_scale` to imports and replace `expected = window_residual(...)` so it fails
RED before `boundary_residuals` is edited):

```python
    drive_rows = mu_rows.gather(1, index.reshape(-1, 1))
    expected = window_residual(
        win_field,
        index,
        mu_rows,
        frame,
        batch.inward[index],
        scales.u_max / scales.u_ref,
    ) / window_velocity_scale(batch.windows.reshape(-1, FEATURE_DIM), drive_rows)
```

Now edit `boundary_residuals` (`:3719`):

(a) move `drive`'s line above `residuals["windows"]` and divide:

```python
    drive = mu_rows.gather(1, window_index.reshape(-1, 1))
    residuals["windows"] = window_residual(
        window_field,
        window_index,
        mu_rows,
        frame,
        batch.inward[window_index],
        scales.u_max / scales.u_ref,
    ) / window_velocity_scale(window_rows, drive)
```

and remove the duplicated `drive = mu_rows.gather(1, window_index.reshape(-1, 1))` a few lines
below (keeping `win_t_weights` using `drive`).

(b) after `q_in, q_ref = window_inflow(batch, scales, frame)` (`:3830`):

```python
    active = batch.mu.amax(dim=1) > 0.0
    q_ratio = q_in / float(q_ref)
    flux_scale = mass_balance_scale(q_ratio, active, Q_RATIO_FLOOR).reshape(-1, 1)
    slab_scale = mass_balance_scale(q_ratio, active, Q_RATIO_FLOOR_SLAB).reshape(1, -1)
```

and divide the three mass residuals by their scales:
- `residuals["flux"] = flux_residual(...) / flux_scale`
- `residuals["door_flux"] = door_throughflow(...) / flux_scale`
- `residuals["slab_flux"] = slab_flux_residual(...) / slab_scale`

Run:

```bash
.venv/bin/python -m pytest tests/test_rans_v11_engine.py tests/test_equation_fixes.py tests/test_rans_temperature_training.py -q
```

Expected: all pass.

#### Task 3.4 — commit

```bash
.venv/bin/python -m ruff format training/train_rans_temperature.py tests/test_rans_v11_engine.py tests/test_equation_fixes.py
.venv/bin/python -m ruff check training/train_rans_temperature.py --select E4,E7,E9,F
```

`.hermes/scratch/commit_low_speed_scaling.txt`:

```
fix(thermal): low-speed divisors on the window and mass-balance residuals

The velocity window residual was raw, so the same relative delivery error costs
(mu/0.5)^2 less at low speed; L_flux, L_door_flux and L_slab_flux were normalised
by the fixed q_ref, so a mu = 0.1 row carried 1/25 of the weight of a mu = 0.5 one.
Measured on the 36 000-step field, the sweep fails exactly there: all_open mu 0.1
delivery 0.715 / door-win 1.349 / A4 1.309; single_window2 mu 0.3 collective shut
inflow 17.5 %.

- windows: open rows / clamp(mu_max, 0.10)/0.5 (low_speed_velocity_scale, renamed
  from continuity_velocity_scale; CONTINUITY_SCALE_FLOOR -> LOW_SPEED_SCALE_FLOOR);
  shut rows / clamp(mu_mean, 0.05)/0.5 (window_velocity_scale) -- mu_mean because
  Q_imp ~ sum(mu) = 6 mu_mean: 100x squared on the five shut panes of a
  single-window <= 0.3 row. balanced_window_weights stays out of windows (it would
  split the squared residual 50/50 open/shut, lowering the shut share; Q2: open
  X %, shut Y %).
- flux, door_flux / clamp(q_in/q_ref, 0.08)/0.5; slab_flux / clamp(q_in/q_ref, 0.15)/0.5
  (mass_balance_scale). The slab floor is gentler because its MC noise floor scales
  as 1/scale^2 (Phase 0 Q1 table).
- Fixes the stale 12-column fixture of the velocity-scale test.

L_windows / L_flux / L_door_flux / L_slab_flux are not directly comparable with
gen-1 unscaled logs from here on. Balancer floors are unchanged.
```

```bash
git add training/train_rans_temperature.py tests/test_rans_v11_engine.py tests/test_equation_fixes.py
git commit -F .hermes/scratch/commit_low_speed_scaling.txt
```

---

### Phase 4 — `Stage.rar`, `Stage.eta_min`, `--fine-only`, and the `--resume` schedule guard

#### Task 4.1 — write the failing tests

Append to `tests/test_rans_temperature_training.py`:

```python
def test_the_default_plan_keeps_rar_off_the_coarse_stage():
    stages = plan_stages(RunConfig())
    assert [stage.label for stage in stages] == [
        "coarse spin-up",
        "fine resolution",
        "fine polish",
    ]
    assert [stage.rar for stage in stages] == [False, True, True]
    assert all(stage.eta_min is None for stage in stages)


def test_plan_stages_fine_only_skips_the_coarse_spin_up():
    cfg = parse_args(
        [
            "--fine-only",
            "--lr",
            "3e-4",
            "--lr-stage3",
            "1.2e-4",
            "--stage-fine",
            "8000",
            "--stage-polish",
            "8000",
        ]
    )
    stages = plan_stages(cfg)
    assert [stage.label for stage in stages] == ["fine warm-start", "fine polish"]
    assert [stage.iterations for stage in stages] == [8000, 8000]
    assert [stage.lr for stage in stages] == [3e-4, 1.2e-4]
    assert [stage.rar for stage in stages] == [True, True]
    assert [round(stage.eta_min, 12) for stage in stages] == [3e-5, 2.5e-5]
    assert all(stage.points.n_interior == 8800 for stage in stages)
    assert all(stage.points.n_per_slab == 256 for stage in stages)
    # a tiny --lr clamps eta_min <= lr so the cosine never ramps upward
    tiny = plan_stages(parse_args(["--fine-only", "--lr", "1e-5"]))
    assert all(stage.eta_min <= stage.lr for stage in tiny)
    assert [stage.iterations for stage in plan_stages(parse_args(["--fine-only", "--smoke"]))] == [
        10,
        10,
    ]


def test_max_iters_notice_counts_two_stages_when_fine_only():
    from training.train_rans_temperature import max_iters_notice

    notice = max_iters_notice(RunConfig(max_iters=2000, fine_only=True))
    assert notice is not None
    assert "2 x 2000 = 4000" in notice
    assert "12000/12000" in notice


def test_audit_every_flag_overrides_the_cadence():
    assert parse_args([]).audit_every == 10_000
    assert parse_args(["--audit-every", "8000"]).audit_every == 8_000
    assert parse_args(["--smoke", "--audit-every", "8000"]).audit_every == 40


def test_validate_resume_schedule_rejects_fine_only_mismatch():
    from training.train_rans_temperature import validate_resume_schedule

    validate_resume_schedule(RunConfig(fine_only=True), {"fine_only": True})
    validate_resume_schedule(RunConfig(fine_only=False), {})
    with pytest.raises(ValueError, match="--fine-only"):
        validate_resume_schedule(RunConfig(fine_only=False), {"fine_only": True})
    with pytest.raises(ValueError, match="--fine-only"):
        validate_resume_schedule(RunConfig(fine_only=True), {"fine_only": False})
```

*(Ensure `pytest` is imported in `tests/test_rans_temperature_training.py`; it already is at the top of that test file.)*

Run:

```bash
.venv/bin/python -m pytest tests/test_rans_temperature_training.py -q -k "rar_off or fine_only or audit_every_flag or validate_resume_schedule"
```

Expected: 5 failures (RED).

#### Task 4.2 — `Stage.rar`, `Stage.eta_min`, the RAR gate and the scheduler

(a) `Stage` (`:3095-3105`) — both fields last, with defaults:

```python
    nu_floor: float = (
        0.0  # dimensionless floor on the laminar part; 0.0 is the unmodified PDE
    )
    rar: bool = True  # residual-based refinement refresh inside this stage
    eta_min: float | None = None  # cosine floor; None -> 5 % of lr (the from-scratch default)
```

(b) the loop gate (`:5909`):

```python
            if stage.rar and cfg.rar_every > 0 and step % cfg.rar_every == 0:
```

(c) the scheduler (`:5842-5844`):

```python
        eta_min = stage.lr * 0.05 if stage.eta_min is None else float(stage.eta_min)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=max(1, stage.iterations), eta_min=eta_min
        )
```

(d) the `rar_every` comment (`:165-167`):

```python
    # RAR: on every stage whose Stage.rar is True (stages 2 and 3 by default, both fine stages of a
    # --fine-only run; never the coarse spin-up). 1 000 on the stage-local step gives 12 refreshes
    # per 12k fine stage (8 per 8k stage).
```

#### Task 4.3 — `RunConfig.fine_only`, flags, `plan_stages`, `max_iters_notice`, and `validate_resume_schedule`

(a) `RunConfig`, after the three stage lengths (`:159-161`):

```python
    # --fine-only: two fine stages with RAR and no coarse spin-up (the warm-start schedule).
    # Lengths come from stage_fine and stage_polish, rates from lr and lr_stage3.
    fine_only: bool = False
```

(b) module constants next to `FLOOR_*` (`:49-60`):

```python
FINE_ONLY_ETA_FLOORS = (3e-5, 2.5e-5)
"""Cosine floors for the two --fine-only stages: 3e-4 -> 3e-5 and 1.2e-4 -> 2.5e-5. The default
5 % of the stage rate would take the second stage to 6e-6, the dead tail gen 1 ended in."""
```

(c) `plan_stages` (`:4012-4043`):

```python
def plan_stages(cfg: RunConfig) -> List[Stage]:
    """The steady stages: coarse spin-up, fine resolution, fine polish -- or two fine stages.

    Default (``fine_only=False``):
      stage 1  ``stage_coarse`` steps at ``lr_stage1``  COARSE  no RAR
      stage 2  ``stage_fine``   steps at ``lr``         FINE    RAR
      stage 3  ``stage_polish`` steps at ``lr_stage3``  FINE    RAR
      every stage's cosine ends at 5 % of its rate (``eta_min=None``).
    Warm start (``fine_only=True``, ``--fine-only``): no coarse spin-up; two fine stages with RAR,
    ``stage_fine`` at ``lr`` (cosine floor 3e-5) and ``stage_polish`` at ``lr_stage3`` (floor
    2.5e-5), clamped to ``<= stage.lr``. A warm start starts from a developed field: the coarse
    budget has nothing to spin up and the 8e-4 opening rate is 8x the rate the field converged at.

    All stages train the same steady PDE on the same parameter distribution: there is no time
    window, no replay and no stage branch anywhere in the forward pass. Every stage is
    ``parameterised=True``.
    """
    coarse, fine = stage_points(cfg)
    if cfg.fine_only:
        labels = ["fine warm-start", "fine polish"]
        lengths = [cfg.stage_fine, cfg.stage_polish]
        lrs = [cfg.lr, cfg.lr_stage3]
        points = [fine, fine]
        uses_rar = [True, True]
        eta_mins: List[float | None] = [
            min(cfg.lr, max(cfg.lr * 0.05, FINE_ONLY_ETA_FLOORS[0])),
            min(cfg.lr_stage3, max(cfg.lr_stage3 * 0.05, FINE_ONLY_ETA_FLOORS[1])),
        ]
    else:
        labels = ["coarse spin-up", "fine resolution", "fine polish"]
        lengths = [cfg.stage_coarse, cfg.stage_fine, cfg.stage_polish]
        lrs = [cfg.lr_stage1, cfg.lr, cfg.lr_stage3]
        points = [coarse, fine, fine]
        uses_rar = [False, True, True]
        eta_mins = [None, None, None]
    if cfg.max_iters > 0:
        lengths = [cfg.max_iters] * len(labels)
    return [
        Stage(
            label=label,
            iterations=int(length),
            lr=float(lr),
            parameterised=True,
            points=budget,
            rar=use_rar,
            eta_min=eta_min,
            nu_floor=float(cfg.nu_floor),
        )
        for label, length, lr, budget, use_rar, eta_min in zip(
            labels, lengths, lrs, points, uses_rar, eta_mins
        )
    ]
```

(d) `max_iters_notice` and `validate_resume_schedule` (`:4046-4060`):

```python
def max_iters_notice(cfg: RunConfig) -> str | None:
    """Warning text when ``max_iters`` overrides every stage length, else None."""
    if cfg.max_iters <= 0:
        return None
    planned = (
        (cfg.stage_fine, cfg.stage_polish)
        if cfg.fine_only
        else (cfg.stage_coarse, cfg.stage_fine, cfg.stage_polish)
    )
    return (
        f"--max-iters {cfg.max_iters} overrides every stage length: this run is "
        f"{len(planned)} x {cfg.max_iters} = {len(planned) * cfg.max_iters} steps, not the "
        f"configured {'/'.join(str(value) for value in planned)} = {sum(planned)} schedule"
    )


def validate_resume_schedule(cfg: RunConfig, saved_config: Mapping[str, object]) -> None:
    """Refuse --resume when fine_only disagrees between the checkpoint and the CLI.

    main() builds plan_stages(cfg) from the CLI before loading the checkpoint: resuming a finished
    2-stage --fine-only run (stage_index = 2) without --fine-only would plan 3 stages and run an
    unplanned 12 000-step Stage 3, while resuming an interrupted --fine-only Stage 1 without
    --fine-only would drop into coarse spin-up at 8e-4.
    """
    saved_fine_only = bool(saved_config.get("fine_only", False))
    if saved_fine_only != bool(cfg.fine_only):
        flag_hint = "pass --fine-only" if saved_fine_only else "omit --fine-only"
        raise ValueError(
            f"checkpoint has fine_only={saved_fine_only} while this command has "
            f"fine_only={cfg.fine_only}; {flag_hint} when resuming this run."
        )
```

and call `validate_resume_schedule` right in `main()` where `cfg.resume` is already inspected for
`saved_date` (`:5465`):

```python
    saved_date = ""
    if cfg.resume and Path(cfg.resume).exists():
        saved_cfg = (
            torch.load(Path(cfg.resume), map_location="cpu", weights_only=False)
            .get("config", {})
        )
        validate_resume_schedule(cfg, saved_cfg)
        saved_date = str(saved_cfg.get("run_date", ""))
```

(e) `parse_args` — add the flags right after `--lr` (updating `--lr`'s help text to note
"`--lr-stage1`/`--lr-stage3` override `--lr`"), and apply the overrides right after
`if args.lr is not None:` and **before** `if args.smoke:`:

```python
    parser.add_argument(
        "--lr-stage1", type=float, default=None, help="first stage rate (default 8e-4)"
    )
    parser.add_argument(
        "--lr-stage3", type=float, default=None, help="last stage rate (default 8e-5)"
    )
    parser.add_argument("--stage-coarse", type=int, default=None)
    parser.add_argument("--stage-fine", type=int, default=None)
    parser.add_argument("--stage-polish", type=int, default=None)
    parser.add_argument(
        "--audit-every",
        type=int,
        default=None,
        help="audit cadence in steps (default 10000; 8000 aligns it with 8k stages)",
    )
    parser.add_argument(
        "--fine-only",
        action="store_true",
        help="two fine stages with RAR, no coarse spin-up (the warm-start schedule)",
    )
```

```python
    if args.lr_stage1 is not None:
        cfg = replace(cfg, lr_stage1=float(args.lr_stage1))
    if args.lr_stage3 is not None:
        cfg = replace(cfg, lr_stage3=float(args.lr_stage3))
    if args.audit_every is not None:
        cfg = replace(cfg, audit_every=max(0, int(args.audit_every)))
    for key, value in (
        ("stage_coarse", args.stage_coarse),
        ("stage_fine", args.stage_fine),
        ("stage_polish", args.stage_polish),
    ):
        if value is not None:
            cfg = replace(cfg, **{key: max(1, int(value))})
    if args.fine_only:
        cfg = replace(cfg, fine_only=True)
```

Run:

```bash
.venv/bin/python -m pytest tests/test_rans_temperature_training.py tests/test_rans_artefacts.py tests/test_rans_gates.py -q
```

Expected: all pass.

#### Task 4.4 — smoke run of `--fine-only` AND evaluator compatibility check

```bash
cd /Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training
.venv/bin/python training/train_rans_temperature.py --smoke --fine-only --tag smoke_fine_only \
  --device cpu --no-terminal-images 2>&1 | grep -E "Stage [0-9]|RAR refresh" | head -6
.venv/bin/python - <<'EOF'
import glob, torch
path = sorted(glob.glob("outputs/*/smoke_fine_only/model_final.pth"))[-1]
p = torch.load(path, map_location="cpu", weights_only=False)
print(path, "iteration", p["iteration"], "stage_index", p["stage_index"], "fine_only", p["config"]["fine_only"])
EOF
PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py \
  outputs/$(date +%Y-%m-%d)/smoke_fine_only/model_final.pth --device cpu > /tmp/smoke_eval.log 2>&1 || true
tail -5 /tmp/smoke_eval.log
rm -rf outputs/$(date +%Y-%m-%d)/smoke_fine_only outputs/evals/$(date +%Y-%m-%d)_smoke_fine_only /tmp/smoke_eval.log
```

Expected:
- Two stage lines (`Stage 1 fine warm-start | .../10`, `Stage 2 fine polish | .../10`), an
  `RAR refresh at ...` line inside Stage 1, no `Stage 3`; `iteration 20 stage_index 2 fine_only True`.
- `scripts/eval_rans_thermal.py` completes its table and exits cleanly (exit 1 `GATES_FAILED` on an
  untrained 20-step smoke model is expected; **no Python traceback / `IndexError` on 2 stages**). If
  `eval_rans_thermal.py` indexes `plan_stages(cfg)[2]` instead of `[-1]`, fix that index to `[-1]`
  before proceeding.

#### Task 4.5 — commit

```bash
.venv/bin/python -m ruff format training/train_rans_temperature.py tests/test_rans_temperature_training.py
.venv/bin/python -m ruff check training/train_rans_temperature.py --select E4,E7,E9,F
.venv/bin/python -m pytest tests/test_rans_temperature_training.py -q
```

`.hermes/scratch/commit_fine_only_schedule.txt`:

```
feat(thermal): Stage.rar, Stage.eta_min, --fine-only and per-stage length/lr/audit flags

A warm start starts from a developed field: the coarse spin-up (5 280 points, no
RAR, lr 8e-4 = 8x the rate the field converged at) has nothing to spin up, and
gen 1's stage 3 (12 000 steps, lr 8e-5, 4.75 h) produced no trend in any term. The
schedule a warm start needs -- two fine stages with RAR at 3e-4 and 1.2e-4 -- could
not be expressed: --lr sets all three rates equal, --max-iters sets all lengths
equal, and the cosine always ends at 5 % (3e-4 -> 1.5e-5, 1.2e-4 -> 6e-6, below the
4e-5 productive band).

Stage.rar replaces the index >= 1 RAR gate; Stage.eta_min sets the cosine floor
(default None -> 5 %, clamped <= stage.lr); --fine-only plans two fine stages with
floors 3e-5 and 2.5e-5 (FINE_ONLY_ETA_FLOORS); --stage-coarse/--stage-fine/
--stage-polish, --lr-stage1/--lr-stage3 and --audit-every expose the existing
config fields; validate_resume_schedule refuses --resume when fine_only mismatches
the checkpoint.
```

```bash
git add training/train_rans_temperature.py tests/test_rans_temperature_training.py
git commit -F .hermes/scratch/commit_fine_only_schedule.txt
```

---

### Phase 5 — model docs (builder + committed HTML, one commit)

#### Task 5.1 — update `docs/build_model_docs.py`

(a) the "the three steady stages" block (`:1124-1137`) becomes:

```python
            (
                "the steady stages",
                (
                    "stage 1: 12 000 steps at 8 &times; 10<sup>&minus;4</sup>, coarse budget "
                    "(5 280 interior points, no refinement); stage 2: 12 000 steps at "
                    "3 &times; 10<sup>&minus;4</sup>, full budget (8 800 interior points) with a "
                    "residual-based refinement refresh every 1 000 steps; stage 3: 12 000 steps at "
                    "8 &times; 10<sup>&minus;5</sup>, full budget with the same refresh. Each "
                    "cosine ends at 5 % of its stage rate unless <code>Stage.eta_min</code> sets a "
                    "floor. <code>--fine-only</code> drops the coarse stage and runs two fine "
                    "stages with refinement (<code>--stage-fine</code> and "
                    "<code>--stage-polish</code> steps at <code>--lr</code> and "
                    "<code>--lr-stage3</code>, cosine floors 3 &times; 10<sup>&minus;5</sup> and "
                    "2.5 &times; 10<sup>&minus;5</sup>), the schedule a warm start uses. All "
                    "stages train the same steady PDE on the same parameter distribution and "
                    "share one Adam; only the learning rate, the point budget and the balancer "
                    "are reset at a stage boundary."
                ),
            ),
```

(b) the "parameter sampling" block (`:1139-1143`) becomes:

```python
            (
                "parameter sampling",
                (
                    "every step draws eight parameter vectors: two from a scrambled Sobol set "
                    "(non-isothermal), a single-window row at 0.2-1.0, a low-speed buoyant row "
                    "(one to two windows at 0.03-0.15), one all-shut isothermal row, one "
                    "all-open high-speed corner (0.80-1.00), one all-open low-speed row (a shared "
                    "base in 0.04-0.30 times a per-window factor in 0.75-1.25, clipped to "
                    "0.03-0.35) and one partial-open row (two to five windows, 0.15-1.0), so the "
                    "closed-room limit, the single-window response, the low-speed all-open corner "
                    "and the partially open room are always supervised."
                ),
            ),
```

(c) append to the page's `limits` tuple (using HTML entities matching the rest of the builder):

```python
            (
                "The slab-flux planes are sampled, not integrated: <code>--points-per-slab</code> "
                "points per plane per parameter vector give the term a Monte Carlo floor of order "
                "(A~/q_ref)<sup>2</sup> &sigma;<sup>2</sup>/M, which the balancer then has to "
                "work around."
            ),
```

#### Task 5.2 — rebuild, verify, commit

```bash
cd /Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training
.venv/bin/python docs/build_model_docs.py
.venv/bin/python -m pytest tests/test_model_docs.py -q
git diff --stat docs/
```

Expected: `test_model_docs.py` passes; `git diff --stat docs/` shows `docs/build_model_docs.py`
and `docs/rans-thermal.html`.

`.hermes/scratch/commit_docs_v3.txt`:

```
docs(model): document the warm-start flags, sampler rows, low-speed scales and slab budget

Records --fine-only/--stage-*/--lr-stage*/--audit-every/--points-per-slab, Stage.rar
and Stage.eta_min, the two new sampler rows and isothermal-Sobol threshold, the
low-speed divisors on the window and mass-balance residuals, and the Var/M floor of
the sampled slab planes.
```

```bash
git add docs/build_model_docs.py docs/rans-thermal.html
git commit -F .hermes/scratch/commit_docs_v3.txt
```

---

### Phase 6 — the 4 000-step screen, then the 16 000-step run (no code)

#### Task 6.1 — final test/lint gate, then launch the screen

```bash
cd /Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training
.venv/bin/python -m ruff check training/train_rans_temperature.py tests/test_rans_temperature_training.py \
  tests/test_rans_v11_engine.py tests/test_equation_fixes.py --select E4,E7,E9,F
.venv/bin/python -m ruff format --check training/train_rans_temperature.py tests/test_rans_temperature_training.py \
  tests/test_rans_v11_engine.py tests/test_equation_fixes.py
.venv/bin/python -m pytest -q
```

Expected: **`343 passed`**, `0 failed` (`333` baseline + `10` new tests: `2` in Phase 1, `1` in
Phase 2, `2` in Phase 3, `5` in Phase 4). Do not start a 1.6 h run on a red tree.

Launch the screen:

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft1_calib --device mps --no-terminal-images \
  --warm-start outputs/2026-12-23/rans_temperature/model_final.pth \
  --fine-only --lr 3e-4 --lr-stage3 1.2e-4 \
  --max-iters 2000 --audit-every 2000 --points-per-slab 1024
```

*(Use `--points-per-slab 512` if Task 1.4 downgraded it, or `256` if Task 0.2 showed bias dominance.)*
Expected artefacts: `audit_002000.json` (end of Stage 1), `audit_004000.json` (end of Stage 2),
`model_stage1.pth`, `model_final.pth` (`stage_index 2`). Wall time: `4 000 x ~1.45 s ≈ 1.6 h`.

#### Task 6.2 — evaluate the screen

```bash
PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py \
  outputs/<date>/rans_v11_ft1_calib/model_final.pth --device cpu
```

Read the logged `slab` (`L_slab_flux`, scaled units) median over the last 10 log lines, and run
Task 0.1's unscaled `M = 1024` check on `rans_v11_ft1_calib/model_final.pth` if you want a direct
unscaled reading against Gen 1:

```bash
grep "Stage 1 fine warm-start" outputs/<date>/rans_v11_ft1_calib/launch.log | tail -5
grep "Stage 2 fine polish"     outputs/<date>/rans_v11_ft1_calib/launch.log | tail -10
```

Go/No-Go table (`L_slab_init_scaled` = Phase 0 Q1's scaled `M = 1024` mean on the parent
checkpoint under the Phase-2 sampler):

| metric | parent (`model_final.pth`) | 4k screen go gate | where |
| --- | ---: | --- | --- |
| `A4_divergence_ratio` at `mu = 0.7` | `0.6101` | **`<= 0.53` at 4 000 and lower than at 2 000** | `audit_002000.json`, `audit_004000.json` |
| `L_slab_flux` (scaled log median / unscaled probe at `M = 1024`) | `L_slab_init_scaled` (unscaled `~0.7–0.9e-3` at `1024`, `2.8e-3` at `256`) | **scaled `<= 0.85 * L_slab_init_scaled` and not rising** (or unscaled `M = 1024` **`< 1.0e-3`**) | `launch.log` / Phase 0 probe |
| `all_open_mu0.1` `win_over_imp` / `door_over_win` | `0.715` / `1.349` | **`>= 0.85`** / **`0.85–1.15`** | `summary.csv` |
| `single_window2_mu0.3` `shut_abs_ratio` | `17.48 %` | **`<= 11 %`** (target `<= 8 %`, `>= 37 %` drop on ~500 draws, on track for `<= 5 %` at 16k) | `summary.csv` |
| `half_open_mu0.6_024` `A4_divergence` | `1.258` | **`<= 0.90`** | `summary.csv` |
| `A1 / A9` | `0.984 / 0.977` | stay in **`0.95–1.05`** | `audit_004000.json` |
| `A2 / A3 / A11 / A12` | `0.0` | stay **exactly `0`** | `audit_004000.json` |
| `A14_thermal_response` | `0.1574` | **`>= 0.14`** | `audit_004000.json` |
| weighted share of `windows`, last CSV row | `10.4 %` | **`< 50 %`** (if `> 50 %` while `A4` is flat, lower `floor_continuity` and `floor_windows` together to `1.0`) | `loss_history.csv` |

Record the results in `docs/EVAL_<date>_RANS_V11_FT1_CALIB.md`. Any failed gate: stop and report
before launching Task 6.3.

#### Task 6.3 — launch the full 16 000-step fine warm start (only if screen is green)

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft1 --device mps --no-terminal-images \
  --warm-start outputs/2026-12-23/rans_temperature/model_final.pth \
  --fine-only --lr 3e-4 --lr-stage3 1.2e-4 \
  --stage-fine 8000 --stage-polish 8000 \
  --audit-every 8000 --points-per-slab 1024
```

Wall time: `16 000 x ~1.45 s ≈ 6.5 h`; audits written at `8 000` (end of Stage 1) and `16 000`
(end of Stage 2). Stop cleanly if ever needed via `kill -INT <python pid>` (not `caffeinate`), and
remember to include `--fine-only` (and the stage/slab flags) if resuming an interrupted checkpoint.

Verify saved config after completion, then run the full field sweep:

```bash
.venv/bin/python - <<'EOF'
import glob, torch
path = sorted(glob.glob("outputs/*/rans_v11_ft1/model_final.pth"))[-1]
cfg = torch.load(path, map_location="cpu", weights_only=False)["config"]
print({k: cfg[k] for k in ("fine_only", "points_per_slab", "lr", "lr_stage3", "stage_fine",
                          "stage_polish", "audit_every", "warm_start")})
EOF
PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py \
  outputs/<date>/rans_v11_ft1/model_final.pth --device cpu
```

---

### Phase 7 — update untracked audit/recommendation notes

#### Task 7.1 — sync `steady_thermal_rans_v11_warm_start_recommendations.md`

Record the Phase 0 Q1/Q2 numbers and Task 1.4 benchmark results in
`steady_thermal_rans_v11_warm_start_recommendations.md`, ensuring it reflects:
- `--fine-only --lr 3e-4 --lr-stage3 1.2e-4 --stage-fine 8000 --stage-polish 8000 --audit-every 8000 --points-per-slab 1024` CLI invocation,
- `scripts/eval_rans_thermal.py outputs/<date>/<tag>/model_final.pth` (checkpoint path, not directory),
- `FPC = 0.876` throat / `0.893` mid-room (`10.7 %–12.4 %` variance reduction vs. with-replacement, already active on the `192x128x64` production grid at `M <= 1030`, and guarded per row via `rows=batch_mu` for `M > 1030` and coarse grids),
- `L_slab_flux` screen gate calibrated in the Phase 3 scaled units (`Q_RATIO_FLOOR_SLAB = 0.15`).

---

## 5. Tests and validation summary

| phase / task | red test | green after |
| --- | --- | --- |
| 1.1–1.3 | `test_points_per_slab_flag_overrides_only_that_budget`, `test_slab_planes_are_sampled_independently_per_parameter_row` | `tests/test_rans_temperature_training.py`, `tests/test_rans_sampling.py` |
| 2.1–2.2 | `test_sample_parameters_covers_all_open_low_speed_and_partial_open_rows` (+ amended `n = 2 000` isothermal check) | `tests/test_rans_temperature_training.py`, `tests/test_equation_fixes.py`, `tests/test_rans_audit_fixes.py` |
| 3.1 | rename + 11-column fixture cleanup (`test_low_speed_velocity_scale_is_normalized_and_guarded`) | `tests/test_equation_fixes.py`, `tests/test_rans_v11_engine.py` |
| 3.2 | `test_window_velocity_scale_splits_open_and_shut_rows` (5 rows, both clamp floors exercised), `test_mass_balance_scale_is_the_relative_inflow_with_floors` | `tests/test_equation_fixes.py` |
| 3.3 | `test_a_fused_boundary_pass_reproduces_the_separate_window_and_wall_residuals` (updated expectation) | `tests/test_rans_v11_engine.py` |
| 4.1–4.3 | `test_the_default_plan_keeps_rar_off_the_coarse_stage`, `test_plan_stages_fine_only_skips_the_coarse_spin_up`, `test_max_iters_notice_counts_two_stages_when_fine_only`, `test_audit_every_flag_overrides_the_cadence`, `test_validate_resume_schedule_rejects_fine_only_mismatch` | `tests/test_rans_temperature_training.py` |
| 4.4 | 20-step `--smoke --fine-only` run + `scripts/eval_rans_thermal.py` 2-stage smoke check | `iteration 20 stage_index 2 fine_only True`, clean eval exit |
| 5.2 | `test_the_committed_pages_match_the_builder` | `tests/test_model_docs.py` |
| 6.1 | full test & ruff suite before launching MPS training | **`343 passed`**, `0 failed` |

---

## 6. Settled design choices & remaining operational notes

- **Unconditional sampler & low-speed scaling:** Kept unconditional (no extra `RunConfig` boolean flags). Phases 2 and 3 are separate, self-contained commits so `git revert` bisects cleanly if needed without leaving permanent dead flags in `RunConfig`.
- **CLI precedence:** Because `--lr-stage1` and `--lr-stage3` are applied after `--lr` (and before `--smoke`) in `parse_args`, `--lr 3e-4 --lr-stage3 1.2e-4` works regardless of argument order on the command line.
- **`A13` buoyancy:** Left untouched as a documented hydrostatic `p'` formulation limit so the screen cleanly isolates the four flow/conservation fixes.
- **Borderline `shut_abs_ratio` at 4 000 steps:** Harmonized at `<= 11 %` (`>= 37 %` relative reduction from `17.48 %` over ~500 single-window draws in 4k steps) as the Go threshold to proceed to the full 16 000-step generation when all other gates are green.