# Evaluation of `outputs/2026-12-23/rans_v11_ft1_calib` (v11 steady, 4 000-step warm-start screen)

Prepared 2026-12-24 15:30 CET from the run directory in this checkout. The `launch.log` first line
names the producing root
`/Users/wb/Documents/Personal/experiments/dt_pinn_training/outputs/2026-12-24/rans_v11_ft1_calib`
(the run was made on the other machine and synced into this checkout as
`outputs/2026-12-23/rans_v11_ft1_calib`); the newest log line (15:02:52) matches the mtime of
`model_final.pth` and `launch.log` (15:02), so the copy is complete. The field sweep was run on
`model_final.pth` on this machine (CPU, ~2 min).

## Provenance

| item | value |
| --- | --- |
| run tag / directory | `outputs/2026-12-23/rans_v11_ft1_calib` (produced as `outputs/2026-12-24/rans_v11_ft1_calib`) |
| trainer | `training/train_rans_temperature.py`, the warm-start plan's code: `43e6494`, `6ac65f8`, `f9eb0f3`, `b7cec57`, `005fe7d` (and `0b15957`, the resume guard, which a `--warm-start` run does not touch) |
| architecture | `fourier_mlp_v11_steady_msrff`, 636 169 parameters (log), 11 input columns, float32 |
| schedule run | `--fine-only --lr 3e-4 --lr-stage3 1.2e-4 --max-iters 2000 --audit-every 2000 --points-per-slab 1024`: **2 x 2 000 = 4 000** steps. Stage 1 `fine warm-start` (fine budget, RAR, lr 3e-4, cosine floor 3e-5) + stage 2 `fine polish` (fine budget, RAR, lr 1.2e-4, cosine floor 2.5e-5) |
| warm start | `outputs/2026-12-23/rans_temperature/model_final.pth` (v11, 36 000 steps from scratch, audit A4 0.6101) |
| grid | 192x128x64, cache `distance_grids_v3_192x128x64.npz` in the run |
| batch / points | `batch_mu 8`, 8 800 interior, 6 400 per window, 3 200 per door, **1 024 per slab plane per mu vector**, 1 600 wall |
| parameter sampler | the plan's Phase 2 rows: 2 Sobol (non-isothermal), single-window + low-speed buoyant sparse rows, shut isothermal anchor, high corner, all-open low-speed row, 2-5 window partial row |
| residual scaling | the plan's Phase 3 divisors: open windows / `clamp(mu_max,0.10)/0.5`, shut panes / `clamp(mu_mean,0.05)/0.5`, `flux`/`door_flux` / `clamp(q_in/q_ref,0.08)/0.5`, `slab_flux` / `clamp(q_in/q_ref,0.15)/0.5` |
| RAR | `rar_every 1 000` in **both** stages (refreshes at 0, 1 000, 2 000, 3 000), pool 16 000, fraction 0.15 |
| device / dtype | `mps`, `torch.float32`, `data_free: true` |
| run period | 2026-12-24 13:24:12 -> 15:02:52 = 5 920 s = **1.64 h** for 4 000 steps (**1.48 s/step**) |
| measured cost | stage 1 2 971 s (1.485 s/step), stage 2 2 944 s (1.472 s/step) |
| artefacts | `run_config.json`, `geometry_manifest.json`, `conditions_initial.png`, `domain_and_samples.png`, `loss.png`, `loss_history.csv` (10 rows at `plot_every 500`), `audit_002000.json` (14:13:48), `audit_004000.json` == `audit.json` (15:02:52), `model_stage1.pth`, `model_stage2.pth`, `model_final.pth` (`stage_index 2`), `launch.log` (400 stage rows at `log_every 10`, 4 RAR lines, 1 WARNING = the `--max-iters` notice, no errors) |
| field sweep | `scripts/eval_rans_thermal.py outputs/2026-12-23/rans_v11_ft1_calib/model_final.pth --device cpu` -> `outputs/evals/2026-12-23_rans_v11_ft1_calib/` (`model_final_eval.json`, `summary.csv`). 22 checks, **20 pass, 2 fail** (`A4 divergence`, `A13 buoyancy`) |
| slab probe | `.hermes/scratch/probe_v11_warm_start_claims.py` on this checkpoint (exact 55 021-node plane census; M ladder at 8 vectors, 20 seeds) |

**Data-free statement.** No measurement or CFD reference exists for this room in this repository.
Everything below is internal consistency, a physics limit, or a comparison with earlier runs of this
project. A checkpoint that passes is internally consistent and admissible, **not** validated.

**Method.** Audit numbers are the run's own `audit_002000.json` / `audit_004000.json` (no
recomputation was needed; the sweep's recomputation reproduces `audit.json` to 7.3e-8). Loss trends
come from `launch.log` at its 10-step cadence, aggregated as medians over 400-step blocks;
`loss_history.csv` (500-step cadence) supplies the weighted shares `w_k L_k / sum_j w_j L_j`.
Field numbers are the sweep's `summary.csv` rows. Where the training code's loss scaling changed
with this plan (windows, flux, door_flux, slab_flux), the two checkpoints are compared **in matched
units** (the same probe run on each field), not through the two logs.

---

## Verdict

**The screen did its job: both structural defects it was built to fix are gone by wide margins,
divergence is falling, and nothing that passed has regressed. Three of its nine gates were missed —
one of them cannot pass by construction, and one is a family the sampler now covers but only
thinly.**

- Sweep failures against the family gates: **4 -> 2**. `inlet delivery range` (0.667 -> **0.947**) and
  `total shut-window inflow ratio` (0.175 -> **0.047**) now pass. What remains is `A4 divergence`
  (0.5755 against the 0.40 family bar) and `A13 buoyancy` (the accepted formulation limit).
- Every audit number that was passing is still in band; every loss term on an unchanged scale is at
  or below the parent's 36 000-step level after 4 000 steps (continuity 0.43x, energy 0.04x,
  doors 0.41x, momentum_y 0.82x).
- The one real miss is `A4`: 0.5947 at 2 000 -> **0.5755** at 4 000 (parent 0.6101, -5.7 %). The
  screen gate of <= 0.53 assumed roughly twice this rate of fall.
- `half_open` divergence did not move (1.258 -> 1.250). The partial-open family is in support now
  (12.5 % of rows) but saw only ~500 rows in 4 000 steps; the single-window corner, which has been
  in support all along, also did not move (1.935 -> 1.923) — the low-window-count families are not
  sampling holes, they are hard.
- The `L_slab_flux` gate (`<= 7.31e-4`) **cannot pass at M = 1024**: the exact plane census puts the
  physical imbalance at 1.90e-5 while the M = 1 024 estimator's own floor is 6.6e-4 unscaled /
  9.2e-4 scaled. Measured in matched units, the physical slab imbalance **fell 41 %** (3.22e-5 ->
  1.90e-5); the gate is a calibration artefact, not a training failure.

| gate | parent (36 000) | screen gate | calib (4 000) | verdict |
| --- | ---: | --- | ---: | --- |
| `A4_divergence_ratio` (audit, mu 0.7, all six open) | 0.6101 | <= 0.53 and lower than at 2 000 | 0.5947 -> **0.5755** | **miss** (-8.6 %), falling |
| `L_slab_flux` log median, last 10 rows (scaled) | 8.60e-4 (calibrated) | <= 7.31e-4 and not rising | 8.30e-4 (final row 9.2e-4) | **miss, at the estimator's floor** (R4) |
| `all_open_mu0.1` `win_over_imp` / `door_over_win` | 0.715 / 1.349 | >= 0.85 / 0.85-1.15 | **0.999** / **1.020** | **pass** |
| `single_window2_mu0.3` `shut_abs_ratio` | 17.48 % | <= 11 % (target <= 8 %) | **4.69 %** | **pass** (target met) |
| `half_open_mu0.6_024` `A4_divergence` | 1.258 | <= 0.90 | 1.250 | **miss**, unmoved |
| `A1` / `A9` | 0.984 / 0.977 | 0.95-1.05 | 1.0048 / 1.0094 | pass |
| `A2` / `A3` / `A11` / `A12` | 0 | exactly 0 | 0 | pass (structural) |
| `A14_thermal_response` | 0.1574 | >= 0.14 | 0.1521 | pass |
| weighted share of `windows`, last CSV row | 10.4 % | < 50 % | 18.2 % | pass |

---

## Findings

### R1 — The delivery and shut-window failures are fixed, by margins far outside noise

| case | parent | calib | gate |
| --- | ---: | ---: | --- |
| inlet delivery range over the sweep (`win_over_imp`) | 0.667-1.004 | **0.947-1.020** | 0.85-1.15 |
| `all_open_mu0.1` `win_over_imp` | 0.7146 | **0.9991** | >= 0.85 |
| `all_open_mu0.1` `door_over_win` | 1.349 | **1.020** | 0.85-1.15 |
| `single_window2_mu0.3` collective shut inflow | 17.48 % | **4.69 %** | <= 5 % |
| `single_window2_mu0.3` worst-patch shut leak | 3.94 % | **1.19 %** | <= 5 % |
| `single_window2_mu0.3` `door_over_win` | 0.865 | **0.952** | 0.85-1.15 |
| `half_open_mu0.6_024` collective shut inflow | 3.14 % | **0.87 %** | <- |
| `five_open_w1_shut` collective shut inflow | 0.20 % | **0.074 %** | <- |
| low-speed mean speed (`all_open_mu0.1`) | 0.0891 m/s | **0.1032 m/s** | monotone ladder |

`all_open_mu0.3/0.5/0.6/1.0` delivery is 1.008 / 1.006 / 1.004 / 0.955 (parent 0.980 / 0.994 /
0.994 / 0.960): the mid-range rows were already in band and stayed there; the fix is at the low end
where the low-speed divisor acts.

The mechanism is visible in the probe's matched-unit run (`windows` velocity term, 8 vectors, the
same sampler and the same divisor on both fields): `L_windows` 3.977e-4 (parent) -> **7.738e-5**
(calib), 0.20x. The shut panes hold 30.4 % of `sum r^2` of that term now (35.1 % on the parent)
while their inflow is 3.7x smaller — i.e. a shut leak no longer gets cheap in the objective just
because the inflow it leaks against is small, which is what the 100x `mu_mean` divisor was for.

### R2 — Divergence fell 5.7 %, and the gain is concentrated at low speed

| audit step | A4 | delta |
| ---: | ---: | ---: |
| parent 36 000 | 0.6101 | - |
| calib 2 000 | 0.5947 | -0.0154 (-2.5 %) |
| calib 4 000 | 0.5755 | -0.0192 (-3.2 %) |

The sweep's per-case A4 (different point cloud from the audit's) shows where it moved:

| case | parent A4 | calib A4 | ratio | mean speed |
| --- | ---: | ---: | ---: | ---: |
| `all_open_mu0.1` | 1.309 | **0.934** | 0.71x | 0.103 m/s |
| `all_open_mu0.3` | 0.802 | **0.668** | 0.83x | 0.318 |
| `all_open_mu0.5` | 0.664 | 0.614 | 0.92x | 0.530 |
| `all_open_mu0.6` | 0.634 | 0.611 | 0.96x | 0.634 |
| `all_open_mu1.0` | 0.661 | 0.669 | 1.01x | 1.012 |
| `five_open_w1_shut` | 0.864 | 0.880 | 1.02x | 0.842 |
| `half_open_mu0.6_024` | 1.258 | 1.250 | 0.99x | 0.307 |
| `single_window2_mu0.3` | 1.935 | 1.923 | 0.99x | 0.055 |

The low-speed rows are where the objective now pushes (mass-balance and window divisors) and they
are where A4 moved; the high-speed rows are flat, and the whole improvement in the audit number is
the low- and mid-speed end. The finite-difference cross-check at mu 0.5 (500 points): FD 0.533 vs
network 0.614 (ratio 0.87; parent 0.631 vs 0.664, 0.95) — both read the same order; the network's
Jacobian is 13 % below the FD value rather than 5 %, worth watching but not a gate.

Stage 1 of this screen is a 4x-compressed copy of the full run's stage 1 (2 000 steps from 3e-4
instead of 8 000). Its two halves fell 0.0154 then 0.0192: the second half, at 2.5x lower lr, did
more, which says the field is not at a floor — the schedule is still converting steps into A4.

### R3 — The half-open and single-window corners did not move; they are hard, not unsampled

The gen-1 sampler had **zero** vectors with 3-5 open windows and zero all-open vectors with
max mu <= 0.1. The new sampler gives ~500 partial-open rows in 4 000 steps (~125 with three
windows, ~70 of those at moderate speed) against ~18 000 all-open rows the parent saw in 36 000
steps. `half_open_mu0.6_024` A4 is unchanged (1.250) and so is `single_window2_mu0.3` (1.923) —
and the single-window family has been in gen-1 support all along (22 543 vectors at mu <= 0.3).
So the low-window-count divergence is a property of the field the objective is willing to accept
there, not a sampling hole: 4 000 steps at 12.5 % exposure moved neither.

Consequence for planning: expect the 16 000-step run (4x exposure, ~2 000 partial rows) to move
`half_open` somewhat, but **not** to reach 0.90. If partial-open divergence matters, the lever is
its sampler share (a second partial row) — a separate change that would need its own screen, and
it would confound any comparison with the current run.

### R4 — The `L_slab_flux` gate cannot pass at M = 1024; the physical term halved

The plan set the gate at `<= 0.85 x L_slab_init_scaled` = 7.31e-4, calibrated on the parent. The
exact full-plane census on the calib checkpoint (55 021 nodes, zero sampler noise):

| quantity | parent | calib |
| --- | ---: | ---: |
| census, unscaled / scaled | 3.217e-5 / 1.073e-4 | **1.902e-5 / 5.285e-5** |
| M = 1 024 unscaled mean +/- sd | 6.524e-4 +/- 2.10e-4 | 6.607e-4 +/- 2.19e-4 |
| M = 1 024 scaled (the logged value) | 8.425e-4 | 9.203e-4 |
| M = 2 048 unscaled | 2.981e-4 | 3.010e-4 |

The ladder is still 1/M (512 -> 1 024 -> 2 048 halves each time), so the logged `slab` column at
M = 1 024 is ~97 % estimator noise on either field. In matched units the *physical* slab imbalance
**fell 41 %** (3.217e-5 -> 1.902e-5); the logged number is a bit higher only because the sampler
noise on the new field is a bit larger. Verdict: the gate was miscalibrated, not the model. Keep
`--points-per-slab 1024`; read `slab_flux` from the census (or a M = 2 048 reading) when its
physical size matters; do not gate on the logged value.

### R5 — Loss: every term on an unchanged scale is at or below the parent's 36 000-step level

Raw losses, parent at 36 000 (its last row) against calib at 4 000. Only the terms whose scaling did
not change with the plan are comparable row by row:

| term | parent @36 000 | calib @4 000 | ratio |
| --- | ---: | ---: | ---: |
| `L_momentum_x` | 2.150e-4 | 1.616e-4 | 0.75 |
| `L_momentum_y` | 1.598e-3 | 1.312e-3 | 0.82 |
| `L_momentum_z` | 6.540e-5 | 4.806e-5 | 0.73 |
| `L_continuity` | 2.059e-3 | 8.922e-4 | **0.43** |
| `L_energy` | 4.136e-4 | 1.594e-5 | 0.04 |
| `L_windows_t` | 1.064e-4 | 1.125e-5 | 0.11 |
| `L_doors` | 2.736e-4 | 1.108e-4 | 0.41 |
| `L_walls_t` | 8.826e-5 | 7.021e-6 | 0.08 |

`L_windows`, `L_flux`, `L_door_flux` and `L_slab_flux` are in the new (Phase 3) units and are **not**
comparable to the parent's log rows; the matched-unit readings are in R1 (windows 0.20x) and R4
(slab, at the floor).

`total` went 1.571e-2 (step 1) -> 5.838e-3 (step 4 000). Weighted shares at 4 000: continuity
30.7 %, momentum_y 19.8 %, windows 18.2 %, slab_flux 14.5 %, door_flux 6.6 %, flux 3.9 %,
momentum_x 2.5 %, doors 1.6 %, momentum_z 1.2 %, energy 0.5 %, windows_t 0.4 %, walls_t 0.06 %.
The `windows` share stays well under the 50 % gate — the 100x shut divisor did not swamp the
objective (the balancer holds continuity and windows at their 2.0 floors).

Two excursions inside the run, both against the trend: `L_momentum_y` 9.53e-4 at step 1 ->
1.31e-3 at 4 000 (it ends below the parent's 1.598e-3; its share rose from 3 % to 19.8 % because
the rest fell), and `L_flux` is the one term above the parent's level (1.464e-4 -> 1.868e-4, +28 %,
share 3.9 %). Both are watch items, neither is a gate.

### R6 — The passing audit gates stayed passing; the thermal block is unchanged

`A1_flux_ratio` 1.0048 (doors 0.5418 / 0.4629), `A9_door_throughflow_ratio` 1.0094, `A7_jet_ratio`
1.0071 (min 0.9918), `A10_monotone` 1.0 (worst slope 0.2311), `A6_sensitivity` 0.4735 (min 0.4606),
`A5_wall_slope` 0.3173, `A8` door shares 0.5368 / 0.4632 (spread 0.0091), `A2`/`A3`/`A11`/`A12`
exactly 0.0, `A14_thermal_response` 0.1521 (parent 0.1574), `A13_buoyancy_delta_w` -4.63e-4 m/s
(parent -2.48e-4; the bar is +0.02, still a formulation limit).

Thermal block (mu 0.3 all windows): isothermal cases exact (0.0 violation, theta_std 0), cold and
hot jets rms 0.0655 (1.97 C) with T in [16.02, 27.98] C, warm inlet rms 0.197 (5.90 C), window BC
gamma 0.851-0.863 with rms 0.33-0.44 C, low-mu aperture rms 0.365 C. Same band as the parent.

### R7 — Cost: 1.48 s/step at M = 1024; the screen took 1.64 h

Stage 1 1.485 s/step, stage 2 1.472 s/step, 5 920 s wall for 4 000 steps on the M5. The plan's
projection (~1.7 h) held; the 16 000-step run projects to **~6.6 h** at the same rate. The
`--fine-only` schedule ran as designed: two stages, RAR refreshed at 0/1 000/2 000/3 000 (stage 1
included — the old `index >= 1` gate would have left it unrefined), cosine floors 3e-5 / 2.5e-5
visible in the log (lr 2.50e-05 at step 4 000).

### R8 — The artefacts prove which code produced the run

`run_config.json` carries `fine_only: true`, `points_per_slab: 1024`, `max_iters: 2000`,
`audit_every: 2000`, `lr: 3e-4`, `lr_stage3: 1.2e-4`; the log's stage labels are
`fine warm-start` / `fine polish`; `audit_002000.json` and `audit_004000.json` exist. The single
WARNING is the `--max-iters 2000 overrides every stage length: 2 x 2000 = 4000` notice.

---

## Recommendation: launch the 16 000-step run, from the calibration checkpoint

**Go.** Nothing in this screen says the objective, the sampler or the scaling is wrong; the two
gates that failed (A4, half_open) fail by degree, and R2's within-run trajectory says steps at these
rates still convert to A4. The one thing to fix is the launch point: warm start the 16 000 steps
from **this calibration checkpoint**, not from the 36 000-step parent, so the 4 000 steps already
paid for are kept (`--warm-start outputs/2026-12-23/rans_v11_ft1_calib/model_final.pth`). Same
16 000-step budget, same schedule shape; the field starts at A4 0.5755 instead of 0.6101.

  caffeinate -i .venv/bin/python training/train_rans_temperature.py \
    --tag rans_v11_ft1 --device mps --no-terminal-images \
    --warm-start outputs/2026-12-23/rans_v11_ft1_calib/model_final.pth \
    --fine-only --lr 3e-4 --lr-stage3 1.2e-4 \
    --stage-fine 8000 --stage-polish 8000 \
    --audit-every 8000 --points-per-slab 1024

(If the planned parent-start is preferred for a clean single-schedule comparison, the same command
with `--warm-start outputs/2026-12-23/rans_temperature/model_final.pth` is the alternative; it
re-spends those 4 000 steps inside its own stage 1.)

Expected outcome, from the screen's own slope (-0.015 then -0.019 per 2 000 steps at falling lr):

- `A4` (audit) **0.45-0.53** at 16 000, most likely ~0.50. The family bar (0.40) will probably not
  be met in one generation; the v11 bar (1.0) is met already.
- `half_open` A4 **falls but stays above 0.90** (R3). Gate it as "<= 1.05 and lower than 1.250".
- everything else: hold the screen's bands (delivery 0.85-1.15, shut <= 5 %, A1/A9 0.95-1.05,
  structural zeros, A14 >= 0.14, windows share < 50 %).
- read `slab_flux` from the census/M = 2 048, not from the M = 1 024 log column (R4).

If after 16 000 steps A4 lands ~0.50 with half_open still ~1.2, the next lever is the partial-open
sampler share (a second partial row), not more steps of this objective — and it should get its own
screen rather than being folded into a warm start.

---

## Limits of this evaluation

- One screen, one seed, 4 000 steps: the A4 trajectory has three points (parent, 2 000, 4 000); the
  16 000-step projection is an extrapolation, not a fit.
- The audit's A4 (0.5755) and the sweep's per-case A4s use different point clouds (and the audit
  reads mu 0.7, the sweep 0.1-1.0); they agree in ordering, not in value (audit 0.5755 at mu 0.7
  against the sweep's 0.6142 at mu 0.5 and 0.6114 at mu 0.6).
- `half_open` and `single_window` A4 were each measured once on each checkpoint; a 0.5-1 % change
  is not distinguishable from the sweep's own sampling noise.
- The sweep's `L_windows`/`L_slab_flux` matched-unit readings come from a single 8-vector probe
  batch; the direction (0.20x, census -41 %) is far larger than its noise, the absolute values are
  not audit numbers.
- The eval reports `parameters: 636553` where the trainer logs 636169; the difference is the
  counting convention already noted for the parent run, not a model change.

## Artefact index

- `outputs/2026-12-23/rans_v11_ft1_calib/` — run directory (see Provenance).
- `outputs/evals/2026-12-23_rans_v11_ft1_calib/` — `model_final_eval.json`, `summary.csv`.
- `outputs/evals/2026-12-24_rans_temperature/` — the parent's sweep, for the comparison columns.
- `.hermes/scratch/probe_v11_warm_start_claims.py` — slab census / M ladder and the `windows`
  open-shut split; takes the run directory as its argument.
- `.hermes/plans/2026-12-24_113713-v11-warm-start-four-changes.md` — the plan these gates came from.
- `plans/steady_thermal_rans_v11_warm_start_recommendations.md`, `v11_warm_start_consolidated_plan_audit.md`
  — the recommendation and audit documents with the measurement amendments.
