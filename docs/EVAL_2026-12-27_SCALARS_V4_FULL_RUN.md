# Evaluation of `outputs/2026-12-26/scalars_pinn` (coupled scalars v4, finished 25 000-step run — temperature-only prior, door-outflow budget, mean-square losses, S7 bound audit)

Prepared 2026-12-27 21:15 CET from the synced run directory
`outputs/2026-12-26/scalars_pinn` in this checkout. The `launch.log` first line is the geometry
dump at `2026-12-27 13:52:55,724` and its last line (`20:52:20,313`) names the producing root
`/Users/wb/Documents/Personal/experiments/dt_pinn_training/outputs/2026-12-27/scalars_pinn`; the
recorded `run_config.json` keeps that host's absolute `geometry_dir` and `output_root`. The newest
log line timestamp (`2026-12-27 20:52:20`) equals the mtime of `model_final.pth`
(`Dec 27 20:52:20`), so the copy is complete. `scripts/eval_scalars.py` was re-run on CPU against
the run's own flow backbone (the recorded `rans_v12_base` file is present in this checkout) and
reproduces `audit_scalars.json` to float32 round-off; six read-only probes (field decomposition,
door/window aperture values, wall-band temperature profile, closed-room energy budget, backbone
flux) ran on CPU.

## Provenance

| item | value |
| --- | --- |
| run directory | `outputs/2026-12-26/scalars_pinn` (producing host wrote `outputs/2026-12-27/scalars_pinn`) |
| trainer | `training/train_scalars_pinn.py` at `a624da7` (2026-12-27 13:51:50, one minute before launch): v4 commits `9866385`, `6714745`, `2157cba`, `e800e4d`, `cf57970`, `a624da7` |
| architecture | `scalars_rff_mlp_v4`; 390 531 trainable + 51 974 frozen prior = 442 505 parameters; `cond_dim 89, n_rff 48, width 256, layers 4, seed 0` |
| frozen prior | v12 mixing fraction `n_f 128`, head width 128, `has_prior True`, `prior_handoff_gain 3.0`; log line `ventilation prior attached (n_f=128, has_prior=True)` |
| flow backbone | `outputs/2026-12-26/rans_v12_base/model_final.pth`, `sha256 311836ed247c4de6521bc7bb994f36c2a31b1c19a08ca0e1d32802aaf7fb9bb4` (matches the checkpoint payload), arch `fourier_mlp_v12_steady_msrff` |
| schedule as run | stage 1 `warmup` 5 000 steps, lr 1.0e-3 → 5.0e-4 (cosine); stage 2 `refine` 20 000 steps, lr 5.0e-4 → 2.5e-5 (cosine); 25 000 steps total |
| batch | `batch_scenarios 8`, `points_interior 8192` (stage 1: 4096), 64 per window, 48 per door, 256 walls, 128 bulk, 24 per door patch |
| RAR | `rar_every 1000`, `rar_pool 12000`, `rar_fraction 0.15` |
| balancer | enabled, `alpha 0.95`, `beta 0.99`; floors `pde 0.5 / window 0.75 / bc 0.5 / global 1.75` |
| cadences | `log_every 10`, `progress_every 1000`, `save_every 1000`, `audit_every 5000` |
| grid / constants | `distance_grids_v1_192x128x64.npz`; `u_max 5.0`, `nu 1.51e-5`, `data_free True`, `seed 0`, `device auto` (MPS on the training host) |
| run period | 13:52:55 → 20:52:20 CET on 2026-12-27 = 25 165 s wall (log `seconds` column 25 158.4 = 6.99 h); median 1.0 s/step (CSV diffs: min 0.9, max 3.2) |
| artefacts | `launch.log` 3 788 lines: 2 500 stage lines (500 stage-1 + 2 000 stage-2), 1 269 WARNINGs (all `rans stratum door short by N points: topped up from the uniform pool`, N = 1…19), 0 ERRORs, 5 `audit at step` lines; 5 `audit_<step>.json` + `audit_scalars.json`; 27 `progress/iter_*.png`; `loss_history.csv` 25 000 rows x 30 columns; `model_stage1` (iter 5 000, stage 1), `model_stage2` / `model_latest` / `model_final` (iter 25 000, stage 2 step 20 000) |
| audit recompute | `scripts/eval_scalars.py --device cpu` → `outputs/evals/2026-12-27_scalars_v4/eval_scalars_final.json`, `GATES_FAILED` (exit 1); all 8 boolean fields identical to `audit_scalars.json`, largest numeric difference 1.8e-4 ppm on `S1_delta_co2_ppm` |

## Data-free statement and method

**Data-free statement.** Every number in this report is an internal-consistency check against
analytic expectations (closed-room accumulation, CSTR exchange, the trainer's own budget) or a
field statistic of the checkpoint. No measurement, no reference CFD solution and no external
dataset is used; `data_free: true` is recorded in the run config and the checkpoint payload. A
green gate here means admissible, never validated.

**Method.** The quoted S1–S7 numbers are the trainer's own `audit_<step>.json` rows, and
`scripts/eval_scalars.py` on `model_final.pth` reproduces `audit_scalars.json` exactly on every
boolean (the float fields agree to float32 round-off, table above). All probes load
`model_final.pth` with `load_scalar_checkpoint`, take the audit's own 256-point uniform fluid
sample (`sample_interior(..., mix=(1, 0, 0, 0))`, seed 0) and decompose each prediction into
`phi0` + `model(x, tau, cond, phi0) - phi0` + `g_prior(tau) m_v12(x) delta_vent`. The backbone
flux probe samples 600 points per aperture with `sample_patch` and integrates `u . n` at 0.10 m
inside the opening plane. Loss rows are the per-step `loss_history.csv`; weighted shares are
`w_k L_k / sum_j w_j L_j` recomputed from the same row's `L_` and `w_` columns (the row's
`total` agrees with the recomputed sum to 3e-6 absolute: 0.189971 against 0.189968 on the last
row).

Loss levels are **not** comparable across the v2, v3 and v4 runs: v4 changed every term to
`mean_square` (`2157cba`), folded the extremum penalty into `pde_*` and `mass_*`/`energy_glob`,
folded the psychrometric penalty into `pde_h2o`, and changed the global budget to the
door-outflow flux (`6714745`). Each run's weighted shares describe its own objective only. The
S1–S6 audit definitions are unchanged since v2; **S7 exists only from v4** and has no earlier
column.

## The scalar-run series

Each column is read from that run's own audit JSON at the iteration named; all three runs use
the same audit code path (`audit_scalars_field`, 256 samples, seed 0). The v2 and v3 runs were
stopped mid-stage-2 (last CSV rows 11 053 and 11 038), so their 10 000-step audits bound what
v4 looked like at the same schedule point, not a finished run.

| run | change | schedule | S1 ΔCO2 err | S1 Δx err | S1 ΔT err | S2 flush CO2 at tau=1 | all_passed (S1–S6) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `2026-12-22/scalars_pinn` (v2, flow `rans_finetune_5`), audit 10 000 | v2 objective: advection-scaled residuals, floors 0.5/0.75/0.5/1.75, flow-adapted time gate | 5k + 20k | 3.74 % | 7.33 % | 34.2 % | 426.7 ppm | false |
| `2026-12-26/scalars_v3_v12` (v3, flow `rans_v12_base`), audit 10 000 | v3: frozen v12 prior on all three fields, room-mean budget | 5k + 20k | 3.27 % | 18.59 % | 11.6 % | 417.0 ppm | false |
| `2026-12-26/scalars_pinn` (**v4**, flow `rans_v12_base`), audit 25 000 | temperature-only prior + handoff gate, door-outflow budget, mean-square terms, extremum bound, S7 audit | 5k + 20k, finished | 4.89 % | 1.70 % | 40.6 % | 524.6 ppm | false |

Note on the v2 row: `outputs/evals/2026-12-22_scalars_pinn/eval_scalars.json` is a recompute of
v2's `model_latest.pth` at iteration 11 000 and reads S1 ΔT 0.834 K (12.2 %), Δx 4.19 %, S2 CO2
[1400, 847.4, 459.7, 431.3] — quote the 10 000-step audit above for a matched iteration; the two
show v2's S1 temperature error moving between 12 % and 34 % over the last thousand steps.

## Verdict

**The 25 000-step run finishes with S2–S6 green and S1 and S7 red, and with a ventilated
exchange that is 7–10x weaker than the flow backbone it rides on — a regression against v2 and
v3 — so the checkpoint is internally admissible on the closed-room source gates but not fit to
promote to the twin.**

| gate | metric | v2 @10k | v3 @10k | v4 @25k | gate | verdict |
| --- | --- | ---: | ---: | ---: | --- | --- |
| S1 | ΔCO2 rel err | 3.74 % | 3.27 % | 4.89 % | < 4 % | **FAIL** |
| S1 | Δx_H2O rel err | 7.33 % | 18.59 % | 1.70 % | < 4 % | pass |
| S1 | ΔT rel err | 34.2 % | 11.6 % | 40.6 % | < 10 % | **FAIL** |
| S1 | closed-room pass | false | false | false | all three | **FAIL** |
| S2 | monotone at tau 0, 0.05, 0.20, 1.0 (3 fields) | pass | pass | pass | all decreasing | pass |
| S2 | dry CO2 at tau=1 (ambient 420 ppm) | 426.7 | 417.0 | 524.6 | — | see R1 |
| S2 | temperature at tau=1 | 16.47 | 17.52 | 18.61 | — | see R1 |
| S3 | near drop > far drop, all fields | pass | pass | pass | all three | pass |
| S4 | occupancy slopes > 0 (0/10/20/40) | pass | pass | pass | all positive | pass |
| S4 | dry CO2 slope [ppm / 10 people] | 33.73 | 33.22 | 35.05 | 39.91 analytic | 12 % low |
| S4 | x_H2O slope [1e-4 / 10 people] | 1.286 | 1.198 | 1.220 | 1.369 analytic | 11 % low |
| S4 | temperature slope [K / 10 people] | 0.229 | 0.218 | 0.273 | 0.248 Robin / 0.420 adiabatic | 10 % high vs Robin |
| S5 | RH range [%] | 35.8–38.8 | 22.4–53.1 | 32.1–59.2 | [0, 100] + cooling property | pass |
| S6 | t = 0 max error | 0.0 | 0.0 | 0.0 | < 1e-6 | pass |
| S7 | max under 420 ppm | n/a | n/a | 10.94 ppm | 0 | **FAIL** |
| S7 | max under 16.0 C | n/a | n/a | 0.111 K | 0 | **FAIL** |
| S7 | max RH violation | n/a | n/a | 0.0 % | 0 | pass |
| — | `all_passed` (S1–S6) | false | false | false | — | — |

Per-audit trend of the v4 run (its own five audit files):

| step | S1 ΔCO2 err | S1 Δx err | S1 ΔT err | S7 max under CO2 [ppm] | S7 max under T [K] | S7 pass | S2 CO2 tau=1 [ppm] | S4 CO2 slope |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 5 000 | 19.18 % | 21.76 % | 41.2 % | 0.00 | 0.000 | pass | 616.4 | 29.43 |
| 10 000 | 4.22 % | 6.50 % | 65.2 % | 5.69 | 0.000 | fail | 516.0 | 27.40 |
| 15 000 | 1.02 % | 16.85 % | 40.8 % | 16.36 | 0.031 | fail | 511.6 | 32.25 |
| 20 000 | 2.17 % | 8.59 % | 43.2 % | 12.83 | 0.309 | fail | 529.6 | 33.75 |
| 25 000 | 4.89 % | 1.70 % | 40.6 % | 10.94 | 0.111 | fail | 524.6 | 35.05 |

What moved: S3, S4, S5 and S6 were green at every audit; S1 never passed (its ΔCO2 oscillates
around the 4 % gate, its ΔT sits at 41–43 % from 5 000 steps except 65 % at 10 000); S7 was
green only at 5 000 steps.

## Findings

### R1 — The ventilated exchange is 7–10x weaker than the backbone's own delivery (regression against v2 and v3)

The flow backbone delivers the nominal flow at the test condition; the scalar field does not
flush at that rate, and the deficit is largest at late time.

| probe (six windows at mu 0.5, as in the progress scenario and S2) | value |
| --- | ---: |
| backbone inlet flux, 0.10 m inside the six window planes (600 pts per aperture) | 22.232 m³/s (per window 3.61–3.79) |
| backbone door flux, 0.10 m inside the two door planes | 22.223 m³/s (door_0 12.05, door_1 10.18) |
| so V / Q = 18.6 s; 300 s = 16.1 time constants | CSTR target at 300 s = ambient to 1e-7 |
| S2 flush dry CO2 mean at tau 0.05 / 0.20 / 1.0 | 1086.7 / 807.0 / 524.6 ppm |
| CSTR-implied exchange Q from the decay, 0 → 300 s | 3.08 m³/s (14 % of 22.2) |
| CSTR-implied exchange Q from the decay, 60 → 300 s | 2.25 m³/s (10 % of 22.2) |
| same audit at 10 000 steps | 516.0 ppm; 5 000 steps 616.4 ppm — no progress in the last 15 000 steps |
| v2 @10k / v3 @10k for the same gate | 426.7 / 417.0 ppm |
| progress scenario at t = 300 s, 256 pts: dry CO2 mean [min, max] | 507.96 [409.06, 765.02] ppm |
| progress scenario steady target at Q = 22.232 (c_amb + 15 * S_CO2 / Q) | 423.7 ppm |
| progress scenario at t = 300 s: T mean | 17.660 C vs well-mixed steady 16.405 C |
| progress scenario at t = 300 s: RH mean [min, max] | 43.58 [40.95, 46.97] % |
| window-aperture dry CO2 at t = 300 s (200 pts per window) | 419.3 ppm mean (per window 410.9–427.9) |
| door-aperture dry CO2 at t = 300 s (200 pts per door) | 463.74 ppm (door_0 458.3, door_1 469.2) |

The window boundary condition is met (the apertures read 419.3 against 420 ppm ambient) while the
room mean is 508 ppm: the exchange is happening at the openings, the volume is not turning over.

Mechanism measured. The v4 global budget (`6714745`) is
`Q_in (phi_in - phi_door_bar)` with `phi_door_bar` the pointwise flux-weighted door mean, divided
by `max(1, t_ref Q_in / V)` (`global_conservation_residual`). At Q = 22.2 m³/s that divisor is
16.13, and the term never sees the room mean. On the progress scenario at 300 s:

| form | residual on the 25 000-step field | squared |
| --- | ---: | ---: |
| v4 door-outflow form, door mean 463.74 ppm | -0.060 | 3.64e-3 |
| room-mean form, room mean 507.96 ppm | -0.121 | 1.47e-2 |

The logged `mass_co2` is 2.10e-3 at the last row (a mean over the 8 sampled scenarios and it
also carries the bulk extremum penalty), of the same order as the door-form value, so the term
is small on a field that is 84 ppm above its steady mean. Alongside that, the objective's
composition moved under v4 (last rows, each run's own weights): PDE terms 53.5 % (v3 @11k) →
77.3 % (v4 @25k), boundary terms `bc_*` 25.1 % → 5.6 %, `mass_* + energy_glob` 9.8 % → 3.8 % —
an association, not an attribution, because the term definitions changed in the same commits.

Caveat on the v3 comparison: the v3 run's prior carried a CO2 gap (removed in v4, `9866385`)
of -980 ppm on this scenario (phi_in - phi0) at the frozen prior's measured mixing fraction
m ≈ 0.20, so v3's 417.0 ppm is not a like-for-like trained-branch number. The clean comparison
is the v2 run, which had no prior and the room-mean budget, and reached 426.7 ppm.

### R2 — S1 temperature: the 41 % miss is a resolved wall layer, not a missing wall-loss term

S1's closed-room ΔT is 1.0444 K against the audit's Robin expectation 0.7430 K (the adiabatic
rise is 1.2593 K, so the field keeps 82.9 % of the adiabatic rise; the well-mixed Robin solution
keeps 59.0 %). The value is flat from 5 000 steps on (1.049, 1.227, 1.046, 1.064, 1.044 K), so
it is not a slow convergence.

The frozen prior contributes exactly zero in this scenario: at mu = 0 the v12 mixing fraction is
0 (`m` mean/min/max 0.00000 over the 256 points at tau = 1; `g_prior` 0.8647). The whole ΔT is
the trained branch.

Near-wall temperature profile of the S1 field at tau = 1 (400 lattice points per mask-distance
band, 192x128x64 grid), against the 256-point fluid mean 21.044 C:

| mask distance band | 0–0.05 m | 0.05–0.10 m | 0.10–0.20 m | 0.20–0.40 m | 0.40–1.00 m | 1.00–3.00 m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T mean at t = 300 s [C] | 20.090 | 20.613 | 20.642 | 20.774 | 21.127 | 21.552 |
| dry CO2 mean [ppm] | 501.3 | 525.0 | 522.3 | 529.0 | 547.7 | 573.1 |

The wall-adjacent band stays 0.45–1.46 K below the interior. The trainer's global energy budget
uses `wall_loss_t = A * gamma * (T_wall_points - T_room)` with `T_wall_points` the model's own
wall-sample temperature, not the bulk mean (`compute_loss_terms`), whereas
`closed_room_expected_delta_robin` is the well-mixed solution with the wall at the bulk
temperature. With the measured wall-band temperature at tau = 1 (20.593 C, a separate 300-point
draw) the budget sink is `1.6092 * (20.593 - 20) = 0.954 m³/s` against `1.6092 * (21.044 - 20) =
1.681 m³/s` for the well-mixed sink at the same bulk mean. The Robin boundary condition residual
`bc_temp` never moved: per-step median 9.62e-4 (steps 1–300) → 8.82e-4 (steps 24 000–25 000) and
the smallest weighted term at the last row (0.55 % share).

The band is ~1 m thick, about 150x thicker than the Robin length
`alpha_m / gamma = 6.4 mm`; the trainer's effective temperature diffusivity carries the plume
floor `d_occ(30) = 0.008 * (30/40)^(1/3) = 7.27e-3 m²/s`, whose diffusion length over 300 s is
1.48 m. So the model has a thick, boundary-layer-resolved wall drop, and the well-mixed
expectation it is gated against cannot be met by such a field whatever the wall-loss weight
does. This is a gate-versus-model-form mismatch to settle before R2 is billed as a training
failure: compare against the Robin solution with the same wall layer (or evaluate the expected
ΔT with the field's own wall-band temperature).

### R3 — Closed-room source magnitude is right to a few percent but not consistently across conditioning states

| audit | S1 ΔCO2 [ppm] (err) | S1 Δx_H2O (err) | S1 ΔT [K] (err) | S4 CO2 slope | S4 x slope | S4 T slope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 000 | 142.69 (+19.18 %) | 3.2125e-4 (-21.76 %) | 1.049 (41.2 %) | 29.43 | 8.03e-5 | 0.228 |
| 10 000 | 124.78 (+4.22 %) | 4.3730e-4 (+6.50 %) | 1.227 (65.2 %) | 27.40 | 1.063e-4 | 0.237 |
| 15 000 | 118.51 (-1.02 %) | 3.4142e-4 (-16.85 %) | 1.046 (40.8 %) | 32.25 | 1.184e-4 | 0.248 |
| 20 000 | 122.33 (+2.17 %) | 3.7533e-4 (-8.59 %) | 1.064 (43.2 %) | 33.75 | 1.205e-4 | 0.269 |
| 25 000 | 125.58 (+4.89 %) | 4.0361e-4 (-1.70 %) | 1.044 (40.6 %) | 35.05 | 1.220e-4 | 0.273 |
| analytic | 119.73 | 4.106e-4 | 0.743 (Robin) | 39.91 | 1.369e-4 | 0.248 (Robin) / 0.420 (adiabatic) |

The 30-person closed-room CO2 rise is 4.9 % high at the last audit while the 10-people occupancy
slope is 12.2 % low: the source response differs by conditioning state, and the S1 CO2 error
oscillates 1.0–19.2 % across audits with the stage-2 cosine step (lr 2.5e-5 at the end).

### R4 — S7 under-floor excursions: 20 of 256 points below 420 ppm, 3 below 16.0 C at t = 300 s

S7 is the new v4 audit on the progress scenario (15 people, six windows at mu 0.5, initial
900 ppm / 50 % / 22 C, outdoor 420 ppm / 16 C / 45 %), 256 fluid points at tau = 1.

| measure | value |
| --- | ---: |
| points below the 420 ppm floor | 20 / 256, worst 409.06 ppm (10.94 ppm under) |
| their wall distance (grid mask distance) | min 0.041, median 0.510, max 1.472 m — not a wall-only artefact (worst point 1.090 m) |
| points below the 16.0 C floor | 3 / 256, worst 15.889 C (0.111 K under), wall distance 0.104–0.544 m |
| RH range at t = 300 s | 40.95–46.97 % (no violation) |

The temperature excursions are the frozen prior's: at tau = 1 the handoff gate is still
`g_prior = 0.2231` (Q* = 0.5, `prior_handoff_gain` 3.0) over `m` up to 0.998, so the prior term
reads -0.571 / -0.802 / -0.348 K at the three under-floor points (m 0.427 / 0.599 / 0.260) while
the trained branch there is above 16 C (16.46 / 16.76 / 16.32 C from total minus prior). The
CO2 troughs are the trained branch's — the prior's CO2 amplitude is exactly zero in v4.

### R5 — Loss trend, composition and floors

Per-step medians over 1 000-row windows (first row: steps 1–300) of `loss_history.csv` (25 000 rows):

| window | total | pde_co2 | pde_h2o | pde_temp | win_co2 | win_h2o | win_temp | bc_co2 | bc_h2o | bc_temp | mass_co2 | mass_h2o | energy_glob |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–300 | 1.195 | 4.62e-1 | 1.80e-1 | 1.09e-1 | 6.08e-2 | 8.58e-2 | 8.54e-3 | 5.83e-2 | 3.83e-2 | 9.62e-4 | 4.81e-2 | 6.95e-2 | 2.66e-2 |
| 5–6k | 0.283 | 1.42e-1 | 5.61e-2 | 5.65e-2 | 1.36e-2 | 1.16e-2 | 3.08e-3 | 1.07e-2 | 8.37e-3 | 9.37e-4 | 3.53e-3 | 3.55e-3 | 1.23e-3 |
| 15–16k | 0.196 | 1.05e-1 | 4.68e-2 | 4.47e-2 | 1.00e-2 | 6.49e-3 | 2.18e-3 | 8.58e-3 | 6.75e-3 | 8.96e-4 | 1.37e-3 | 1.16e-3 | 5.88e-4 |
| 24–25k | 0.198 | 9.64e-2 | 4.48e-2 | 5.44e-2 | 9.45e-3 | 6.41e-3 | 2.03e-3 | 7.87e-3 | 6.31e-3 | 8.82e-4 | 7.68e-4 | 5.42e-4 | 4.10e-4 |

From step 5 000 to 25 000 the PDE terms fall 1.0–1.5x only (pde_co2 1.42e-1 → 9.64e-2 = 1.47x,
pde_h2o 5.61e-2 → 4.48e-2 = 1.25x, pde_temp 5.65e-2 → 5.44e-2 = 1.04x); `bc_temp` falls 6 %
from step 5 000 to the end (9.37e-4 → 8.82e-4).
Weighted shares at the last row (step 25 000, recomputed from the `L_`/`w_` columns;
`sum w_k L_k = 0.18997` against the logged total 0.18997):

| term | L | w | share |
| --- | ---: | ---: | ---: |
| pde_co2 | 1.274e-1 | 0.5217 | 35.0 % |
| pde_temp | 3.898e-2 | 1.1719 | 24.1 % |
| pde_h2o | 6.010e-2 | 0.5769 | 18.2 % |
| win_h2o | 1.464e-2 | 1.0121 | 7.8 % |
| win_co2 | 7.510e-3 | 1.1911 | 4.7 % |
| bc_co2 | 1.053e-2 | 0.5174 | 2.9 % |
| mass_co2 | 2.102e-3 | 1.9621 | 2.2 % |
| bc_h2o | 7.260e-3 | 0.5595 | 2.1 % |
| mass_h2o | 8.681e-4 | 2.9199 | 1.3 % |
| win_temp | 2.165e-3 | 0.7545 | 0.9 % |
| bc_temp | 1.069e-3 | 0.9732 | 0.6 % |
| energy_glob | 3.054e-4 | 1.7500 (floor) | 0.3 % |

Floor occupancy in the last 500 rows: energy_glob 255/500, win_temp 240/500, mass_co2 133/500,
bc_h2o 61/500, pde_co2 60/500, win_co2 56/500, mass_h2o 55/500, pde_h2o 53/500, bc_co2 47/500,
win_h2o 44/500, pde_temp 8/500, bc_temp 4/500. `energy_glob` sits on its 1.75 floor for half of
the final 500 steps with 0.3 % of the objective.

Progress figure at step 25 000 (1 000-point mid-height slice, z = 1.56 m; panel titles):

| row | t = 0 s | t = 10 s | t = 300 s |
| --- | --- | --- | --- |
| dry CO2 [ppm] | 900.0 [900.0, 900.0] | 797.9 [418.9, 930.4] | 507.4 [409.7, 783.7] |
| wet CO2 [ppm] | 888.3 [888.3, 888.3] | 788.4 [415.3, 918.2] | 503.0 [406.4, 775.7] |
| RH [%] | 50.0 [50.0, 50.0] | 48.9 [39.3, 51.2] | 43.5 [39.8, 47.3] |
| temperature [C] | 22.0 [22.0, 22.0] | 20.8 [17.1, 22.3] | 17.7 [15.4, 20.6] |

The t = 300 s panels still show the window jet band (low CO2 along y ≈ 9 m and down the left
half) and a warmer, CO2-rich lower-centre region near the doors: the field has not mixed to its
steady level at 300 s, consistent with R1.

### R6 — Run health and artefact consistency

* The run completed all 25 000 steps and wrote `model_final.pth` + `model_stage2.pth` at 20:52:20;
  `model_latest.pth` is the same iteration and stage (25 000, stage 2 step 20 000) and no
  `model_interrupted.pth` exists.
* 0 ERROR lines; 1 269 WARNING lines, all the door-stratum top-up notice (`short by N points`,
  N = 1…19: 337 at 1, 273 at 2, 190 at 3, …, one at 19).
* The audit chain has no gaps: audits at 5 000, 10 000, 15 000, 20 000 and 25 000 steps (the
  first 5 000 steps take 1 h 19 m, each further 5 000 1 h 25 m), and `audit_scalars.json` equals
  `audit_025000.json`.
* `scripts/eval_scalars.py` on `model_final.pth` reproduces `audit_scalars.json` on every boolean
  and to float32 round-off on the floats (max 1.8e-4 ppm), so the audit numbers are not stale
  with respect to the checkpoint; exit code 1 (`GATES_FAILED`).
* The synced `run_config.json` keeps the producing host's `geometry_dir` and `output_root`;
  `eval_scalars.py` therefore needs the repo's `geometries/` symlinked at the recorded path for
  the call (created and removed for this evaluation). The recorded flow checkpoint path resolves
  in this checkout and its sha256 matches the checkpoint payload.

## Recommendation

Do not promote `model_final.pth` to the twin. The next thing to settle is R1's budget, by
measurement rather than a new curriculum: recompute the door-outflow residual on a real
`make_batch` draw at a six-window condition (the field's own door mean, the 16.13 divisor, at
both mu 0.5 and mu 1.0) and compare it with the room-mean form on the same field, before deciding
between removing the `max(1, t_ref Q/V)` divisor and restoring a room-mean term. R2 needs a gate
decision first: either compare S1's ΔT with the Robin solution at the model's wall-band
temperature, or accept a well-mixed expectation that a boundary-layer-resolved field cannot meet.
R4's temperature excursion is fixed by the prior handoff, not by the loss.

If a single-lever screen is launched after that measurement, the command shape is (from
`parse_args`; the shipped defaults are the rates this run used — do not pass `--lr`, and
`--max-iters N` overrides every stage length):

```
.venv/bin/python training/train_scalars_pinn.py \
  --flow-checkpoint outputs/2026-12-26/rans_v12_base/model_final.pth \
  --tag scalars_v5 --device mps
```

Expected clock on the training host at the same 1.0 s/step: 25 000 steps ≈ 7.0 h. Evaluation
command, run after the run directory is synced (with the `geometries` symlink at the recorded
`geometry_dir` if the copy carries the training host's path):

```
.venv/bin/python scripts/eval_scalars.py \
  --flow-checkpoint outputs/2026-12-26/rans_v12_base/model_final.pth \
  --scalars-checkpoint outputs/<date>/<tag>/model_final.pth \
  --output outputs/evals/<date>_<tag>/eval_scalars.json --device cpu
```

Watch list, each with its numeric stop trigger:

1. S2 flush dry CO2 at tau = 1 — stop if it lands above 440 ppm (the flow's own Q gives 420.0;
   v2 read 426.7, v3 read 417.0). This is the R1 number.
2. Progress-scenario t = 300 s means — stop above 440 ppm dry CO2 or 16.8 C (steady targets
   423.7 ppm / 16.41 C with Q = 22.23 m³/s).
3. `mass_co2` weighted share at the last row — if it is above 5 % while the S2 flush number at
   item 1 is unchanged, the budget term is being satisfied locally and the divisor/form is still
   the problem, not the weight.
4. S7 `max_under_co2_ppm` and `max_under_temp_c` — stop unless both read 0 (gate value).
5. S1 ΔCO2 rel err — stop if it is above 4 % again while the S4 CO2 slope stays more than 10 %
   below 39.91 ppm / 10 people (current state: +4.89 % at 30 people against a slope of 35.05,
   i.e. −12.2 %).
6. `s/step` — abort if the median exceeds 1.5 s/step on the same host (this run's median 1.0).

## Limits of this evaluation

* Internal consistency only (data-free): S1–S7 compare the field with analytic expectations and
  the trainer's own residuals, not with measurements or a reference CFD solution.
* All minima/maxima quoted are sample statistics: the audit's 256 uniform fluid points (seed 0)
  for S1–S7, 200 points per aperture for the door/window values, 400 lattice points per
  mask-distance band for the wall profile, 600 per aperture for the backbone flux. The 256-point
  sample is not volume weighted and carries no wall weighting.
* The backbone flux is an unweighted area integral at 0.10 m inside the aperture plane; with the
  frame taper applied it would read 20.82 m³/s at the windows and 21.85 m³/s at the doors.
* Loss levels are incomparable across v2, v3 and v4 (mean → mean-square, extremum and
  psychrometric penalties folded into `pde_*`/`mass_*`/`energy_glob`, budget form changed).
  Shares compare within a run only; the v3-to-v4 share comparison in R1 is an association.
* S7 exists only from v4: the v2 and v3 columns have no bound-metric counterpart.
* The v2 and v3 columns are their 10 000-step audits from runs stopped at ~11 000 steps; they are
  not finished-run endpoints, and the v3 run's prior carried CO2/H2O gaps that v4 removed.
* R2's wall-band probe uses the run's own 192x128x64 mask-distance grid; the band means are
  lattice statistics, and the "well-mixed" comparison is the audit's own expectation formula.
* One seed, one flow backbone, one scenario per gate; no parameter sweep was run on the scalar
  model (there is no scalar counterpart of `eval_field_sweep.py`).

## Artefact index

| path | what |
| --- | --- |
| `outputs/2026-12-26/scalars_pinn/run_config.json` | the shipped config as run (incl. producing-host paths) |
| `outputs/2026-12-26/scalars_pinn/launch.log` | 3 788 lines, 2 500 stage rows, 5 audit lines, 1 269 WARNINGs, 0 ERROR |
| `outputs/2026-12-26/scalars_pinn/loss_history.csv` | 25 000 rows x 30 columns (12 terms + 12 weights) |
| `outputs/2026-12-26/scalars_pinn/audit_{005000,010000,015000,020000,025000}.json`, `audit_scalars.json` | the audit chain quoted above |
| `outputs/2026-12-26/scalars_pinn/model_final.pth`, `model_latest.pth`, `model_stage1.pth`, `model_stage2.pth` | checkpoints (iter 25 000 / 25 000 / 5 000 / 25 000) |
| `outputs/2026-12-26/scalars_pinn/progress/iter_*.png` | 27 progress figures; `iter_025000.png` quoted in R5 |
| `outputs/evals/2026-12-27_scalars_v4/eval_scalars_final.json` | `scripts/eval_scalars.py` recompute of `model_final.pth` (this evaluation) |
| `outputs/2026-12-26/scalars_v3_v12/audit_010000.json` | v3 comparison column |
| `outputs/2026-12-22/scalars_pinn/audit_{005000,010000}.json` | v2 comparison column |
| `outputs/evals/2026-12-22_scalars_pinn/eval_scalars.json` | v2 recompute at iteration 11 000 (referred to in the series note) |
| `docs/EVAL_2026-12-22_RANS_TRANSIENT_COLLAPSE_AND_SCALARS.md` | the earlier scalar evaluation (v2, Problem 3) |
| `docs/EVAL_2026-12-18_SCALARS_READINESS.md` | the scalar readiness assessment |
| scratch probes (not in the repo) | `~/.hermes/cache/scratch/probe_scalars_v4.py`, `probe_doors_v4.py`, `probe_wall_t_v4.py`, `probe_wall_profile_v4.py`, `probe_s1_budget_v4.py`, `probe_flow_flux.py` |
