# Evaluation of `outputs/2026-12-27/scalars_v5_full` (coupled scalars v5, 25 000-step full run) — and a review of the proposed 3-D S1 reference swap

Prepared 2026-12-28 10:40 CET from the synced run directory `outputs/2026-12-27/scalars_v5_full`
in this checkout. The `launch.log` first line is the geometry dump at `2026-12-28 00:12:46,372`; the
flow-backbone line at `00:12:50,713` names `outputs/2026-12-26/rans_v12_base/model_final.pth`
`sha256=311836ed247c`, and `prior-free field assembly (arch scalars_rff_mlp_v5)` follows at
`00:12:50,961`. The last line (`2026-12-28 06:39:42,016`) names the producing root
`/Users/wb/Documents/Personal/experiments/dt_pinn_training/outputs/2026-12-28/scalars_v5_full` — the
local directory carries `2026-12-27` while the producing host's log says `2026-12-28`; the recorded
`run_config.json` keeps that host's absolute `geometry_dir` / `output_root` and `device: auto`. The
newest log timestamp equals the mtime of `model_final.pth`, `model_latest.pth`, `model_stage2.pth`,
`audit_025000.json` and `audit_scalars.json` (all `06:39:41-42`), so the copy is complete;
`audit_scalars.json` and `audit_025000.json` are identical (2 307 bytes each). The run was launched
seven minutes after the last trainer commit (`11bab67`/`a0aec64` at `00:05:58`), so the training code
is that tree: v5 prior-free with the linear + quadratic extremum hinge at weight 5.0.

All probes here are read-only on CPU against `model_final.pth` with the run's own
`distance_grids_v1_192x128x64.npz`. The 3-D reference solves are new, separate numpy/scipy/pyamg
scripts in the scratch directory (not in the repo), run on the run's own mask and
`OccupancySpotField`.

## Provenance

| item | value |
| --- | --- |
| run directory | `outputs/2026-12-27/scalars_v5_full` (producing host wrote `.../outputs/2026-12-28/scalars_v5_full`) |
| trainer | `training/train_scalars_pinn.py` at `11bab67` (2026-12-28 00:05:58, 7 min before launch): the v5 tree plus `a0aec64` (hinge at weight 5.0) and its docs page |
| architecture | `scalars_rff_mlp_v5`; 390 531 trainable parameters (390 678 state-dict entries incl. 147 RFF buffer entries); `cond_dim 89, n_rff 48, width 256, layers 4, seed 0`; no prior, `model_shape` keys `cond_dim, layers, n_rff, seed, width` |
| flow backbone | `outputs/2026-12-26/rans_v12_base/model_final.pth`, `sha256 311836ed247c4de6521bc7bb994f36c2a31b1c19a08ca0e1d32802aaf7fb9bb4` (matches the checkpoint payload), arch `fourier_mlp_v12_steady_msrff` |
| schedule as run | stage 1 `warmup` 5 000 steps, lr 1.0e-3 -> 5.0e-4 (cosine); stage 2 `refine` 20 000 steps, lr 5.0e-4 -> 2.5e-5; 25 000 steps, no `--max-iters` |
| batch | `batch_scenarios 8`, `points_interior 8192` (stage 1: 4 096), 64 per window, 48 per door, 256 walls, 128 bulk, 24 per door patch |
| RAR | `rar_every 1000`, `rar_pool 12000`, `rar_fraction 0.15` |
| balancer | enabled, `alpha 0.95`, `beta 0.99`; floors `pde 0.5 / window 0.75 / bc 0.5 / global 1.75` |
| cadences | `log_every 10`, `progress_every 1000`, `save_every 1000`, `audit_every 5000` |
| grid / constants | `distance_grids_v1_192x128x64.npz`; 1 067 194 fluid voxels, spacing `(0.08910, 0.07941, 0.05475)` m, V = 413.4378 m3; `u_max 5.0`, `nu 1.51e-5`, `data_free True`, `seed 0` |
| run period | 2026-12-28 00:12:46 -> 06:39:42 CET = 23 216 s wall (CSV `seconds` 23 209.2 = 6.447 h); 0.928 s/step average |
| artefacts | `launch.log` 3 788 lines: 2 500 stage lines, 1 269 WARNINGs (all `rans stratum door short by N points: topped up from the uniform pool`), 0 ERROR, 5 `audit at step` lines; `audit_005000.json` ... `audit_025000.json` + `audit_scalars.json`; 27 `progress/iter_*.png`; `loss_history.csv` 25 000 rows x 30 columns; `model_stage1` (iter 5 000, 01:24:55), `model_stage2` / `model_latest` / `model_final` (iter 25 000, 06:39:41-42) |
| checkpoint load | `iteration 25000`, `stage_index 2`, `stage_step 20000`, `model_arch scalars_rff_mlp_v5`, `data_free True` |

## Data-free statement and method

**Data-free statement.** Every number in this report is either an internal-consistency gate of the
trainer (closed-room accumulation, flush decay, occupancy slopes), a field statistic of the
checkpoint, or a purpose-built solve of the trainer's own PDE. No measurement, no reference CFD
solution and no external dataset is used; `data_free: true` is recorded in the run config and the
checkpoint payload. A green gate means admissible, never validated.

**Method.** Quoted S1-S7 rows are the run's `audit_025000.json` (identical to
`audit_scalars.json`). The probes load `model_final.pth` with `load_scalar_checkpoint`, rebuild the
audit's 256-point uniform fluid sample (`sample_interior(..., mix=(1, 0, 0, 0))`, seed 0) and two
8 192-point samples (seeds 1, 2), and call `predict_at_points`. Loss rows and weighted shares come
from `loss_history.csv` (`w_k L_k / sum_j w_j L_j`, recomputed per row from the `L_` columns; the
last row's `total` 0.215692 equals the recomputed sum 0.215687).

**The 3-D solve (new).** Finite-volume discretisation of the trainer's own temperature equation
in the shut room on the run's exact 192 x 128 x 64 fluid mask: `dT/dt = div(D grad T) + q`,
`q = SOURCE_HEAT * density` from the trainer's own `OccupancySpotField` with the 30 active spots
(`audit_setup(30, [0.0]*6, ...)` ordering: the first 30 of `spot_coords_m()`, i.e. complete y rows
1.5 / 3.0 / 4.5 m plus 6 of the 8 spots at y = 6.0 m), `D = ALPHA_M + d_occ(30) = 7.28975e-3 m2/s`,
Robin `D dT/dn = -GAMMA_WALL (T - 20)` on every mask wall face except the two door apertures
(Neumann, as the trainer's door BC), `T(0) = 20 C`, 300 s. Integrated volume source
`sum(q) dV = 1.735508 K m3/s` against the analytic `30 * SOURCE_HEAT = 1.735509`; discrete wall faces
473.51 m2, of which 468.04 m2 Robin and 5.46 m2 door-Neumann. Backward Euler and Crank-Nicolson
time marches with a pyamg smoothed-aggregation preconditioned CG (tolerance 1e-12, step-0 residual
<= 4e-13); the matrix is symmetric (`abs(A - A.T).max() < 1e-12`). Validation: (i) in the
well-mixed limit `D -> 1.0 m2/s` the march reads 0.7576 K against the closed-form 0-D value 0.7567 K
computed with the same 468.0 m2 of Robin faces; (ii) two independent operator assemblies agree at
0.9719 K; (iii) the adiabatic limit is the exact integral 1.25931 K.

## Verdict

**The run is a clean, completed 25 000-step run whose only failing gate is S1 temperature; the
proposed reference swap is legitimate in principle but its numbers do not hold. The exact 3-D
diffusion-Robin solve on the run's own mask and 30-spot field reads 0.976 K — above the quoted
[0.85, 0.96] band — for which the checkpoint's 0.895 K still passes the 10 % gate at 8.3 %, by
about 1.7 points. The same solve including the trainer's own vertical Richardson damping reads
1.092 K, for which the checkpoint fails at 18.0 %. So "the 3-D target" is a modelling choice, not a
number, and "all 7 gates green, ready to promote" is true only under the isotropic idealisation; the
checkpoint also carries two defects no S1-S7 gate measures (a +0.10 K / +6 ppm empty-room drift and
a ~10x late-time ventilation deficit).**

Audit gates at 25 000 steps and what the swap would give:

| gate | metric | this run | reference | verdict |
| --- | --- | ---: | --- | --- |
| S1 | dCO2 rel err | 2.21 % (122.372 vs 119.728 ppm) | 0-D 119.728 ppm (exact in 3-D too) | pass |
| S1 | dx_H2O rel err | 0.76 % (4.0746e-4 vs 4.1060e-4) | 0-D 4.1060e-4 (exact in 3-D too) | pass |
| S1 | dT vs 1-D slab | 0.89497 K (14.54 % high) | slab 0.78134 K | **fail** |
| S1 | dT vs 3-D diffusion-Robin | 0.89497 K (8.29 % low) | **0.9759 K** (measured here) | pass (1.7-point margin) |
| S1 | dT vs 3-D with trainer d_z | 0.89497 K (18.03 % low) | 1.0918 K (measured here, dt = 10 s) | **fail** |
| S2 | flush monotone (CO2 at 300 s) | 1400 > 893.1 > 536.2 > 448.5 ppm | only monotone | pass (equilibrium 420.0 ppm) |
| S3 | near > far drop, 3 fields | pass | near > far | pass |
| S4 | slopes > 0 (0/10/20/40) | min CO2 34.71 ppm, min T 0.2364 K | > 0 | pass (analytic 39.91 ppm, -13.0 %) |
| S5 | RH in [0, 100] + cooling | 37.13-43.30 % | bounds | pass |
| S6 | t = 0 max error | 0.0 | < 1e-6 | pass |
| S7 | progress-scenario bounds | max_under_co2 0.0 ppm, max_under_temp 0.0 K | 0.0 / 0.0 | pass |
| — | `all_passed` (S1-S6) | false | all true | false (S1 only) |

## Findings

### R1 — The run is clean and only S1 fails; the audit trend is not monotone

All five audits, S2-S6 pass at every one; S7 passes at four of five (15 000: `max_under_co2_ppm`
9.79); S1 fails at every one on temperature (and on dx at 5 000 / 10 000):

| step | dCO2 ppm (rel) | dx_H2O (rel) | dT vs slab 0.78134 K (rel) | S4 min CO2 slope | S2 CO2 @300 s | S1_pass |
| ---: | --- | --- | --- | ---: | ---: | --- |
| 5 000 | 141.13 (17.88 %) | 3.7993e-4 (7.47 %) | 0.9098 (16.44 %) | 30.86 | 524.0 | false |
| 10 000 | 110.40 (7.79 %) | 4.6853e-4 (14.11 %) | 1.0361 (32.60 %) | 28.98 | 479.8 | false |
| 15 000 | 112.81 (5.78 %) | 3.9286e-4 (4.32 %) | 0.8254 (5.64 %) | 32.73 | 457.8 | false |
| 20 000 | 118.90 (0.70 %) | 4.0260e-4 (1.95 %) | 0.9173 (17.40 %) | 34.08 | 450.7 | false |
| 25 000 | 122.37 (2.21 %) | 4.0746e-4 (0.76 %) | 0.8950 (14.54 %) | 34.71 | 448.5 | false |

* CO2 and moisture converge properly: 17.9 % -> 2.2 % and 7.5 % -> 0.76 %; the screen's -10.8 % dx
  miss is closed. S4's CO2 slope rises 30.9 -> 34.7 ppm per 10 people, still -13.0 % against the
  analytic 39.91.
* Temperature does not converge: 0.910, 1.036, 0.825, 0.917, 0.895 K — a 0.21 K (25 %) swing
  between the 15k and 20k checkpoints, and the final value (+14.5 %) is worse than the 5 000-step
  screen's +5.10 % (0.82119 K). The gate outcome is a property of the checkpoint, not of the run.
* Loss is quiet: `total` 0.982 -> 0.169 (medians over the first / last 1 000 rows); `pde_co2`
  0.307 -> 0.106, `pde_h2o` 0.146 -> 0.046, `pde_temp` 0.0415 -> 0.0145, `mass_co2` 0.079 -> 0.0027,
  `energy_glob` 0.026 -> 0.0004. No term is stalled. Median weighted shares over steps 24 001-25 000:
  pde_co2 42.9 %, pde_h2o 20.2 %, pde_temp 5.4 %, win_co2 4.7 %, win_h2o 4.0 %, bc_co2 3.2 %,
  mass_co2 3.2 %, bc_h2o 2.4 %, mass_h2o 2.0 %, win_temp 0.6 %, energy_glob 0.4 %, bc_temp 0.3 %.
  The Robin wall BC remains the smallest weighted term (last-row share 0.12 %).

### R2 — The 3-D diffusion-Robin target is 0.976 K, not [0.85, 0.96]; and the slab is 25 % low

Measured on the run's exact 192 x 128 x 64 mask with the trainer's 30-spot source, D = 7.28975e-3
m2/s, gamma = 3.30573e-3 m/s, Robin on the 468.04 m2 of mask wall faces, doors Neumann, 300 s:

| variant | 300 s volume-mean dT | note |
| --- | ---: | --- |
| backward Euler, dt = 10 s (30 steps) | 0.9679 K | 61 s |
| backward Euler, dt = 5 s (60 steps) | 0.9719 K | 110 s |
| Crank-Nicolson, dt = 5 s (60 steps) | 0.9759 K | 100 s |
| Richardson from the two BE runs, dt -> 0 | **0.9759 K** | `0.9719 + (0.9719 - 0.9679)` |
| gamma scaled to the budget's 486.8 m2 | 0.9645 K | wall-area convention, -0.7 % |
| direct steady state (`A T = q`) | 1.9026 K | context; slab steady is 1.2169 K |
| trainer's own d_z damping, Picard (dt = 10 s) | 1.0918 K | see R5 |
| same on the 96 x 64 x 32 grid | 1.0327 K | V 379.15 m3, 444.3 m2 faces — grid-dependent |

* **The slab underestimates the 3-D value by 24.9 %** (`0.9759 / 0.78134 - 1`). The mechanism is
  geometric: at 300 s the diffusive length `sqrt(D t)` is 1.48 m while the 30 occupants sit at
  z = 1.2 m and >= 0.745 m from every wall; the slab puts a uniform source in a layer of thickness
  `L = V/A = 0.8493 m` (every element 0.42 m from the wall) and so over-predicts wall loss. The 3-D
  transient keeps 77.5 % of the adiabatic 1.2593 K, the slab 62.0 %, the 0-D 59.0 %. At steady
  state the gap is larger still (1.9026 vs 1.2169 K).
* **The quoted band [0.85, 0.96] K is below the exact solve**: its top edge 0.96 is 1.7 % under
  0.9759. The earlier estimates were lower still (the v5 plan's risk 2 said 0.82-0.86 K; the v5
  improvement document's 1.00 was the midpoint of the adiabatic and 0-D values, not a solution).
  Three successive "box" guesses and the slab all fall short; only the grid solve gives the number.
* **The grid matters**: the 96 x 64 x 32 lattice holds 379.15 m3 against 413.44 m3 (a coarser flood
  fill loses 8 % of the volume) and reads 1.0327 K, +5.8 %. A 3-D reference is defined for the grid
  it was solved on; the audit's smoke grid would need its own solve or a pinned value.
* **Two time-march checks**: the well-mixed limit (D = 1 m2/s) reproduces the closed-form 0-D value
  to 0.12 % (0.7576 vs 0.7567 K) and the source integral is exact to 1e-6. The 2-minute solve
  premise is fair: one 300 s march costs 61-110 s on this machine (operator assembly 0.9 s).

### R3 — The proposed decision rule is post-hoc, and read literally it does not fire

* The rule says: adopt the 3-D target only if it "lands in [0.85, 0.96] K (as the box solve
  predicts)". The band's midpoint is 0.905, the checkpoint's own measured value 0.89497 (dense mean
  0.8878); the band clearly brackets the answer being tested. The exact solve reads 0.9759 — 1.7 %
  **above** the band — so the stated condition is false and the plan's `if` branch does not execute,
  even though the gate would in fact pass (8.29 % < 10 %).
* The right criterion is orthogonal to the outcome: a 3-D solve on the trainer's own mask, constants
  and source field is a strictly better physics reference than a 1-D slab, so it should be adopted
  as the reference whether the checkpoint passes or fails; then report the gate result. Conditioning
  adoption on "the gate turns green" makes the new reference a fitted quantity.
* The gate arithmetic for the 25k checkpoint (measured m = 0.89497, 10 % relative tolerance):
  passes for any reference R in `[m/1.1, m/0.9] = [0.8136, 0.9944]`; with the dense 8 192-point mean
  m = 0.8878 the window is `[0.8071, 0.9864]`. Against R = 0.9759 the acceptable reading band is
  `[0.8783, 1.0735]` — the measured 0.895 clears the lower bound by 1.7 points. Against the
  trainer's own damped PDE solve (R = 1.0918) the window is `[0.9826, 1.2010]` and 0.895 fails.
* Because S2-S6 and S7 are already true at 25 000, adopting R = 0.9759 does turn all seven green:
  `S1_pass = err_co2 < 4 % and err_x < 4 % and err_temp < 10 %` becomes true (2.21 %, 0.76 %,
  8.29 %) and `all_passed` follows. So the arithmetic of the claim is right, the premise is not.

### R4 — The pass margin is the size of the audit's own noise

* Audit sample (256 points, seed 0): dT = 0.89497 K. Dense 8 192-point means: 0.8912 K (seed 1),
  0.8844 K (seed 2) -> 0.8878 K; a 256-point subsample of the dense field has sd 0.022-0.023 K
  (2.6 %) about the volume mean. The field is not a uniform offset: T mean 20.891 K, std 0.385 K,
  min 19.898, max 21.911 K at tau = 1.
* Against R = 0.9759 the error is 8.29 % on the audit sample and 9.03 % on the dense mean — 1.0 to
  1.7 percentage points under the 10 % gate. The window closes at a reference 2 % higher (0.9944)
  or 17 % lower (0.814); the measured variants in R2 span 0.9645 (pass at 7.2 %) to 1.0327 (fail
  at 13.3 %).
* The 15 000-step checkpoint of the same run read 0.8254 K: against the 3-D 0.9759 that is 15.4 %
  (fail). Only the final checkpoint passes, and the audit's own checkpoint-to-checkpoint scatter
  (0.825-1.036 K) is larger than the gate margin.

### R5 — "The trainer's own PDE" carries two temperature terms the isotropic diffusion-Robin solve omits

`cdr_residual` in the trainer's closed-room path (`interior_residuals_for_scenario`) carries two
temperature terms the proposed solve leaves out:

* **Vertical Richardson damping.** The temperature diffusivity is anisotropic: `d_z = D / (1 +
  5 * coupling * max(0, Ri))`, `Ri = (g / Tv) (dTv / dz) / (shear^2 + 1e-4)`, `coupling = 1` in
  stage 2 (ramp 0). In a shut room the frozen flow is exactly zero so `shear^2 = 0` and the floor
  does all the work: `Ri = 335 * dTv/dz`. Any positive (stable) vertical gradient above 0.003 K/m
  damps the vertical diffusivity by more than half. Solving the 3-D problem with this damping (two
  Picard passes from the isotropic field, dt = 10 s) reads **1.0918 K** instead of 0.9679 K (+12.8 %);
  34 % of the fluid carries damping < 0.1, 29 % after the second pass, and the damping field's mean
  moving 0.653 -> 0.710 says the fixed point is near. Against 1.0918 the checkpoint's 0.895 K
  is 18.0 % low — the S1 gate fails.
* **Buoyancy advection.** `u_total = u_flow + w_buoy(pred T, pred x)`, with
  `w_buoy = 0.35 * sqrt(g * 0.5 m * |Tv - <Tv>| / <Tv>) * sign`. On the checkpoint's own S1 field at
  tau = 1: `|w_buoy|` mean 0.0239 m/s, p95 0.0383, max 0.0455 m/s - an advective length of 7.2 m
  over 300 s against the 1.48 m diffusive length (Peclet ~ 5 on the diffusive length, 7 on the
  metre reference). This term is not in any diffusion
  solve and it is nonlinear in the predicted field. (The flow backbone contributes nu_t ~ 1e-6
  m2/s at mu = 0, 0.01 % of D — negligible; the closed-room transport in the trainer's PDE is
  advection-dominated by the model's own buoyancy speed.)
* So the "true 3-D PDE target" is a family: 0.9759 K (isotropic diffusion-Robin), 1.0918 K (with
  the trainer's d_z), a different number again with w_buoy or a different shear floor. Whichever is
  adopted must be named with the terms included and omitted; calling the isotropic one "the
  trainer's own PDE" is wrong by the +12.8 % the damping alone adds.

### R6 — The empty-room drift is ~10-13 % of the S1 signals and is what S4's miss is

Closed room, no people, initial 800 ppm / 22.00 C / 50 % RH (audit `audit_setup(0, [0]*6, ...)`),
tau = 1: CO2 806.02 ppm (+6.02), T 22.103 C (+0.103 K), x_H2O 0.01305 (+3e-5), RH 49.8 %.
Conservation says the field should hold exactly (`phi0` is uniform and no source is active; the
S6 gate at tau = 0 is exact). Consequences:

* S1's dT 0.89497 K = a source response of ~0.792 K plus the ~0.103 K drift (assuming the drift at
  the 20 C S1 state is the same size as the 0.103 K measured at the 22 C S4 state). The source
  response 0.792 K is the slab 0.7813 K (+1.4 %) and 18.8 % below the 3-D 0.9759 K. The 8.3 % pass
  against 0.976 is the drift covering an ~19 % source shortfall.
* The occupancy sweep (shut room at 300 s, per-10-person increments relative to N = 0):
  0.236 (0->10), 0.251 (10->20), 0.278 (20->40) K per 10 people; the 3-D reference gives
  0.9759 / 3 = 0.325 per 10 and the slab 0.260. S4's min temperature slope 0.2364 vs slab 0.260.
* S4's CO2 min slope 34.71 ppm is the drift: N = 10 reads 840.74 from 800 (40.74 ppm, +2.1 % of the
  analytic 39.91); the reported slope is 840.74 - 806.02 = 34.71 (-13.0 %). The per-person source
  is right; the empty-room baseline is the defect.
* S7's exact-zero bound is met at 25 000 (0.0 ppm / 0.0 K) and missed at 15 000 on CO2 (9.79 ppm);
  the drift shows the model does not conserve a closed-empty field to better than 6 ppm / 0.1 K.

### R7 — The ventilated exchange stays ~10x below the backbone's flux (S2/S7 pass on weaker tests)

S2 flush (0 people, six windows at mu = 0.5, initial 1 400 ppm / 28 C), audit means at 25 000:
1 400.0 / 893.09 / 536.22 / 448.52 ppm at 0 / 15 / 60 / 300 s (matching the audit's `S2_co2_means`).
Pairwise CSTR fits `420 + 980 exp(-t/tau)` give `Q_eff = V/tau`: 12.90 m3/s over 15-60 s but only
2.42 m3/s over 60-300 s (4.07 m3/s over 15-300 s). The backbone delivers 23.505 m3/s at mu = 0.5
(V/Q = 17.6 s), so 300 s is 17 time constants and the well-mixed value is 420 ppm; the room-mean
equilibrium is 420.0 ppm / 16.77 C and the field sits at 448.52 ppm / 17.323 C. The progress
scenario (15 people, six windows at mu = 0.5) at 300 s reads CO2 452.8 mean [424.4, 551.1],
T 16.9 [16.4, 18.0], RH 44.4 % against its 423.5 / 16.42 equilibrium. The S2 gate only tests
monotone decrease (`S2_pass`), and S7 only the bounds, so both are green while the exchange deficit
persists (v4 @25k 3.1 m3/s, v5 screen 4.6, this run 2.4-4.1 at late time). The S1 reference swap
does not touch it.

### R8 — What the swap touches if it is adopted (it is an audit-side change, not a retrain)

* `audit_scalars_field` calls `closed_room_expected_delta_slab_robin` synchronously (0.12 s,
  numpy) and logs `S1_expected_temp_c` / `_0d_c` / `_adiab_c`. A 3-D solve on the production grid
  costs 61-110 s per call in the scratch implementation — acceptable once at an audit every 5 000
  steps, but it needs the run's `grids` and an `OccupancySpotField` (both reachable inside the audit
  already take `grids`, `geometry`, `fluid`). Pin either a committed solver plus a cached value, or
  a constant with a test that reproduces it from the solver.
* The reference is grid-dependent (0.9759 on 192 x 128 x 64, 1.0327 on 96 x 64 x 32, and the smoke
  audit's slab value is already 0.8163 K rather than 0.7813): the smoke's S1 expectation and
  `tests/test_scalars_training.py` (`S1_expected_temp_c > S1_expected_temp_0d_c`) need the value the
  grid produces.
* `docs/coupled-scalars.html` (built by `docs/build_model_docs.py`, drift-tested by
  `tests/test_model_docs.py`) states the 1-D slab 0.7813 K and must be rebuilt with the new
  reference and its derivation.
* `scripts/eval_scalars.py` on this checkout needs the geometry fallback first: the checkpoint
  records `geometry_dir /Users/wb/Documents/Personal/experiments/dt_pinn_training/geometries`, which
  does not exist here, and `load_audit_scene` calls `load_geometry(cfg.geometry_dir)` directly (the
  documented symlink workaround, or route through `load_scalar_checkpoint`'s fallback).
* CO2 and moisture need no new reference: in the closed room they have no wall sink, so their
  volume mean is exactly `N S t / V` at any time, in any geometry, whatever the diffusion solve;
  only temperature moves. That part of the proposal's logic is right.

### R9 — "Ready to promote" exceeds what the seven gates measure

With the isotropic 3-D reference all seven flags read true at 25 000 (`S1_pass`, `S2`-`S6`, `S7`,
`all_passed`), and no retrain is needed. But the gates are data-free consistency checks, and the
checkpoint carries three facts they do not gate: the 8.29-9.03 % S1 temperature margin (R4), the
+6.0 ppm / +0.103 K empty-room drift (R6), and the 10x late-time ventilation deficit (R7). The
"promote" decision is therefore the user's, on the strength of those recorded limits — not a
consequence of the flags. Promotion into the twin also needs the serving contract (a `ModelKind`
and the two-path flow + scalars checkpoint), which is a separate plan; nothing in this run is a
serving artefact.

## Recommendation

1. **Do not encode the band's rule.** Compute the reference first, adopt it unconditionally, and
   report the gate against it. The value this measurement gives for the isotropic diffusion-Robin
   problem on the run's own grid is **0.9759 K** (BE dt = 5: 0.9719; BE dt = 10: 0.9679; CN dt = 5:
   0.9759; Richardson 0.9759), with `D = 7.28975e-3 m2/s`, `gamma = 3.30573e-3 m/s`, 468.04 m2 of
   mask Robin faces + 5.46 m2 door Neumann, 30 active spots in `spot_coords_m()` order, 300 s,
   T(0) = T_room = 20 C. Wall-area convention (budget 486.8 m2 -> 0.9645 K) and grid (96 x 64 x 32
   -> 1.0327 K) shift it at the percent level; name both in the constant's comment.
2. **Decide which PDE the reference is, in writing.** If "the trainer's own PDE" is meant literally,
   the solve must include `d_z = D / (1 + 5 max(0, Ri))` (Ri with `shear = 0`, floor 1e-4) and
   `w_buoy`, which changes the target to ~1.09 K and beyond (R5) and flips the gate to a fail at
   18 %. A diffusion-Robin reference is defensible only when labelled as that idealisation, with the
   two omitted terms named beside the constant.
3. **If the isotropic 0.9759 K reference is adopted**: log `S1_expected_temp_slab_c 0.78134` beside
   `S1_expected_temp_c 0.9759`, state `S1_temp_rel_err 8.29 %` on the 25 000 checkpoint as a pass
   with a 1.7-point margin, rebuild the docs page, and record in the run's evaluation that the
   temperature reference moved by +24.9 % and why (geometric wall distance, not a fit).
4. **Before calling the checkpoint promoted**, write down the two open defects with these numbers
   in the promotion note: empty-room drift +6.02 ppm / +0.103 K at 300 s (and S4's 34.71 vs 39.91
   slope is this drift), late-time flush `Q_eff` 2.42 m3/s vs the backbone's 23.505 m3/s (448.5 vs
   420.0 ppm at 300 s). If the next iteration is commissioned, those two are the targets — both are
   training-objective/sampler issues, not reference-gate issues.
5. **Cost check.** No retrain for the reference swap; one `scripts/eval_scalars.py` run with the
   geometry fallback plus one 61-110 s 3-D solve (or a pinned constant). The multi-scenario
   evaluation of this checkpoint (below) needs no new code either.

## Multi-scenario probe (the "multiple scenario case" on this checkpoint)

256 uniform fluid points (seed 0), `audit_setup` scenarios, room means at tau = 0 / 0.5 / 1.0:

| scenario | CO2 @300 s [ppm] (sd) | x_H2O @300 s | T @300 s [C] (sd) | RH @300 s | reference |
| --- | ---: | ---: | ---: | ---: | --- |
| closed 30 people (420 ->) | 542.37 (26.7) | 0.01192 | 20.895 (0.38) | 49.0 % | dCO2 119.73, slab dT 0.781, 3-D dT 0.976 |
| closed 0 people (800 ->) | 806.02 (11.4) | 0.01305 | 22.103 (0.22) | 49.8 % | 800 / 22.000 (drift +6.0 ppm, +0.103 K) |
| closed 10 people | 840.74 (16.7) | 0.01317 | 22.339 (0.26) | 49.5 % | 839.9 ppm; +0.236 K source response vs +0.248 (0-D) / +0.260 (slab) / +0.325 (3-D), linearised per 10 people |
| closed 20 people | 881.10 (22.4) | 0.01329 | 22.605 (0.32) | 49.2 % | 879.8 ppm; +0.502 vs 0.495 / 0.521 / 0.651 |
| closed 40 people | 969.54 (32.0) | 0.01356 | 23.215 (0.44) | 48.4 % | 959.6 ppm; +1.112 vs 0.991 / 1.042 / 1.301 |
| flush empty mu 0.5 (1400 ->) | 448.52 (21.3) | 0.00760 | 17.323 (0.33) | 39.0 % | 420.0 ppm / 16.77 C well-mixed |
| 15 people half-open | 453.65 (21.1) | 0.00840 | 16.888 (0.24) | 44.3 % | 423.5 ppm / 16.42 C |
| 15 people closed | 960.08 (19.5) | 0.01323 | 22.465 (0.29) | 49.4 % | 900 + 59.9 ppm, +0.39 K (slab) |
| cold-dry outdoor mu 0.5, 15 p (5 C / 30 %) | 445.41 (17.8) | 0.00290 | 6.295 (0.43) | 30.7 % | 6.12 C well-mixed |
| hot-humid outdoor mu 0.5, 15 p (32 C / 80 %) | 452.72 (10.6) | 0.03748 | 31.288 (0.23) | 83.3 % | 31.4 C well-mixed |

Reads: the direction and magnitude of the outdoor-air responses (cold-dry 6.295 vs 6.12 C; hot-humid
31.288 vs 31.4 C), the occupancy ordering and S3/S7 shapes are all sensible; the misses are the
two documented ones — the closed-room empty drift (all closed rows carry the +6 ppm / +0.1 K
baseline) and the ~25-30 ppm residual above the flush equilibrium at tau = 1.

## Limits of this evaluation

* The 3-D reference solves are mine (scratch scripts, not repo code). They share a half-cell Robin
  treatment (gamma / (1 + gamma h / 2D)) and a face-averaged anisotropic conductance; validated
  against the 0-D well-mixed limit (0.12 %), two independent assemblies, three time schemes, and
  the exact source integral. The anisotropy in R5 is a Picard approximation (2 passes, T gradient
  only, x_H2O gradient dropped) and omits the w_buoy advection, so 1.0918 K is a two-pass
  approximation, not a converged reference, and the w_buoy term is not accounted for at all.
* The 3-D value is a volume mean over fluid voxels; the audit compares a 256-point sample mean
  (sd 2.6 %, R4). The empty-room drift decomposition (0.895 = 0.792 + 0.103) assumes the drift at
  the 20 C S1 state equals the 0.103 K measured at the 22 C S4 state.
* The 96 x 64 x 32 grid is a different domain (V 379.15 vs 413.44 m3), so its 1.0327 K is a
  volume/grid effect, not a mesh-refinement error.
* The multi-scenario probe is 256 points per scenario, one seed, one checkpoint; its sd column is
  the spatial spread, not the sampling noise of the mean (which is sd / 16).
* Everything is internal consistency: `data_free: true`, no measurement, no validation.

## Artefact index

* `outputs/2026-12-27/scalars_v5_full/run_config.json` — as-run config (host paths, `device auto`)
* `outputs/2026-12-27/scalars_v5_full/audit_005000.json` ... `audit_025000.json`, `audit_scalars.json` (= `audit_025000.json`)
* `outputs/2026-12-27/scalars_v5_full/loss_history.csv` — 25 000 rows x 30 columns
* `outputs/2026-12-27/scalars_v5_full/launch.log` — 3 788 lines
* `outputs/2026-12-27/scalars_v5_full/progress/iter_*.png` — 27 images
* `outputs/2026-12-27/scalars_v5_full/model_{stage1,stage2,latest,final}.pth`
* `outputs/2026-12-27/scalars_v5_full/distance_grids_v1_192x128x64.npz`
* scratch probes (outside the repo): `~/.hermes/cache/scratch/probe_scalars_v5_full.py`,
  `probe_multiscenario_v5_full.py`, `multiscenario_v5_full.json`, `s1_3d_solve.py`,
  `s1_3d_variants.py`, `s1_3d_aniso.py`, `s1_3d_check_dilute_limit.py` (+ `.log` files)
* earlier reports: `docs/EVAL_2026-12-27_SCALARS_V4_FULL_RUN.md`, `docs/EVAL_2026-12-27_SCALARS_V5_5K_SCREEN.md`
* plan: `.hermes/plans/2026-12-27_214710-scalars-v5-prior-free-execution.md` (risk 2's 0.82-0.86 K
  estimate), `.hermes/plans/2026-12-28_000010-scalars-v5-post-screen-update.md`
