# Evaluation of `outputs/2026-12-26/scalars_v5_screen` (coupled scalars v5, 5 000-step screen — prior-free assembly, room-mean budget, shut-room source parity, pooled extremum guard, slab S1 reference)

Prepared 2026-12-27 23:55 CET from the synced run directory
`outputs/2026-12-26/scalars_v5_screen` in this checkout. The `launch.log` first line is the
geometry dump at `2026-12-27 22:27:41,745` and its last line (`2026-12-27 23:43:08,361`) names
the producing root `/Users/wb/Documents/Personal/experiments/dt_pinn_training/outputs/2026-12-27/scalars_v5_screen`;
the recorded `run_config.json` keeps that host's absolute `geometry_dir` and `output_root` and
`device: auto`. The newest log line timestamp (`23:43:08`) equals the mtime of `model_final.pth`,
`model_latest.pth`, `model_stage2.pth` and `audit_scalars.json`, so the copy is complete;
`cmp audit_scalars.json audit_005000.json` is identical (one audit in the run). The screen was
launched at `22:27:41`, after the last trainer commit `38e98d8` (`22:25:19`), so the training
code is that commit. Read-only probes on CPU (`probe_s7_v5_screen.py` and a dense field
statistic loop) ran against `model_final.pth` with the run's own grid file.

## Provenance

| item | value |
| --- | --- |
| run directory | `outputs/2026-12-26/scalars_v5_screen` (producing host wrote `outputs/2026-12-27/scalars_v5_screen`) |
| trainer | `training/train_scalars_pinn.py` at `38e98d8` (2026-12-27 22:25:19, two minutes before launch): the v5 commits `4808366`, `5e38411`, `bdc5e54`, `9fd47a3`, `eb0d14b`, `5a4fa85`, `3bf979c` plus the duplicate `door_g` reshape refactor |
| architecture | `scalars_rff_mlp_v5`; 390 531 trainable parameters (390 678 state-dict entries including the 147 RFF buffer entries); `cond_dim 89, n_rff 48, width 256, layers 4, seed 0`; no `vent_prior`, no `prior_handoff_gain`, `model_shape` keys `cond_dim, layers, n_rff, seed, width` |
| flow backbone | `outputs/2026-12-26/rans_v12_base/model_final.pth`, `sha256 311836ed247c4de6521bc7bb994f36c2a31b1c19a08ca0e1d32802aaf7fb9bb4` (matches the checkpoint payload), arch `fourier_mlp_v12_steady_msrff` |
| schedule as run | `max_iters 2500`: stage 1 `warmup` 2 500 steps, lr 1.0e-3 → 5.0e-4 (cosine); stage 2 `refine` 2 500 steps, lr 5.0e-4 → 2.5e-5 (cosine); 5 000 steps total (the full run would be 5 000 + 20 000 at the same lr ladder) |
| batch | `batch_scenarios 8`, `points_interior 8192` (stage 1: 4 096), 64 per window, 48 per door, 256 walls, 128 bulk, 24 per door patch |
| RAR | `rar_every 1000`, `rar_pool 12000`, `rar_fraction 0.15` |
| balancer | enabled, `alpha 0.95`, `beta 0.99`; floors `pde 0.5 / window 0.75 / bc 0.5 / global 1.75` |
| cadences | `log_every 10`, `progress_every 1000`, `save_every 1000`, `audit_every 5000` |
| grid / constants | `distance_grids_v1_192x128x64.npz`; `u_max 5.0`, `nu 1.51e-5`, `data_free True`, `seed 0` |
| run period | 22:27:41 → 23:43:08 CET on 2026-12-27 = 4 527 s wall (log `seconds` column 4 520.4 = 1.256 h); median 0.900 s/step (CSV diffs: mean 0.904, p95 1.000, max 2.9) |
| artefacts | `launch.log` 771 lines: 250 stage-1 + 250 stage-2 lines, 256 WARNINGs (all `rans stratum door short by N points: topped up from the uniform pool`, N = 1…15), 0 ERRORs, 1 `audit at step` line; `audit_005000.json` + `audit_scalars.json`; 8 `progress/iter_*.png` (1, 1 001, 2 001, 2 500, 2 501, 3 501, 4 501, 5 000); `loss_history.csv` 5 000 rows x 30 columns; `model_stage1` (iter 2 500, stage 1, 23:03:46), `model_stage2` / `model_latest` / `model_final` (iter 5 000, stage 2 step 2 500) |
| checkpoint load | `iteration 5000`, `stage_index 2`, `stage_step 2500`, `model_arch scalars_rff_mlp_v5`, `data_free True` |

## Data-free statement and method

**Data-free statement.** Every number in this report is an internal-consistency check against
analytic expectations (closed-room accumulation, CSTR exchange, the trainer's own budget) or a
field statistic of the checkpoint. No measurement, no reference CFD solution and no external
dataset is used; `data_free: true` is recorded in the run config and the checkpoint payload. A
green gate here means admissible, never validated, and a 5 000-step screen is a floor, not an
endpoint (the stage-2 cosine is compressed into 2 500 steps: lr reaches the full run's final
2.5e-5 at step 5 000 instead of 25 000).

**Method.** The quoted S1–S7 numbers are the run's own `audit_005000.json` rows. The probes load
`model_final.pth` with `load_scalar_checkpoint`, rebuild the audit's 256-point uniform fluid
sample (`sample_interior(..., mix=(1, 0, 0, 0))`, seed 0) and a denser 8 192-point sample
(seed 1), evaluate the progress scenario (`scalar_progress_scenario`: 15 people, six windows at
mu = 0.5, initial 900 ppm / 50 % / 22 °C, outdoor 420 ppm / 16 °C / 45 %) with
`predict_at_points` at tau = 0.05, 0.2, 1.0, and compute the well-mixed references with the
flow backbone's own window inflow at mu = 0.5 (`q_in 23.505 m³/s`, V/Q = 17.59 s, A·gamma_wall =
1.609 m³/s, V = 413.4378 m³). Loss rows are the per-step `loss_history.csv`; weighted shares are
`w_k L_k / sum_j w_j L_j` recomputed from the same row (the last row's `total` 0.152634 agrees
with the recomputed sum 0.152635).

Loss levels are **not** comparable with the v4 runs: v5 deletes the frozen prior, closes the
global budget with the room mean instead of the door-outflow flux, divides the shut-room budget
by `shut_accumulation_scale`, and moves the extremum penalty out of `mass_*`/`energy_glob` into
one pooled term inside `pde_*`. The S1 temperature reference also changed (0-D 0.7430 K →
1-D slab 0.7813 K, with `S1_expected_temp_0d_c` and `S1_expected_temp_adiab_c` logged beside it);
v4's 40.6 % is against the 0-D 0.7430 and is +33.7 % against the slab.

## Verdict

**The prior-free v5 clears the closed-room and flush triggers (S1 ΔCO₂ 2.47 %, S1 ΔT 5.10 % of
the slab, S2 flush 455.5 ppm at 300 s), but the screen fails its S7 trigger: at t = 300 s the
progress field dips below the outdoor floor at 75 of 256 audit points for temperature (worst
15.28 °C, −0.72 K) and 62 of 256 for CO₂ (worst 400.8 ppm, −19.2 ppm). Under the plan's T10a
rule (trigger 4, `max_under_temp_c <= 0.01 K`) the 25 000-step run is not launched as-is until
that is decided.**

T10a proceed/stop triggers, read from `audit_005000.json` and `loss_history.csv`:

| # | trigger | screen bound | v5 @5k | verdict |
| --- | --- | --- | ---: | --- |
| 1 | S2 flush dry CO₂ at tau = 1 | <= 485 ppm (stop >= 550) | 455.51 ppm | **pass** (under the review's < 460 target too) |
| 2 | S1 ΔCO₂ rel err | < 15 % | 2.47 % | **pass** |
| 3 | S1 ΔT against the slab 0.7813 K | below v4's 1.044 K | 0.82119 K (+5.10 %) | **pass** |
| 4 | S7 `max_under_temp_c` / watch `max_under_co2_ppm` | <= 0.01 K / <= 8.0 ppm | 0.7152 K / 19.18 ppm | **FAIL** (temp) and watch exceeded |
| 5 | stage-2 `pde_temp` max/median | not measurable in a screen | 2.10× over the 2 500 compressed stage-2 steps | n/a |
| 6 | median s/step | <= 1.5 | 0.900 | **pass** |

Audit gates and the plan's "v5 @5k (screen)" candidates:

| gate | metric | v4 @5k | v4 @25k | v5 @5k (screen) | screen candidate | status |
| --- | --- | ---: | ---: | ---: | --- | --- |
| — | `all_passed` (S1–S6) | false | false | false | S2–S6 true | S1 false (Δx), S7 false |
| S1 | ΔCO₂ rel err | 19.18 % | 4.89 % | 2.47 % | < 10 % | pass |
| S1 | Δx_H2O rel err | 21.76 % | 1.70 % | 10.76 % | < 10 % | miss (borderline) |
| S1 | ΔT rel err (slab 0.78134 K) | 41.24 % (vs 0-D) | 40.57 % (vs 0-D) | 5.10 % | < 15 % | pass |
| S1 | closed-room pass | false | false | false | all three | fail on Δx only |
| S2 | dry CO₂ at tau = 1 | 616.44 ppm | 524.61 ppm | 455.51 ppm | <= 485 | pass |
| S2 | temperature at tau = 1 | 19.58 °C | 18.61 °C | 17.39 °C | <= 17.6 | pass |
| S3 | near drop > far drop (3 fields) | pass | pass | pass | all three | pass |
| S4 | slopes > 0 (0/10/20/40 people) | pass | pass | pass | all positive | pass |
| S4 | dry CO₂ slope [ppm / 10 people] | 29.43 | 35.05 | 25.80 | >= 34.0 | miss (analytic 39.91, −35.4 %) |
| S5 | RH range [%] | 27.2–50.5 | 32.1–59.2 | 32.76–43.24 | [0, 100] + cooling | pass |
| S6 | t = 0 max error | 0.0 | 0.0 | 0.0 | < 1e-6 | pass |
| S7 | max under 420 ppm | 0.0 | 10.94 | 19.18 | <= 8.0 | miss |
| S7 | max under 16.0 °C | 0.0 | 0.111 | 0.7152 | <= 0.01 | **FAIL** |

## Findings

### R1 — The closed-room temperature gate is met for the first time; Δx is now the S1 miss

The audit's S1 is a closed 30-person room over 300 s against the closed-form expectation:

* **ΔT 0.82119 K against the slab 0.78134 K = +5.10 %** (gate 10 %). v4 read 1.049 K at 5 000
  and 1.044 K at 25 000 steps, both +33–34 % against the same slab. The 5.10 % figure also lands
  at the low edge of the 0.82–0.86 K 3-D estimate recorded as risk 2 of the plan (the occupants
  at z = 1.2 m sit ≥ 0.745 m from every wall, so a box holds more warm volume than the 0.849 m
  slab).
* **ΔCO₂ 122.686 ppm against 119.728 ppm = +2.47 %** (gate 4 %; v4 4.89 % at 25 000).
* **Δx_H2O 3.6643e-4 against 4.1060e-4 = −10.76 %** (gate 4 %) → `S1_pass` false. v4 at 5 000 was
  −21.76 % and reached −1.70 % by 25 000; the v5 screen sits about midway, still low.

The provenance keys are present and ordered as expected: `S1_expected_temp_c 0.78134`,
`S1_expected_temp_0d_c 0.74298`, `S1_expected_temp_adiab_c 1.25933`.

### R2 — The ventilated exchange is ~2× v4's at the same step, still short of the well-mixed rate

S2 flushes an empty room (0 people, six windows at mu = 0.5, initial 1 400 ppm / 28 °C) back to
outdoor air. Reading the two readings as exponential decays against the well-mixed rate
(τ₀ = V/Q_in = 17.59 s for the flow backbone's 23.505 m³/s):

| time | v5 CO₂ [ppm] | τ_eff [s] | Q_eff [m³/s] | v4 @25k CO₂ | Q_eff | v4 @5k Q_eff | well-mixed CO₂ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15 s (tau 0.05) | 1 022.44 | 30.8 | 13.4 | 1 086.68 | 10.6 | 9.8 | 837.7 |
| 60 s (tau 0.20) | 615.09 | 37.2 | 11.1 | 806.98 | 6.4 | 6.1 | 452.3 |
| 300 s (tau 1.0) | 455.51 | 90.4 | 4.6 | 524.61 | 3.1 | 2.2 | 420.0 |

Temperature at the same points: 28 → 22.87 → 18.12 → 17.39 °C (v4 @25k 28 → 24.49 → 20.95 →
18.61). The early exchange is the best any run has produced (Q_eff 13.4 m³/s at 15 s, 57 % of
the backbone's 23.5 m³/s; v4 25 000: 45 %), but the tail stalls: the last 35.5 ppm above
ambient takes a τ of ~90 s instead of 17.6 s. The room-mean budget with the room-mean exchange
(v5) and the shut-room divisor are in place, so this is the trained field's remaining lag, not a
missing term.

### R3 — S7: the field crosses the outdoor floor across the whole room, and the pooled guard is inert

The S7 block of the audit scores the fixed progress scenario at tau = 1 on the 256 uniform
interior points against the minimum principle floor (`min(phi0_min, phi_in)`, temperature also
`min(..., T_room)`): CO₂ floor 420 ppm, temperature floor 16.0 °C.

* **Audit 256 points at tau = 1:** CO₂ min 400.82 ppm (19.18 under, 62 points below 420, 20
  below 410); T min 15.285 °C (0.7152 under, 75 points below 16.0, 9 below 15.5). 29 % of the
  sample is below the temperature floor, 24 % below the CO₂ floor.
* **Dense 8 192-point probe at tau = 1:** CO₂ min 389.1, 17.6 % below 420; T min 14.98, 31.5 %
  below 16. So the audit's S7 rows are a *sample* of a larger excursion.
* **The violation is room-wide, not a near-window pocket:** the dense sample's T mean by distance
  to the inlet plane is 15.75 °C (0–0.1 m), 15.72 (0.1–0.2), 15.72 (0.2–0.5), 15.77 (0.5–1.0),
  15.90 (1.0–3.0); the worst temperature point (11.15, 7.09, 0.12 m, 1.75 m from the opening
  plane, 0.12 m above the floor) and the worst CO₂ point (10.65, 6.74, 2.80 m, 2.10 m from the
  plane, under the ceiling) are both interior features. The sub-floor points span x 0.23–15.45,
  y 2.52–9.10, z 0.03–3.10 m.
* **Reference:** with 15 people and the backbone's 23.5 m³/s, the well-mixed state at 300 s is
  T 16.419 °C and CO₂ 423.51 ppm. The dense field at tau = 1 has T mean 16.469 (std 0.747,
  p5 15.466, p95 17.953, max 18.878) and CO₂ mean 455.80 (std 43.4, p5 407.98, p95 557.47, max
  605.24). The temperature *mean* is at the equilibrium: the violation is the ±0.75 K spread
  crossing a floor that sits 0.42 K below the mean. Carbon dioxide is 32 ppm above equilibrium in
  the mean (the R2 tail) and its spread drags the lower tail under 420 ppm.
* **When it appears:** at tau = 0.05 (15 s) the field is clean (CO₂ min 562.3, T min 17.77); at
  tau = 0.2 (60 s) it is already below both floors (CO₂ min 362.9, 64 points below 420; T min
  15.218, 62 points below 16). The over-flush is a mid-transient feature of the trained branch;
  the deleted prior can no longer push the early field below floor (g_prior is gone), so this is
  the network itself.
* **The pooled extremum penalty is not the lever at this weight:** evaluated on the audit's 256
  points at this checkpoint with `windows_open=True`, the pooled term is **CO₂ 2.09e-5, H₂O
  8.33e-5, T 3.43e-5** against `pde_co2 0.143`, `pde_h2o 0.034`, `pde_temp 0.023` at step 5 000
  — 700–6 700× below the PDE terms it is added to. At `EXTREMUM_PENALTY_WEIGHT = 1.0` it cannot
  pull the field back to the floor inside 5 000 steps (the plan's T3 note measured the same 670×
  gap on v4 and kept the weight; that decision stands as a correctness fix, not as a cure for
  S7).
* **History:** S7 is not monotone. v4 read 0 / 0 at 5 000 steps (its field was still close to
  phi0 under the prior) and 10.94 ppm / 0.111 K at 25 000. The v5 screen already shows
  19.18 ppm / 0.715 K at 5 000, i.e. 1.8× and 6.4× v4's endpoint.

### R4 — The shut-room occupancy response is under-scaled at 5 000 steps (S4)

S4 reads the room-mean slope between 0, 10, 20 and 40 people in a shut room at tau = 1. The
audit gates only positivity (`S4_pass` true), but the plan's screen candidate is the analytic
magnitude:

| field | v5 @5k | v4 @5k | v4 @25k | analytic (0-D) | v5 error |
| --- | ---: | ---: | ---: | ---: | ---: |
| dry CO₂ [ppm / 10 people] | 25.797 | 29.425 | 35.052 | 39.909 | −35.4 % |
| x_H₂O [1e-4 / 10 people] | 0.811 | 0.803 | 1.220 | 1.369 | −40.7 % |
| temperature [K / 10 people] | 0.1999 | 0.2276 | 0.2729 | 0.2477 (Robin) | −19.3 % |

`shut_accumulation_scale` equalises the three shut-room budget terms at 0.12 in the *loss*; the
forward field still carries the deficit of a 5 000-step model. v4 gained +19 % on the CO₂ slope
between 5 000 and 25 000 steps (29.43 → 35.05); carried over, v5 would land near 31 at 25 000,
still below the plan's promotion target of 36.0.

### R5 — Loss trend, composition and floors

5 000 rows. `total` median: 1.4725 (steps 1–300), 0.5425 (1 000–1 500), 0.3544 (2 000–2 500),
0.3338 (2 501–3 000), 0.2824 (3 500–4 000), 0.2632 (4 500–5 000); the last row is 0.152634
(a low outlier of the last window). Stage rows: step 1 stage 1 lr 1.0e-3 total 1.4712; step 2 501
stage 2 lr 5.0e-4 total 0.406945; step 5 000 lr 2.5e-5.

Weighted shares of the objective (`w_k L_k / sum_j w_j L_j`, last row / median over 4 501–5 000):

| term | last row | median 4 501–5 000 | term | last row | median 4 501–5 000 |
| --- | ---: | ---: | --- | ---: | ---: |
| pde_co2 | 46.9 % | 38.8 % | bc_co2 | 1.6 % | 1.9 % |
| pde_h2o | 18.1 % | 20.6 % | bc_h2o | 1.4 % | 1.4 % |
| pde_temp | 9.8 % | 5.8 % | bc_temp | 0.4 % | 0.2 % |
| win_co2 | 3.6 % | 4.6 % | mass_co2 | 6.1 % | 4.6 % |
| win_h2o | 2.8 % | 5.8 % | mass_h2o | 5.3 % | 2.8 % |
| win_temp | 0.6 % | 0.8 % | energy_glob |3.3 % | 0.6 % |

Weighted terms at their floor in the last 500 rows (of 500 steps): `energy_glob` 216 time
points, `mass_co2` 121, `win_temp` 113, `win_co2` 73, `bc_h2o` 72, `mass_h2o` 71, `pde_temp` 59,
`bc_co2` 58, `pde_co2` 25, `bc_temp` 14, `win_h2o` 5, `pde_h2o` 1. Term medians (4 501–5 000,
unweighted): pde_co2 0.1587, pde_h2o 0.0733, pde_temp 0.0240, win_co2 0.0126, win_h2o 0.0118,
win_temp 0.0022, bc_co2 0.0088, bc_h2o 0.0063, bc_temp 0.00061, mass_co2 0.0056, mass_h2o
0.0035, energy_glob 0.00094.

Stage-2 stability: `pde_temp` median 0.02593, max 0.0544 (step 2 940) → max/median 2.10×; the
largest `total` in stage 2 is 1.6043 (5.55× the median 0.2892). The first-stage spikes are the
warm-up (largest `total` 5.61 at step 28, 3.92 at 38, 3.90 at 33). For reference only (objective
changed, see Method), v4's medians over the same steps were pde_co2 0.1321, pde_h2o 0.0601,
pde_temp 0.0620, total 0.3029: v5's `pde_temp` is 2.6× lower at the same step, `pde_co2` 1.2×
higher — consistent with R1 (temperature now right) and R3/R4 (CO₂ and occupancy still moving).

### R6 — Run health and artefact consistency

* 4 527 s wall (log `seconds` 4 520.4 = 1.256 h) for 5 000 steps: median 0.900 s/step → the
  25 000-step run would take ≈ 6.3 h at this rate on the same device.
* 0 ERRORs; 256 WARNINGs, all `rans stratum door short by N points: topped up from the uniform
  pool` (N = 1…15: 1×81, 2×45, 3×43, 4×31, 5×18, 6×18, 7×6, 8×2, 9×2, 10×2, 11×4, 14×3, 15×1), the
  same geometry-sampling artefact as v4 (1 269 warnings over 25 000 steps).
* 8 progress images, 4 checkpoints: `model_stage1` at 23:03:46 (iter 2 500), `model_stage2` /
  `model_latest` / `model_final` at 23:43:08 (iter 5 000, stage 2 step 2 500). One audit, at step
  5 000; `audit_scalars.json` is identical to `audit_005000.json`.
* Checkpoint payload loads as `scalars_rff_mlp_v5`, `iteration 5000`, `stage_index 2`,
  `stage_step 2500`, `data_free True`, flow sha256 `311836ed247c…` matching the recorded backbone.
* The directory carries a `.DS_Store` from Finder; it is not part of the run.

## Recommendation

1. **Do not launch the 25 000-step run on the strength of this screen alone.** Triggers 1, 2, 3
   and 6 pass with good margins (S1 ΔT 41 % → 5.1 %, flush 616 → 455 ppm, 0.90 s/step); trigger 4
   (S7 temperature) fails and the S7 CO₂ watch is exceeded, and R4's occupancy slope is 35 % below
   analytic. Under the plan's own rule the full run waits for a decision on S7.
2. **The S7 decision is a policy choice, not a code bug.** At step 5 000 the field is already at
   the correct temperature mean (16.469 vs 16.419 °C equilibrium) with a ±0.75 K spread; the
   floor is 0.42 K below the mean, so any spread wider than 0.42 K fails an exact-zero gate.
   Two ways forward, and they are alternatives, not additions:
   * **Treat S7 as a promotion gate (the plan's Q3) and run the full 25 000 steps.** The screen's
     job was the S1/S2/S4 trend; S7 is not monotone across training (v4: 0/0 at 5 000 → 10.9/
     0.111 at 25 000), so a 5 000-step S7 reading is the weakest possible evidence about the
     25 000-step value. Promotion would still be judged on `<= 3.0 ppm / <= 0.01 K` at 25 000.
     The risk is paying 6.3 h for a field that still misses S7 and S4 (R4 projects ≈ 31 ppm/10
     people, under the 36.0 target).
   * **Make the extremum guard bite.** The pooled term is 700–6 700× below the PDE terms at
     weight 1.0; a weight in the 100–1 000 range (or an L4 / hinge form) would give it a
     measurable share. That is a plan change (the plan deliberately kept 1.0 as a correctness
     fix), undoes one of the six levers and needs its own screen.
3. **Worth deciding now, separately from S7:** the S4 magnitude target (36.0) and the S1 Δx
   target (4 %) both still look reachable only with a long run — accept them as 25 000-step
   criteria rather than screen criteria, or add a screen-sized criterion that v5 has already
   passed (S4 ≥ 25.0, S1 Δx ≤ 12 %).

No code change is proposed here; the trainer is at `38e98d8` and the T10b command from the plan
is unchanged.

## Limits of this evaluation

* The screen is 5 000 steps with a compressed stage-2 cosine; its loss values and its gate values
  are a floor, not an endpoint forecast (the plan states the same).
* One audit (one sample, 256 points, seed 0). The dense 8 192-point probe confirms the pattern
  and shows the true minima are lower than the audit's (T 14.98 vs 15.285, CO₂ 389.1 vs 400.8).
* The well-mixed references (Q_eff, equilibrium 16.419 °C / 423.51 ppm) use the backbone's own
  window inflow at mu = 0.5 and the trainer's constants; they are analytic consistency values,
  not measurements.
* Loss-level comparisons with v4 are qualitative because the objective changed.
* All checks are internal consistency only; a green gate would mean admissible, never validated.

## Artefact index

* `outputs/2026-12-26/scalars_v5_screen/run_config.json` — as-run config (host paths, `max_iters 2500`, `device auto`)
* `outputs/2026-12-26/scalars_v5_screen/audit_005000.json` — the only audit (`= audit_scalars.json`, 76 lines, 8 boolean fields)
* `outputs/2026-12-26/scalars_v5_screen/loss_history.csv` — 5 000 rows × 30 columns
* `outputs/2026-12-26/scalars_v5_screen/launch.log` — 771 lines
* `outputs/2026-12-26/scalars_v5_screen/progress/iter_*.png` — 8 images
* `outputs/2026-12-26/scalars_v5_screen/model_{stage1,stage2,latest,final}.pth`
* scratch probes (outside the repo): `~/.hermes/cache/scratch/probe_s7_v5_screen.py` (+ `.out`)
* comparison runs: `outputs/2026-12-26/scalars_pinn` (v4), `outputs/2026-12-26/scalars_v3_v12` (v3)
