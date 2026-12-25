# Evaluation of `outputs/2026-12-23/rans_temperature` (v11 steady, full 3 x 12 000 run)

Prepared 2026-12-24 11:15 CET from the run directory in this checkout. No process was
running. The `launch.log` first line names the producing root
`/Users/wb/Documents/Personal/experiments/dt_pinn_training/outputs/2026-12-23/rans_temperature`
(a synced copy of this checkout's directory); the newest log line (2026-12-24 11:00:25) matches
the mtime of `model_final.pth` and `launch.log` (11:00), so the copy is complete.

## Provenance

| item | value |
| --- | --- |
| run tag / directory | `outputs/2026-12-23/rans_temperature` |
| trainer | `training/train_rans_temperature.py`, HEAD `b3f20ae` (trainer landed in `4cbe96d`) |
| architecture | `fourier_mlp_v11_steady_msrff`, 636 169 parameters, 11 input columns, float32 |
| schedule run | 3 x 12 000 = **36 000** steps: coarse spin-up (12 000, lr 8e-4, coarse budget) + fine resolution (12 000, lr 3e-4, fine) + fine polish (12 000, lr 8e-5, fine), cosine to 5 % per stage |
| warm start | none (from scratch, `warm_start = ""`) |
| grid | 192x128x64, cache `distance_grids_v3_192x128x64.npz` |
| batch / points | `batch_mu 8`, 8 800 interior, 6 400 per window, 3 200 per door, 256 per slab, `interior_chunks 1`, coarse factor 0.6 |
| RAR | `rar_every 1 000`, stages 2 and 3 only, pool 16 000, fraction 0.15 |
| device / dtype | `mps`, `torch.float32`, `data_free: true` |
| run period | 2026-12-23 22:44:39 -> 2026-12-24 11:00:25 = 44 146 s = **12.26 h** for 36 000 steps (1.23 s/step mean) |
| measured cost | 0.833 s/step stage 1 (9 996 s, 22:44:39 -> 01:31:15), 1.422 s/step stage 2 (17 061 s, -> 06:15:36), 1.424 s/step stage 3 (17 089 s, -> 11:00:25) |
| artefacts | `run_config.json`, `geometry_manifest.json`, `conditions_initial.png`, `domain_and_samples.png`, `loss.png`, `loss_history.csv` (75 rows = 3 x 25 at `plot_every 500`), 7 progress figures (`iter_005000` .. `iter_035000`), 3 `.vtu` + `flow.pvd` (`iter_010000/020000/030000_mu0.30_Tin16_Tr22`), 4 audits (`audit_010000/020000/030000/036000.json`), `audit.json` == `audit_036000.json`, `model_stage1/2/3.pth`, `model_latest.pth` (20 000, an in-run snapshot), `model_final.pth`, `launch.log` (3 600 stage rows at `log_every 10`) |
| field sweep | `scripts/eval_rans_thermal.py` on `model_final.pth` (CPU, ~2 min) -> `outputs/evals/2026-12-24_rans_temperature/` |
| not written | `model_interrupted.pth` (the run was not interrupted; `model_final.pth` carries `stage_index = 3 = len(stages)`) |

**Data-free statement.** No measurement or CFD reference exists for this room in this repository.
Everything below is internal consistency, a physics limit, or a comparison with earlier runs of
this project (`rans_v11_calib`, v10's calibration, the v6/v7 finetune chain `rans_finetune_3` ..
`rans_finetune_6`). A checkpoint that passes is internally consistent and admissible, **not**
validated.

**Method.** Audit numbers are the run's own JSONs at 10 000 / 20 000 / 30 000 / 36 000 steps (no
recomputation was needed). Loss trends come from `launch.log` at its 10-step cadence, aggregated as
medians over 5-row windows (first 5 vs last 5 of a stage) or over +/-25-row windows at named
iterations; `loss_history.csv` (500-step cadence) is used only for the weighted shares
`w_k L_k / sum_j w_j L_j` and the pinned-weight counts. The field description is read from
`progress/iter_035000.png` (the last figure; the run drew no 36 000 figure because
`progress_every = 5 000`).

**Field sweep (added 2026-12-24, second pass).** `scripts/eval_rans_thermal.py` (new, v11-native;
the v7-era scratch evaluator called the deleted 4-argument `to_features` and `transient=`) was run
on `model_final.pth` on CPU against the run's own 192x128x64 grid cache, 1 500 interior points at
random lattice nodes, 600 points per patch, 300 per aperture, 500 wall-band and 500 far-field
points, nine opening vectors, eight temperature pairs, the buoyancy probe and the window-BC sweep.
Its audit recomputation reproduces `audit.json` to 7.9e-8; its loss block reproduces the CSV
weighted shares of R2 (slab_flux 39.0 %, continuity 27.0 %, windows 10.4 %, momentum_y 8.6 %).
Output: `outputs/evals/2026-12-24_rans_temperature/` (`model_final_eval.json`, `summary.csv`,
`run.log`). The sibling v7 baseline is `outputs/evals/2026-12-21_rans_finetune_5/`.

---

## Verdict

**The run finished cleanly and is a real improvement on every earlier from-scratch attempt, but it
misses the v10 finetune chain it is being compared with, and it stopped learning at step 24 000.**
Structure is exact, the mass budget is in band, the inlet and jet gates are the best this family
has recorded; the divergence gate passes the v11 bar (<= 1.0) but reads 0.610 against the 0.4-0.6
converged band and 1.6x `rans_finetune_5`'s 0.362. The thermal amplitude is 0.157 against 0.176
(ft5) / 0.240 (ft6).

**The field sweep (R7) fails four of the family's gates, and three of them the audit cannot see.**
`A4 <= 0.40` and `A13` were already known. New: at the low-speed corner the windows deliver only
0.667-0.773 of the inflow they are asked for (band 0.85-1.15, ft5 read 0.920-0.949) and the doors
then exhaust 1.35x what the windows deliver; and in the single-window case the *collective*
shut-window inflow is 17.5 % of `Q_imp` against a 5 % gate (per-patch worst 3.9 %, ft5 7.3 %).
Divergence is 0.66 at mu 0.5-1.0 but 0.80 at mu 0.3, 1.31 at mu 0.1, 1.26 half-open and 1.94
single-window - the audit's 0.610 at mu 0.7 is the best corner of the cube, not the typical one.

**Answer to "more iterations or a warm start":** the third stage bought nothing measurable, so
more iterations of this objective at these rates will not move the numbers - the two options are
not a choice, they are one option (a warm start is the only way to add steps at all, because
`--resume` on a finished run exits after zero steps). One further generation is worth it only as a
measured 2 h calibration first, with a numeric go/no-go gate; see Rec 1. With the sweep in hand the
better buy is the low-speed / sparse-opening corner (Rec 3), which is where the new failures are and
which a same-objective warm start has no measured reason to repair.

| gate | 10 000 | 20 000 | 30 000 | 36 000 | bar | verdict |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| A4_divergence_ratio | 0.8556 | 0.6649 | 0.5996 | 0.6101 | <= 1.0 (band 0.4-0.6) | pass v11 bar; **miss band** |
| A9_door_throughflow_ratio | 0.9711 | 0.9842 | 0.9649 | 0.9765 | 0.95-1.05 | pass |
| A1_flux_ratio | 0.9578 | 0.9789 | 0.9587 | 0.9839 | 0.95-1.05 | pass |
| A7_jet_ratio_mean / min | 1.0164 / 0.9985 | 1.0079 / 1.0014 | 1.0089 / 0.9983 | 0.9950 / 0.9783 | ~1, band 0.98 | pass |
| A10_monotone / worst slope | 1.0 / 0.2273 | 1.0 / 0.2350 | 1.0 / 0.2357 | 1.0 / 0.2377 | 1.0 | pass |
| A2 / A3 / A11 / A12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | exactly 0 | pass (structural) |
| A5_wall_slope | 0.3781 | 0.3726 | 0.3945 | 0.3735 | v8 0.31-0.32, v10 calib 0.67 | reported, no band |
| A14_thermal_response | 0.1417 | 0.1519 | 0.1556 | 0.1574 | ft5 0.176, ft6 0.240 | below family |
| A13_buoyancy_delta_w_ms | +0.00147 | -0.00011 | +0.00018 | -0.00025 | > +0.02 | **fail (family-wide)** |
| A6_sensitivity_mean / min | 0.4765 / 0.4544 | 0.4761 / 0.4550 | 0.4814 / 0.4597 | 0.4823 / 0.4627 | every mu moves the field | pass |
| A8_door0 / door1 / spread | 0.5425 / 0.4575 / 0.0091 | 0.5351 / 0.4649 / 0.0089 | 0.5258 / 0.4742 / 0.0084 | 0.5261 / 0.4739 / 0.0085 | symmetric | pass |

Note the A13 and A5 readings are not gates the run failed in the v11 sense - A13 has no pass band in
`audit_field`, the 0.02 m/s bar is the v8 finetune acceptance gate (ft5 read -7.7e-6, ft6 -2e-6).

---

## Findings

### R1 - The run stopped learning at step 24 000; stage 3 (12 000 steps, 4.75 h) bought nothing

Per-term medians at named iterations (`launch.log`, +/-25-row windows):

| iteration (stage, lr) | total | cont | win | wint | slab | momy | en | dflux |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 000 (1, 9.1e-5) | 1.43e-2 | 1.7e-3 | 1.3e-3 | 1.3e-4 | 3.5e-3 | 6.7e-4 | 2.4e-4 | 6.7e-4 |
| 20 000 (2, 8.6e-5) | 1.09e-2 | 1.4e-3 | 7.0e-4 | 1.3e-4 | 3.2e-3 | 1.4e-3 | 3.6e-4 | 6.5e-4 |
| 24 100 (3, 8e-5) | 1.06e-2 | 1.7e-3 | 1.1e-3 | - | 3.5e-3 | 1.6e-3 | 1.6e-4 | - |
| 30 000 (3, 4.2e-5) | 1.28e-2 | 1.9e-3 | 6.8e-4 | 5.7e-5 | 2.3e-3 | 1.7e-3 | 2.3e-4 | 3.6e-4 |
| 36 000 (3, 4.0e-6) | 1.45e-2 | 1.8e-3 | 7.6e-4 | 9.5e-5 | 2.8e-3 | 1.6e-3 | 4.1e-4 | 1.7e-4 |

Log-linear slope over the last 6 000 steps (30 000 -> 36 000), as a factor over those 6 000 steps:
total x1.012, continuity x1.000, windows x1.011, windows_t x0.988, slab_flux x1.126, momentum_y
x1.056, energy x1.203, door_flux x0.957. Only `door_flux` (weighted share 4 %) is still falling.
`L_slab_flux` and `L_energy` are drifting **up**.

Stage-by-stage (first-5 vs last-5 medians of the 10-step rows; ratios > 1 are reductions):

| stage | total | cont | win | wint | flux | slab | dflux | momy | en |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 coarse 8e-4 (12k) | 26.4x | 17.8x | 100x | 147x | 29x | 5.3x | 238x | rose 20x | rose 14x |
| 2 fine 3e-4 (12k) | 1.18x | 2.21x | 2.25x | 4.27x | 2.55x | 0.96x (rose) | 2.48x | 0.75x (rose) | 1.70x |
| 3 polish 8e-5 (12k) | 0.93x (rose) | 1.83x | 1.90x | 0.99x | 1.92x | 1.14x | 2.59x | 1.12x | 0.66x (rose) |

The stage-3 row is entirely the first ~50 steps after the lr drop 3e-4 -> 8e-5 (cont 1.7e-3 at
24 100 already). From 24 100 to 36 000 there is no trend in any term. The stage-1 rises of the
momentum and energy residuals are the designed behaviour of the v11 ansatz (deleted potential IC
and velocity zero-init: residuals start near 1e-6 and wake up as the head trains) and are not a
regression.

In the audit, the same shape: A4 0.856 -> 0.665 across stage 2 (**-22 %**, the only real gain
after stage 1), 0.665 -> 0.600 across the first half of stage 3, 0.600 -> 0.610 at the end.

### R2 - Where the objective's mass sits: two floors bind, and the biggest share is a flat term

Weighted shares `w_k L_k / sum_j w_j L_j` from `loss_history.csv` at the last row of each stage:

| iteration | slab_flux | continuity | windows | momentum_y | energy | windows_t | door_flux |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 000 | 30.8 % | 26.5 % | 13.1 % | 9.9 % | 5.1 % | <5 % | 4.0 % |
| 24 000 | 26.5 % | 31.6 % | 14.6 % | 12.8 % | 5.3 % | <5 % | 2.2 % |
| 36 000 | 39.0 % | 27.0 % | 10.4 % | 8.6 % | 5.0 % | <5 % | 4.1 % |

Pinned-weight counts over the 75 CSV rows (value == configured floor):

| key | floor | rows at floor |
| --- | ---: | ---: |
| `windows` | 2.0 | 75 / 75 |
| `momentum_z` | 1.5 | 75 / 75 |
| `sealed` | 0.0 | 75 / 75 (structurally zero) |
| `windows_t` | 2.0 | 71 / 75 |
| `continuity` | 2.0 | 60 / 75 |
| `slab_flux` | 0.75 | 4 / 75 (rises to 1.97 at 36 000) |
| `momentum_x`, `momentum_y`, `energy`, `doors`, `walls_t`, `flux`, `door_flux` | | 3-4 / 75 (start rows only) |

Reading: the balancer wants `continuity` **lower** than 2.0 and cannot get there (60/75 rows at the
floor), so the continuity term is not starved - it is the opposite. The recorded v11 rule is "change
the floors only if the continuity share exceeds 50 % while A4 is flat": measured 27 %, so **no floor
change is proposed** and the record stands. `windows` and `momentum_z` have had no downward freedom
for the whole run.

The term that now holds the largest weight is `slab_flux` (39 % at 36 000, weight raised by the
balancer 0.75 -> 1.97) and it is flat-to-rising (x1.13 over the last 6 000 steps). That is the
single clearest diagnostic to run next on the final checkpoint (per-plane and per-mu slab residuals,
to see whether the 2-3e-3 floor is the network or the plane sampler/mask), and it is not something
another generation of the same objective will settle by itself.

### R3 - A14 saturates at 0.157: 65 % of `rans_finetune_6`, 89 % of `rans_finetune_5`

`A14_thermal_response` (RMS(theta - theta_room) at mu 0.5, theta_in 0, theta_room 0.5) reads
0.1417 / 0.1519 / 0.1556 / 0.1574 at 10k/20k/30k/36k - the calibration's "still growing slowly" was
real but it has now stopped, at 0.157. Family record: ft3 0.143, ft4 0.164, ft5 0.176, ft6 0.240.
The v11 amplitude has caught up to the *first* finetune generation and no further. Bounds are
exact (A11 = 0, A12 = 0), so this is amplitude, not admissibility. Same conclusion as R1: it
stopped moving at the same point the loss did.

### R4 - Comparison with the predecessors

| metric | v9 (10k) | v10 calib (442) | v11 calib (6 000) | **v11 full (36 000)** | v6/v7 ft4 (48k) | ft5 (48k) | ft6 (10k) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A4 divergence | 4.34 | 2.39 | 1.543 | **0.610** | 0.400 | 0.362 | 0.391 |
| A1 flux | - | 0.956 | 1.017 | **0.984** | 0.995 | 0.994 | 0.991 |
| A9 door throughflow | - | 0.747 | 0.939 | **0.977** | 0.982 | 0.978 | 0.971 |
| A7 jet mean / min | - | 0.783 / 0.683 | 0.925 / 0.904 | **0.995 / 0.978** | 0.989 | 0.987 | 0.982 |
| A5 wall slope | - | 0.665 | 0.442 | **0.374** | 0.294 | 0.309 | 0.324 |
| A10 monotone / slope | - | 1.0 / 0.177 | 1.0 / 0.218 | **1.0 / 0.238** | 1.0 | 1.0 | 1.0 / 0.237 |
| A13 buoyancy d w (m/s) | - | -0.0159 | 6.2e-5 | **-2.5e-4** | 2.3e-4 | -7.7e-6 | -2.0e-6 |
| A14 thermal response | - | 0.093 | 0.136 | **0.157** | 0.164 | 0.176 | 0.240 |
| steps in the chain | 10k | 442 | 6k | **36k** | 48k+chain | 48k+chain | 10k of 12k |

What is better than ft5/ft6: A7 (0.995/0.978 against 0.987/0.982), A9 (0.977 against 0.978/0.971),
A1, A10's worst slope (0.238). What is worse: A4 (1.6x ft5, 1.7x ft6), A5 (0.374 against 0.309).
A14 sits between ft3 and ft4. A13 is the family's known gap and is not a v11 regression.

Caveat on the ft numbers: ft4/ft5 are `fourier_mlp_v7_buoyancy_pressure` and `fourier_mlp_v6_thermal_mixing`
12-input transient models with 486 217 / smaller parameter counts, each the end of a 48 000-step
generation warm-started from the previous one; ft6 was warm-started from ft5 and **interrupted at
step 14 640** (only its 10 000 audit exists). v11 has 11 inputs, 636 169 parameters, and trained
from scratch. `load_checkpoint` refuses the old checkpoints by name, so the numbers above are
quoted from the earlier runs' own `audit.json`, not re-measured.

Also note the audits are not at the same point of a schedule: v11's 10 000 audit fell inside
stage 1 (near the end of its cosine), the 20 000 audit inside stage 2, the 30 000 and 36 000
audits inside stage 3.

### R5 - The field at iteration 35 000 is coherent and monotone in the parameter vector

`progress/iter_035000.png`, z = 1.56 m, fixed 0-6 m/s speed scale, the three steady scenarios:

| scenario | speed mean | speed max | T mean (min, max) C |
| --- | ---: | ---: | --- |
| all-open, mu 0.30 | 0.396 m/s | 4.63 m/s | 20.82 (16.01, 22.00) |
| window 2 only, 0.80 | 0.170 m/s | 4.13 m/s | 21.15 (16.01, 22.00) |
| low-speed buoyant, 0.08 | 0.091 m/s | 1.59 m/s | 25.07 (13.01, 28.00) |

Against the calibration's figure at 5 000 (0.340 / 5.77 m/s, 0.152 / 2.96, 0.097 / 1.89): the
all-open mean speed rose 16 % while its peak fell 20 % - the jet spread out, which is the direction
A4 wants. Cold plumes hang under the window row and descend to the floor, the two doors draw down,
temperature stays inside the two bounds in every panel, and the scenario means scale with the
opening vector. The 0.08 panel still sits nearer the 28 C room than the 13 C inlet (25.07 C) -
the low-mixing corner that the missing buoyancy branch (A13) predicts.

### R6 - The evaluator gap is closed; the two family gates are now measured, and v11 fails one worse

The v11 audit covers A1-A14; it did **not** cover the two gates the v10 chain failed before: total
shut-window inflow as a fraction of `Q_imp` (ft5: 7.34 %, gate <= 5 %) and single-window `door/win`
at window_2, mu 0.3 (ft5: 0.857, gate 0.85-1.15). `scripts/eval_rans_thermal.py` (new, committed
with tests in `tests/test_eval_rans_thermal.py`) now supplies them, on the training lattice.
Measured on `model_final.pth`: total shut-window inflow **17.5 %** (2.4x ft5, worse than ft4's
13.4 %), per-patch worst 3.9 % (passes 5 % - the per-patch reading that would have said "fine"),
single-window `door/win` **0.865** (passes at the lower edge, ft5 0.857). The per-patch gate and
the collective gate disagree, which is the failure mode the earlier evaluations already named.

The two stale tools stay as they were: `.hermes/scratch/eval_rans_2026-12-18.py` still builds
features with the deleted 4-argument `to_features` and passes `transient=`; `scripts/eval_field_sweep.py`
still imports `training.rans_train` and refuses a thermal checkpoint.

### R7 - Field sweep: four gates fail, three of them outside the audit's probe points

`scripts/eval_rans_thermal.py` on `model_final.pth` (CPU, 1 500 interior points on the 192x128x64
lattice, 600 per patch, 300 per aperture; the run's own `audit_field` recomputed as a cross-check,
max |recomputed - audit.json| = 7.9e-8; FD divergence at mu 0.5 = 0.631 against the network's 0.664,
ratio 0.95 - the closest to 1 of this family, ft5 0.436 against 0.339).

Airflow sweep (`summary.csv`; `leak%` worst single patch, `shut%` sum over shut windows, both over
`Q_imp`; `w/i` wall band (<= 0.40 m) against far field (> 0.80 m) mean speed):

| case | Q_imp | win/imp | door/win | leak% | shut% | speed mean / max | p99 | w/i | A4 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| all closed mu 0.0 | 0.00 | - | - | - | - | 0.000 / 0.00 | 0.00 | - | 0.000 |
| all open mu 0.1 | 4.60 | **0.715** | **1.349** | 0.00 | 0.00 | 0.089 / 1.93 | 0.99 | 0.515 | **1.309** |
| all open mu 0.3 | 13.81 | 0.980 | 0.991 | 0.00 | 0.00 | 0.313 / 4.65 | 3.03 | 0.572 | 0.802 |
| all open mu 0.5 | 23.02 | 0.994 | 0.972 | 0.00 | 0.00 | 0.526 / 7.41 | 4.93 | 0.579 | 0.664 |
| all open mu 0.6 | 27.63 | 0.994 | 0.974 | 0.00 | 0.00 | 0.632 / 8.81 | 5.87 | 0.579 | 0.634 |
| all open mu 1.0 | 46.04 | 0.960 | 0.974 | 0.00 | 0.00 | 1.026 / 13.74 | 9.32 | 0.577 | 0.661 |
| five open, window 1 shut | 38.37 | 0.961 | 0.973 | 0.20 | 0.20 | 0.849 / 11.72 | 7.89 | 0.587 | 0.864 |
| half open (0.6/0/0.6/0/0.6/0) | 13.81 | 0.982 | 0.966 | 1.22 | 3.14 | 0.305 / 4.64 | 3.06 | 0.551 | **1.258** |
| single window 2, mu 0.3 | 2.30 | 0.948 | 0.865 | 3.94 | **17.48** | 0.046 / 1.35 | 0.68 | 0.659 | **1.935** |

Per-window delivery at mu 0.1: window 1..6 = 0.755, 0.686, 0.705, 0.702, 0.667, 0.773 (ft5:
0.920-0.949). Every other case is 0.93-1.004 per window. `single window 2 at mu 0.3` delivers 0.773
of what its own boundary condition asks.

Against ft5's sweep, case by case (A4 / win-over-imp / shut%): mu 0.1 0.796 / 0.933 / 0.00;
mu 0.3 0.463 / 0.990 / 0.00; mu 0.5 0.339 / 0.986 / 0.00; mu 0.6 0.325 / 0.985 / 0.00;
mu 1.0 0.388 / 0.984 / 0.00; five-open 0.499 / 0.983 / 0.34; half-open 0.663 / 0.985 / 0.52;
single-window 1.346 / 1.026 / 7.34. v11 is 1.6-2.0x ft5's divergence in every case, and its
low-speed delivery is the one gate ft5 passed and v11 fails.

Thermal sweep (mu 0.3): all eight pairs stay inside the two bounds exactly
(`max_principle_violation_C = 0.000` in every case), the three isothermal cases are exactly
isothermal, cold jet 16 C in / 22 C room reads T in [16.02, 22.00] with rms from room 0.068
(ft5 0.076); wall-band temperature rms 0.12-0.36 C; window-aperture rms 0.13-0.38 C over the case
set. Window-BC sweep over mu = 0.01..1.0 (10 C in / 25 C room, single window 2): gamma 0.851-0.863,
target vs measured mean temperature agrees to 0.1 C, residual rms 0.33-0.37 C (ft5 0.14-0.22 C -
v11 about 2x worse and still sub-degree). Buoyancy probe at window 2, mu 0.08, 1.5 m inward:
w cold -8.5e-5, hot -3.3e-4 m/s, delta_w **-2.5e-4 m/s**, slope d w / d theta_in -2.5e-4 m/s -
the same null as A13. The vertical-structure split in the cold-jet case (mu 0.3) is +9.5 mm/s
(warm minus cool) - a real but tiny buoyant signature, an order below a physical plume. The
sweep's own independent A14 sample (mu 0.5, 0 / 0.5, 1 500 points) reads 0.1705 against the audit's
0.1574 (3 000 points) - the same number to sample size.

Speed ceiling: the volume peak is 7.41 m/s at mu 0.5 and 13.74 m/s at mu 1.0 against `u_max` 5.0
(`u_ref` 12.51): 0.9 % / 2.7 % of nodes above `u_max`. A standing defect of the family, not new.

Reading: the model's best corner is mu 0.5-1.0 all-open (win/imp 0.99, door/win 0.97, w/i 0.58,
A4 0.63-0.66); it degrades on three axes the audit does not probe.

**Which of those corners the sampler visits** (the trainer's own `sample_parameters(8, rng)` drawn
36 000 times = 288 000 parameter vectors, the run's whole budget, seed 0):

| support | draws | share |
| --- | ---: | ---: |
| 0 windows open (anchor) | 36 000 | 12.5 % |
| 1 window open | 53 939 | 18.7 % |
| 2 windows open | 18 061 | 6.3 % |
| 3, 4 or 5 windows open | **0** | 0 % |
| 6 windows open (Sobol + high corner) | 180 000 | 62.5 % |
| 6 open with max mu <= 0.1 | **0** | 0 % |
| 6 open with max mu <= 0.2 | 7 | 0.0024 % |
| 6 open with max mu <= 0.3 | 120 | 0.042 % |
| 1 window open with mu <= 0.3 | 22 543 | 7.8 % |

So the sweep's failing corners split in two. `all_open_mu0.1` (delivery 0.70, door/win 1.35,
A4 1.31) and `half_open_mu0.6_024` (A4 1.26) and `five_open_w1_shut` (A4 0.86) sit in **support the
sampler never visits** - a Sobol row draws all six mu uniform in [0, 1], so a shut window (a
measure-zero event) appears only in the sparse rows (one or two windows open) and the anchor, and
all-open at mu <= 0.1 was drawn zero times in 288 000 vectors. Those failures are extrapolation,
and a warm start on the same sampler has no reason to change them. The single-window failure
(delivery 0.773, collective shut inflow 17.5 %, A4 1.94) **is** in support - 22 543 single-window
vectors with mu <= 0.3 were drawn - so that one is a residual the objective holds at a floor, not a
sampling hole, and it is the family's chronic failure (ft4 13.4 %, ft5 7.34 %, v11 17.5 %).

---

## Recommendations

Ordered. None applied.

### Rec 1 (the answer) - Do not extend this run; treat a warm start as one measured 2 h experiment

Facts that decide it:

- `--resume` cannot add steps: `model_final.pth` carries `stage_index = 3 = len(stages)`, and the
  stage loop is `if index < stage_index: continue`, so a resume exits after zero steps.
- More steps therefore require a new run: `--warm-start outputs/2026-12-23/rans_temperature/model_final.pth`
  (weights only; fresh optimiser, scheduler, balancer, history, stage 1 at iteration 0, lr 8e-4).
  This is the same mechanism the v6/v7 chain used (ft3 -> ft4 -> ft5 -> ft6).
- Warm start is **v11 -> v11 only**: `warm_start_from` refuses any other `model_arch` by name
  ("v11 is steady with 11 input columns, so an earlier weight set is not loadable"). ft5/ft6
  weights cannot be transferred. The gap to them cannot be closed by starting from them.
- The evidence against expecting much: stage 3 produced no trend in any term (R1), A4 moved +2 %
  in its second half, A14 is flat. The plateau looks like a fixed point of the
  (objective, sampler, floors) triple, not of the step budget.
- The evidence from the family's own warm start: ft6 was warm-started from ft5 at 5e-4 and its
  total rose from 2.34e-3 at step 1 to 1.22e-2 within 1 000 steps; at its 10 000 audit A4 read
  0.391 against the parent's 0.362. A fresh high-lr stage on a converged field costs about 10 000
  steps to walk back in and had not beaten the parent yet when it was stopped.

So: one controlled generation, screened cheaply first. The calibration is the v11 recipe that
already worked once - `--max-iters 2000` gives 3 x 2 000 = 6 000 steps at 0.833 / 1.422 / 1.424 s/step
= **~2.0 h** on this machine:

```
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft1_calib --device mps --no-terminal-images \
  --warm-start outputs/2026-12-23/rans_temperature/model_final.pth \
  --max-iters 2000
```

Go/no-go at 6 000 steps (the run writes only its final `audit_006000.json`; audit
`model_stage1.pth` / `model_stage2.pth` locally with the trainer's own `audit_field` for the
trajectory, as in `EVAL_2026-12-23_RANS_V11_CALIBRATION.md`):

| check | go | no-go |
| --- | --- | --- |
| A4 at 6 000 | <= 0.53 (13 % under 0.610, the family's per-generation rate) and falling from stage 2 to 3 | >= 0.58 or flat |
| total at step 10 of generation 2 | <= 2x the parent's last logged total (1.5e-2) | > 3x (the ft6 lr shock) |
| A1 / A9 | still in 1.0 +/- 0.05 | any drift outside |
| A11 / A12 / A2 / A3 | still exactly 0 | any non-zero |

If it fails, stop and accept this checkpoint (Rec 2). If it passes, the full generation is

```
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft1 --device mps --no-terminal-images \
  --warm-start outputs/2026-12-23/rans_temperature/model_final.pth
```

at **12.26 h** on this machine (same 3 x 12 000 shape), or 2 x 12 000 / `--max-iters 8000`
(~8.2 h) if you accept dropping the polish stage's 4.75 h, which in generation 1 bought nothing.
`--tag` must be new: the trainer refuses to warm-start into a directory that already holds a
`loss_history.csv` (it would overwrite the finished run).

One config limitation to know before choosing a lower starting rate: the CLI's only lr control is
`--lr`, which sets **all three** stage rates to the same value (`replace(cfg, lr=..., lr_stage1=...,
lr_stage3=...)`) and therefore removes the annealing; there is no `--lr-stage1` and no flag for
the stage lengths. A polish-shaped generation (e.g. 3e-4 -> 8e-5 -> 3e-5) is a code/config edit,
not a flag. That edit is the one lever a generation-2 result would justify *if* the 2 h
calibration shows the default 8e-4 stage-1 shock above.

### Rec 2 - Accept the checkpoint as the steady flow model if the twin is the deliverable

Passes on its own audit: A1 0.984, A9 0.977, A7 0.995 / 0.978 (the best in this family), A6 0.48,
A10 monotone with all six ladders, A2/A3/A11/A12 exactly zero, A4 0.610 (v11 bar 1.0, twice-over the
from-scratch calibration's 1.543, one generation short of the transient chain's 0.36-0.39). The sweep
(R6/R7) adds four exceptions to name in whatever ships: divergence 1.6x the v10 chain at every case
and 1.3-1.9 in the low-speed / sparse corners, no buoyant velocity response (A13), door/window
imbalance at mu 0.1 (delivery 0.67-0.77, doors 1.35x), and 17.5 % collective shut-window inflow in
the single-window case. Two of the three new failures are outside the sampled support, so serving
must state the valid band (all six windows at mu 0.3-1.0; not the low-speed all-open corner, not
3-5 open windows, not the single-window low-speed corner). Cost of accepting: zero.

### Rec 3 - Fix the sampler's blind corners before spending a warm start on them (R7)

The sweep's two new failures outside the audit are sampling holes, measured on the trainer's own
`sample_parameters`: 0 draws of all-open at mu <= 0.1 and 120 at mu <= 0.3 in 288 000 vectors;
0 draws of 3, 4 or 5 open windows (shut windows only come from the sparse rows' one- and two-window
draws and the anchor). A warm start with the same sampler will reproduce them. If those corners are
in the served band, the change is to the sampler (an all-open low-speed row and a 3-5-window row
beside the existing single-window and buoyant rows) - a code edit with its own test, and the same
kind of change `sample_parameters`' docstring records for the single-window corner after ft4.
The single-window failure itself is in support (22 543 draws at mu <= 0.3) and did not learn:
that is the residual to push (its own loss term / more weight), not a sampler change.

### Rec 4 - Diagnose `slab_flux` on the final checkpoint before any further training

`L_slab_flux` holds 39 % of the weighted objective at 36 000, its weight has been raised by the
balancer to 1.97, and its residual is flat-to-rising since stage 1's end (3.6e-3 -> 2.4e-3 ->
2.8e-3). Resolve it per plane and per mu on `model_final.pth` (four planes plus the door throat).
If the floor is in the sampler/mask geometry rather than the network, that is a one-script fix that
no amount of training will substitute for; if it is the network, it is the term to watch in
generation 2. Do not touch the floors first: R2 measured continuity at 27 % share (the v11 rule
triggers at 50 %).

### Rec 5 - A13 buoyancy is a formulation decision, not a step budget

`A13_buoyancy_delta_w_ms` is +0.0015 / -0.0001 / +0.0002 / -0.0002 m/s across the run - noise around
zero, against a physical expectation of 0.05-0.2 m/s at the 0.08 corner. The chain reads the same
(ft5 -7.7e-6, ft6 -2e-6, v10 calib -0.0159 wrong sign). The mechanism was already diagnosed on
ft5: `p'` satisfies the vertical momentum residual hydrostatically while `w` stays
temperature-blind. Decide explicitly: accept and document it as a limitation of the served model
(the scalar handoff's low-speed mixing depends on it), or change the formulation. More iterations
have not moved it in four runs.

### Rec 6 - If a generation is launched anyway: the levers in measured order

1. These logs (R1): `--max-iters 8000` or the default 12 000 shape; no change to sampled points.
2. `batch_mu 8 -> 16` - the v11 benchmark measured 21.37 GB peak at batch 8 on the 32 GB M1 Pro, so
   16 is untested and is a code/config edit, not a flag. Measure before adopting.
3. Floors: only after the continuity weighted share is re-measured above 50 % (27 % now). Never
   raise `floor_continuity` - the calibration already measured that it holds its residual flat while
   dominating the objective.

### Rec 7 - Done: the evaluator exists and is tested; run it on every finished checkpoint

`scripts/eval_rans_thermal.py` (new, v11-native) with `tests/test_eval_rans_thermal.py` (5 tests:
the unit conversion, the check assembly on a clean result and on the two ft5 failures, the
monotone / wall-band flags, and a smoke-checkpoint end-to-end run). It writes `model_final_eval.json`
and `summary.csv` in `outputs/evals/<date>_<tag>/` and exits 1 when a gate fails. ~2 min on CPU for
`model_final.pth`. The gate is the sweep's `all_passed`, and this run's answer is `GATES_FAILED`
(A4, A13, inlet delivery at mu 0.1, total shut-window inflow).
`.hermes/scratch/eval_rans_2026-12-18.py` was left untouched as the v7-era record.

---

## Limits of this evaluation

- The field sweep is point-based, not a lattice integral: 1 500 interior points drawn once (seed 0)
  from the 192x128x64 fluid nodes, 600 per patch, 300 per aperture. A patch flux is a mean of 600
  network evaluations times the patch area, the same estimator as the v7 evaluation, so the two are
  comparable; it is not the trainer's own flux integral.
- The sweep is at 10 opening vectors and 8 temperature pairs, not a full grid. `all_open_mu0.1`
  and the 3-5-window cases are outside the trainer's sampled support (R7), so their numbers are
  extrapolation readings, not training-set performance.
- The per-case A4 is from the network's Jacobian at mu fixed per case; the FD cross-check runs at
  mu 0.5 only (0.631 against 0.664, ratio 0.95).
- The audit's A4/A5 are at mu = 0.7 over interior fluid points and A1/A7/A9 at mu = 0.5; the sweep
  now supplies the parameter response per case, but only at the nine vectors listed.
- The comparison against ft4/ft5/ft6 is across architectures (12-input transient v6/v7 models
  against the 11-input steady v11): audit numbers are quoted from their own audit JSONs, the
  sweep's ft5 numbers from `outputs/evals/2026-12-21_rans_finetune_5/eval_rans_2026-12-18.json`
  (same case list, same probe sizes, 8-input v7 field), and the checkpoints are not loadable here
  (`load_checkpoint` refuses the old `MODEL_ARCH`).
- A14/A13 definitions are identical in both trainers (the audit function is shared in spirit, not
  in code: v11 dropped A15), so those comparisons are like-for-like in formula; A4's denominator
  and probe set are the same shape.
- The sweep's `wall_over_interior` uses the distance bands <= 0.40 m and > 0.80 m, while the ft5
  evaluator did not compute that ratio at all, so there is no cross-generation number for it; the
  v11 reading (0.52-0.66 across the open cases) matches the airflow evaluator's "soft wall layer
  ~0.6" expectation.
- The A4 trend attribution to stages (10 000 in stage 1, 20 000 in stage 2, 30 000 inside stage 3)
  is by `launch.log` timestamps, because `audit_every = 10 000` does not align with the 12 000-step
  stage boundaries.

## Artefact index

| what | file |
| --- | --- |
| run directory | `outputs/2026-12-23/rans_temperature/` |
| final checkpoint | `outputs/2026-12-23/rans_temperature/model_final.pth` (iteration 36 000, `stage_index` 3) |
| stage checkpoints | `model_stage1.pth` (12 000), `model_stage2.pth` (24 000), `model_stage3.pth` (36 000) |
| audits | `audit_010000.json`, `audit_020000.json`, `audit_030000.json`, `audit_036000.json`, `audit.json` |
| loss history / log | `loss_history.csv` (75 rows), `launch.log` (3 600 stage rows) |
| figures | `progress/iter_005000.png` .. `iter_035000.png`, `loss.png`, `conditions_initial.png`, `domain_and_samples.png` |
| snapshots | `inference/iter_010000_mu0.30_Tin16_Tr22.vtu`, `iter_020000_...`, `iter_030000_...`, `flow.pvd` |
| config / manifest | `run_config.json`, `geometry_manifest.json` |
| calibration report | `docs/EVAL_2026-12-23_RANS_V11_CALIBRATION.md` |
| field sweep (v11) | `outputs/evals/2026-12-24_rans_temperature/model_final_eval.json`, `summary.csv`, `run.log` (12 `.vtu` only with `--export`) |
| field sweep (ft5 baseline) | `outputs/evals/2026-12-21_rans_finetune_5/eval_rans_2026-12-18.json` |
| sweep evaluator | `scripts/eval_rans_thermal.py`, `tests/test_eval_rans_thermal.py` |
| predecessor audits | `outputs/2026-12-20/rans_finetune_3/audit.json`, `.../rans_finetune_4/audit.json` (48k), `outputs/2026-12-21/rans_finetune_5/audit.json` (48k), `outputs/2026-12-22/rans_finetune_6/audit.json` (10k, interrupted) |
| v7-era evaluator (untouched) | `.hermes/scratch/eval_rans_2026-12-18.py` |
