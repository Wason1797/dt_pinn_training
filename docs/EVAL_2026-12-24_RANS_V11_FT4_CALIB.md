# Evaluation of `outputs/2026-12-23/rans_v11_ft4_calib` (v11 steady, fourth 4 000-step warm-start screen)

Prepared 2026-12-25 01:20 CET from the run directory in this checkout. The `launch.log` first line
names the producing root
`/Users/wb/Documents/Personal/experiments/dt_pinn_training/outputs/2026-12-24/rans_v11_ft4_calib`
(the run was made on the training machine and synced into this checkout as
`outputs/2026-12-23/rans_v11_ft4_calib`); the newest log line (2026-12-25 00:35:52) matches the
mtime of `model_final.pth` and `audit.json` (00:35), so the copy is complete. The field sweeps were
run on this machine (CPU, ~4 s per checkpoint).

## Provenance

| item | value |
| --- | --- |
| run tag / directory | `outputs/2026-12-23/rans_v11_ft4_calib` (produced as `outputs/2026-12-24/rans_v11_ft4_calib`) |
| trainer | `training/train_rans_temperature.py` at `d86c5a5`: the four commits of `.hermes/plans/2026-12-24_223411-v11-ft4-structural-seal-parity-polish.md` — `9594ab8` structural shut-inlet seal in `FluidMask` (`INLET_MASK_DELTA = 1e-3`, `inlet_low`/`inlet_high` in the checkpoint, `evaluate` passes `mu`), `6fdf359` open-pane count parity (`window_velocity_scale` open branch = continuity divisor x `sqrt(open fraction)`, `SHUT_PANE_BOOST` deleted), `5334c6c` `FINE_ONLY_LR_STAGE3 = 5e-5`, `d86c5a5` model docs |
| architecture | `fourier_mlp_v11_steady_msrff`, **636 169** trainable parameters (log; the eval JSON's `636 553` is the state-dict sum = 636 169 + 384 buffer entries), 11 input columns, float32 |
| schedule run | the plan's screen command, `--fine-only --max-iters 2000 --audit-every 2000` — no numeric tuning flag. `run_config.json`: `lr 2e-4`, `lr_stage3 5e-5`, `stage_fine 8000`, `stage_polish 8000`, `audit_every 2000`, `points_per_slab 1024`, `fine_only true`, `max_iters 2000`, `batch_mu 8`, `rar_every 1000`, `rar_fraction 0.15`, `seed 0`, `floor_continuity 2.0`, `floor_windows 2.0`. **2 x 2 000 = 4 000** steps: stage 1 `fine warm-start` lr 2e-4 (cosine floor 3e-5), stage 2 `fine polish` lr **5e-5** (floor 2.5e-5). Identical to `ft3_calib` except `lr_stage3`, `device` (`mps`), `terminal_images false`, `warm_start` |
| warm start | `outputs/2026-12-23/rans_v11_ft3_calib/model_final.pth` (audit A4 0.5298, single-window leak 8.04 %) |
| grid / batch | 192x128x64, cache `distance_grids_v3_192x128x64.npz` in the run; `batch_mu 8`, 8 800 interior, 6 400 per window, 3 200 per door, 1 024 per slab plane per mu vector, 1 600 wall — as ft1-ft3 |
| residual scaling | continuity and the open-pane velocity BC: `clamp(mu_mean, 0.10) / 0.5`, the BC x `sqrt(open fraction)` (so a single-window row divides its open pane by 10.2 instead of 25.0); a shut pane is structurally still (`ell = 0` on the pane, residual identically 0). Flux / door / slab divisors as ft1-ft3 |
| RAR | `rar_every 1 000` in both stages: refreshes at 0 / 1 000 / 2 000 / 3 000, 1 320 anchors each, 4 scoring cases (as `4010932`) |
| device / dtype | `mps`, `torch.float32`, `data_free: true` |
| run period | 2026-12-24 22:55:53 -> 2026-12-25 00:35:52 = 5 999 s = **1.666 h** for 4 000 steps (**1.497 s/step**); stage 1 2 993.4 s (1.497 s/step), stage 2 2 999.8 s (1.500 s/step) |
| artefacts | `run_config.json`, `geometry_manifest.json`, `conditions_initial.png`, `domain_and_samples.png`, `loss.png`, `loss_history.csv` (10 rows at `plot_every 500`), `audit_002000.json` (23:45), `audit_004000.json` == `audit.json` (00:35), `model_stage1.pth`, `model_stage2.pth`, `model_final.pth` (`stage_index 2`), `launch.log` (426 lines, 400 stage rows, 4 RAR lines, 1 WARNING = the `--max-iters` notice, 0 errors) |
| stage startup lines | `stage 1 fine warm-start: warm Adam, fresh scheduler/balancer, lr 2.0e-04 -> 3.0e-05, 12 keys`, `stage 2 fine polish: warm Adam, fresh scheduler/balancer, lr 5.0e-05 -> 2.5e-05, 12 keys` |
| field sweep | `PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py outputs/2026-12-23/rans_v11_ft4_calib/model_final.pth --device cpu` -> `outputs/evals/2026-12-23_rans_v11_ft4_calib/` (`model_final_eval.json`, `summary.csv`). 22 checks, **20 pass, 2 fail** (`A4 divergence`, `A13 buoyancy delta w m/s`) |
| trajectory sweep | the same script on `model_stage1.pth` (iteration 2 000) with `--out outputs/evals/2026-12-23_rans_v11_ft4_calib_stage1` -> `model_stage1_eval.json`: **20 pass, 2 fail** (the same two) — the shut inflow is already 0.000 % at 2 000 |
| matched-unit probe | `.hermes/scratch/probe_v11_ft2_shut_terms.py outputs/2026-12-23/rans_v11_ft3_calib outputs/2026-12-23/rans_v11_ft4_calib` (log `.hermes/scratch/probe_ft4_terms.log`): the trainer's own `interior_residuals` + `boundary_residuals` + `scalar_losses` at the sweep's single-window / half-open / all-open-0.6 rows, one fixed point cloud, same code on both checkpoints |

**Data-free statement.** No measurement or CFD reference exists for this room in this repository.
Everything below is internal consistency, a physics limit, or a comparison with earlier runs of this
project. A checkpoint that passes is internally consistent and admissible, **not** validated.

**Method.** Audit numbers are the run's own `audit_002000.json` / `audit_004000.json` (the sweep's
recomputation reproduces `audit.json` to 2.9e-7). `L_windows` is not comparable with ft3_calib (five
panes are structurally zero and the open divisor gained `sqrt(open fraction)`), so loss levels are
compared only through the matched-unit probe; weighted shares `w_k L_k / sum_j w_j L_j` and the
weights `w_k` come from `loss_history.csv`. Field numbers are the sweep's `summary.csv` and
`per_window` records.

---

## The calibration series at a glance (ft1-ft4)

Four 4 000-step screens, each warm-started from the previous one (ft1 from the 36 000-step
`rans_temperature` parent, audit A4 0.6101), each changing the objective and then measuring the
same 22-check sweep and audit. The series' whole story is visible in the first six numeric columns:
no screen has held both the boundary and the divergence green at the same time.

| screen | what it changed (commits) | schedule | audit A4 (2k -> 4k) | single A4 | half A4 | single leak | delivery single / half-min | inlet range | sweep pass | windows share | verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| ft1_calib | warm-start plan code (`43e6494`..`005fe7d`): new sampler rows, divisors on `mu_max` (open) / `mu_mean` (shut), `--fine-only` schedule, slab 1 024 | `--lr 3e-4 --lr-stage3 1.2e-4` | 0.5947 -> 0.5755 | 1.923 | 1.250 | 4.68 % | 0.979 / 0.958 | 0.947-1.020 | 20/22 | 18.2 % | Go (superseded: leak/delivery trade found in ft2) |
| ft2_calib | continuity on `mu_mean` floor 0.08 (`4575ae2`), RAR scoring rotation (`4010932`), fine-only defaults + slab 1 024 (`8417b92`), log/docs (`f280961`) | defaults `2e-4` then `1e-4` | 0.5611 -> 0.5412 | 1.649 | 1.043 | **8.77 %** | 0.862 / 0.896 | 0.862-1.015 | 19/22 | 25.3 % | **NO-GO** (leak stop row) |
| ft3_calib | floor 0.08 -> 0.10 (`1c44c7b`), open-pane BC parity on `mu_mean` (`9f4bad0`), `SHUT_PANE_BOOST = 2.0` (`cd2a48d`), docs (`382bda8`) | `2e-4` then `1e-4` | 0.5453 -> 0.5298 | 1.506 | 0.945 | 8.04 % | 0.878 / 0.910 | 0.878-1.018 | 19/22 | 24.2 % | **NO-GO** (leak + A4) |
| ft4_calib | structural shut-inlet seal (`9594ab8`), open-pane count parity + boost retired (`6fdf359`), polish 5e-5 (`5334c6c`), docs (`d86c5a5`) | `2e-4` then **`5e-5`** | 0.5562 -> 0.5501 | 1.583 | 0.983 | **0.000 %** | **0.989 / 0.968** | 0.928-1.020 | 20/22 | 33.3 % | **NO-GO** (A4 stop row) |

What the series established, screen by screen:

- **ft1** fixed the two structural defects it was built for (inlet delivery 0.667 -> 0.947, shut
  inflow 0.175 -> 0.047 ratio) and its 4 000 steps moved A4 0.6101 -> 0.5755; its own report said
  go, and the review then sent it to a second screen because the boundary margin was thin.
- **ft2** (continuity on `mu_mean` + rotating RAR rows) moved both sparse corners for the first
  time (single 1.923 -> 1.649, half-open 1.250 -> 1.043) and passed the audit gate at 0.5412, but
  the leak doubled to 8.77 % and the delivery floor fell to 0.862: the objective was buying
  interior divergence with boundary residual at the sparse rows.
- **ft3** (divisor tweaks only: floor 0.08 -> 0.10, open-pane parity, `SHUT_PANE_BOOST = 2.0`)
  returned A4 to 0.5298 — the best of the series — but the leak only moved 8.77 -> 8.04 %: a 4x
  weight could not buy what the mask then bought structurally.
- **ft4** (this report) changes the geometry of the trade: the shut panes are sealed by the wall
  mask, so the leak is exactly 0.000 % at both stage boundaries, the delivery recovers to 0.989 /
  0.968, and the divergence pays for it (audit A4 0.5501, the two sparse corners above their
  gates).

Across all four screens: 20/22 is the best sweep count (ft1, ft4); the two failures are always
`A4 divergence` and `A13 buoyancy delta w m/s` (A13 has never passed: the buoyancy probe reads
7.6e-5 m/s here against > 0.02). The balancer's `w_continuity` and `w_windows` are pinned at their
2.0 floors in every screen; the weighted shares are comparable only within a fixed term definition,
so the *level* of the windows share moved between screens for definitional reasons (R5).

---

## Verdict

**No — do not start the 16 000-step run yet. The structural seal delivered exactly what it was
built for and the divergence is now the one open gate.** Shut-window inflow is **0.000 %** in all
three sweep cases at *both* stage boundaries (it was 8.04 / 2.50 / 0.21 %), open-pane delivery went
0.878 -> **0.9887** (single-window) and 0.910 -> **0.9681** (half-open minimum), the inlet delivery
range is inside its window (**0.9284-1.0197** against `0.92-1.05`), and the sweep passes **20 of
22** checks (up from 19). But the two divergence rows the plan wrote in advance as the price of the
seal (section 6.1) are the ones that fail: audit **A4 0.5501** against the `<= 0.525` gate and over
the `>= 0.540` stop line (ft3 was 0.5298), and both sparse corners sit above their gates
(`single_window2_mu0.3` 1.583 against `<= 1.48`, `half_open` 0.983 against `<= 0.93`).

| gate (from the ft4 plan, Task 4.3) | ft3_calib | go gate | stop / re-examine | ft4_calib | verdict |
| --- | ---: | --- | --- | ---: | --- |
| `single_window2_mu0.3` `shut_abs_ratio` | 8.04 % | <= 0.01 % | > 0.05 % | **0.000 %** | pass |
| `half_open_mu0.6_024` `shut_abs_ratio` | 2.50 % | <= 0.01 % | > 0.05 % | **0.000 %** | pass |
| `five_open_w1_shut` `shut_abs_ratio` | 0.21 % | <= 0.01 % | > 0.05 % | **0.000 %** | pass |
| `single_window2_mu0.3` open-pane delivery | 0.878 | >= 0.93 | < 0.90 | **0.9887** | pass |
| `half_open` min open-pane delivery | 0.910 | >= 0.94 | < 0.91 | **0.9681** | pass |
| `inlet delivery range` | 0.878-1.018 | 0.92-1.05 | low < 0.89 or high > 1.10 | **0.9284-1.0197** | pass |
| audit A4 (mu 0.7, `audit_004000.json`) | 0.5298 | <= 0.525 and lower at 4k than 2k | >= 0.540 | **0.5501** (0.5562 -> 0.5501) | **stop** (>= 0.540) |
| `single_window2` / `half_open` A4 | 1.506 / 0.945 | <= 1.48 / <= 0.93 | > 1.65 / > 1.02 | **1.583 / 0.983** | **miss both gates**, under the stop lines |
| sweep checks failing (of 22) | 3 | 2 (`A4 <= 0.4`, `A13` only) | > 2 | **2** (`A4`, `A13`) | pass |
| `windows` / `continuity` weighted share (last CSV row) | 24.2 % / 42.4 % | both < 50 % | either > 55 % with A4 flat | **33.3 % / 43.8 %** | pass |
| A1 / A9 | 1.0042 / 1.0055 | 0.95-1.05 | outside | 0.9991 / 1.0097 | pass |
| A2 / A3 / A11 / A12 | 0 | exactly 0 | any non-zero | 0 | pass |
| A14 | 0.1599 | >= 0.14 | < 0.14 | 0.1585 | pass |

Eleven of thirteen gate rows are green. The two that are not are the same quantity, divergence
(the audit A4 row and the two sparse corners it shares its row with).

- **Leak (solved structurally):** 8.04 / 2.50 / 0.21 % -> **0.000 %** in every case, and 0.000 %
  already in the 2 000-step checkpoint — the 0.12 m no-slip layer is in the mask, not in a weight,
  so the polish stage cannot take it back out. This ends the four-screen fight with the leak.
- **Delivery (recovered and calmer):** `single_window2_mu0.3` 0.878 -> **0.9887**; the three
  half-open panes 0.938 / 0.952 / 0.910 -> 0.975 / 1.002 / 0.968; every inlet in 0.928-1.020.
- **Divergence (gave the ft3 gain back, and more):** audit A4 0.5755 (ft1) -> 0.5412 (ft2) ->
  0.5298 (ft3) -> **0.5501** (ft4); six of the eight corners are worse than ft3 (single +5.1 %,
  half-open +4.0 %, mu 0.5/0.6 +2 %, five_open +0.9 %, mu 1.0 +0.4 %), only `all_open_mu0.1` and
  `all_open_mu0.3` marginally better; the FD cross-check 0.4576 -> 0.4724.
- **Mechanics clean:** the plan's command ran unchanged, 4 000 steps in 1.666 h, no divergence,
  no health stop, the balancer floors held.

---

## Findings

### R1 — The seal works: shut panes are exactly still, and the open panes got calmer

Matched-unit probe (same point cloud, same code at HEAD, ft3 and ft4 checkpoints):

| row, window | ft3 mean &#124;r&#124; | ft4 mean &#124;r&#124; |
| --- | ---: | ---: |
| `single_window2_mu0.3`, window_2 (open) | 0.0627 | **0.0174** |
| `single_window2_mu0.3`, the five shut panes | 0.0052-0.0070 | **0.0** (exactly) |
| `half_open_mu0.6_024`, windows 1 / 3 / 5 (open) | 0.0142 / 0.0134 / 0.0186 | **0.0077 / 0.0050 / 0.0078** |
| `half_open_mu0.6_024`, windows 2 / 4 / 6 (shut) | 0.0027-0.0043 | **0.0** |
| `all_open_mu0.6`, six open panes | 0.0032-0.0055 | **0.0024-0.0033** |

The window term fell 6.5x on the probe cloud (2.649e-3 -> 4.103e-4); the shut panes contribute a
hard zero rather than a small number, and in the same probe the continuity term fell 8.103e-4 ->
7.282e-4 (-10 %) and momentum_y was unchanged (5.717e-3 -> 5.713e-3). The boundary terms that
moved were flux (2.758e-3 -> 2.922e-3, +6 %), door_flux (+3.5 %) and slab_flux (+2.9 %).

### R2 — Delivery and leak were one quantity the whole time

| run | leak (single-window) | delivery (single-window) | half-open min delivery | inlet range | audit A4 |
| --- | ---: | ---: | ---: | --- | ---: |
| ft1_calib | 4.68 % | 0.979 | 0.958 | 0.947-1.020 | 0.5755 |
| ft2_calib | 8.77 % | 0.862 | 0.896 | 0.862-1.015 | 0.5412 |
| ft3_calib | 8.04 % | 0.878 | 0.910 | 0.878-1.018 | 0.5298 |
| ft4_calib | **0.000 %** | **0.9887** | **0.9681** | 0.928-1.020 | 0.5501 |

In ft3 the leak was 8.04 % and delivery 0.878 (12.2 % of the imposed inflow missing); with the
shut panes sealed delivery is 0.9887 (1.1 % short). The boundary is now quiet in the sweep's own
checks (`shut-window leak ratio 0.0`, `total shut-window inflow ratio 0.0`, `single-window
door/win 0.9878`, `win/imp 0.9887`, `door/win 0.9878`).

### R3 — Divergence gave back the ft3 gain on six of eight cases

| case | ft2_calib A4 | ft3_calib A4 | ft4_calib A4 |
| --- | ---: | ---: | ---: |
| `all_open_mu0.1` | 0.864 | 0.802 | 0.798 |
| `all_open_mu0.3` | 0.616 | 0.583 | 0.582 |
| `all_open_mu0.5` | 0.578 | 0.559 | 0.572 |
| `all_open_mu0.6` | 0.576 | 0.564 | 0.575 |
| `all_open_mu1.0` | 0.643 | 0.632 | 0.635 |
| `five_open_w1_shut` | 0.835 | 0.807 | 0.814 |
| `half_open_mu0.6_024` | 1.043 | 0.945 | 0.983 |
| `single_window2_mu0.3` | 1.649 | 1.506 | 1.583 |
| **audit A4 (mu 0.7)** | 0.5412 | 0.5298 | **0.5501** |
| **FD probe (mu 0.5)** | 0.4888 | 0.4576 | **0.4724** |

Six of eight corners are worse than ft3 (by 0.4-5 %), the audit is +0.020 and the independent FD
check +0.015. The field is now asked to be divergence-free under a stricter a-priori condition:
five of six panes carry a no-slip layer and no air may move through them, which the ft3 field
was free to leak through (that leaking sheet was a flow structure the network did not have to
resolve). The plan (section 6.1) predicted the divergence "can give ground" in this direction and
set the `0.53-0.54 with a zero leak` branch; the audit is at 0.550 and the two sparse corners are
above their gates.

### R4 — The cost sits in stage 1, and the 5e-5 polish stage buys it back only a little

| iteration | stage | lr | total | L_continuity | L_windows | audit A4 | single A4 | half A4 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 000 (audit) | 1 | 3e-5 -> 5e-5 | 1.467e-2 | 3.849e-3 | 1.783e-3 | 0.5562 | 1.5504 | 0.9986 |
| 4 000 (final) | 2 | 2.5e-5 | 1.263e-2 | 2.771e-3 | 2.106e-3 | 0.5501 | 1.5832 | 0.9826 |

Stage 1 (the same 2e-4 -> 3e-5 schedule as ft3) already ends at A4 0.5562 against ft3's 0.5453 —
the seal's divergence cost is in the field adjustment during stage 1, not in the polish stage. The
5e-5 polish stage then moved audit A4 by -0.0062 in 2 000 steps (ft3's 1e-4 polish stage moved
-0.0155 in the same 2 000 steps): it is a quieter stage, as asked, and the price is a slower
recovery. The stage boundary had the expected transient (step 2001 total 2.518e-2, L_continuity
8.038e-3, lr 3e-5 -> 5e-5) and settled to 1.263e-2.

### R5 — The loss balance: continuity and windows own 77 % of the weighted loss

Weighted shares at the last CSV row: continuity **43.8 %**, windows **33.3 %**, momentum_y 7.8 %,
slab_flux 6.8 %, door_flux 3.7 %, flux 2.0 %, rest < 1 %; `w_continuity` and `w_windows` are both
pinned at their 2.0 floors (as in ft1-ft3). The windows *share* rose from 24.2 % to 33.3 % while
the raw term fell 6.5x on the probe: the count parity multiplied the single open pane's weight by 6
(divisor 25.0 -> 10.2) and the balancer is free to spend that budget — that was the intended
direction. `L_continuity` at the end is 2.771e-3 against ft3's 1.919e-3 (+44 % raw on the actual
training rows, and the raw probe term fell slightly): the same field, measured at the audit's
mu = 0.7, is less divergence-free than ft3's.

### R6 — Everything else held

A1 0.9991 (0.95-1.05), A5 0.3296 (0.2-0.6), A7 1.0131 / min 1.0014, A9 1.0097, A10 monotone 1.0
(worst slope 0.2325), A8 door0 share 0.5435 (spread 0.0106), A2 / A3 / A11 / A12 exactly 0,
A13 7.57e-5 m/s (the buoyancy probe, the one check that has failed in every screen; target > 0.02),
A14 0.1585 (>= 0.14; independent 0.1716). Thermal sweep: cold jet rms 0.0677 theta, T min 16.01 C,
T max 27.99 C, isothermal 0.0, low-mu aperture rms 0.344 C (mu 0.01; all seven <= 0.39 C), wall
band 0.541 of interior speed, speed monotone [0.1064, 0.3229, 0.6382, 1.0134]. `A1_door0_ratio`
0.5453 / `A1_door1_ratio` 0.4538.

### R7 — Mechanics: the plan's command ran unchanged

`caffeinate -i ... --tag rans_v11_ft4_calib --device mps --no-terminal-images --warm-start
outputs/2026-12-24/rans_v11_ft3_calib/model_final.pth --fine-only --max-iters 2000 --audit-every
2000` — 4 000 steps in 5 999 s (1.497 s/step; stage 1 2 993 s, stage 2 3 000 s), 400 stage rows,
4 RAR refreshes (0 / 1 000 / 2 000 / 3 000, 1 320 anchors), 1 WARNING (the `--max-iters` notice),
0 errors, one thermal-health line at 200 (`theta_deviation_noniso 0.1556`, `theta_std_noniso
0.1334`, `theta_response_cold_hot 0.600`). `run_config.json` has `lr_stage3 5e-05`, so the polish
stage really ran at 5e-5.

---

## Recommendation: no 16 000-step run from this checkpoint yet

The plan's Task 4.3 rule is explicit: if every go row is green, run the 16 000 steps; otherwise
stop and report the table. Two go rows are not green (`audit A4 0.5501 >= 0.540` stop line; the
two sparse corners above `1.48` / `0.93`). Running 16 000 steps at the same schedule from a 0.550
checkpoint would spend ~11 h to polish a divergence the stage-2 rate moved only -0.0062 per
2 000 steps — the plan's expected band for the full run is A4 0.44-0.48, and nothing in this
screen points that way without a change to the objective.

What the evidence says about the next lever (this report does not choose it; it needs a plan):

- **The continuity pressure is the one quantity the seal changed.** Raw `L_continuity` is 44 %
  higher than ft3's end on the training rows while `w_continuity` sits at its 2.0 floor and the
  continuity share is 43.8 %; `momentum_y` is unchanged. Raising the continuity weight (balancer
  `floor_continuity`, or the divisor reference) attacks the measured regression directly, on every
  row including the audit's mu = 0.7.
- **The plan's section 6.1 named `CONTINUITY_MU_MEAN_FLOOR` 0.10 -> 0.12.** That floor only binds
  where mu_mean < 0.10 — the single-window (0.05) and half-open (0.067) rows — and the audit A4 is
  measured at mu = 0.7 where it does not bind. It would act on the two sparse corners that are
  above their gates (1.583, 0.983), weakening the continuity term there by a further 31 % squared
  (weight 25 -> 17.4), which is the same direction ft3's 0.08 -> 0.10 went; it would not move the
  0.550 audit number directly.
- **Not the mask and not the boundary weights.** The boundary rows are green with margin (0.000 %
  leak, 0.989 / 0.968 delivery, 0.928-1.020 range) — do not touch the seal, the count parity or
  the 5e-5 polish rate to recover divergence.

## Limits of this evaluation

- No measurement or CFD reference exists for this room: every number is internal consistency. A
  checkpoint that passes is admissible, not validated.
- `L_windows` and the weighted shares are not comparable in level with ft3_calib (the structural
  zeros and the `sqrt(open fraction)` divisor changed the term definition); the matched-unit probe
  and the sweep's field numbers are.
- The matched-unit probe uses one fixed point cloud and the three sweep rows, not the training
  distribution; its "terms" are raw sums at that cloud (`probe_v11_ft2_shut_terms.py`).
- The FD probe (`fd_divergence_ratio_mu0.5`) is a finite-difference cross-check at mu 0.5 on the
  eval's own grid, not an independent solver.
- A13 (buoyancy delta w) fails in every screen (7.57e-5 m/s here against > 0.02 m/s) and is not a
  criterion this series has ever met; the thermal field is consistent but has no buoyancy signal at
  that probe.

## Artefact index

| path | what |
| --- | --- |
| `outputs/2026-12-23/rans_v11_ft4_calib/` | the synced run (see Provenance) |
| `outputs/evals/2026-12-23_rans_v11_ft4_calib/{model_final_eval.json,summary.csv}` | the final-checkpoint sweep (22 checks, 20 pass) |
| `outputs/evals/2026-12-23_rans_v11_ft4_calib_stage1/{model_stage1_eval.json,summary.csv}` | the 2 000-step sweep (22 checks, 20 pass) |
| `.hermes/scratch/eval_ft4.log`, `.hermes/scratch/eval_ft4_stage1.log` | the sweep console output |
| `.hermes/scratch/probe_ft4_terms.log` | the matched-unit probe, ft3 vs ft4 |
| `.hermes/plans/2026-12-24_223411-v11-ft4-structural-seal-parity-polish.md` | the plan and its Task 4.3 gate table |
| `docs/EVAL_2026-12-24_RANS_V11_FT3_CALIB.md` | the previous screen's report (the comparison run) |
