# Evaluation of `outputs/2026-12-23/rans_v11_ft3_calib` (v11 steady, third 4 000-step warm-start screen)

Prepared 2026-12-24 22:10 CET from the run directory in this checkout. The `launch.log` first line
names the producing root
`/Users/wb/Documents/Personal/experiments/dt_pinn_training/outputs/2026-12-24/rans_v11_ft3_calib`
(the run was made on the training machine and synced into this checkout as
`outputs/2026-12-23/rans_v11_ft3_calib`); the newest log line (21:05:21) matches the mtime of
`model_final.pth` and `audit.json` (21:05), so the copy is complete. The field sweeps were run on
this machine (CPU, ~4 s per checkpoint).

## Provenance

| item | value |
| --- | --- |
| run tag / directory | `outputs/2026-12-23/rans_v11_ft3_calib` (produced as `outputs/2026-12-24/rans_v11_ft3_calib`) |
| trainer | `training/train_rans_temperature.py` at `382bda8`: the four commits of `.hermes/plans/2026-12-24_190337-v11-ft3-window-parity-shut-boost.md` — `1c44c7b` `CONTINUITY_MU_MEAN_FLOOR` 0.08 -> 0.10, `9f4bad0` open-pane velocity BC on `mu_mean` (`window_velocity_scale` open branch = `interior_continuity_scale`; `low_speed_velocity_scale` / `LOW_SPEED_SCALE_FLOOR` deleted), `cd2a48d` `SHUT_PANE_BOOST = 2.0`, `382bda8` model docs |
| architecture | `fourier_mlp_v11_steady_msrff`, **636 169** trainable parameters (log; the eval JSON's `636 553` is the floating-point state-dict sum = 636 169 + 384 buffer entries), 11 input columns, float32 |
| schedule run | the plan's screen command, `--fine-only --max-iters 2000 --audit-every 2000` — no numeric tuning flag. `run_config.json`: `lr 2e-4`, `lr_stage3 1e-4`, `stage_fine 8000`, `stage_polish 8000`, `audit_every 2000`, `points_per_slab 1024`, `fine_only true`, `max_iters 2000`, `batch_mu 8`, `rar_every 1000`, `rar_fraction 0.15`, `seed 0`, `floor_continuity 2.0`, `floor_windows 2.0`. **2 x 2 000 = 4 000** steps: stage 1 `fine warm-start` lr 2e-4 (cosine floor 3e-5), stage 2 `fine polish` lr 1e-4 (floor 2.5e-5). Identical to `ft2_calib` except `device` (`mps`), `terminal_images false`, `warm_start` |
| warm start | `outputs/2026-12-23/rans_v11_ft2_calib/model_final.pth` (audit A4 0.5412, single-window leak 8.77 %) |
| grid / batch | 192x128x64, cache `distance_grids_v3_192x128x64.npz` in the run; `batch_mu 8`, 8 800 interior, 6 400 per window, 3 200 per door, **1 024 per slab plane per mu vector**, 1 600 wall — as ft1/ft2 |
| residual scaling | windows / flux / door_flux / slab_flux divisors as ft1_calib (`f9eb0f3`); continuity and the open-pane velocity BC both `clamp(mu_mean, 0.10) / 0.5`; shut-pane rows `clamp(mu_mean, 0.05) / 0.5 / 2.0` (`SHUT_PANE_BOOST`) |
| RAR | `rar_every 1 000` in both stages: refreshes at 0 / 1 000 / 2 000 / 3 000, 1 320 anchors each, 4 scoring cases (as `4010932`) |
| device / dtype | `mps`, `torch.float32`, `data_free: true` |
| run period | 2026-12-24 19:26:13 -> 21:05:21 = 5 948 s = **1.652 h** for 4 000 steps (**1.487 s/step**); stage 1 2 962.8 s (1.481 s/step), stage 2 2 980.3 s (1.490 s/step) |
| artefacts | `run_config.json`, `geometry_manifest.json`, `conditions_initial.png`, `domain_and_samples.png`, `loss.png`, `loss_history.csv` (10 rows at `plot_every 500`), `audit_002000.json` (20:15), `audit_004000.json` == `audit.json` (21:05), `model_stage1.pth`, `model_stage2.pth`, `model_final.pth` (`stage_index 2`), `launch.log` (426 lines, 400 stage rows, 4 RAR lines, 1 WARNING = the `--max-iters` notice, 0 errors) |
| stage startup lines | `stage 1 fine warm-start: warm Adam, fresh scheduler/balancer, lr 2.0e-04 -> 3.0e-05, 12 keys`, `stage 2 fine polish: warm Adam, fresh scheduler/balancer, lr 1.0e-04 -> 2.5e-05, 12 keys` |
| field sweep | `PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py outputs/2026-12-23/rans_v11_ft3_calib/model_final.pth --device cpu` -> `outputs/evals/2026-12-23_rans_v11_ft3_calib/` (`model_final_eval.json`, `summary.csv`). 22 checks, **19 pass, 3 fail** (`A4 divergence`, `A13 buoyancy delta w m/s`, `total shut-window inflow ratio`) |
| trajectory sweep | the same script on `model_stage1.pth` (iteration 2 000) -> `model_stage1_eval.json` in the same directory: **20 pass, 2 fail** (`A4 divergence`, `A13 buoyancy delta w m/s`) — the shut-inflow check passes there |
| matched-unit probe | `.hermes/scratch/probe_v11_ft2_shut_terms.py outputs/2026-12-23/rans_v11_ft2_calib outputs/2026-12-23/rans_v11_ft3_calib` (log `.hermes/scratch/probe_ft3_terms.log`): the trainer's own `interior_residuals` + `boundary_residuals` + `scalar_losses` at the sweep's single-window / half-open / all-open-0.6 rows, one fixed point cloud, same code on both checkpoints |

**Data-free statement.** No measurement or CFD reference exists for this room in this repository.
Everything below is internal consistency, a physics limit, or a comparison with earlier runs of this
project. A checkpoint that passes is internally consistent and admissible, **not** validated.

**Method.** Audit numbers are the run's own `audit_002000.json` / `audit_004000.json` (the sweep's
recomputation reproduces `audit.json` to 2.0e-7). The window divisors changed between ft2_calib
(open pane on `mu_max`) and ft3_calib (parity on `mu_mean`, shut panes `SHUT_PANE_BOOST = 2.0`), so
**no `L_windows` column is comparable between the two checkpoints**; the matched-unit probe is.
Weighted shares `w_k L_k / sum_j w_j L_j` and the weights `w_k` come from `loss_history.csv`. Field
numbers are the sweep's `summary.csv` and `per_window` records.

---

## Verdict

**No — do not start the 16 000-step run. The screen lifts every divergence and every boundary
number over `ft2_calib` — audit A4 0.5412 -> 0.5298, `single_window2_mu0.3` A4 1.649 -> 1.506,
its shut inflow 8.77 % -> 8.04 %, its delivery 0.862 -> 0.878, all eight flowing cases lower in
A4 — so the ft3 changes point the right way, but three gate rows are still at stop level and the
dominant obstacle is not the divisors, it is the polish stage: in both ft2 and ft3 the 2 000-step
checkpoint passes the 5 % leak bar (4.98 % / 4.30 %) and the 2 000-step polish stage takes it back
out (8.77 % / 8.04 %). The 16 000-step fine schedule keeps that stage for 8 000 steps.** At the
measured drift (+3.7 leak points per 2 000 polish steps) the leak would end near 19 %.

| gate (from the ft3 plan, Task 6.2) | ft2_calib | go gate | stop / re-plan | ft3_calib | verdict |
| --- | ---: | --- | --- | ---: | --- |
| `single_window2_mu0.3` `shut_abs_ratio` | 8.77 % | <= 5.0 % | > 6.0 % | **8.04 %** | **stop** (above the 6 % stop) |
| `single_window2_mu0.3` open-pane delivery | 0.862 | >= 0.92 | < 0.88 | **0.878** | **stop** (0.878 < 0.88 by 0.0016) |
| `half_open_mu0.6_024` `shut_abs_ratio` | 2.96 % | <= 1.5 % | > 2.5 % | **2.499 %** | miss gate, under the stop line by 0.001 |
| `half_open_mu0.6_024` open-pane deliveries | 0.927 / 0.945 / 0.896 | >= 0.94 each | < 0.90 any | **0.938 / 0.952 / 0.910** | miss gate (one pane 0.938), above stop |
| inlet delivery range, low edge | 0.862 | >= 0.92 | < 0.88 | **0.878** (range 0.878-1.018) | **stop** (same number as row 2) |
| audit A4 (mu 0.7, `audit_004000.json`) | 0.5412 | <= 0.530, lower than at 2 000 | >= 0.545 | **0.5298** (0.5453 -> 0.5298) | **pass** |
| `single_window2_mu0.3` A4 | 1.649 | <= 1.60 | > 1.75 | **1.506** | **pass** |
| `half_open_mu0.6_024` A4 | 1.043 | <= 1.00 | > 1.10 | **0.945** | **pass** |
| sweep checks failing (of 22) | 3 (A4, A13, shut inflow) | 2 (A4, A13) | > 2 | **3** (A4, A13, shut inflow) | **stop** |
| `windows` weighted share (last CSV row) | 25.3 % | <= 45 % | > 55 % and a boundary row unmet | **24.2 %** | pass |
| `continuity` weighted share | 42.9 % | < 50 % | > 55 % with audit A4 >= 0.545 | **42.4 %** | pass |
| structural and thermal hold | A1 1.0044 / A9 1.0027 / zeros / A14 0.1616 | A1, A9 in 0.95-1.05; zeros exact; A14 >= 0.14 | any miss | A1 1.0042 / A9 1.0055 / zeros 0 / A14 0.1599 | pass |

Six of twelve rows are green, two are short of their go gate but above stop, and three stop rows
fire (four if the delivery is counted twice, which rows 2 and 5 do).

- **Divergence (best of the series):** audit A4 0.5755 (ft1) -> 0.5412 (ft2) -> **0.5298** (ft3);
  the independent finite-difference cross-check 0.5328 -> 0.4888 -> **0.4576**; every flowing sweep
  case lower than in ft2 (table in R1). Audit A4 now meets the calibration gate (<= 0.530) for the
  first time; the sweep's own family gate is still `<= 0.4`.
- **Boundary (recovered, not restored):** single-window leak 8.77 % -> **8.04 %**, delivery
  0.862 -> **0.878**; `half_open` leak 2.96 % -> **2.50 %**, deliveries 0.927 / 0.945 / 0.896 ->
  **0.938 / 0.952 / 0.910**. Still a long way from `ft1_calib`'s boundary (0.979 delivery, 4.69 %
  leak; `half_open` 0.87 %).
- **The leak doubled in stage 2 in both screens:** 4.30 % (2 000) -> 8.04 % (4 000) here, 4.98 %
  -> 8.77 % in ft2_calib, 3.42 % -> 4.69 % in ft1_calib — while the polish stage improves A4 and
  delivery a little (R3).
- **No loss blow-out:** `continuity` 42.4 % and `windows` 24.2 % of the weighted loss, both balancer
  weights pinned at their 2.0 floors; the plan's forecast of a 50-58 % `windows` share did not
  materialise (R2).

---

## Findings

### R1 — The best divergence of the series, on every case

| case | ft1_calib A4 | ft2_calib A4 | ft3_calib A4 |
| --- | ---: | ---: | ---: |
| `all_open_mu0.1` | 0.934 | 0.864 | **0.802** |
| `all_open_mu0.3` | 0.668 | 0.616 | **0.583** |
| `all_open_mu0.5` | 0.614 | 0.578 | **0.559** |
| `all_open_mu0.6` | 0.611 | 0.576 | **0.564** |
| `all_open_mu1.0` | 0.669 | 0.643 | **0.632** |
| `five_open_w1_shut` | 0.880 | 0.835 | **0.807** |
| `half_open_mu0.6_024` | 1.250 | 1.043 | **0.945** |
| `single_window2_mu0.3` | 1.923 | 1.649 | **1.506** |

Eight of eight flowing cases improved, the sparse ones most in absolute terms (-8.7 % and -9.4 %
from ft2). The audit number at mu 0.7 went 0.5412 -> **0.5298** (its 2 000-step value was 0.5453,
so stage 1 gave 0.0041 back and stage 2 took 0.0155 — see R3). The FD probe at mu 0.5: 0.4888 ->
**0.4576**.

### R2 — The loss balance did what the divisors told it, but the forecast share was wrong

Weighted shares at the last CSV row: continuity 42.4 %, windows 24.2 %, momentum_y 11.0 %,
slab_flux 9.7 %, door_flux 5.5 %, flux 3.9 %, rest < 2 %; `w_continuity` and `w_windows` are both
2.0 (the balancer's floor, as in ft1 and ft2).

The plan's forecast (Phase 0): the windows term rises ~4x on the ft2 field, `windows` share at
step 1 near 50-58 %. Measured: row 1 had `windows` 20.6 % (ft2 8.3 %), `continuity` 62.8 %
(ft2 78.2 %); raw terms at row 1 L_windows 1.176e-3 (ft2 5.477e-4, **x2.15**), L_continuity
3.593e-3 (ft2 5.173e-3, **x0.69**). At the end: 24.2 % against ft2's 25.3 %. The floor change cut
the continuity loss at the same sparse rows the window weights were raised on (39.1 -> 25), and
the trainer's batch is mostly uniform rows (all-open / Sobol) where both divisors are unchanged.

Per-row squared weights at the sweep's single-window corner (mu max 0.3, mu mean 0.05), the number
the plan came to change:

| run | continuity | open pane | shut panes | shut : continuity | shut : open |
| --- | ---: | ---: | ---: | ---: | ---: |
| ft1_calib | 2.78 | 2.78 | 100 | 36 | 36 |
| ft2_calib | 39.1 | 2.78 | 100 | 2.6 | 36 |
| ft3_calib | 25.0 | 25.0 | 400 | 16 | 16 |

So relative to continuity the shut panes are 6x stronger than in ft2, but relative to the open
pane they are 2.25x weaker than in both earlier screens (the open pane was multiplied 9x, the shut
panes 4x). Net on the field: leak -8 %, delivery +0.016, A4 -0.029 — all three better than ft2,
none of them at the gate.

### R3 — The leak is made in the polish stage, in all three screens

The stage-1 checkpoint is the 2 000-step point; the polish stage is 2 001-4 000.

| run | stage-1 leak | final leak | x | stage-1 delivery | final | stage-1 A4 (audit) | final | stage-1 FD div |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ft1_calib (lr 3e-4 / 1.2e-4) | 3.42 % | 4.69 % | 1.37 | 0.952 | 0.979 | 0.5947 | 0.5755 | 0.542 |
| ft2_calib (2e-4 / 1e-4) | 4.98 % | 8.77 % | 1.76 | 0.852 | 0.862 | 0.5611 | 0.5412 | 0.495 |
| ft3_calib (2e-4 / 1e-4) | 4.30 % | 8.04 % | 1.87 | 0.868 | 0.878 | 0.5453 | 0.5298 | 0.466 |

The same direction every time: the warm-start stage (lr 2-3e-4) holds or pushes the leak down from
the parent's end (ft3 stage 1 took 8.77 % -> 4.30 %, ft1 stage 1 took 17.48 % -> 3.42 %), and the
polish stage (lr 1e-4) doubles it at the sparse corner while A4 falls 0.0155-0.0199 and the
delivery rises 0.010-0.027. `half_open` shows it too (ft3 2.08 % -> 2.50 %, ft2 2.47 % -> 2.96 %) and so
does `five_open_w1_shut` (ft3 0.19 % -> 0.21 %).

**Consequence for the 16 000-step run:** its `--fine-only` schedule is 8 000 + 8 000, i.e. 4x the
polish stage that just doubled the leak. Linear in the measured drift (+3.74 points per 2 000
steps) the leak would end near 19 % — the same order the ft2 report estimated (20-25 %) — and the
family shut-inflow gate (<= 5 %) would fail by a wide margin.

### R4 — The boundary at the single-window corner: delivery and leak are one quantity

`single_window2_mu0.3` (`Q_imp` 2.302 m3/s): `Q_win` 2.207 = open pane 2.022 (**0.878** of Q_imp) +
shut panes 0.185 (**0.080**), `win_over_imp` 0.9587, `door_over_win` 1.0009. The shut leak is
spread over the five panes at 0.027-0.043 m3/s each (ft2 0.030-0.047); per-patch worst 1.88 %
(ft2 2.03 %). The open pane under-delivers by 12.2 % and the shut panes add 8.0 %: the 4.1 %
deficit of `win_over_imp` is the rest. To pass both gates at once the field has to gain ~+0.042
open delivery and lose ~-0.030 shut leak at the same time.

The probe shows why it is a residual-level trade and not a sampling artefact: the mean |r| on the
five shut panes is 0.0103-0.0140 (ft2 0.0113-0.0147), their sum ratio 0.916 is exactly the leak
ratio 8.04/8.77, and the shut panes hold 56.1 % of the window r^2 at that row (ft2 55.9 %). The
shut-pane residual *is* the leak; it fell 11 % under a 4x weight.

`half_open_mu0.6_024`: deliveries 0.938 / 0.952 / 0.910, shut 2.50 % (ft2 0.927 / 0.945 / 0.896,
2.96 %). `five_open_w1_shut`: deliveries 0.943-0.958, shut 0.21 % (ft2 0.27 %). All-open
`win_over_imp` 0.952-1.003.

### R5 — The two screens bracket the trade; the level matters, not only the ratio

| run | `half_open` weights (cont / open / shut) | `half_open` leak | `half_open` A4 | `single_window2` leak | audit A4 |
| --- | --- | ---: | ---: | ---: | ---: |
| ft1_calib | 0.69 / 0.69 / 2.78 | 0.87 % | 1.250 | 4.69 % | 0.5755 |
| ft3_calib | 2.78 / 2.78 / 11.1 | 2.50 % | 0.945 | 8.04 % | 0.5298 |

At `half_open` the ft3 weights are *uniform* 4x ft1's (same ratios 1 : 1 : 4 after rounding; the
4x comes from the `mu_mean` divisor replacing `mu_max` on continuity and open, and the shut boost),
yet the leak rose 2.9x and A4 fell 24 %. A uniform scale leaves the ratios untouched and still
moves the field: the trade responds to the *level* of the continuity/window weights relative to
the rest (their share went 48.9 % -> 66.6 %), not only to the pane ratios. The same is visible at
the single-window corner: ft1 (2.78 / 2.78 / 100) passes the boundary and fails A4, ft3
(25 / 25 / 400) passes A4 and fails the boundary.

What remains untested: the ratio effect at that corner is confounded with the 9x level increase
(ft1 -> ft3 multiplied continuity and open 9x and shut 4x), so "raise the shut boost at the ft3
level" and "lower the level at the ft3 ratio" are still two distinct experiments.

### R6 — Everything else held

Structural: A1 1.0042, A9 1.0055, A2 / A3 / A11 / A12 exactly 0, A5 0.3237, A6 0.4675,
A7 1.0037 (min 0.9888), A8 spread 0.0105, A10 monotone 1.0 (worst slope 0.2334).
Thermal: A14 0.1599 (independent 0.1738), all three isothermal cases exactly 0, cold jet theta rms
0.0688 (2.06 C), hot jet 0.0689 (2.07 C), warm-inlet 0.2067, window-BC rms 0.29-0.37 C over the mu sweep,
low-mu aperture 0.331 C.
A13 buoyancy delta w: -1.85e-4 m/s (ft2 -2.20e-5, ft1 -4.63e-4, parent -2.48e-4) — the check
(`> 0.02 m/s`) fails in every run of the series, two orders of magnitude short; it is a standing
failure, not a new one.
Wall band slower than interior: worst all-open 0.5405 (single-window 0.580).

### R7 — Mechanics: the plan's command ran unchanged, 1.65 h

The screen command of the plan's Task 6.1 ran with no numeric flag; the log shows the fine-only
defaults (`lr 2.0e-04 -> 3.0e-05`, `lr 1.0e-04 -> 2.5e-05`, 12 keys each). 5 948 s for 4 000 steps,
1.487 s/step (ft2: 1.479 s/step). 1 WARNING (the `--max-iters` notice), 0 errors, 4 RAR refreshes
of 1 320 anchors. `run_config.json` differs from ft2_calib only in `device`, `terminal_images` and
`warm_start`. The eval's audit recomputation matches `audit.json` to 2.0e-7.

---

## Recommendation: no 16 000-step run; fix the polish stage before the next screen

**Do not start the 16 000-step run.** This is a "distance" no-go, not a "direction" no-go: the ft3
changes improved every metric the plan measures, and none of them should be reverted. What blocks
the long run is that (a) the polish stage doubles the leak in every screen of the series (R3) and
the 16 000-step schedule keeps that stage for 8 000 steps, and (b) the single-window corner still
fails both boundary gates by 0.042 and 0.030 of Q_imp (R4).

The cheapest informative screen is the polish stage itself, since it is the one thing that has
killed the leak gate three times in a row and it needs no code change:

1. **Polish-stage screen (no code change, 1.65 h).** Same command as ft3, warm started from the
   ft3 checkpoint, with the polish rate halved:
   `--tag rans_v11_ft4_calib --device mps --no-terminal-images --warm-start outputs/2026-12-23/rans_v11_ft3_calib/model_final.pth --fine-only --max-iters 2000 --audit-every 2000 --lr-stage3 5e-5`.
   Question it answers: does the 4.30 -> 8.04 % drift scale with the polish rate (then the long
   run can be made safe by rate), or is it the frontier moving while A4 falls (then no rate fixes
   the trade and the next lever is the balance)? Go gate: `single_window2` shut <= 6 %, audit A4
   <= 0.535, single A4 <= 1.55, delivery >= 0.88, sweep failures 2. Stop: leak > 7.5 % or audit
   A4 >= 0.545.
2. **Boundary-balance screen (code change, 1.65 h).** If (1) shows the drift is the frontier and
   not the rate: raise `CONTINUITY_MU_MEAN_FLOOR` 0.10 -> 0.15, keeping parity and the shut boost.
   The sparse-row weights become 11.1 / 11.1 / 400 (shut : continuity 36, exactly ft1_calib's
   ratio, at 4x ft1's level instead of 9x) — the interpolating point between the two bracketing
   screens of R5 (ft1 boundary-good / A4-worst, ft3 A4-good / boundary-worst). Go gate as above
   plus audit A4 <= 0.530 and single A4 <= 1.60.
3. **Only after a screen clears every go row**, the 16 000-step run. Even then, set expectations:
   the family sweep gate is audit A4 <= 0.4 and the polish stage has been delivering about -0.0155
   per 2 000 steps here; 16 000 steps would land near 0.47-0.50, i.e. a further milestone, not a
   pass.

---

## Limits of this evaluation

- One seed, one 4 000-step screen per point; the leak's response is read across three screens with
  several changes at once (floor 0.08 -> 0.10, open parity, shut boost 4x squared), so the credit
  between them is not an ablation. R5's `half_open` row is the cleanest comparison available
  (identical ratios, uniform 4x level) and it shows the level itself moves the boundary.
- The "stage 2" here is the polish stage after a warm restart (fresh optimiser, scheduler and
  balancer at iteration 2 000), so the drift attributed to the polish rate may be partly the
  restart; a screen with `--lr-stage3 5e-5` (recommendation 1) separates those.
- The matched-unit probe uses one point cloud (128 interior / 1 200 per window / 64 per door /
  256 per slab) at three fixed parameter rows; it is a fixed-row comparison, not a field average.
- The 16 000-step extrapolations (leak ~19 %, audit A4 ~0.47-0.50) are linear over 4x the studied
  interval and are quoted for scale only.
- Stage-1 checkpoints are evaluated at iteration 2 000 only; there is no reading in between, so
  the within-stage slope is not resolved.
- No measurement or CFD reference exists for this room: everything is consistency against physics
  limits and against earlier runs of this project.

---

## Artefact index

- run: `outputs/2026-12-23/rans_v11_ft3_calib/` (`launch.log`, `run_config.json`,
  `loss_history.csv`, `audit_002000.json`, `audit_004000.json` == `audit.json`,
  `model_stage1.pth`, `model_stage2.pth`, `model_final.pth`, `loss.png`)
- parent: `outputs/2026-12-23/rans_v11_ft2_calib/` (evaluated in
  `docs/EVAL_2026-12-24_RANS_V11_FT2_CALIB.md`); grandparent
  `outputs/2026-12-23/rans_v11_ft1_calib/` (`docs/EVAL_2026-12-24_RANS_V11_FT1_CALIB.md`);
  36 000-step parent `outputs/2026-12-23/rans_temperature/`
  (`docs/EVAL_2026-12-24_RANS_V11_FULL_RUN.md`)
- field sweeps: `outputs/evals/2026-12-23_rans_v11_ft3_calib/model_final_eval.json` +
  `summary.csv` (final checkpoint) and `model_stage1_eval.json` (2 000); the same pairs for
  `2026-12-23_rans_v11_ft2_calib/` and `2026-12-23_rans_v11_ft1_calib/`;
  `outputs/evals/2026-12-24_rans_temperature/model_final_eval.json` (36 000-step parent)
- matched-unit probe: `.hermes/scratch/probe_v11_ft2_shut_terms.py`
  (run log `.hermes/scratch/probe_ft3_terms.log`)
- plan being executed: `.hermes/plans/2026-12-24_190337-v11-ft3-window-parity-shut-boost.md`
