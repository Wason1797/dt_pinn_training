# Evaluation of `outputs/2026-12-23/rans_v11_ft2_calib` (v11 steady, second 4 000-step warm-start screen)

Prepared 2026-12-24 19:00 CET from the run directory in this checkout. The `launch.log` first line
names the producing root
`/Users/wb/Documents/Personal/experiments/dt_pinn_training/outputs/2026-12-24/rans_v11_ft2_calib`
(the run was made on the training machine and synced into this checkout as
`outputs/2026-12-23/rans_v11_ft2_calib`); the newest log line (17:33:42) matches the mtime of
`model_final.pth` and `audit.json` (17:33), so the copy is complete. The field sweeps were run on
this machine (CPU, ~2 min each).

## Provenance

| item | value |
| --- | --- |
| run tag / directory | `outputs/2026-12-23/rans_v11_ft2_calib` (produced as `outputs/2026-12-24/rans_v11_ft2_calib`) |
| trainer | `training/train_rans_temperature.py` at `f280961`: the three code changes of `2026-12-24_153230-v11-divergence-continuity-rar-regime.md` — `4575ae2` continuity divisor on `mu_mean` (floor 0.08), `4010932` RAR scoring cases rotating half-open / single-window, `8417b92` `--fine-only` defaults + slab 1 024, `f280961` stage log + docs |
| architecture | `fourier_mlp_v11_steady_msrff`, **636 169** trainable parameters (log; the eval JSON's `636 553` is the floating-point state-dict sum = 636 169 + 384 buffer entries), 11 input columns, float32 |
| schedule run | the plan's screen command, `--fine-only --max-iters 2000 --audit-every 2000` — **no numeric tuning flag**: the regime defaults did the rest. `run_config.json`: `lr 2e-4`, `lr_stage3 1e-4`, `stage_fine 8000`, `stage_polish 8000`, `audit_every 2000`, `points_per_slab 1024`, `fine_only true`, `max_iters 2000`. **2 x 2 000 = 4 000** steps, stage 1 `fine warm-start` lr 2e-4 (cosine floor 3e-5), stage 2 `fine polish` lr 1e-4 (floor 2.5e-5) |
| warm start | `outputs/2026-12-23/rans_v11_ft1_calib/model_final.pth` (the first screen, audit A4 0.5755) |
| grid | 192x128x64, cache `distance_grids_v3_192x128x64.npz` in the run |
| batch / points | `batch_mu 8`, 8 800 interior, 6 400 per window, 3 200 per door, **1 024 per slab plane per mu vector**, 1 600 wall |
| parameter sampler | unchanged from ft1_calib: 2 Sobol (non-isothermal), single-window + low-speed buoyant sparse rows, shut isothermal anchor, high corner, all-open low-speed row, 2-5 window partial row |
| residual scaling | windows / flux / door_flux / slab_flux divisors as in ft1_calib (`f9eb0f3`); interior continuity now `clamp(mu_mean, 0.08) / 0.5` |
| RAR | `rar_every 1 000` in both stages: refreshes at 0 / 1 000 / 2 000 / 3 000, 1 320 anchors each, **4 scoring cases** (two all-open unchanged, one alternating half-open, one rotating single-window) |
| device / dtype | `mps`, `torch.float32`, `data_free: true` |
| run period | 2026-12-24 15:55:05 -> 17:33:42 = 5 917 s = **1.644 h** for 4 000 steps (**1.479 s/step**) |
| measured cost | stage 1 2 961.7 s (1.481 s/step), stage 2 2 944.4 s (1.472 s/step) — identical to ft1_calib's 1.480 s/step at the same slab budget, so the two extra RAR scoring cases cost nothing measurable |
| artefacts | `run_config.json`, `geometry_manifest.json`, `conditions_initial.png`, `domain_and_samples.png`, `loss.png`, `loss_history.csv` (10 rows at `plot_every 500`), `audit_002000.json` (16:44), `audit_004000.json` == `audit.json` (17:33), `model_stage1.pth`, `model_stage2.pth`, `model_final.pth` (`stage_index 2`), `launch.log` (400 stage rows, 4 RAR lines, 1 WARNING = the `--max-iters` notice, 0 errors) |
| stage startup lines | `stage 1 fine warm-start: ... lr 2.0e-04 -> 3.0e-05, 12 keys`, `stage 2 fine polish: ... lr 1.0e-04 -> 2.5e-05, 12 keys` — the `--fine-only` defaults are what ran, with no flag passed |
| field sweep | `PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py outputs/2026-12-23/rans_v11_ft2_calib/model_final.pth --device cpu` -> `outputs/evals/2026-12-23_rans_v11_ft2_calib/` (`model_final_eval.json`, `summary.csv`). 22 checks, **19 pass, 3 fail** (`A4 divergence`, `A13 buoyancy`, `total shut-window inflow ratio`) |
| trajectory sweeps | the same script on `model_stage1.pth` of both ft2_calib and ft1_calib (and on ft1_calib's `model_final.pth`), so the leak and the corner A4s have a 4-point series instead of one endpoint; the stage-1 results sit beside the final ones as `model_stage1_eval.json` in each `outputs/evals/` directory |
| matched-unit probe | `.hermes/scratch/probe_v11_ft2_shut_terms.py outputs/2026-12-23/rans_v11_ft1_calib outputs/2026-12-23/rans_v11_ft2_calib`: the trainer's own `interior_residuals` + `boundary_residuals` + `scalar_losses` at the sweep's single-window / half-open / all-open-0.6 parameter rows, one fixed point cloud, same code on both checkpoints |

**Data-free statement.** No measurement or CFD reference exists for this room in this repository.
Everything below is internal consistency, a physics limit, or a comparison with earlier runs of this
project. A checkpoint that passes is internally consistent and admissible, **not** validated.

**Method.** Audit numbers are the run's own `audit_002000.json` / `audit_004000.json` (the sweep's
recomputation reproduces `audit.json` to 2.8e-7). The two checkpoints' interior-continuity
divisors differ, so **no log column of `L_continuity` is comparable between them**; the matched-unit
probe (R3) is. Weighted shares `w_k L_k / sum_j w_j L_j` come from `loss_history.csv`. Field
numbers are the sweep's `summary.csv` rows.

---

## Verdict

**Do not launch the 16 000-step run yet. The divergence fixes worked — the audit gate passed and
both sparse corners moved for the first time in 40 000 steps — but the closed-window leak at those
corners doubled, which trips two stop-level rows of the screen's own gate table, and the drift is
systematic: it rose at every one of the four checkpoints since the shut-pane divisor landed
(3.4 -> 4.7 -> 5.0 -> 8.8 %) while the audit A4 fell (0.595 -> 0.541).**

- 8 of the 11 gate rows are green. Two are **stop-level trips** (`single_window2_mu0.3`
  `shut_abs_ratio` 8.77 % against a 6.5 % stop; family sweep failures 3 against a limit of 2), and
  two miss their go gate short of the stop (`single_window2` A4 1.649 against <= 1.45; `half_open`
  1.043 against <= 1.00).
- `A4_divergence_ratio` (audit, mu 0.7): 0.5755 -> 0.5611 (2 000) -> **0.5412** (4 000): the gate
  (<= 0.555, falling) passes, and the fall rate (-0.0199 per 2 000 steps in stage 2) is ft1_calib's
  own (-0.0192). The independent finite-difference cross-check at mu 0.5 agrees: 0.5328 -> 0.4888.
- The sparse corners moved for the first time: `single_window2_mu0.3` A4 1.923 -> **1.649** (-14.3 %,
  flat through the whole 36 000-step run and the first screen) and `half_open_mu0.6_024`
  1.250 -> **1.043** (-16.6 %). Every one of the nine airflow cases improved.
- The cost of that gain is boundary adherence at the same corners: the collective shut-window inflow
  at `single_window2_mu0.3` went 4.69 % -> **8.77 %** of the imposed flow (per-patch worst
  1.19 % -> 2.03 %, so both readings agree), `half_open` 0.87 % -> 2.96 %, `five_open` 0.07 % ->
  0.27 %. The sweep's inlet-delivery floor fell from 0.947 to **0.862** (bar 0.85).
- Matched units, the same three fixed parameter rows on both checkpoints: interior continuity
  residual **0.61x**, but `windows` **2.42x**, `flux` 1.49x, `door_flux` 1.28x. The field is trading
  boundary residual for interior divergence, and at the rate measured (1 leak point per 0.01 A4) the
  family A4 bar of 0.40 would cost ~14 more leak points (-> ~23 %), worse than the 17.5 % the first
  screen's shut-pane divisor fixed.

| gate | ft1_calib | go gate | stop / re-plan | ft2_calib | verdict |
| --- | ---: | --- | --- | ---: | --- |
| `single_window2_mu0.3` A4 | 1.923 | <= 1.45 | > 1.75 | **1.649** (-14.3 %) | **miss**, in the 1.55-1.75 "another 4 000 steps" band |
| `half_open_mu0.6_024` A4 | 1.250 | <= 1.00 | > 1.15 | **1.043** (-16.6 %) | **miss gate**, above stop |
| audit A4 (mu 0.7, `audit_004000.json`) | 0.5755 | <= 0.555 and lower than at 2 000 | >= 0.58 | 0.5611 -> **0.5412** | **pass** |
| `all_open_mu0.1` `win_over_imp` / `door_over_win` | 0.999 / 1.020 | hold 0.90-1.10 | outside 0.85-1.15 | **0.970 / 1.024** | pass |
| `single_window2_mu0.3` `shut_abs_ratio` | 4.69 % | hold <= 5.0 % | > 6.5 % | **8.77 %** | **stop** |
| family sweep failing checks | 2 (A4, A13) | <= 2 | > 2 | **3** (A4, A13, shut inflow) | **stop** (new failure) |
| `A1` / `A9` | 1.0048 / 1.0094 | 0.95-1.05 | outside | 1.0044 / 1.0027 | pass |
| `A2` / `A3` / `A11` / `A12` | 0 | exactly 0 | any non-zero | 0 | pass (structural) |
| `A14_thermal_response` | 0.1521 | >= 0.14 | < 0.14 | 0.1616 | pass |
| weighted share of `continuity` (last CSV row) | 30.7 % | < 55 % | > 60 % with A4 stalled | 42.9 % (52.0 % at 2 000) | pass |
| weighted share of `windows` | 18.2 % | < 50 % | > 50 % | 25.3 % | pass |

---

## Findings

### R1 — The divergence gain is real, broad, and concentrated at the sparse corners

Audit A4 0.5755 -> 0.5611 -> 0.5412; the finite-difference divergence estimate at mu 0.5 (a different
estimator on a different point cloud: 500 interior points) 0.5328 -> 0.4888. Sweep A4 per case,
ft1_calib -> ft2_calib:

| case | ft1 | ft2 | change |
| --- | ---: | ---: | ---: |
| `all_open_mu0.1` | 0.934 | 0.864 | -7.5 % |
| `all_open_mu0.3` | 0.668 | 0.616 | -7.8 % |
| `all_open_mu0.5` | 0.614 | 0.578 | -5.9 % |
| `all_open_mu0.6` | 0.611 | 0.576 | -5.7 % |
| `all_open_mu1.0` | 0.669 | 0.643 | -3.9 % |
| `five_open_w1_shut` | 0.880 | 0.835 | -5.1 % |
| `half_open_mu0.6_024` | 1.250 | **1.043** | -16.6 % |
| `single_window2_mu0.3` | 1.923 | **1.649** | -14.3 % |

The 36 000-step run and the first screen left `single_window2` at 1.935 / 1.923 and `half_open` at
1.258 / 1.250; the two changes of this plan — continuity on `mu_mean` (which multiplies the
single-window row's continuity weight by (0.6/0.16)^2 = 14x) and rotating the RAR scoring rows
through the half-open and single-window corners — moved both. The gain came in **stage 1**:
`single_window2` 1.923 -> 1.667 in the first 2 000 steps (lr 2e-4) and 1.667 -> 1.649 in the second
(lr 1e-4, the polish stage), `half_open` 1.250 -> 1.097 -> 1.043.

### R2 — The closed-window leak drifts up at every checkpoint — it is a trend, not an endpoint fluke

| checkpoint | audit A4 (mu 0.7) | `single_window2` A4 | `half_open` A4 | `single_window2` `shut_abs_ratio` | `half_open` `shut_abs_ratio` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 36 000-step parent (`rans_temperature`) | 0.6101 | 1.935 | 1.258 | 17.48 % | 3.14 % |
| ft1_calib @2 000 | 0.5947 | 1.992 | 1.256 | 3.42 % | 0.50 % |
| ft1_calib @4 000 | 0.5755 | 1.923 | 1.250 | 4.69 % | 0.87 % |
| ft2_calib @2 000 | 0.5611 | 1.667 | 1.097 | 4.98 % | 2.47 % |
| ft2_calib @4 000 | 0.5412 | 1.649 | 1.043 | **8.77 %** | **2.96 %** |

The shut-pane divisor of `f9eb0f3` pulled the parent's 17.48 % down to 3.42 % in ft1's first
2 000 steps; from there the leak has risen monotonically through four checkpoints while A4 fell.
The per-window breakdown of the sweep agrees with the collective number: at `single_window2_mu0.3`
every one of the five shut panes leaks 0.030-0.047 m3/s (mean normal speed 0.017-0.027 m/s; total
0.202 m3/s against Q_imp 2.302 m3/s), and the worst patch went 1.19 % -> 2.03 % of the panel flow.
This is not the two-readings disagreement of ft4/ft5 (13.4 % vs 7.34 %): both readings moved the
same way.

Slope over the four checkpoints: A4 -0.0535 against leak +5.35 points, i.e. **1 % of Q_imp leaked
buys 0.010 of audit A4**. Reaching the family A4 bar (0.40) from 0.5412 at that rate costs ~14
more leak points -> ~23 %. That projection is crude (four points, two lr schedules, 4 000 steps
each), but it says the drift, not the step budget, is what stands between this field and the A4
bar.

### R3 — Matched-unit terms: the interior improved, the boundary did not

The trainer's own residuals on one fixed batch of the sweep's three corners (128 interior points,
1 200 per window, 64 per door, 256 per slab plane, 32 wall points, seed 0), same code on both
checkpoints, so the divisors are identical:

| term | ft1_calib | ft2_calib | ratio |
| --- | ---: | ---: | ---: |
| `continuity` | 1.350e-3 | 8.171e-4 | **0.61** |
| `momentum_x` / `momentum_y` / `momentum_z` | 1.192e-4 / 4.699e-3 / 5.927e-5 | 1.131e-4 / 5.510e-3 / 4.206e-5 | 0.95 / 1.17 / 0.71 |
| `energy` | 9.522e-6 | 1.239e-5 | 1.30 |
| `windows` | 1.305e-4 | 3.159e-4 | **2.42** |
| `doors` | 1.021e-4 | 1.009e-4 | 0.99 |
| `flux` | 1.883e-3 | 2.812e-3 | **1.49** |
| `door_flux` | 2.394e-3 | 3.062e-3 | **1.28** |
| `slab_flux` | 1.548e-3 | 1.679e-3 | 1.08 |

Per-row window residual (mean r^2 per window, the same patch on both fields):

| row | block | ft1 | ft2 | ratio |
| --- | --- | ---: | ---: | ---: |
| `single_window2_mu0.3` | open pane | 1.522e-4 | 7.600e-4 | 4.99 |
| `single_window2_mu0.3` | shut panes (x5) | 2.422e-4 | 4.340e-4 | 1.79 |
| `half_open_mu0.6_024` | open panes (x3) | 1.088e-4 | 3.641e-4 | 3.35 |
| `half_open_mu0.6_024` | shut panes (x3) | 3.854e-5 | 1.412e-4 | 3.66 |
| `all_open_mu0.6` | open panes (x6) | 9.061e-5 | 2.063e-4 | 2.28 |

Read this with care: the window residual is a per-point velocity error at the aperture, so it also
rises when the aperture profile gets steeper while the flux stays right — the all-open row shows
2.28x while its sweep delivery (0.995-1.000) and audit A7 (1.0007) are unchanged. What the probe
does establish is that the interior residual fell while every boundary block rose at the same rows,
and that the largest rise at the sparse corner is on the **open** pane, the side that also shows the
delivery drop (R4).

### R4 — The inlet-delivery floor fell from 0.947 to 0.862, 1.4 % above the gate

| metric | 36 000 parent | ft1_calib | ft2_calib |
| --- | ---: | ---: | ---: |
| inlet delivery range over the sweep (worst pane or case) | 0.667-1.004 | 0.947-1.020 | **0.862-1.015** |
| `single_window2_mu0.3` open-pane delivery | 0.773 | 0.979 | **0.862** |
| `half_open_mu0.6_024` open-pane deliveries | 0.954 / 0.968 / 0.931 | 0.967 / 0.988 / 0.958 | 0.927 / 0.945 / 0.896 |
| `all_open_mu0.1` `win_over_imp` | 0.715 | 0.999 | 0.970 |

The check still passes (target 0.85-1.15) but the margin is 1.4 %, and the open-pane delivery at the
sparse corner went 0.979 -> 0.862 in a single screen: no room for another 16 000 steps of the same
drift. Under-delivery through the open pane and the leak through the shut panes are the same story:
at `single_window2` the field passes 1.985 + 0.202 = 2.187 m3/s against an imposed 2.302, 5 % short
at the window boundary, which the door balance (door/win 1.001) then has to absorb.

### R5 — Slack: the loss level fell, but both terms in the trade are pinned at their floors

`loss_history.csv` last row: total 9.771e-3 (ft1_calib 1.378e-2); weighted shares continuity
42.9 %, windows 25.3 %, momentum_y 10.0 %, slab_flux 9.1 %, door_flux 5.8 %, flux 3.6 % (at 2 000:
continuity 52.0 %, windows 20.2 %, energy 7.5 % — the energy term was a transient).

Pinned at their balancer floors in the last row: `w_continuity` 2.0 (floor 2.0), `w_windows` 2.0
(floor 2.0), `w_windows_t` 2.0 (floor 2.0), `w_momentum_z` 1.5 (floor 1.5). The balancer therefore
has **no freedom to move the continuity/windows ratio**: it is fixed by the per-row divisors
(continuity `clamp(mu_mean, 0.08)/0.5`, open panes `clamp(mu_max, 0.10)/0.5`, shut panes
`clamp(mu_mean, 0.05)/0.5`). At `single_window2_mu0.3` (mu_mean 0.05, mu_max 0.3) the weight on
each squared residual (1/scale^2) is 39.1 for continuity, 2.78 for the open pane and 100 for the
shut panes — ft1_calib's mu_max continuity divisor gave 2.78 at that row, so R1's 14x is exactly
that change. The closed panes already dominate `L_windows` there (74 % of its sum r^2) and still
leak more every checkpoint.

The logged `L_windows` (1.239e-3 here against 1.394e-3 at ft1's 4 000) does **not** show the
sparse-corner regression, because the sampler's 8 rows are dominated by the all-open ones; the
fixed-row probe of R3 does. The logged `L_slab_flux` column is at the M = 1 024 estimator floor
(ft1_calib R4) and carries no trend.

### R6 — Everything else held

| metric | ft1_calib | ft2_calib | band |
| --- | ---: | ---: | --- |
| `A1` flux ratio | 1.0048 | 1.0044 | 0.95-1.05 |
| `A9` door throughflow | 1.0094 | 1.0027 | 0.95-1.05 |
| `A7` jet ratio mean / min | 1.0071 / 0.9918 | 1.0007 / 0.9856 | ~1 |
| `A8` door share spread | 0.0091 | 0.0100 | small |
| `A5` wall slope | 0.3173 | 0.3371 | 0.2-0.6 |
| `A6` sensitivity mean / min | 0.4735 / 0.4606 | 0.4664 / 0.4553 | — |
| `A10` monotone | 1.0 | 1.0 | 1.0 |
| `A2` / `A3` / `A11` / `A12` | 0 | 0 | exactly 0 |
| `A13` buoyancy delta w | -4.63e-4 m/s | -2.20e-5 m/s | family limit (fails either way) |
| `A14` thermal response (audit / independent) | 0.1521 / 0.165 | 0.1616 / 0.1756 | >= 0.14 |
| window BC sweep rms | 0.33-0.44 C | 0.31-0.41 C | < 3 C |
| cold-jet rms from room | 0.0655 | 0.0696 | >= 0.02 |
| wall band slower than interior (worst all-open) | 0.551 | 0.543 | < 1.0 |
| all-open rows `win_over_imp` range | 0.955-1.008 | 0.952-1.000 | 0.85-1.15 |

The thermal block did not move (A14 improved slightly); the structural zeros hold; the door split
and the jet profile are unchanged.

### R7 — Cost and run mechanics: the plan's defaults worked with no flag

1.479 s/step, 1.644 h for 4 000 steps — indistinguishable from ft1_calib's 1.480 s/step at the same
slab budget, so the second pair of RAR scoring cases (4 refreshes x 2 extra cases) is inside run-to-run
noise. The run was launched with `--fine-only --max-iters 2000 --audit-every 2000` and nothing
else; `run_config.json` and the stage startup lines confirm the regime defaults applied
(lr 2e-4 -> floor 3e-5, lr 1e-4 -> floor 2.5e-5, slab 1 024). A 16 000-step run on the same
schedule at that rate is **16 000 x 1.48 s = 23 500 s = 6.5 h**.

---

## Recommendation: fix the leak trade before spending 6.5 h

**Do not start the 16 000-step run.** The screen trips two stop-level rows of its own gate table
(shut inflow 8.77 % > 6.5 %; family failures 3 > 2), and the leak's 4-point trajectory says another
16 000 steps of the same objective would push it to roughly 20-25 % — undoing the delivery/shut fix
that the previous screen spent 4 000 steps and a divisor change to buy, and probably dropping the
inlet-delivery floor below 0.85 as well.

What is worth keeping: the plan's direction is right. Continuity on `mu_mean` plus the rotating RAR
scoring rows is the first change in 40 000 steps to move `single_window` and `half_open` (-14 %,
-17 %) and it passes the audit gate at ft1's own rate. The whole problem is the price: the
objective pays for interior divergence with boundary residual at the sparse corners.

The remedy has to change the ratio between the two terms, and since `w_continuity` and `w_windows`
are both pinned at their 2.0 floors the only handle is the per-row divisors. One 4 000-step screen
(1.6 h) per candidate, in this order:

1. **Strengthen the closed-pane divisor** — the leak is the metric that regressed, and it is the
   closed panes' residual that is un-pinned-by-construction but not strong enough. In
   `window_velocity_scale` the shut branch divides by `clamp(mu_mean, LOW_SPEED_SHUT_FLOOR) /
   MOMENTUM_FORCE_SCALE_REF_MU`; a shut-specific reference of 0.25 instead of 0.5 doubles the
   linear multiplier, i.e. 4x squared weight on the shut panes, and leaves the open panes, the
   continuity term and every uniform row untouched. Expect the leak to come back toward ft1's
   4-5 % and the sparse-corner A4 gain to give back some ground; gate it on
   `shut_abs_ratio <= 5 %` **and** audit A4 < 0.5412 (no stall) **and** `single_window2` A4 <= 1.55.
2. **Cap the sparse-row continuity boost** — `CONTINUITY_MU_MEAN_FLOOR` 0.08 -> 0.15 lowers the
   `single_window2` row's continuity weight from 39.1 to 11.1 (4x less than what R1's gain was
   bought with; ft1_calib's mu_max divisor was 2.78 there) and the all-open mu 0.1-0.15 rows with
   it (25 -> 11.1); `half_open` (mu_mean 0.3, weight 2.78) is unaffected. This is the fallback if
   (1) trades back too much A4, or if the leak survives (1).
3. **Do not re-run Phase 6's floor release (FLOOR_CONTINUITY 2.0 -> 1.0, FLOOR_WINDOWS 2.0 -> 1.0)
   on this evidence**: its trigger (continuity share > 60 % with A4 flat) does not fire here
   (42.9 %, falling), and both terms in the trade sit at their floors, so releasing both does not
   reliably move weight toward the windows.

A cheap 4 000-step continuation with the current code is *not* recommended as a first move: the
trajectory says it would push the leak to ~13 % and the delivery to the 0.85 floor, i.e. it would
spend 1.6 h to confirm the drift that four checkpoints already show.

If, after a green screen (audit A4 < 0.5412, `single_window2` A4 <= 1.55, `half_open` <= 1.00,
shut <= 5 %, delivery >= 0.90, structural zeros), the 16 000-step run follows, its targets stay as
the plan's: audit A4 <= 0.50 toward 0.45, `half_open` <= 0.85, `single_window2` <= 1.15, delivery
in 0.85-1.15, shut <= 5 %.

---

## Limits of this evaluation

- One 4 000-step screen, one seed: the audit A4 trajectory has three points per generation and the
  sweep one reading per checkpoint (two for the stage-1 and final pairs, which is what R2's table is).
- The leak's dependence on the objective is inferred from a 4-point trajectory and a matched-unit
  residual probe, not from an ablation: within this plan three things changed at once (continuity
  divisor, RAR scoring cases, lr 3e-4/1.2e-4 -> 2e-4/1e-4). The `half_open` row is the closest thing
  to a control: ft1_calib still divided continuity by mu_max (0.6/0.5 = 1.2, squared weight 0.69
  there) and ft2_calib by mu_mean (0.3/0.5 = 0.6, weight 2.78), a 4x increase, while its open panes
  (0.69) and shut panes (2.78) did not move; its leak rose 0.87 % -> 2.96 % and its A4 fell
  1.250 -> 1.043 in the same direction as `single_window2` (continuity x14 there). That supports the
  divisor as the cause, but the RAR scoring cases and the lower lr changed at the same time, so no
  single-cause claim is made.
- The matched-unit probe uses one point cloud (128 interior / 1 200 per window / 64 per door / 256
  per slab) and the sweep's three corner rows; it is a fixed-row comparison, not a field average.
- The A4-vs-leak slope (0.010 A4 per leak point) is a secant over two generations at different lr
  schedules, quoted for scale only.
- The shut-window inflow check reads the single_window2 case; ft4/ft5 showed the collective and
  per-patch readings can disagree by 2x. Here they agree (both rose), which is the only reason it is
  treated as a stop.
- No measurement or CFD reference exists for this room: everything is consistency against physics
  limits and against earlier runs of this project.

---

## Artefact index

- run: `outputs/2026-12-23/rans_v11_ft2_calib/` (`launch.log`, `run_config.json`,
  `loss_history.csv`, `audit_002000.json`, `audit_004000.json` == `audit.json`,
  `model_stage1.pth`, `model_stage2.pth`, `model_final.pth`, `loss.png`)
- parent: `outputs/2026-12-23/rans_v11_ft1_calib/` (evaluated in
  `docs/EVAL_2026-12-24_RANS_V11_FT1_CALIB.md`); grandparent
  `outputs/2026-12-23/rans_temperature/` (36 000 steps, `docs/EVAL_2026-12-24_RANS_V11_FULL_RUN.md`)
- field sweeps: `outputs/evals/2026-12-23_rans_v11_ft2_calib/model_final_eval.json` +
  `summary.csv` (final checkpoint) and `model_stage1_eval.json` (2 000); the same pair for
  `2026-12-23_rans_v11_ft1_calib/`
- matched-unit probe: `.hermes/scratch/probe_v11_ft2_shut_terms.py`
  (run log `.hermes/scratch/probe_shut_terms.log`)
- plan being executed: `.hermes/plans/2026-12-24_153230-v11-divergence-continuity-rar-regime.md`
