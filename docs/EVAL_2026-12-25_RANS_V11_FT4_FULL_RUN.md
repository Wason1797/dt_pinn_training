# Evaluation of `outputs/2026-12-24/rans_v11_ft4` (v11 steady, 16 000-step warm-start run)

Prepared 2026-12-25 11:56 CET from the run directory in this checkout. The `launch.log` first line
names the producing root
`/Users/wb/Documents/Personal/experiments/dt_pinn_training/outputs/2026-12-25/rans_v11_ft4`
(the run was made on the training machine on 2026-12-25 and synced into this checkout as
`outputs/2026-12-24/rans_v11_ft4`); the newest log line (2026-12-25 08:25:34) matches the mtime of
`model_final.pth` and `audit.json` (08:25), so the copy is complete. The multiple-case sweeps were
run on this machine (CPU, 19 s per checkpoint).

## Provenance

| item | value |
| --- | --- |
| run tag / directory | `outputs/2026-12-24/rans_v11_ft4` (produced as `outputs/2026-12-25/rans_v11_ft4`) |
| trainer | `training/train_rans_temperature.py` at `d86c5a5`, the same code that trained `ft4_calib` (structural shut-inlet seal `9594ab8`, open-pane count parity `6fdf359`, `--fine-only` polish default 1e-4 with absolute floors 3e-5 / 2.5e-5 `5334c6c`, docs `d86c5a5`) |
| architecture | `fourier_mlp_v11_steady_msrff`, **636 169** trainable parameters (the eval JSON's `636 553` is the state-dict sum; the extra 384 entries are buffers), 11 input columns, float32 |
| schedule run | **2 x 8 000 = 16 000** steps, `--fine-only` with no numeric flag (`max_iters 0`, no `--max-iters`): stage 1 `fine warm-start` lr 2e-4 -> 3e-5, stage 2 `fine polish` lr **1e-4** -> 2.5e-5. `run_config.json`: `lr 2e-4`, `lr_stage1 8e-4` (unused, 2-stage run), `lr_stage3 1e-4`, `stage_fine 8000`, `stage_polish 8000`, `fine_only true`, `audit_every 8000`, `inference_every 10000`, `progress_every 5000`, `batch_mu 8`, `points_per_slab 1024`, `rar_every 1000`, `rar_fraction 0.15`, `seed 0`, `floor_continuity 2.0`, `floor_windows 2.0` |
| warm start | `outputs/2026-12-24/rans_v11_ft4_calib/model_final.pth` (iteration 4 000, audit A4 0.5501, shut-window leak 0.000 %) |
| grid / batch | 192x128x64, cache `distance_grids_v3_192x128x64.npz` in the run; 8 800 interior, 6 400 per window, 3 200 per door, 1 024 per slab plane per mu vector, 1 600 wall |
| residual scaling | continuity and the open-pane velocity BC on `clamp(mu_mean, 0.10) / 0.5` with the BC x `sqrt(open fraction)`; a shut pane is a wall in `FluidMask` (`ell = 0`, residual identically 0) |
| RAR | 16 refreshes, 1 320 anchors each: at 0 / 1 000 ... 7 000 (stage 1) and 8 000 ... 15 000 (stage 2) |
| device / dtype | `mps`, `torch.float32`, `data_free: true` |
| run period | 2026-12-25 01:42:19 -> 08:25:34 = 24 195 s = **6.72 h** for 16 000 steps (**1.512 s/step**); stage 1 12 084 s (1.511 s/step), stage 2 12 105 s (1.513 s/step) |
| artefacts | `run_config.json`, `geometry_manifest.json`, `conditions_initial.png`, `domain_and_samples.png`, `loss.png`, `loss_history.csv` (34 rows at `plot_every 500`), `progress/iter_005000/010000/015000.png`, `inference/iter_010000_mu0.30_Tin16_Tr22.vtu` + `flow.pvd`, `audit_008000.json`, `audit_016000.json` == `audit.json`, `model_stage1.pth` (8 000), `model_stage2.pth` == `model_final.pth` (16 000), `launch.log` (1 637 lines, 1 600 stage rows, 16 RAR lines, 0 WARNING, 0 ERROR, 1 thermal-health line at 200) |
| stage startup lines | `stage 1 fine warm-start: warm Adam, fresh scheduler/balancer, lr 2.0e-04 -> 3.0e-05, 12 keys`, `stage 2 fine polish: warm Adam, fresh scheduler/balancer, lr 1.0e-04 -> 2.5e-05, 12 keys` |
| field sweep (16 000) | `PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py outputs/2026-12-24/rans_v11_ft4/model_final.pth --out outputs/evals/2026-12-24_rans_v11_ft4 --device cpu --export` -> `model_final_eval.json`, `summary.csv`, 12 `.vtu`; **22 checks, 20 pass (17 regular + 3 structural), 2 fail** (`A4 divergence`, `A13 buoyancy delta w m/s`); audit recomputation reproduces `audit.json` to 1.2e-7 |
| field sweep (stage 1, 8 000) | the same script on `model_stage1.pth`, `--out outputs/evals/2026-12-24_rans_v11_ft4_stage1`; **20 pass, 2 fail** (the same two); its audit recomputation reproduces `audit_008000.json` to 6.0e-8 (its `audit_run_dir_numbers` block quotes the *final* `audit.json` of the run dir, so read `audit_recomputed_numbers` for the 8 000 field) |
| sampler support | `sample_parameters(8)` x 16 000 draws, seed 0 = 128 000 rows (the trainer's own sampler) |

**Data-free statement.** No measurement or CFD reference exists for this room in this repository.
Everything below is internal consistency, a physics limit, or a comparison with earlier runs of this
project. A checkpoint that passes is internally consistent and admissible, **not** validated.

**Method.** Audit numbers are the run's own `audit_008000.json` / `audit_016000.json`. Loss trends
come from `launch.log` at its 10-step cadence (medians over +/-25-row windows, and first-5 vs
last-5 of each stage); weighted shares `w_k L_k / sum_j w_j L_j` and weights come from
`loss_history.csv` (and the sweep's own `loss_history` block, identical). Field numbers are the
sweep's `summary.csv`, `airflow_cases`, `thermal_cases` records. Everything is computed in this
session from those files; no number is carried by eye from a figure.

**Series context.** The 4 000-step screen that this run warm-started from (`ft4_calib`) was a
**NO-GO** in `docs/EVAL_2026-12-24_RANS_V11_FT4_CALIB.md` (its plan Task 4.3 stop row: audit A4
0.5501 >= 0.540), so the 16 000-step run was launched outside the plan's Task 4.4 authorisation.
This report therefore reads it as a 16 000-step test of the same objective from that checkpoint
(plan Task 4.4's own expectation for this run was audit A4 **0.44-0.48**).

---

## Verdict

**Mechanics clean, boundary perfect, divergence flat: the run is the series' best on the sparse
corners and on the boundary, and it still misses the 16 000-step expectation by 0.07-0.11.**

- The structural seal held at **both** stage boundaries: shut-window inflow **0.000 %** in all three
  shut cases at 8 000 and 16 000, open-pane delivery 0.924-1.024 over all 39 open panes (38 of 39
  inside the plan's 0.93-1.03 band), single-window `door/win` 0.978, A9 1.0013, A1 0.9880.
- The two sparse corners moved to the **best values of the whole v11 series**:
  `single_window2_mu0.3` A4 1.583 -> **1.465** (-7.4 %), `half_open_mu0.6_024` 0.983 -> **0.884**
  (-10.0 %); 7 of the 8 corners are better than the 4k screen.
- But the audit **A4 is flat**: 0.5501 (parent, 4k) -> 0.5580 (8k) -> **0.5466** (16k), a net
  **-0.0035 (-0.6 %)** over the 12 000 steps after the 4 000-step parent (this run's 16 000 steps
  cost 6.72 h), 0.067 above the band's top. 20/22 sweep checks pass; the two failures are the
  family's old ones (`A4`, `A13`).
- **The recorded v11 floor rule fires for the first time**: continuity holds **57.7 %** of the
  weighted objective at 16 000 (`w_continuity` pinned at its 2.0 floor in 26 of 34 CSV rows) while
  A4 is flat — the recorded trigger is "continuity share > 50 % and A4 flat -> lower
  `floor_continuity` and `floor_windows` to 1.0". No floor change is applied here (it needs its own
  plan and test update); it is the one lever the measurement points at.

**Answer to "are we better than v6/v7" (details in R7):** better on the **boundary and the door
throughflow**, not better on **divergence**. Against v7 (`rans_finetune_5`, 48 000 steps):
shut-window inflow 0.000 % against 7.34 % collective (2.16 % per patch), single-window `door/win`
0.978 against 0.857, A9 1.0013 against 0.9783, the wall layer closer to no-slip (A5 0.3355 against
0.3088 v7 / 0.2942 v6 — A5 falls as the layer weakens, so the higher is the better; wall-band
speed ratio 0.540 against 0.645 / 0.666); A7 inlet/jet 1.016 / 1.012 against 0.987 / 0.982, both
families within ±2 % of 1.0 (v11 nearer on the min, v6 nearer on the mean); A1 0.9880 against
0.9939 / 0.9954, slightly further from 1.0 but inside the ±5 % band. What is worse: A4 **0.5466
against 0.3617** (1.51x, and 1.36x v6 `rans_finetune_4`'s 0.4003), worse in every all-open sweep
case (1.65x at mu 0.5), A14 0.1659 against 0.1757 (v7) / 0.1641 (v6). The two families' A13 nulls
are the same (~1e-4 against a 0.02 m/s target).

### The run against the plan's Task 4.4 expectation

| expectation at 16 000 (plan Task 4.4) | measured | verdict |
| --- | --- | --- |
| shut inflow 0.00 % in every case, at 8k and 16k | **0.000 %** in all three shut cases at both (leak 0.0 % at the 8k sweep too) | pass |
| open deliveries 0.93-1.03 | **0.9240-1.0236** over the 39 open panes; one pane outside: `window_2` at `all_open_mu1.0` 0.9240 (was 0.9284 at 4k) | 38 / 39 in band |
| 20 / 22 sweep checks | **20 / 22** (17 regular + 3 structural pass; `A4`, `A13` fail) | pass |
| audit A4 in the 0.44-0.48 band | **0.5466** (0.5580 at 8k) | **miss** (+0.067 at the band's top) |
| no stage-2 boundary regression | A4 0.5580 -> 0.5466; sweep corners 6 of 8 lower at 16k than at 8k | pass |
| (screen gate, carried) single / half A4 <= 1.48 / <= 0.93 | **1.4653 / 0.8841** | pass (both, series best) |
| (family gate) sweep failures back to 2 | **2** (`A4 <= 0.4`, `A13`) | pass |
| A1 / A9 in 0.95-1.05 | 0.9880 / 1.0013 | pass |
| A2 / A3 / A11 / A12 exactly 0 | 0 / 0 / 0 / 0 | pass (structural) |
| A14 >= 0.14 | **0.1659** | pass |

---

## The v11 warm-start series at a glance

| run | what it changed | schedule | audit A4 | single A4 | half A4 | single leak | delivery single / half-min | inlet range | sweep | verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| `rans_temperature` (from scratch, 36k) | — | 12k + 12k + 12k, 8e-4 / 3e-4 / 8e-5 | 0.6101 | 1.935 | 1.258 | 17.48 % | 0.773 / 0.931 | 0.667-1.004 | 18/22 (4 fail) | gen-1 baseline |
| `ft1_calib` (4k) | warm-start plan (sampler rows, divisors, fine-only, slab 1 024) | 2e-4 then 1.2e-4 | 0.5947 -> 0.5755 | 1.923 | 1.250 | 4.68 % | 0.979 / 0.958 | 0.947-1.020 | 20/22 | go, superseded |
| `ft2_calib` (4k) | continuity on `mu_mean` floor 0.08, RAR rotation, defaults | 2e-4 then 1e-4 | 0.5611 -> 0.5412 | 1.649 | 1.043 | 8.77 % | 0.862 / 0.896 | 0.862-1.015 | 19/22 | NO-GO (leak) |
| `ft3_calib` (4k) | floor 0.10, open-pane parity, `SHUT_PANE_BOOST = 2.0` | 2e-4 then 1e-4 | 0.5453 -> 0.5298 | 1.506 | 0.945 | 8.04 % | 0.878 / 0.910 | 0.878-1.018 | 19/22 | NO-GO (leak + A4) |
| `ft4_calib` (4k) | structural shut-inlet seal, count parity, polish 5e-5 | 2e-4 then 5e-5 | 0.5562 -> 0.5501 | 1.583 | 0.983 | **0.000 %** | 0.989 / 0.968 | 0.928-1.020 | 20/22 | NO-GO (A4 stop) |
| **`ft4` (16k, this run)** | none (same objective, `--fine-only` defaults) | 2e-4 (8k) then **1e-4** (8k) | 0.5501 -> 0.5580 -> **0.5466** | **1.465** | **0.884** | **0.000 %** | 0.983 / 0.973 | 0.924-1.024 | 20/22 | **flat A4; corners improved** |

The warm-start chain's whole span (36 000-step parent -> 16 000 steps here, 32 000 warm-start
steps in all: four 4 000-step screens plus this run): audit A4 0.6101 -> 0.5466 (-10.4 %),
single-window A4 1.935 -> 1.465 (-24.3 %), half-open 1.258 -> 0.884 (-29.7 %), collective shut
inflow 17.48 % -> 0.000 %, single-window delivery 0.773 -> 0.983.

---

## Findings

### R1 — Audit A4 is flat over 12 000 steps: the generation bought -0.6 %

| checkpoint | step | stage, lr | audit A4 | fd probe (mu 0.5) | A1 | A5 | A14 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `ft4_calib` (parent) | 4 000 | 2, 2.5e-5 | 0.5501 | 0.4724 | 0.9991 | 0.3296 | 0.1585 |
| `ft4` stage 1 | 8 000 | 1, 3e-5 | 0.5580 | 0.4999 | 0.9984 | 0.3294 | 0.1640 |
| `ft4` final | 16 000 | 2, 2.5e-5 | **0.5466** | 0.4913 | 0.9880 | 0.3355 | 0.1659 |

Stage 1 (8 000 steps at 2e-4 -> 3e-5) **raised** A4 by 0.0080 — the warm reheat's usual cost —
and the 8 000-step polish stage (lr 1e-4, four times the calib's 5e-5 rate) brought it back to
0.5466, 0.0035 under the parent. Over the same 12 000 steps the same objective moved nothing
else: A5 +0.006, A6 -0.001, A10 worst slope 0.2325 -> 0.2314, A8 spread 0.0106 -> 0.0127.

The finite-difference cross-check (central differences of the network at the lattice spacing, mu
0.5, 500 points) reads 0.4913 against 0.4724 at the parent — but the sweep's 1 500-point autograd
value at the same mu fell 0.5723 -> 0.5605, so the two estimators now disagree by 12.3 % where
they disagreed by 17.5 % at 4 000 (`fd / autograd` 0.876 against 0.825). Read the pair, not the FD
row alone: the field is not getting less divergence-free, the FD probe is just a different sample.

### R2 — The sparse corners are the best of the series; the all-open corners did not move

Per-case A4 (`summary.csv`, 1 500 interior points, network Jacobian):

| case | ft3_calib | ft4_calib (4k) | ft4 stage 1 (8k) | **ft4 (16k)** | change 4k -> 16k |
| --- | ---: | ---: | ---: | ---: | ---: |
| `all_open_mu0.1` | 0.802 | 0.798 | 0.839 | **0.813** | +1.8 % (worse) |
| `all_open_mu0.3` | 0.583 | 0.582 | 0.597 | **0.578** | -0.7 % |
| `all_open_mu0.5` | 0.559 | 0.572 | 0.564 | **0.560** | -2.1 % |
| `all_open_mu0.6` | 0.564 | 0.575 | 0.563 | **0.563** | -2.1 % |
| `all_open_mu1.0` | 0.632 | 0.635 | 0.629 | **0.634** | -0.1 % |
| `five_open_w1_shut` | 0.807 | 0.814 | 0.779 | **0.783** | -3.8 % |
| `half_open_mu0.6_024` | 0.945 | 0.983 | 0.923 | **0.884** | **-10.0 %** |
| `single_window2_mu0.3` | 1.506 | 1.583 | 1.560 | **1.465** | **-7.4 %** |

Seven of eight cases are lower than the 4k screen; only the low-speed all-open corner is slightly
worse, and it is the case with the smallest sampler share among the sweep's non-uniform corners
(2.15 % of rows have all six open with max mu <= 0.1, against 7.9 % single-window at mu <= 0.3 and
3.2 % with three windows open, R8). The two sparse corners that the seal had pushed up at
ft4_calib (1.583, 0.983) came back to below the ft3 values (1.506, 0.945) — the first time a v11
checkpoint is best-of-series on both corners at once.

### R3 — The loss balance: continuity now holds 57.7 % and the recorded floor rule fires

Weighted shares `w_k L_k / sum_j w_j L_j` (sweep `loss_history`, last CSV row):

| iteration | continuity | windows | windows_t | momentum_y | slab_flux | energy | flux | door_flux |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 000 (parent's last, ft4_calib) | 43.8 % | 33.3 % | < 1 % | 7.8 % | 6.8 % | < 1 % | 2.0 % | 3.7 % |
| 8 000 (stage 1 end) | 56.8 % | 24.3 % | 0.5 % | 4.8 % | 4.2 % | 1.1 % | 4.6 % | 2.2 % |
| 16 000 (final) | **57.7 %** | 14.0 % | 8.5 % | 6.3 % | 4.2 % | 3.4 % | 2.1 % | 1.7 % |

Weights at 16 000: `w_continuity` **2.0000** (= `floor_continuity`), `w_windows` **2.0000**
(= `floor_windows`), `w_windows_t` 2.424, `w_momentum_z` 1.5000 (floor, 34/34 rows),
`w_slab_flux` 1.016, `w_flux` 1.210, `w_energy` 1.871, `w_door_flux` 0.896. `w_continuity` sits on
its floor in **26 of 34** CSV rows (it was 60 of 75 in the 36 000-step gener-1 run) and the
continuity *share* rose from 43.8 % to 57.7 % while A4 stayed flat.

That is exactly the recorded v11 trigger: **"continuity share > 50 % and A4 flat -> lower
`floor_continuity` and `floor_windows` to 1.0, otherwise leave them"** (the same rule the 36 000
run quoted at 27 % to justify *not* changing them). The series has now crossed the threshold; the
change is a floors edit that changes the objective's normalisation and needs its own plan, its
ordering-invariant test update (`windows >= continuity > walls_t`) and a re-measured share — this
report applies none of it. What the measurement also says: `windows` (the boundary term that is
doing the right thing here) fell in raw level through the run — 3.38e-3 at step 1, 2.35e-3 at
4 000, 2.00e-3 at 8 000, 1.03e-3 at 16 000 (`loss_history.csv`) — so its *share* fell for a reason
the balancer is allowed to have; the one term that grew its share was continuity, at its floor.

Stage-by-stage log medians (first-5 vs last-5 of the 10-step rows in `launch.log`), reduction factor:

| stage | total | continuity | windows | windows_t | slab_flux | momentum_y | energy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1, 8 000 steps, 2e-4 -> 3e-5 | 1.79x | 1.85x | 2.40x | 0.59x (rose) | 1.45x | 1.11x | 0.18x (rose) |
| 2, 8 000 steps, 1e-4 -> 2.5e-5 | 2.00x | 2.05x | 4.08x | 3.13x | 1.24x | 1.09x | 1.49x |

The stage-1 rises are small-magnitude terms moving on the log scale: `energy` 4.9e-5 -> 2.8e-4
(median first 5 vs last 5) and `windows_t` 3.4e-5 -> 5.8e-5, neither above a ~5e-4 level. The
stage-2 boundary reheat is visible in the CSV: total 1.65e-2 (last row of stage 1) -> **2.38e-2**
at step 8 001 -> 1.47e-2 at 16 000, `L_continuity` 4.69e-3 -> 8.68e-3 -> 4.26e-3.

### R4 — The boundary is the best it has been, at both stage boundaries

| quantity (sweep) | ft4_calib (4k) | ft4 stage 1 (8k) | **ft4 (16k)** | gate |
| --- | ---: | ---: | ---: | --- |
| `single_window2_mu0.3` shut inflow | 0.000 % | 0.000 % | **0.000 %** | <= 0.01 % |
| `half_open_mu0.6_024` shut inflow | 0.000 % | 0.000 % | **0.000 %** | <= 0.01 % |
| `five_open_w1_shut` shut inflow | 0.000 % | 0.000 % | **0.000 %** | <= 0.01 % |
| `single_window2_mu0.3` open-pane delivery | 0.9887 | 0.9797 | **0.9834** | >= 0.93 |
| `half_open` min open-pane delivery | 0.9681 | 0.9672 | **0.9733** | >= 0.94 |
| inlet delivery range (39 panes) | 0.9284-1.0197 | 0.9288-1.0268 | **0.9240-1.0236** | 0.92-1.05 |
| single-window `door/win` | 0.9878 | 1.0001 | **0.9780** | 0.85-1.15 |
| A1 mass balance | 0.9991 | 0.9984 | **0.9880** | 1 +/- 0.05 |
| A9 door throughflow | 1.0097 | 1.0112 | **1.0013** | 1 +/- 0.05 |
| A7 jet ratio mean / min | 1.0131 / 1.0014 | 1.0154 / 1.0082 | **1.0160 / 1.0119** | ~1 |
| door share spread (A8) | 0.0106 | 0.0117 | **0.0127** | symmetric |

The seal is structural (`ell = 0` on a shut pane), so the sweep prints 0.0000 in all three cases
at both stage boundaries; it cannot drift. The one reading outside the plan's 0.93-1.03 band is
`window_2` at `all_open_mu1.0` (0.9240, down 0.0044 from 4k): at mu 1.0 the top of the speed range
it is the same pane that was lowest at 4k (0.9284) — a persistent, mild deficit of the fastest
inflow through the second inlet, not new.

### R5 — Thermal: amplitude up 4.6 %, bounds and isothermal exact, window BC still 2x the v7 residual

| quantity | ft4_calib (4k) | ft4 stage 1 | **ft4 (16k)** | v11 36k parent | v7 ft5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A14 thermal response (audit) | 0.1585 | 0.1640 | **0.1659** | 0.1574 | 0.1757 |
| A14 independent (1 500 pts) | 0.1716 | 0.1769 | **0.1783** | 0.1705 | 0.1865 |
| cold-jet rms from room (16 in / 22) | 0.0677 | 0.0698 | **0.0704** | 0.0682 | 0.0757 |
| cold-jet T min / hot T max (C) | 16.01 / 27.99 | 16.02 / 27.98 | **16.02 / 27.98** | 16.02 / 27.98 | 16.02 / 27.98 |
| max principle violation (all 8 pairs) | 0 | 0 | **0** | 0 | ~1.8e-7 |
| isothermal theta deviation | 0 | 0 | **0** | 0 | 1.2e-8 |
| window BC sweep rms (mu 0.01..1.0) | 0.311-0.389 C | - | **0.295-0.334 C** | 0.329-0.370 C | 0.137-0.219 C |
| low-mu aperture rms (mu 0.01) | 0.3438 C | 0.3336 C | **0.3335 C** | 0.3540 C | 0.1535 C |
| buoyancy delta w (A13 probe) | +7.6e-5 | -3.6e-4 | **-1.3e-4 m/s** | -2.5e-4 | -7.7e-6 |

A14 has climbed 0.1585 -> 0.1659 over this run and is now level with v6 `rans_finetune_4` (0.1641)
and 6 % under v7 `ft5` (0.1757); the 36 000-step parent sat at 0.1574, so the chain's 32 000
warm-start steps have bought the thermal amplitude +5.4 %. Not yet past the v7 family. A13 is the
family-wide null in every run (magnitude 1e-4 against a 0.02 m/s target); the vertical-structure
split at the cold jet (warm minus cool at 0.2-0.4 m)
reads +20.3 mm/s (4k: +17.3 mm/s, 36k parent: +9.5 mm/s, ft5: +4.9 mm/s) — a real, small buoyant
signature growing in the right direction, still an order below a physical plume.

### R6 — The step cost and the stage shape are as before; nothing anomalous in the log

- 1.512 s/step mean (stage 1 1.511, stage 2 1.513), 16 000 steps in 6.72 h — the same 1.50 s/step
  as the ft4 screen (1.497), so the seal's six extra aperture boxes cost nothing measurable.
- 16 RAR refreshes at the 1 000 cadence (stage 1 included), 1 320 anchors each.
- 0 WARNING, 0 ERROR, 0 collapse/NaN lines; one thermal-health line at step 200
  (`theta_deviation_noniso 0.1550`, `theta_std_noniso 0.1328`, `theta_response_cold_hot 0.600`).
- `seal` (L_sealed) is 0.0e+00 in every console row, as it must be with the structural mask.
- `audit.json` == `audit_016000.json`; the sweep's recomputation reproduces it to 1.2e-7.

### R7 — Comparison with the v6/v7 transient finetune chain

The comparators are the transient 12-input models: **v6** `rans_finetune_4`
(`fourier_mlp_v6_thermal_mixing`, 486 088 parameters, 48 000 steps) and **v7**
`rans_finetune_5` (`fourier_mlp_v7_buoyancy_pressure`, 486 217 parameters, 48 000 steps) with
`rans_finetune_6` warm-started from it and interrupted at 10 000 of 12 000 (audit only; no sweep).
v6 `ft4` is the fourth run of its chain (20k + 20k + 20k + 48k steps); v7 `ft5` adds 48 000 more
and `ft6` 10 000 more on top. v11 `ft4` has 636 169 parameters, 11 input columns, is steady (no
time coordinate) and trained 36 000 steps from scratch plus 32 000 warm-start steps (four
4 000-step screens and this 16 000-step run).
Audit numbers are each run's own `audit.json`; the sweep numbers come from the same 22-check script
(`outputs/evals/2026-12-21_rans_finetune_5/eval_rans_2026-12-18.json`, identical case list and
probe sizes).

| audit metric | v6 ft4 (48k) | v7 ft5 (48k) | v7 ft6 (10k, interrupted) | **v11 ft4 (16k)** | best |
| --- | ---: | ---: | ---: | ---: | --- |
| A4 divergence (mu 0.7) | 0.4003 | **0.3617** | 0.3908 | 0.5466 | v7 ft5 |
| A1 flux ratio | 0.9954 | 0.9939 | 0.9913 | 0.9880 | v6 |
| A9 door throughflow | 0.9821 | 0.9783 | 0.9713 | **1.0013** | v11 |
| A7 jet mean / min (target 1.0) | 0.9891 / 0.9868 | 0.9867 / 0.9824 | 0.9822 / 0.9744 | **1.0160 / 1.0119** | v6 (mean) / v11 (min) |
| A5 wall slope (closer to 1.0 = sharper wall layer) | 0.2942 | 0.3088 | 0.3241 | **0.3355** | v11 |
| A6 sensitivity mean / min | 0.488 / 0.473 | 0.496 / 0.479 | 0.501 / 0.485 | 0.475 / 0.463 | no band |
| A10 monotone / worst slope | 0.0 (false negative) | 1.0 / 0.2366 | 1.0 / 0.2367 | 1.0 / 0.2314 | — |
| A8 door share spread | 0.0102 | 0.0089 | 0.0096 | 0.0127 | v7 |
| A13 buoyancy delta w (m/s) | +2.3e-4 | -7.7e-6 | -2.0e-6 | -1.3e-4 | all null |
| A14 thermal response | 0.1641 | **0.1757** | 0.2404 | 0.1659 | v7 ft5 / ft6 |
| A2 / A3 / A11 / A12 | 0 | 0 | 0 | 0 | all (structural) |

Per-case sweep A4, the same nine cases:

| case | v6 ft4 | v7 ft5 | **v11 ft4 (16k)** | ratio v11 / ft5 |
| --- | ---: | ---: | ---: | ---: |
| `all_open_mu0.1` | 0.788 | 0.796 | 0.813 | 1.02 |
| `all_open_mu0.3` | 0.475 | 0.463 | 0.578 | 1.25 |
| `all_open_mu0.5` | 0.373 | 0.339 | 0.560 | 1.65 |
| `all_open_mu0.6` | 0.361 | 0.325 | 0.563 | 1.73 |
| `all_open_mu1.0` | 0.449 | 0.388 | 0.634 | 1.63 |
| `five_open_w1_shut` | 0.557 | 0.499 | 0.783 | 1.57 |
| `half_open_mu0.6_024` | 0.744 | 0.663 | 0.884 | 1.33 |
| `single_window2_mu0.3` | 1.392 | 1.346 | 1.465 | 1.09 |
| FD probe (mu 0.5) | 0.439 | 0.436 | 0.491 | 1.13 |

(v6's numbers are quoted from `docs/EVAL_2026-12-21_RANS_FINETUNES.md` and v7's from
`docs/EVAL_2026-12-22_RANS_FINETUNE_5.md` plus `eval_rans_2026-12-18.json`; neither old checkpoint
is loadable with the current code, so neither was re-swept here.)

Boundary and delivery, where v11 wins:

| boundary metric | v6 ft4 (48k) | v7 ft5 (48k) | **v11 ft4 (16k)** |
| --- | ---: | ---: | ---: |
| total shut-window inflow (`single_window2`, share of Q_imp) | 13.4 % | 7.34 % | **0.000 %** |
| shut-window per-patch max | 3.2 % | 2.16 % | **0.000 %** |
| single-window `door/win` | 0.797 | 0.857 | **0.978** |
| inlet delivery range | 0.908-0.995 | 0.920-0.992 | **0.924-1.024** |
| all-open mu 0.1 `win/imp`, `door/win` | 0.922 / 1.038 | 0.933 / 1.029 | **0.991 / 1.016** |
| wall-band / interior speed ratio | 0.645 | 0.666 | **0.540** (tighter, closer to no-slip) |

**Read:** v11's boundary is structurally better than anything in the v6/v7 chain — the shut panes
are walls, not a residual, and delivery and door throughflow are at or nearer 1.0 than either
transient run (A7 is within ±2 % of 1.0 in both families). Its divergence is not: at the audit's
mu 0.7 it is 1.51x v7's and 1.36x v6's, and
the gap is widest in the mid-to-high all-open cases (1.6-1.7x) and narrowest in the single-window
corner (1.09x, where v7 was itself worst). The thermal amplitude is level with v6 and under v7;
the window thermal BC residual is ~2x v7's (0.33 C against 0.15 C). v6/v7 are transient models
whose `tau = 0 -> 1` transient collapsed (v8 measurement); v11 is steady by construction and has
no transient to lose, which is the design trade this comparison does not price.

### R8 — Every failing sweep corner is now inside the sampler's support

`sample_parameters(8)` drawn 16 000 times (seed 0, 128 000 rows — this run's whole parameter
budget):

| support | rows | share |
| --- | ---: | ---: |
| 0 windows open (anchor) | 16 000 | 12.5 % |
| 1 window open | 24 083 | 18.8 % |
| 2 windows open | 11 886 | 9.3 % |
| 3 windows open | 4 056 | 3.2 % |
| 4 windows open |4 076 | 3.2 % |
| 5 windows open | 3 899 | 3.0 % |
| 6 windows open | 64 000 | 50.0 % |
| all 6 open with max mu <= 0.1 | 2 747 | 2.15 % |
| 1 window open with mu <= 0.3 | 10 116 | 7.9 % |

Against the gener-1 sampler (0 draws of 3-5 windows, 0 draws of all-open at mu <= 0.1) the corners
that failed the 36 000-step sweep are now visited: `half_open` (3 windows) and `single_window2`
(1 window) by the sparse/partial rows, `all_open_mu0.1` by the dedicated low-speed all-open row.
So the remaining divergence gap is **not** a sampling hole any more — it is a residual the
objective accepts at these weights, and R2 shows the corners that are sampled most strongly
(1-3 windows) improving over this run while the mid all-open cases did not.

### R9 — Mechanics clean, artefacts complete

16 000 steps in 24 195 s (1.512 s/step); both stage checkpoints + final; audits at 8 000 and
16 000 (`audit.json` == `audit_016000.json`); 3 progress figures (5k / 10k / 15k) and one `.vtu`
inference snapshot at 10 000; 34 loss rows; 1 637 log lines with 0 warnings, 0 errors. No
SIGINT/`model_interrupted.pth` (the run was not interrupted).

---

## Recommendation

Ordered. None applied here.

1. **Do not spend another generation of the same objective from this checkpoint.** The evidence is
   direct: the 12 000 steps after the 4 000-step parent moved audit A4 by -0.0035 (-0.6 %), with
   the stage-1 reheat giving +0.008 back and the polish recovering it; the 16 000-step
   expectation (0.44-0.48) is 0.067-0.107 away and the late slope is under 0.001 A4 per 1 000
   steps. The two sparse corners improved by 7-10 % over the screen, so the run is not worthless —
   it is a better checkpoint than its parent (best-of-series on both corners, best boundary, A14
   +4.6 %).
2. **The one lever the measurement points at is the floor release the recorded rule fires on.**
   Continuity holds 57.7 % of the weighted objective at 16 000 with `w_continuity` pinned at its
   2.0 floor in 26/34 rows and A4 flat — the v11 rule ("continuity share > 50 % and A4 flat ->
   lower `floor_continuity` and `floor_windows` to 1.0") has triggered for the first time in the
   series (it did not in the 36 000-step run, 27 %). That is a floors edit, not a flag: it changes
   the normalisation of the objective, needs its own plan, the
   `windows >= continuity > walls_t` ordering test updated, and a matched-units re-measure of the
   shares; it should be screened 4 000 steps at the fine-only schedule before any full run. Do
   **not** raise `floor_continuity` (family history: it holds its residual flat while dominating
   the objective) and do not touch the seal, the count parity or the mask.
3. **Polish rate is an open attribution the next screen should fix.** This run's polish stage ran
   at the `--fine-only` default **1e-4** (4x the calib's 5e-5, because Task 4.4's command carried
   no `--lr-stage3`). Its 8 000 steps moved A4 -0.0114 and the corners -7 to -10 %; whether that
   is the rate or simply 4x the steps is not identified by one run. The cheap control remains
   `--lr-stage3 5e-5` on the same code.
4. **Accept the checkpoint as the steady flow model if the twin is the deliverable** — with the
   named exceptions: A4 0.5466 against the 0.40 family bar (1.5x v7), A13 null (no buoyant
   velocity response), the two sparse corners (1.465 / 0.884) above the 0.4 band, the FD cross-
   check, and one inlet pane at 0.924 delivery. Its boundary numbers are the best the project has
   (0.000 % shut inflow, delivery 0.92-1.02, door/win 0.978), its structural identities are exact
   (A2/A3/A11/A12 = 0), and its thermal field is admissible in all 8 pairs.
5. **A13 remains a formulation decision**, unchanged in six runs: change the buoyancy branch (or
   accept and document). More steps have never moved it.

## Limits of this evaluation

- No measurement or CFD reference exists for this room: every number is internal consistency. A
  checkpoint that passes is admissible, not validated.
- The sweep is point-based (1 500 interior points, seed 0; 600 per patch; 300 per aperture), not a
  lattice integral, and is evaluated at 9 opening vectors and 8 temperature pairs.
- The audit A4/A5 probes run at mu = 0.7 on all six inlets, where the shut-pane mask gate is 1.0;
  the audit cannot see the seal at all (the sweep's shut cases and the 0.000 % leak do).
- The fd probe is a finite-difference cross-check of the same network on 500 points at mu 0.5, not
  an independent solver; it now sits 12 % below the sweep's 1 500-point autograd value.
- The v6/v7 comparison is across architectures (12-input transient 486k models against an 11-input
  steady 636k model) and across total step counts (48 000 vs 36 000 + 32 000); the old checkpoints
  are refused by `load_checkpoint`, so their numbers are quoted from their own audits and the ft5
  sweep JSON, and v6's per-case sweep values are quoted from its report, not re-measured.
- `loss_history.csv` has 34 rows (`plot_every 500`); shares are read at the last row of each stage
  only, and `L_windows` / weighted shares are comparable with ft4_calib (same code) but not with
  runs before commit `9594ab8`.
- One inlet pane (`window_2`, all-open mu 1.0) is outside the 0.93-1.03 delivery band by 0.006;
  the sweep's own gate is 0.85-1.15 and passes.

## Artefact index

| path | what |
| --- | --- |
| `outputs/2026-12-24/rans_v11_ft4/` | the synced run (see Provenance) |
| `outputs/evals/2026-12-24_rans_v11_ft4/model_final_eval.json`, `summary.csv`, 12 `.vtu` | the final-checkpoint sweep and the 12 exported case fields (incl. `snapshot_params_mu0.3_Tin16_Tr22.vtu`) |
| `outputs/evals/2026-12-24_rans_v11_ft4_stage1/model_stage1_eval.json`, `summary.csv` | the 8 000-step sweep (trajectory) |
| `outputs/evals/2026-12-23_rans_v11_ft4_calib/model_final_eval.json` | the 4 000-step parent's sweep (comparison) |
| `outputs/evals/2026-12-24_rans_temperature/model_final_eval.json` | the 36 000-step from-scratch parent's sweep |
| `outputs/evals/2026-12-21_rans_finetune_5/eval_rans_2026-12-18.json` | the v7 ft5 sweep baseline |
| `outputs/2026-12-20/rans_finetune_4/audit.json`, `outputs/2026-12-21/rans_finetune_5/audit.json`, `outputs/2026-12-22/rans_finetune_6/audit.json` | v6 / v7 predecessor audits (48k / 48k / interrupted 10k) |
| `docs/EVAL_2026-12-24_RANS_V11_FT4_CALIB.md` | the screen this run warm-started from (NO-GO on A4) |
| `docs/EVAL_2026-12-24_RANS_V11_FULL_RUN.md` | the 36 000-step from-scratch run (gen-1) |
| `docs/EVAL_2026-12-22_RANS_FINETUNE_5.md`, `docs/EVAL_2026-12-21_RANS_FINETUNES.md` | the v6 / v7 transient chain reports |
| `scripts/eval_rans_thermal.py` | the 22-check multiple-case sweep |
| `.hermes/plans/2026-12-24_223411-v11-ft4-structural-seal-parity-polish.md` | the plan with Task 4.4's 16 000-step expectation |
