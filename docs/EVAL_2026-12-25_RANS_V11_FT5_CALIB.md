# Evaluation of `outputs/2026-12-25/rans_v11_ft5_calib` (v11 steady, fifth 4 000-step warm-start screen — the simplified objective)

Prepared 2026-12-25 16:10 CET from the run directory in this checkout. The `launch.log` first line
names the producing root
`/Users/wb/Documents/Personal/experiments/dt_pinn_training/outputs/2026-12-25/rans_v11_ft5_calib`
(the run was made on the training machine and synced into this checkout as
`outputs/2026-12-25/rans_v11_ft5_calib`); the newest log line (2026-12-25 15:29:58) matches the
mtime of `model_final.pth` and `audit.json` (15:29), so the copy is complete. The field sweep was
run on this machine (MPS, `--export`).

## Provenance

| item | value |
| --- | --- |
| run tag / directory | `outputs/2026-12-25/rans_v11_ft5_calib` (produced as `outputs/2026-12-25/rans_v11_ft5_calib` in the training root) |
| trainer | `training/train_rans_temperature.py` at `2b22195`: the five commits of `.hermes/plans/2026-12-25_123632-v11-ft5-v7-consolidation.md` — `5051afc` bounded divisors (`interior_continuity_scale` on `mu_mean` clamped to [0.25, 0.50] over 0.50, `window_velocity_scale` on `mu_max` clamped to [0.10, 0.50] over 0.50 x `sqrt(open fraction)`, `mass_balance_scale` upper clamp 0.50, `LOW_SPEED_SHUT_FLOOR` deleted), `bb96782` one RAR-free `--fine-only` stage (16 000 steps, lr 1e-4 -> 1.5e-5, audit and progress every 4 000), `c560e73` shut-inlet thermal gate (`INLET_THERMAL_DELTA_M = 0.05`, `FluidMask.shut_inlet_mask`, one-pass `wall_distance_and_thermal_gate`), `94bbf50` `windows_t` parity (`window_thermal_scale`, `balanced_window_weights` deleted), `2b22195` model docs + rebuilt `docs/rans-thermal.html` |
| architecture | `fourier_mlp_v11_steady_msrff`, **636 169** trainable parameters (log; the eval JSON's `636 553` is the state-dict sum = 636 169 + 384 buffer entries), 11 input columns, float32 — identical to ft4 |
| schedule run | the plan's screen command, `--fine-only --max-iters 4000 --audit-every 2000` — no other flag. `run_config.json`: `lr 1e-4`, `stage_fine 16000` (overridden by `max_iters 4000`), `stage_polish 12000`, `audit_every 2000`, `progress_every 4000`, `points_per_slab 1024`, `fine_only true`, `max_iters 4000`, `batch_mu 8`, `rar_every 1000` (not used: the stage sets `rar=False`), `seed 0`, `floor_continuity 2.0`, `floor_windows 2.0`, `floor_windows_t 2.0`, `floor_energy 0.5`. **1 x 4 000 = 4 000** steps in one stage `fine warm-start`, lr 1e-4 -> 1.5e-5 (cosine floor `FINE_ONLY_ETA_MIN`), no RAR |
| warm start | `outputs/2026-12-25/rans_v11_ft4/model_final.pth` (this checkout: `outputs/2026-12-24/rans_v11_ft4/model_final.pth`; audit A4 0.5466, 0.000 % shut leak) |
| grid / batch | 192x128x64, cache `distance_grids_v3_192x128x64.npz` in the run; `batch_mu 8`, 8 800 interior, 6 400 per window, 3 200 per door, 1 024 per slab plane per mu vector, 1 600 wall — as ft1-ft4 |
| residual scaling | continuity: `clamp(mu_mean, 0.25, 0.50) / 0.50` (unit weight at and above mu_mean 0.50, at most 4x squared on a sparse row); open-pane velocity BC: `clamp(mu_max, 0.10, 0.50) / 0.50 x sqrt(open fraction)`; flux / door / slab: `clamp(q_ratio, floor, 0.50) / 0.50` (floors 0.08 / 0.08 / 0.15); a shut pane is structurally still (`ell = 0` on the pane, residual identically 0) |
| thermal gate | `FluidMask.shut_inlet_mask`: `theta` lifted to `theta_room` on a shut active inlet over a 0.05 m ramp (`INLET_THERMAL_DELTA_M`, = `delta_frame`); exactly 1 on every open inlet and in the room; `windows_t` divided by `sqrt(open fraction)` (`window_thermal_scale`) |
| RAR | none: 0 `RAR refresh` lines (`rar_every 1 000` in the config, stage `rar=False`) |
| device / dtype | `mps`, `torch.float32`, `data_free: true` |
| run period | 2026-12-25 13:49:29 -> 15:29:58 = 6 029 s = **1.675 h** for 4 000 steps (**1.50 s/step**; `loss_history.csv` `seconds` 5 996.0 at step 4 000) |
| artefacts | `run_config.json`, `geometry_manifest.json`, `conditions_initial.png`, `domain_and_samples.png`, `loss.png`, `loss_history.csv` (**9 data rows** at `plot_every 500`: 1, 500, ..., 4000), `audit_002000.json` (14:39), `audit_004000.json` == `audit.json` (15:29), `model_stage1.pth`, `model_final.pth` (`stage_index 1`), `progress/iter_004000.png` (the one progress figure of the screen), `launch.log` (433 lines, 400 stage rows, 0 RAR lines, 1 WARNING = the `--max-iters` notice, 0 errors) |
| stage startup lines | `stage 1 fine warm-start: warm Adam, fresh scheduler/balancer, lr 1.0e-04 -> 1.5e-05, 12 keys`; notice `--max-iters 4000 overrides every stage length: this run is 1 x 4000 = 4000 steps, not the configured 16000 = 16000 schedule` |
| field sweep | `PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py outputs/2026-12-25/rans_v11_ft5_calib/model_final.pth --out outputs/evals/2026-12-25_rans_v11_ft5_calib --device mps --export` -> `model_final_eval.json`, `summary.csv`, 12 `.vtu` snapshots. 22 checks, **20 pass, 2 fail** (`A4 divergence`, `A13 buoyancy delta w m/s` — the same two as ft4 and its 4k screen) |
| shut-pane temperature probe | `.hermes/scratch/probe_ft5_lobes.py` (log `.hermes/scratch/probe_ft5_lobes.log`): theta along a line out from each window centre at z = 1.591 m, `theta_in 0.2` / `theta_room 0.4` (16 / 22 C), for the three progress-figure states (`all_open_mu0.3`, `window2_only_mu0.8`, `all_closed_mu0.0`), ft5_calib and ft4 |

**Data-free statement.** No measurement or CFD reference exists for this room in this repository.
Everything below is internal consistency, a physics limit, or a comparison with earlier runs of this
project. A checkpoint that passes is internally consistent and admissible, **not** validated.

**Method.** Audit numbers are the run's own `audit_002000.json` / `audit_004000.json` (the sweep's
recomputation reproduces `audit.json` to 2.0e-7). The loss terms are **not** comparable in level with
ft4: the per-row divisors changed, the shut panes' velocity and thermal residuals are now exactly
zero, and `windows_t` gained the `sqrt(open fraction)` divisor. Compare shares within a row and the
sweep's field numbers across runs, not raw `L_*`. Field numbers are the sweep's `summary.csv` and
`per_window` records.

---

## The warm-start series at a glance (ft1-ft5_calib)

| screen | what it changed (commits) | schedule | 4 000-step audit A4 | single A4 | half A4 | single leak | inlet range | sweep pass | verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| ft1_calib | warm-start plan code (`43e6494`..`005fe7d`) | `--lr 3e-4 --lr-stage3 1.2e-4` | 0.5755 | 1.923 | 1.250 | 4.68 % | 0.947-1.020 | 20/22 | Go (superseded) |
| ft2_calib | continuity on `mu_mean` 0.08, RAR rotation, fine-only defaults (`4575ae2`, `4010932`, `8417b92`) | defaults `2e-4` then `1e-4` | 0.5412 | 1.649 | 1.043 | **8.77 %** | 0.862-1.015 | 19/22 | NO-GO (leak) |
| ft3_calib | floor 0.10, open-pane BC parity, `SHUT_PANE_BOOST` (`1c44c7b`, `9f4bad0`, `cd2a48d`) | `2e-4` then `1e-4` | 0.5298 | 1.506 | 0.945 | 8.04 % | 0.878-1.018 | 19/22 | NO-GO (leak + A4) |
| ft4_calib | structural shut-inlet seal, count parity, polish 5e-5 (`9594ab8`, `6fdf359`, `5334c6c`) | `2e-4` then `5e-5` | 0.5501 | 1.583 | 0.983 | **0.000 %** | 0.928-1.020 | 20/22 | NO-GO (A4) |
| ft4 (16 000) | the same as ft4_calib, full run | one fine run of the 2-stage plan | 0.5466 at 16k | 1.465 | 0.884 | 0.000 % | 0.924-1.024 | 20/22 | the baseline this screen replaces |
| **ft5_calib** | bounded divisors + one RAR-free stage + shut-inlet thermal gate + `windows_t` parity (`5051afc`..`2b22195`) | **one stage 1e-4 -> 1.5e-5** | **0.4471** | 1.552 | **0.812** | **0.000 %** | **0.963-1.040** | 20/22 | **GO** |

The reference the whole exercise is chasing: v7 `rans_finetune_5` (`fourier_mlp_v7_buoyancy_pressure`,
48 000 steps, `git 9027706`) — audit A4 **0.3617**, FD probe 0.4362, single A4 1.346, half A4 0.663,
single-window shut inflow 7.3 % (it leaked), window BC rms 0.137-0.219 C.

---

## Verdict

**Yes — run the 16 000-step `rans_v11_ft5` from the ft4 checkpoint.** Eight of the plan's ten go
rows are green and the two that are not are a marginal sparse case that ft4's own 4k -> 16k trend
closed, and a loss-composition share whose absolute term is the lowest ever measured. Every number
that measures the field moved far past what the gate asked: audit **A4 0.4471** against a `<= 0.515`
gate (ft4's 4k screen was 0.5501 and its 16k run 0.5466), the FD probe **0.4110** against `<= 0.460`
and now *below v7's 0.4362*, the high-mu cases down 17-20 %, the 39-pane delivery tightened to
**0.9628-1.0396** (ft4 0.9240-1.0236), and the shut-window leak exactly **0.000 %** in all three
shut cases.

| gate (from the ft5 plan, Task 5.3) | ft4 (16k) | go gate at 4 000 | stop / escalate | ft5_calib | verdict |
| --- | ---: | --- | --- | ---: | --- |
| audit A4 (mu 0.7, pointwise AD) | 0.5466 | <= 0.515 and A4(2k) > A4(4k) | >= 0.535 or flat 0.535-0.546 | **0.4471** (0.4678 -> 0.4471) | **pass** |
| macro-scale FD probe (`fd_divergence_ratio_mu0.5`) | 0.4913 | <= 0.460 | >= 0.495 | **0.4110** | **pass** (below v7's 0.4362) |
| `all_open_mu0.5` / `mu0.6` A4 | 0.5605 / 0.5630 | <= 0.51 | >= 0.55 | **0.4689 / 0.4617** | **pass** |
| `all_open_mu1.0` A4 | 0.6342 | <= 0.60 | >= 0.64 | **0.5099** | **pass** |
| `single_window2_mu0.3` / `half_open` A4 | 1.4653 / 0.8841 | hold <= 1.50 / <= 0.90 | > 1.60 / > 0.98 | **1.5521 / 0.8123** | single **miss** (under the stop line), half **pass** |
| `shut_abs_ratio`, three shut cases | 0.000 | 0.000 (structural) | any non-zero | **0.000** (3/3) | **pass** |
| case-level delivery (`win_over_imp`) | 0.949-0.991 | hold 0.94-1.03 | < 0.90 | **0.9670-1.0123** | **pass** |
| 39-pane per-window delivery | 0.9240-1.0236 | min >= 0.92 | pane < 0.88 | **0.9628-1.0396** | **pass** |
| `window_bc_mu_sweep` rms, window_2 only | 0.295-0.334 | <= 0.40 any, <= 0.35 for mu <= 0.6 | > 0.42 | **0.2329-0.2802** | **pass** |
| `continuity` weighted share | 57.7 % | < 50 % | > 55 % | **57.2 %** | **miss** |
| sweep checks failing (of 22) | 2 (`A4`, `A13`) | 2 | > 2 | **2** (`A4`, `A13`) | pass |

What each movement is:

- **Divergence (the goal): solved at the macro scale, improved at every corner.** Audit A4 fell
  0.5501 (ft4 4k) -> **0.4471**, a 19 % drop at the same 4 000-step budget, and it is still falling
  0.4678 -> 0.4471 over the last 2 000 steps. The FD probe fell 0.4724 -> 0.4110 and now beats v7.
  Against its like-for-like ft4 4k screen, six of eight corners improved 12-20 % (mu 0.3 -12.7 %,
  mu 0.5 -18.0 %, mu 0.6 -19.7 %, mu 1.0 -19.7 %, five_open -16.4 %, half_open -17.4 %); single
  -2.0 % and the tiny mu 0.1 case -1.0 %.
- **Boundaries: nothing regressed.** Leak 0.000 % (structural: the mask, not a weight), delivery tightened
  (39-pane min 0.9240 -> 0.9628, max 1.0236 -> 1.0396), window BC rms improved at every mu and is
  now 0.23-0.28 C against ft4's 0.30-0.33 (still far from v7's 0.14-0.22).
- **Thermal: the gate is real but the ghost lobes are still there.** A shut pane holds
  `theta = theta_room` exactly at the pane (22.00 C at 0.06 m; the all-closed case is 22.00 C at
  every distance), A11 0.0 and A12 dev 0.0 stay exact. But 0.6-2 m into the room in front of a shut
  window the field is still 17-19 C and 4 000 steps did not move it (ft4 had the same numbers).
- **The two misses.** `single_window2` 1.5521 is above the `<= 1.50` hold line but below the 1.60
  stop, and down from ft4's own 4k value (1.5832); ft4 then took that case 1.583 -> 1.465 over the
  next 12 000 steps. The continuity share is a weighted-loss composition: `w_continuity` is pinned
  on its untouched 2.0 floor while the absolute `L_continuity` (2.59e-3) is the lowest of any
  checkpoint measured (ft4 4k 2.77e-3, ft4 16k 4.27e-3); the share rose only because the windows
  term fell 4.2x under the new divisor.

---

## Findings

### R1 — The simplified objective bought divergence everywhere, including the audit's mu = 0.7

| case | ft4_calib 4k A4 | ft4 16k A4 | **ft5_calib 4k A4** | v7 (48k) A4 |
| --- | ---: | ---: | ---: | ---: |
| `all_open_mu0.1` | 0.798 | 0.813 | 0.7897 | 0.796 |
| `all_open_mu0.3` | 0.582 | 0.578 | **0.5081** | 0.463 |
| `all_open_mu0.5` | 0.572 | 0.561 | **0.4689** | 0.339 |
| `all_open_mu0.6` | 0.575 | 0.563 | **0.4617** | 0.325 |
| `all_open_mu1.0` | 0.635 | 0.634 | **0.5099** | 0.388 |
| `five_open_w1_shut` | 0.814 | 0.784 | **0.6805** | 0.499 |
| `half_open_mu0.6_024` | 0.983 | 0.884 | **0.8123** | 0.663 |
| `single_window2_mu0.3` | 1.583 | 1.465 | **1.5521** | 1.346 |
| **audit A4 (mu 0.7)** | 0.5501 | 0.5466 | **0.4471** | 0.3617 |
| **FD probe (mu 0.5)** | 0.4724 | 0.4913 | **0.4110** | 0.4362 |

The audit's 0.4678 -> 0.4471 slope over the last 2 000 steps is the useful number: the schedule was
already at lr 5.8e-5 -> 1.5e-5 there, and the 16 000-step run's cosine is at ~8.8e-5 at step 4 000,
so the full run has both more steps and a higher rate to spend than the screen had.

The FD probe being below v7's is the cleaner result of the two: at the macro scale the field is
smoother than the best run this project has, so the remaining gap to v7's 0.3617 audit number is the
sigma = 4.0 Fourier band's grid-scale ringing in `du/dx`, exactly the escalation the plan names for
v12 — not an advection or mass-balance defect.

### R2 — Boundary quality held and got tighter

| quantity | ft4 (16k) | ft5_calib (4k) |
| --- | ---: | ---: |
| `shut_abs_ratio` (all three shut cases) | 0.000 | **0.000** |
| case-level `win_over_imp` | 0.949-0.991 | **0.9670-1.0123** |
| 39-pane delivery | 0.9240-1.0236 | **0.9628-1.0396** |
| worst pane (`delivery_ratio`) | 0.9240 (`all_open_mu1.0`, window_2) | **0.9628** (`five_open_w1_shut`, window_3) |
| best pane | 1.0236 (`all_open_mu0.5`, window_1) | **1.0396** (`all_open_mu0.1`, window_6) |
| A1 / A9 | 0.9907 / 1.0014 | 0.9907 / 1.0014 |
| A7 jet ratio mean / min | 1.013 | 1.0132 / 1.0055 |
| `single-window door/win` check | 0.9780 | 0.9778 |
| `win_over_imp` at `single_window2_mu0.3` | 0.983 | 0.9841 |
| `win_over_imp` at `all_open_mu1.0` | 0.949 | **0.9732** |

The `all_open_mu1.0` case is where the `mu_max` cap shows: the window_2 pane that read 0.9240
(7.6 % short) is now 0.9638, and the whole 39-pane spread narrowed from 0.100 to 0.077 (the worst
pane is no longer at mu 1.0 but at `five_open_w1_shut`, window_3, 0.9628).

### R3 — The loss balance: continuity owns 57 % because the windows term collapsed, not because continuity rose

| term | ft4_calib 4k share | **ft5_calib 4k share** | ft5 raw `L` | ft5 weight |
| --- | ---: | ---: | ---: | ---: |
| continuity | 43.8 % | **57.2 %** | 2.594e-3 | 2.007 (on the 2.0 floor) |
| momentum_y | 7.8 % | 11.7 % | 1.141e-3 | 0.930 |
| windows | 33.3 % | **11.1 %** | 5.046e-4 | 2.000 (floor) |
| slab_flux | 6.8 % | 7.0 % | 5.702e-4 | 1.113 |
| energy | 0.3 % | 5.3 % | 2.711e-4 | 1.788 |
| door_flux | 3.7 % | 2.4 % | 1.350e-4 | 1.599 |
| windows_t | 0.1 % | 1.8 % | 8.226e-5 | 2.000 (floor) |
| momentum_x | 1.0 % | 1.2 % | 1.220e-4 | 0.879 |
| flux | 2.0 % | 0.8 % | 6.648e-5 | 1.162 |
| doors | 0.7 % | 0.8 % | 9.171e-5 | 0.839 |
| momentum_z | 0.5 % | 0.5 % | 3.248e-5 | 1.500 |
| walls_t | 0.0 % | 0.1 % | 2.519e-5 | 0.489 |

The continuity term's absolute level came *down* (2.771e-3 -> 2.594e-3 at the same 4k point) while
the windows term came down 4.2x (2.106e-3 -> 5.046e-4), and both weights sit on the untouched 2.0
floors. So the share rose because the objective it was measured against got smaller, not because
continuity got worse. Its trajectory is flat, not climbing: 42.7 % at step 1, 59.4 % at 1k, 55.3 %
at 2k, 54.6 % at 3k, 57.2 % at 4k. Compare ft4, where the share *climbed* 43.8 % (4k) -> 57.7 %
(16k) while A4 stayed flat at 0.547-0.550; here the share is already 57 % and A4 dropped 0.10.
The gate of `< 50 %` is therefore not the indicator it looked like in the ft4 report: with
`floor_continuity = 2.0` fixed, the share is `2*L_cont / total` and can only fall if the other terms
grow in absolute level.

### R4 — The thermal gate holds the pane exactly; the ghost cold lobes 0.6-2 m out are unchanged

Probe (`.hermes/scratch/probe_ft5_lobes.py`, `window 2 only 0.80`, T in C at 0.06 / 0.15 / 0.30 /
0.60 / 1.00 / 1.50 / 2.00 m out from the wall plane, z = 1.591 m):

| window (state) | ft5_calib 4k | ft4 16k |
| --- | --- | --- |
| w1 shut | 21.98 21.95 21.54 18.37 17.04 16.96 16.86 | 22.00 21.99 21.78 18.50 16.99 16.91 16.84 |
| w2 open 0.8 | 16.01 16.02 16.04 16.10 16.25 16.53 17.07 | 16.01 16.02 16.04 16.09 16.19 16.41 16.91 |
| w3 shut | 22.00 22.00 21.95 20.73 18.60 17.35 17.71 | 22.00 22.00 21.97 20.77 18.45 17.14 17.37 |
| w4 shut | 21.96 21.82 21.15 18.55 17.02 17.05 17.09 | 21.99 21.96 21.71 19.09 16.91 16.83 16.85 |
| w5 shut | 21.98 21.96 21.80 19.90 17.43 17.13 17.36 | 22.00 22.00 21.97 20.96 17.39 16.89 17.13 |
| w6 shut | 22.00 21.99 21.97 21.00 17.61 16.87 17.82 | 22.00 22.00 21.99 21.28 17.57 16.81 17.74 |
| all closed | 22.00 at every distance (exact) | 22.00 at every distance (exact) |
| all open mu 0.3 | 16.0-17.7 at 0.06-2 m, 18-21 at 3 m | same |

Two things are both true. The gate works and is structural: at the pane, a shut window reads
22.0 C and an all-closed room is exactly isothermal (A11 0.0, A12 dev 0.0, the sweep's
`isothermal max |theta - theta_room| 0.0`). And the lobes are untouched: 0.6-2 m in front of a shut
window the field is still 5 C below room (17-19 C) and 4 000 steps of this objective left them
inside 0.1 C of ft4's. The progress figure `progress/iter_004000.png`, panel `window 2 only 0.80`,
shows them as six blue plumes along the top even though five of the six windows are shut.

That is not a bug in the gate but a property of the energy equation at a stagnation point: with
`u = 0` and `alpha_eff ~ 2.2e-7`, a cold blob sitting 0.6-2 m in front of a shut pane satisfies the
residual identically, so no weighted term can see it (the shut pane's `windows_t` residual is 0, the
wall term lives within 0.04 m of a wall, the bounds gate only clamps the range). The gate closed the
0-0.15 m band; the lobe is the network's own field beyond it and needs either much longer training
with a term that would penalise it, or the sigma = 4.0 band's removal. It is the one thing in this
screen that did not improve, and it is why the plan's Task 5.4 visual check is a "read it off the
figure" item rather than a gate row.

The thermal boundary and consistency numbers are otherwise better than ft4: `window_bc_mu_sweep`
rms 0.2329-0.2802 C (ft4 0.295-0.334, both worst at mu 0.03), `A14` 0.1577 (ft4 0.1659;
independent 0.1703), cold jet rms 0.0672 theta, T min 16.02 C, T max 27.98 C, low-mu aperture rms
0.280 C (mu 0.01), `walls_t` share 0.1 %, `windows_t` share 1.8 %.

### R5 — Everything else held: the audit's other 21 numbers

A1 0.9907 (0.95-1.05), A1 door0 0.5419 / door1 0.4488, A2 / A3 / A11 / A12 exactly 0, A5 0.3101
(0.2-0.6), A6 0.4807 / min 0.4689, A7 1.0132 / min 1.0055, A8 door0 0.5439 / door1 0.4561 (spread
0.0129), A9 1.0014, A10 monotone 1.0 (worst slope 0.2404), A13 1.49e-4 m/s (the buoyancy probe —
the one check that has failed in every screen; ft4 -1.33e-4, target > 0.02), A14 0.1577.
`buoyancy_vertical_structure` warm-minus-cool 0.0191 m/s in the 0.2-0.4 m band. Speed monotone in
mu [0.1056, 0.3209, 0.6401, 1.0352], wall band 0.534 of interior speed. No health stop, no
divergence; the thermal-health line at step 200 reads `theta_deviation_noniso 0.1610`,
`theta_std_noniso 0.1371`, `theta_response_cold_hot 0.600`, and the `--max-iters` notice is the
only WARNING in the log.

### R6 — Mechanics: the plan's command ran unchanged

`caffeinate -i ... --tag rans_v11_ft5_calib --device mps --no-terminal-images --warm-start
outputs/2026-12-25/rans_v11_ft4/model_final.pth --fine-only --max-iters 4000 --audit-every 2000` —
4 000 steps in 6 029 s (1.50 s/step), 400 stage rows, **0 RAR lines**, 1 WARNING, 0 errors, one
stage line. `model_stage1.pth` and `model_final.pth` exist (the single stage wrote both);
`audit.json` is byte-identical to `audit_004000.json`. `progress/iter_004000.png` was produced as the
plan predicted (`FINE_ONLY_PROGRESS_EVERY = 4 000`) and `loss_history.csv` has the predicted 9 data
rows. The run directory is 13.9 MB per checkpoint with the 9.5 MB grid cache.

The training-time network count is 636 169 parameters (5 layers x 320, `n_f 128`) — the same as
ft4, so the warm start is exact and no buffer was added by this objective: the load is
`warm start from outputs/2026-12-25/rans_v11_ft4/model_final.pth: stage 1 at iteration 0 with a
fresh optimiser, scheduler, balancer and history`, `12 keys`.

---

## Recommendation: run the 16 000-step `rans_v11_ft5` from the ft4 checkpoint

Per the plan's Task 5.4 (warm-start from ft4, not from `ft5_calib`, so the 16 000 steps are one
unbroken cosine with no second restart):

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft5 --device mps --no-terminal-images \
  --warm-start outputs/2026-12-25/rans_v11_ft4/model_final.pth \
  --fine-only
```

Expect ~6.7 h at 1.50 s/step, one stage line `lr 1.0e-04 -> 1.5e-05`, 0 RAR lines, audits at
4 000 / 8 000 / 12 000 / 16 000, progress figures at the same cadence.

Watch while it runs:

1. **Audit A4 at 4k/8k/12k/16k.** The screen's slope (0.4678 -> 0.4471) implies ~0.42-0.43 by 8k.
   If A4 is flat from 8k to 12k in 0.44-0.48 with the FD probe ~0.40-0.43 and every boundary gate
   green, that is the plan's v12 escalation (train from scratch with `fourier_scales = (1.0, 2.0)`
   on this same simplified objective) — not another divisor tweak.
2. **`single_window2_mu0.3` A4** (1.5521): should follow ft4's 1.583 -> 1.465 trajectory and close
   under 1.50; if it rises past 1.60, stop.
3. **Continuity share**: 57.2 % and flat. Do not read it as a regression on its own; read
   `L_continuity` in absolute terms (2.59e-3, falling) and the audit A4. If the share climbs past
   ~62 % *while A4 stalls*, revisit the 2.0 floor.
4. **`progress/iter_*.png`** for the ghost lobes: 4k did not move them, and the objective has no
   term that can. Track them; they are a v12 (sigma band) question, not an ft5 gate.

What would be escalated instead: if the 16 000-step run ends with audit A4 above ~0.46 and the
FD probe no better than ~0.40, the simplification did all it could and the remaining gap to v7
(0.3617) is the fixed high-frequency Fourier band. The evidence for that reading is already here
(FD probe 0.411 below v7's 0.436 while audit A4 is still 0.085 above v7's).

## Limits of this evaluation

- No measurement or CFD reference exists for this room: every number is internal consistency. A
  checkpoint that passes is admissible, not validated.
- Loss levels and weighted shares are not comparable with ft4 (term definitions changed: clamped
  divisors, structural shut-pane zeros, `windows_t` raised to `sqrt(open fraction)` parity). The
  sweep's field numbers and the audit are comparable; the `windows_t` level especially is not
  (8.2e-5 here against 9.4e-6 at ft4's 4k, with a different definition on both sides).
- The screen ran 4 000 steps of a 16 000-step cosine (`--max-iters 4000`), so its lr ends at
  1.5e-5 where the full run would still be at ~8.8e-5: the screen's final A4 is a **floor** for
  the full run's stopping point, not a forecast of where 16 000 steps end.
- The FD probe is a finite-difference cross-check at mu 0.5 on the eval's own grid, not an
  independent solver; the shut-pane temperature probe is a line probe at z = 1.591 m, not a volume
  average.
- A13 (buoyancy delta w) fails in every screen (1.49e-4 m/s against > 0.02 m/s) and is not a
  criterion this series has ever met; the thermal field is consistent but has no buoyancy signal at
  that probe.

## Artefact index

| path | what |
| --- | --- |
| `outputs/2026-12-25/rans_v11_ft5_calib/` | the synced run (see Provenance) |
| `outputs/evals/2026-12-25_rans_v11_ft5_calib/{model_final_eval.json,summary.csv}` | the sweep (22 checks, 20 pass) |
| `outputs/evals/2026-12-25_rans_v11_ft5_calib/*.vtu` | the 12 exported snapshots (`--export`) |
| `.hermes/scratch/eval_ft5.log` | the sweep console output |
| `.hermes/scratch/probe_ft5_lobes.py`, `.hermes/scratch/probe_ft5_lobes.log` | the shut-pane temperature probe, ft5_calib vs ft4 |
| `.hermes/plans/2026-12-25_123632-v11-ft5-v7-consolidation.md` | the plan, its Task 5.3 gate table and the executed status |
| `docs/EVAL_2026-12-24_RANS_V11_FT4_CALIB.md` | the previous screen's report (the comparison run) |
| `docs/EVAL_2026-12-25_RANS_V11_FT4_FULL_RUN.md` | the ft4 16 000-step report (the baseline) |
| `docs/EVAL_2026-12-22_RANS_FINETUNE_5.md` | the v7 report (the target) |
