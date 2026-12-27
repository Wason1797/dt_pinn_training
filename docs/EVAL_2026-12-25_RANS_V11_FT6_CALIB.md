# Evaluation of `outputs/2026-12-25/rans_v11_ft6_calib` (v11 steady, sixth 4 000-step warm-start screen — the energy closure's own speed floor and transport divisor)

Prepared 2026-12-25 19:10 CET from the run directory in this checkout. The `launch.log` first line
names the producing root
`/Users/wb/Documents/Personal/experiments/dt_pinn_training/outputs/2026-12-25/rans_v11_ft6_calib`
(the run was made on the training machine and synced into this checkout as
`outputs/2026-12-25/rans_v11_ft6_calib`); the newest log line (2026-12-25 19:03:05) matches the
mtime of `model_final.pth`, `audit.json` and `progress/iter_004000.png` (19:03-19:04), so the copy
is complete. The field sweep was run on this machine (`--device mps --export`).

## Provenance

| item | value |
| --- | --- |
| run tag / directory | `outputs/2026-12-25/rans_v11_ft6_calib` (produced as `outputs/2026-12-25/rans_v11_ft6_calib` in the training root) |
| trainer | `training/train_rans_temperature.py` at `1406189`: the four commits of `.hermes/plans/2026-12-25_164443-v11-ft5-wall-damped-energy-diffusivity.md` — `1d5380e` energy-only background speed floor (`ENERGY_EPS_U = 0.05`, `_effective_diffusivity(..., eps_u=)`, shared `EDDY_EPS_U = 1e-3` default for momentum), `ea94af6` the energy residual reads a detached velocity field, `f984bf7` `energy_transport_scale` (`ENERGY_TRANSPORT_REF_U = 0.25`, 1.0 in a jet, 0.2 at a standstill, all-shut row pinned to 1.0), `1406189` model docs + rebuilt `docs/rans-thermal.html` |
| architecture | `fourier_mlp_v11_steady_msrff`, **636 169** trainable parameters (log; the eval JSON's `636 553` is the state-dict sum = 636 169 + 384 buffer entries), 11 input columns, float32 — identical to ft4/ft5 (no buffer, no `MODEL_ARCH` bump) |
| schedule run | the plan's screen command, `--fine-only --max-iters 4000 --audit-every 2000` — no other flag. `run_config.json` is byte-identical to `rans_v11_ft5_calib`'s except `tag`: `lr 1e-4`, `stage_fine 16000` (overridden by `max_iters 4000`), `audit_every 2000`, `progress_every 4000`, `points_per_slab 1024`, `fine_only true`, `max_iters 4000`, `batch_mu 8`, `rar_every 1000` (not used: the stage sets `rar=False`), `seed 0`, `floor_continuity 2.0`, `floor_windows 2.0`, `floor_windows_t 2.0`, `floor_energy 0.5`. **1 x 4 000 = 4 000** steps in one stage `fine warm-start`, lr 1e-4 -> 1.5e-5 (cosine floor `FINE_ONLY_ETA_MIN`), no RAR |
| warm start | `outputs/2026-12-25/rans_v11_ft4/model_final.pth` (this checkout: `outputs/2026-12-24/rans_v11_ft4/model_final.pth`; audit A4 0.5466, 0.000 % shut leak) |
| grid / batch | 192x128x64, cache `distance_grids_v3_192x128x64.npz` in the run; `batch_mu 8`, 8 800 interior, 6 400 per window, 3 200 per door, 1 024 per slab plane per mu vector, 1 600 wall — as ft1-ft5 |
| residual scaling | continuity: `clamp(mu_mean, 0.25, 0.50) / 0.50`; open-pane velocity BC: `clamp(mu_max, 0.10, 0.50) / 0.50 x sqrt(open fraction)`; flux / door / slab: `clamp(q_ratio, floor, 0.50) / 0.50` (floors 0.08 / 0.08 / 0.15); energy: `alpha_eff` at `eps_u = ENERGY_EPS_U = 0.05` (wall-damped, momentum keeps `EDDY_EPS_U = 1e-3`) and `R_energy / energy_transport_scale`, the divisor `clamp(sqrt(\|u~\|^2 + 0.05^2) / 0.25, max 1)` on `max_k mu_k > 0`, 1.0 on the all-shut row |
| thermal gate | as ft5 (`FluidMask.shut_inlet_mask`, `INLET_THERMAL_DELTA_M = 0.05`, `windows_t / sqrt(open fraction)`); unchanged |
| RAR | none: 0 `RAR refresh` lines (`rar_every 1 000` in the config, stage `rar=False`) |
| device / dtype | `mps`, `torch.float32`, `data_free: true` |
| run period | 2026-12-25 17:22:49 -> 19:03:05 = 6 016 s = **1.671 h** for 4 000 steps (**1.504 s/step**, unchanged from ft5's 1.50; the extra first-order `alpha_grad` pass is inside the noise; `loss_history.csv` `seconds` 6 009.4 at step 4 000) |
| artefacts | `run_config.json`, `geometry_manifest.json`, `conditions_initial.png`, `domain_and_samples.png`, `loss.png`, `loss_history.csv` (**9 data rows** at `plot_every 500`), `audit_002000.json` (18:12), `audit_004000.json` == `audit.json` (19:03), `model_stage1.pth`, `model_final.pth` (`stage_index 1`), `progress/iter_004000.png`, `launch.log` (421 lines, 400 stage rows, 0 RAR lines, 1 WARNING = the `--max-iters` notice, 0 errors) |
| stage startup lines | `warm start from outputs/2026-12-25/rans_v11_ft4/model_final.pth: stage 1 at iteration 0 with a fresh optimiser, scheduler, balancer and history`; `stage 1 fine warm-start: warm Adam, fresh scheduler/balancer, lr 1.0e-04 -> 1.5e-05, 12 keys`; thermal health at 200: `theta_deviation_noniso 0.1461`, `theta_std_noniso 0.1233`, `theta_response_cold_hot 0.600` |
| field sweep | `PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py outputs/2026-12-25/rans_v11_ft6_calib/model_final.pth --out outputs/evals/2026-12-25_rans_v11_ft6_calib --device mps --export` -> `model_final_eval.json`, `summary.csv`, 12 `.vtu` snapshots. 22 checks, **20 pass, 2 fail** (`A4 divergence` 0.4414 against `<= 0.4`, `A13 buoyancy delta w m/s` 2.10e-4 against `> 0.02`; both fail in every v11 checkpoint so far), 3 structural (`A11`, `A12` x2) |
| shut-pane temperature probe | `.hermes/scratch/probe_ft5_lobes.py` on ft6_calib (`.hermes/scratch/probe_ft6_lobes.log`) and re-run on ft5_calib (`.hermes/scratch/probe_ft5_lobes_recheck.log`): theta along a line out from each window centre at z = 1.591 m, `theta_in 0.2` / `theta_room 0.4` (16 / 22 C), three states |
| closure probe | `.hermes/scratch/probe_ft6_calib_terms.py` (`.hermes/scratch/probe_ft6_calib_terms.log`): `alpha_eff`, transport scale and normalised `R_energy` at the lobe line, and the squared-residual carry by speed band on the trainer's own `sample_interior` draw (1 200 points, seed 0) |

**Data-free statement.** No measurement or CFD reference exists for this room in this repository.
Everything below is internal consistency, a physics limit, or a comparison with earlier runs of this
project. A checkpoint that passes is internally consistent and admissible, **not** validated.

**Method.** Audit numbers are the run's own `audit_002000.json` / `audit_004000.json` (the sweep's
recomputation reproduces `audit.json` to 6.0e-7). The loss terms are **not** comparable in level with
ft5: `L_energy` is on a different closure (a larger `alpha_eff` in stagnant air, a detached
velocity field, and the transport divisor), so its level is 5.8x ft5's at the same step with an
unchanged weight — read the share and, above all, the sweep's field numbers across runs. Flow terms
(`momentum*`, `continuity`, `windows`, `flux`, `door_flux`, `slab_flux`) are unchanged in definition
but still read as shares, not levels. The lobe and closure probes were run with the HEAD trainer's
own functions on both checkpoints (the ft5 run was retrained under the ft5 code, so its *logged*
terms are ft5's; the probe is a read-only measurement of the fields).

---

## The warm-start series at a glance (ft1-ft6_calib)

| screen | what it changed (commits) | schedule | 4 000-step audit A4 | single A4 | half A4 | single leak | 39-pane delivery | sweep pass | verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| ft1_calib | warm-start plan code (`43e6494`..`005fe7d`) | `--lr 3e-4 --lr-stage3 1.2e-4` | 0.5755 | 1.9225 | 1.2496 | 4.68 % | 0.9471-1.0201 | 20/22 | Go (superseded) |
| ft2_calib | continuity on `mu_mean` 0.08, RAR rotation, fine-only defaults | defaults `2e-4` then `1e-4` | 0.5412 | 1.6491 | 1.0428 | 8.77 % | 0.8622-1.0149 | 19/22 | NO-GO (leak) |
| ft3_calib | floor 0.10, open-pane BC parity, `SHUT_PANE_BOOST` | `2e-4` then `1e-4` | 0.5298 | 1.5059 | 0.9451 | 8.04 % | 0.8784-1.0182 | 19/22 | NO-GO (leak + A4) |
| ft4_calib | structural shut-inlet seal, count parity, polish 5e-5 | `2e-4` then `5e-5` | 0.5501 | 1.5832 | 0.9826 | **0.000 %** | 0.9284-1.0197 | 20/22 | NO-GO (A4) |
| ft4 (16 000) | the same as ft4_calib, full run | one fine run of the 2-stage plan | 0.5466 at 16k | 1.4653 | 0.8841 | 0.000 % | 0.9240-1.0236 | 20/22 | the baseline this screen replaces |
| ft5_calib | bounded divisors + one RAR-free stage + shut-inlet thermal gate + `windows_t` parity (`5051afc`..`2b22195`) | one stage 1e-4 -> 1.5e-5 | 0.4471 (0.4678 -> 0.4471) | 1.5521 | 0.8123 | 0.000 % | 0.9628-1.0396 | 20/22 | GO (16k never run; superseded by ft6) |
| **ft6_calib** | energy closure: own `eps_u` 0.05 floor, detached velocity, transport divisor (`1d5380e`..`1406189`) | one stage 1e-4 -> 1.5e-5 | **0.4414** (0.4618 -> 0.4414) | 1.5445 | 0.8061 | 0.000 % | 0.9635-1.0385 | 20/22 | **NO-GO (lobes)** |

The reference the whole exercise is chasing: v7 `rans_finetune_5` (`fourier_mlp_v7_buoyancy_pressure`,
48 000 steps, 486 217 parameters, `git 9027706`) — audit A4 **0.3617**, FD probe 0.4362, single
1.346, half 0.663, window BC rms 0.137-0.219 C (`outputs/evals/2026-12-21_rans_finetune_5/eval_rans_2026-12-18.json`).

---

## Verdict

**No — do not launch the 16 000-step `rans_v11_ft6` from ft4 with these constants.** The change is
clean and worth keeping: the airflow objective is the best of the series, the boundary gates did not
move, and the new closure is demonstrably active in the stagnant interior. But the gate it was built
to clear is missed and the thermal costs it was allowed to pay are already at their limits: **0 of
15** shut-window rows at 1.0-2.0 m reach 19.5 C (max 19.22 C), four of the five shut windows still
read <= 18.7 C at 1.0 m, A14 is below its 0.145 floor at **0.1444**, and the two wash-out bars sit
0.01 C and 0.2 C from being crossed. Four more times this cosine is more likely to spread the cold
jet into the room than to close a 2.8-4.8 C lobe deficit.

| gate (plan Task 5) | ft5_calib (4k) | ft6_calib (4k) gate | ft6_calib | verdict |
| --- | ---: | --- | ---: | --- |
| audit A4 (mu 0.7) | 0.4471 | <= 0.47 | **0.4414** (0.4618 -> 0.4414) | **pass** |
| `fd_divergence_ratio_mu0.5` | 0.4110 | <= 0.43 | **0.4027** | **pass** (below v7's 0.4362) |
| `shut_abs_ratio`, 3 shut cases | 0.000 | 0.000 | **0.000** (3/3) | **pass** |
| 39-pane delivery range | 0.9628-1.0396 | 0.95-1.04 | **0.9635-1.0385** | **pass** |
| `A14_thermal_response` | 0.1577 | >= 0.145 | **0.1444** | **miss** (by 0.0006; independent 0.1703 -> 0.1561) |
| cold-jet rms from room | 0.0672 | >= 0.050 | **0.0607** | **pass** |
| shut windows 1,3,4,5,6 at 1.0-2.0 m, `window2 only 0.8` | 16.86-18.60 C | >= 19.5 C and rising toward 22 | **17.20-19.22 C**, 0/15 rows | **miss** (the target) |
| open window 2 line 0.15-2.0 m, same state | 16.02-17.07 C | <= 17.5 C | **16.05-17.49 C** | **pass** (0.01 C margin) |
| all-open mu 0.3 line 0.15-2.0 m | 16.03-17.66 C | <= 18.5 C | **16.04-18.30 C** | **pass** (0.20 C margin) |
| all-closed `mu = 0` line | 22.00 C at every distance | 22.00 C | **22.00 C exact** | **pass** |
| `L_energy` / `w_energy` | 2.711e-4 / 1.788 | report only | **1.563e-3 / 1.7994** (share 24.6 %) | report |
| step cost | 1.50 s/step | <= 1.65 s/step | **1.504 s/step** | **pass** |

The plan's own go rule ("go to Phase 6 when every row holds") is therefore not met, and its stop
rule (audit A4 > 0.50, or all five shut windows still <= 18.7 C at 1.0 m) is narrowly not met
either — A4 0.4414 and `w6` reads 19.22 C at 1.0 m — so this screen sits between the two, which is
the case the plan said to report and decide.

What each movement is:

- **Divergence (not the target, and solved further):** audit A4 0.4471 -> **0.4414** (0.4618 at
  2 000 steps), the FD probe 0.4110 -> **0.4027**, and all eight sweep corners lower. The energy
  change did not drag the shared trunk at all: the detached velocity field and the larger alpha are
  invisible to the flow objective.
- **Boundaries: untouched.** Leak 0.000 % in all three shut cases (structural), 39-pane delivery
  0.9635-1.0385 (34 of 39 panes better than ft5, the 5 worse by at most 0.0012), door/win and
  inlet fidelity unchanged within 1e-3.
- **The lobe target: one degree warmer, far from the bar.** The shut panes moved +0.34 to +1.61 C at
  1.0 m (w6 17.61 -> 19.22; w4 17.02 -> 18.22; w5 17.43 -> 18.43; w1 17.04 -> 17.69; w3 at 2.0 m
  17.71 -> 19.00), and the all-closed state stays byte-exact at 22.00 C. Nothing reaches 19.5 C.
- **The price, in the same 4 000 steps:** A14 0.1577 -> 0.1444, window BC rms 0.23-0.28 -> 0.29-0.31
  C, wall-band rms on the cold jet 0.065 -> 0.161 C (max 0.73 -> 1.28 C), cold-jet rms 0.0672 ->
  0.0607. The cold jet is measurably more diffused.
- **Balancer note.** The balancer did not collapse `w_energy` to its 0.5 floor (1.7994 at step
  4 000 against 1.7882 at ft5): the 5.8x level rise was absorbed and the term's weighted share went
  5.3 % -> 24.6 %.

---

## Findings

### R1 — The airflow objective is the best of the series and every corner improved

| case | ft5_calib A4 | **ft6_calib A4** | v7 (48k) A4 | delta |
| --- | ---: | ---: | ---: | ---: |
| `all_open_mu0.1` | 0.7897 | **0.7825** | 0.796 | -0.9 % |
| `all_open_mu0.3` | 0.5081 | **0.5032** | 0.463 | -1.0 % |
| `all_open_mu0.5` | 0.4689 | **0.4636** | 0.339 | -1.1 % |
| `all_open_mu0.6` | 0.4617 | **0.4550** | 0.325 | -1.5 % |
| `all_open_mu1.0` | 0.5099 | **0.5032** | 0.388 | -1.3 % |
| `five_open_w1_shut` | 0.6805 | **0.6751** | 0.499 | -0.8 % |
| `half_open_mu0.6_024` | 0.8123 | **0.8061** | 0.663 | -0.8 % |
| `single_window2_mu0.3` | 1.5521 | **1.5445** | 1.346 | -0.5 % |
| **audit A4 (mu 0.7)** | 0.4471 | **0.4414** | 0.3617 | -1.3 % |
| **FD probe (mu 0.5)** | 0.4110 | **0.4027** | 0.4362 | -2.0 % |

The audit's 0.4618 -> 0.4414 slope over the second 2 000 steps is the same character as ft5's
(0.4678 -> 0.4471): the screen's compressed cosine is still descending when it stops at 1.5e-5
where the 16 000-step schedule would be at ~8.8e-5. So divergence is not what is blocking the run —
the blocker is the thermal gate below.

### R2 — Boundaries held; nothing in the flow was traded for the energy term

| quantity | ft4 (16k) | ft5_calib | **ft6_calib** |
| --- | ---: | ---: | ---: |
| `shut_abs_ratio`, three shut cases | 0.000 | 0.000 | **0.000** |
| case-level `win_over_imp` | 0.9484-1.0150 | 0.9670-1.0123 | **0.9680-1.0129** |
| 39-pane delivery | 0.9240-1.0236 | 0.9628-1.0396 | **0.9635-1.0385** |
| worst pane | 0.9240 (`all_open_mu1.0`, w2) | 0.9628 (`five_open_w1_shut`, w3) | **0.9635** (`five_open_w1_shut`, w3) |
| best pane | 1.0236 | 1.0396 (`all_open_mu0.1`, w6) | **1.0385** (`all_open_mu0.1`, w6) |
| A1 / A9 | 0.9880 / 1.0013 | 0.9907 / 1.0014 | **0.9903 / 1.0015** |
| A7 jet ratio mean / min | 1.0160 / 1.0119 | 1.0132 / 1.0055 | **1.0138 / 1.0059** |
| `single-window door/win` | 0.9780 | 0.9778 | **0.9760** |
| `win_over_imp` at `single_window2_mu0.3` | 0.983 | 0.9841 | **0.9855** |

34 of the 39 panes improved against ft5; the 5 that fell did so by at most 0.0012 (four at
`all_open_mu0.1` — w1, w3, w5, w6 — and one at `all_open_mu0.3` w5; three of the five by less than
0.0002). Mean speeds per case are unchanged within 0.4 % (e.g. `all_open_mu0.5`
0.5353 -> 0.5364 m/s), A5 0.3101 -> 0.3065, A6 0.4807 -> 0.4797, A8 door shares 0.5439 / 0.4561 ->
0.5433 / 0.4567 (spread 0.01289 -> 0.01296), A10 monotone 1.0 (worst slope 0.2405), A13 1.49e-4 -> 2.10e-4 m/s (still the
standing failure, target > 0.02).

### R3 — The lobes: the closure is active in the interior, and 4 000 steps bought one degree

Line probe, `window2_only_mu0.8`, T in C at 1.00 / 1.50 / 2.00 m out from the wall plane
(z = 1.591 m):

| window (shut) | ft5_calib 1.0 / 1.5 / 2.0 | **ft6_calib 1.0 / 1.5 / 2.0** | delta at 1.0 / 2.0 |
| --- | --- | --- | --- |
| w1 | 17.04 16.96 16.86 | 17.69 17.32 17.20 | +0.65 / +0.34 |
| w3 | 18.60 17.35 17.71 | 18.59 18.41 19.00 | -0.01 / +1.29 |
| w4 | 17.02 17.05 17.09 | 18.22 18.08 18.17 | +1.20 / +1.08 |
| w5 | 17.43 17.13 17.36 | 18.43 17.84 18.12 | +1.00 / +0.76 |
| w6 | 17.61 16.87 17.82 | 19.22 18.12 18.81 | +1.61 / +0.99 |
| open w2 (jet) | 16.02 16.53 17.07 | 16.05 17.00 17.49 | +0.03 / +0.42 |
| all-closed | 22.00 at every distance | 22.00 at every distance | exact |

15 shut-window rows at 1.0-2.0 m: **0 >= 19.5 C**, 2 of 15 >= 19.0 C (`w6` at 1.0 m, `w3` at 2.0 m). At 1.0 m four of five shut windows are still <= 18.7 C. The one exception at the pane itself: the
0.15-0.60 m band is slightly *cooler* than ft5 on four of five shut windows (w3 at 0.30 m 21.95 ->
21.38, w1 21.54 -> 21.38) — the larger alpha has started to pull the room's cold back to the
panes it was supposed to push away from. That is the mechanism working in both directions: diffusive
mixing relaxes a gradient instead of moving heat to the room reference.

The closure is in force, measured on this checkpoint (probe `.hermes/scratch/probe_ft6_calib_terms.py`):

| quantity at the lobe line | value |
| --- | --- |
| `alpha_eff` (energy, `eps_u 0.05`) at 0.15 / 0.30 / 0.60 / 1.0 / 2.0 m | 1.81e-5 / 3.47e-5 / 4.6e-5-6.4e-5 / 6.2e-5-1.03e-4 / 8.9e-5-1.4e-4 (ft5: 1.7e-6-1.1e-5) |
| transport scale on the shut-window rows | 0.20 (the 5x residual / 25x squared ceiling), 0.26-0.31 at w1 where the room air is moving |
| `R_energy` at the 30 shut-window points | 4.5e-5 .. 4.5e-2 (mean R^2 **3.25e-4**) against the interior sample's own `L_energy` 1.43e-4 in the same state — the lobe now carries ~2.3x the term's mean level in that state and ~9x the stagnant band's own mean (3.49e-5) |
| interior sample, `window2_only_mu0.8` (1 200 pts, seed 0) | 75.9 % of points below 0.1 m/s, 83.7 % below 0.25 m/s; the < 0.1 m/s band carries **18.5 %** of `L_energy` (mean R^2 3.49e-5), the 0.5-1.0 m/s band 37.5 % |
| interior sample, `all_open_mu0.3` | 53.8 % below 0.1 m/s carrying 11.1 % of `L_energy` |

So the plan's NO-GO concern ("the extra diffusivity is not reaching the interior batch because the
sampler never draws a stagnant point") is refuted: the sampler sees the stagnant air and the
residual there is now O(term level). What the screen shows is the kinetic question, not the
sampling one: 4 000 steps at a cosine already at 5.8e-5 by mid-screen moved the lobes ~1 C of a
2.8-4.8 C deficit, while the same diffusive closure spread the jet outward by 0.4-0.6 C on its own
line.

### R4 — The thermal cost: response, window BC and the wall band all slipped

| quantity | ft4 (16k) | ft5_calib | **ft6_calib** |
| --- | ---: | ---: | ---: |
| A14 audit (mu 0.5) | 0.1659 | 0.1577 | **0.1444** |
| A14 independent | 0.1783 | 0.1703 | **0.1561** |
| cold jet 16/22 C: rms from room (theta) | 0.0705 | 0.0672 | **0.0607** |
| cold jet 16/22 C: window-aperture rms (C) | 0.1105 | 0.1007 | **0.1259** |
| cold jet 16/22 C: T min / max | 16.02 / 22.00 | 16.02 / 22.00 | **16.03 / 22.00** |
| cold jet 16/22 C: wall-band rms / max (C) | 0.0679 / 0.76 | 0.0650 / 0.73 | **0.1611 / 1.28** |
| cold jet 10/25 C: wall-band rms (C) | 0.1702 | 0.1625 | **0.4034** |
| window BC rms sweep (mu 0.01..1.0, C) | 0.295-0.334 | 0.2329-0.2802 | **0.2914-0.3101** |
| low-mu aperture rms (mu 0.01, C) | 0.3335 | 0.2735 | **0.3037** |
| isothermal max abs `theta - theta_room` | 0.0 | 0.0 | **0.0** |
| max principle violation (all 8 scenarios) | 0.0 | 0.0 | **0.0** |
| A11 / A12 drift and theta dev | 0.0 | 0.0 | **0.0** |

Nothing is broken: the bounds, isothermal exactness and the structural gates are exact, T stays in
`[16.03, 27.97]` on the cold/hot pairs, and `T_min/T_max` are unchanged. But the direction of every
*soft* thermal number is down by ~8-10 % (A14, cold-jet rms) or up ~2.5x (wall-band rms): the
near-wall thermal layer, the window aperture match and the cold/hot response all moved the same way
as the lobe did — the closure is a global `alpha` floor, so it acts in the jets and at the walls as
well as in stagnant air. The wall band is only 0.04 m wide, where the mixing length `l_m` is ~5 % of its core value
(`tanh` of 0.0164 m against 0.314 m), so the diffusivity there barely moved (`alpha` at 0.15 m is
1.8e-5 against 9e-5 at 1-2 m): the wall-band rms is a field response, not a mask leak.

### R5 — The loss balance: energy is now a quarter of the objective, and the balancer let it happen

| term | ft5_calib 4k share | **ft6_calib 4k share** | ft6 raw `L` | ft6 weight |
| --- | ---: | ---: | ---: | ---: |
| continuity | 57.2 % | **45.5 %** | 2.600e-3 | 2.001 (floor 2.0) |
| energy | 5.3 % | **24.6 %** | 1.563e-3 | 1.799 |
| momentum_y | 11.7 % | 8.8 % | 1.141e-3 | 0.882 |
| windows | 11.1 % | 8.7 % | 4.986e-4 | 2.000 (floor) |
| slab_flux | 7.0 % | 5.3 % | 5.764e-4 | 1.056 |
| windows_t | 1.8 % | 2.0 % | 1.170e-4 | 2.000 (floor) |
| door_flux | 2.4 % | 1.8 % | 1.334e-4 | 1.508 |
| momentum_x | 1.2 % | 0.9 % | 1.214e-4 | 0.829 |
| flux | 0.8 % | 0.7 % | 6.832e-5 | 1.117 |
| walls_t | 0.1 % | 0.7 % | 9.517e-5 | 0.785 |
| doors | 0.8 % | 0.6 % | 9.285e-5 | 0.800 |
| momentum_z | 0.5 % | 0.4 % | 3.132e-5 | 1.500 |

Shares are `w_k L_k / sum_j w_j L_j` recomputed from the same CSV row (the row's `total` column is
the pre-balance sum, 1.1494e-2 against a recomputed 1.1437e-2). `L_energy` rose 5.8x in level
(2.711e-4 -> 1.563e-3) with `w_energy` essentially unchanged (1.788 -> 1.799, not floored), so the
balancer accepted the new closure; the continuity share fell because the term it was measured
against grew, and `L_continuity` itself came down slightly (2.594e-3 -> 2.600e-3 at the same row —
flat). The energy share over the 9 logged rows oscillates 3.2-24.8 % with no trend
(21.3, 8.7, 24.8, 3.2, 8.3, 13.8, 14.9, 7.4, 24.6 % at steps 1, 500, ..., 4 000) as the batch draws
move the level; no term is stalled and the only weights on a floor are `continuity`, `windows` and
`windows_t`, as in ft5.

### R6 — Mechanics: the plan's command ran unchanged and the screen is complete

`--tag rans_v11_ft6_calib --device mps --no-terminal-images --warm-start
outputs/2026-12-25/rans_v11_ft4/model_final.pth --fine-only --max-iters 4000 --audit-every 2000`:
4 000 steps in 6 016 s (1.504 s/step), 400 stage rows, 0 RAR lines, 1 WARNING (`--max-iters`),
0 errors, one stage line (`12 keys`). `audit.json` is byte-identical to `audit_004000.json`
(the sweep's recompute matches to 6.0e-7), `progress/iter_004000.png` was produced, `loss_history.csv`
has the 9 rows `plot_every 500` gives, `model_stage1.pth` and `model_final.pth` both carry
`stage_index 1`, and the network count is 636 169 trainable — the ft4 warm start loaded unchanged
and the four commits added no buffer.

The progress figure `progress/iter_004000.png` (z = 1.56 m) still draws the cold band along the
window row in the `window 2 only 0.80` panel — six plumes for one open window, five of them in
front of shut panes; the warm band in front of the shut windows is a little thicker than ft5's
(R3's numbers) but not a visible closure. Panel T means: 20.83 C (all-open mu 0.3), 21.10 C
(`window 2 only 0.80`), 25.33 C (low-speed buoyant).

---

## Recommendation: keep `ft6_calib` as the checkpoint, change the lever before running 16 000 steps

Do not run `rans_v11_ft6` from ft4 at `ENERGY_EPS_U = 0.05`. The screen gives the reason: the
closure moved the lobes 1 C while moving the jets 0.4 C and the wall band 2.5x, on a term that now
carries a quarter of the objective. If a full run is wanted, the next step is one single-lever
screen to separate lobe relaxation from jet dilution — lower the background floor, e.g.
`ENERGY_EPS_U = 0.02` (`nu_t` at a standstill is linear in `eps_u`, so that is ~0.4x the present
stagnant alpha, ~2x ft5's core, with the jet cores — speed-dominated — nearly unchanged), or
gate the floor on speed so it acts only where `|u|` is small and leaves the jet cores at ft5's
closure — 1.7 h, read the same table:

| metric | go gate | stop / escalate |
| --- | --- | --- |
| audit A4 | <= 0.445 | >= 0.47 |
| `fd_divergence_ratio_mu0.5` | <= 0.41 | >= 0.43 |
| shut windows 1,3,4,5,6 at 1.0-2.0 m | >= 19.5 C with the jet lines inside their bars | any 1.0 m row <= 18.0 C at the end of the screen |
| open window 2 line 0.15-2.0 m | <= 17.2 C | >= 17.5 C |
| all-open mu 0.3 line 0.15-2.0 m | <= 18.0 C | >= 18.5 C |
| A14 audit | >= 0.150 | <= 0.145 |
| wall-band rms, cold jet 16/22 C | <= 0.12 C | >= 0.16 C |

If the 16 000-step run is launched anyway (its airflow axis is defensible — A4 0.4414 and FD 0.4027
are series bests and the 4 000-step cosine still had lr 8.8e-5 left to spend), watch, in order:

1. **Audit A4 at 4k/8k/12k/16k.** Expect ~0.42-0.43 at 8k on the ft5 slope. Flat from 8k in
   0.43-0.47 is the v12 sigma-band escalation, not another divisor.
2. **The two wash-out lines, every audit.** Open window 2 at 2.0 m is 17.49 C against a 17.5 C bar
   and the all-open line 18.30 C against 18.5 C. Cross either and stop — that is the room-wide
   dilution the bars exist to catch.
3. **`single_window2_mu0.3` A4** (1.5445): follow ft4's 1.583 -> 1.465; stop above 1.60.
4. **A14 and the wall band.** A14 has already lost 0.013 of its 0.1577; if it falls below 0.140 or
   the cold-jet wall-band rms passes 0.25 C the closure is washing the near-wall layer out.
5. **`progress/iter_*.png`** for the lobes, and the line probe at `window 2 only 0.80`; 4k moved
   them 1 C, so 16k should show >= 20 C at 1.0 m of w4/w6 to be worth the 6.7 h.

What would be gained by running it regardless: one unbroken 16 000-step cosine (lr 1e-4 -> 1.5e-5)
slightly past ft5_calib's field, with a warmer but not closed lobe, a slightly more diffused jet and
a wall band 2.5x worse than ft5's. What would be lost: ~6.7 h and the ft5-level thermal response.

## Limits of this evaluation

- No measurement or CFD reference exists for this room: every number is internal consistency. A
  checkpoint that passes is admissible, not validated.
- Loss levels are not comparable with ft5 or earlier (`L_energy` is a different closure, and
  `w_energy` was allowed to move). Shares are within-row quantities. The ft5 `L_energy` 2.711e-4
  quoted for comparison is ft5's own logged value under ft5's code; the closure probe's numbers are
  measured with the HEAD trainer on both checkpoints and are read as a mechanism check, not as
  training losses.
- The screen ran 4 000 steps of a 16 000-step cosine (`--max-iters 4000`), so its lr ends at 1.5e-5
  where the full run would still be at ~8.8e-5: the screen's final A4 is a **floor** for the full
  run's stopping point, not a forecast. The lobe movement is likewise a lower bound — but so is the
  jet dilution, which is the tension the verdict is about.
- The lobe gate is a line probe at z = 1.591 m through the window centres, not a volume average; a
  lobe at another z or x is not caught by it (the progress figure is the only visual at z = 1.56 m).
- The FD probe is a finite-difference cross-check at mu 0.5 on the eval's own grid, not an
  independent solver; the audit's A13 (buoyancy delta w) fails in every screen (2.10e-4 m/s
  against > 0.02 m/s) and is not a criterion this series has ever met.
- The interior attribution is one mu row per state (1 200 points, seed 0), not the training batch;
  `L_energy` there is a single-row mean, smaller than the logged 8-row `L_energy`.

## Artefact index

| path | what |
| --- | --- |
| `outputs/2026-12-25/rans_v11_ft6_calib/` | the synced run (see Provenance) |
| `outputs/evals/2026-12-25_rans_v11_ft6_calib/{model_final_eval.json,summary.csv}` | the sweep (22 checks, 20 pass) |
| `outputs/evals/2026-12-25_rans_v11_ft6_calib/*.vtu` | the 12 exported snapshots (`--export`) |
| `.hermes/scratch/eval_ft6.log` | the sweep console output |
| `.hermes/scratch/probe_ft6_lobes.log`, `.hermes/scratch/probe_ft5_lobes_recheck.log` | the shut-pane temperature line probe, ft6_calib and ft5_calib |
| `.hermes/scratch/probe_ft6_calib_terms.py`, `.hermes/scratch/probe_ft6_calib_terms.log` | the closure probe: alpha, transport scale, `R_energy` at the lobe line and the speed-band attribution of `L_energy` |
| `.hermes/plans/2026-12-25_164443-v11-ft5-wall-damped-energy-diffusivity.md` | the plan, its Task 5 gate table |
| `v11_ft6_implementation_plan_review.md` | the review that approved it (4 nits, 358-test count) |
| `docs/EVAL_2026-12-25_RANS_V11_FT5_CALIB.md` | the parent screen's report (the comparison run) |
| `docs/EVAL_2026-12-25_RANS_V11_FT4_FULL_RUN.md` | the ft4 16 000-step report (the warm start) |
| `docs/EVAL_2026-12-22_RANS_FINETUNE_5.md` | the v7 report (the target) |
