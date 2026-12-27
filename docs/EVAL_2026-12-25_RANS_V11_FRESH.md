# Evaluation of `outputs/2026-12-25/rans_v11_fresh` (v11 steady, the first 36 000-step from-scratch run — RAR off on every stage, energy closure 0.02 / 0.10, Fourier band 2.0)

Prepared 2026-12-26 12:40 CET from the run directory in this checkout. The `launch.log` first line
names the producing root
`/Users/wb/Documents/Personal/experiments/dt_pinn_training/outputs/2026-12-25/rans_v11_fresh`
(the run was made on the training machine and synced into this checkout as
`outputs/2026-12-25/rans_v11_fresh`); the newest log line (2026-12-26 09:27:40) matches the mtime of
`model_final.pth` and `audit.json` (09:27:40), so the copy is complete. The field sweep was run on
this machine (`--device mps --export`).

## Provenance

| item | value |
| --- | --- |
| run tag / directory | `outputs/2026-12-25/rans_v11_fresh` (produced as `outputs/2026-12-25/rans_v11_fresh` in the training root) |
| trainer | `training/train_rans_temperature.py` at `9b9fb14` = `1406189` + the three commits of `.hermes/plans/2026-12-25_194743-v11-fresh-36k-from-scratch.md`: `cc45b1e` the three-stage plan runs every stage without RAR (`uses_rar = [False, False, False]`), `a7b0a2d` `ENERGY_EPS_U = 0.02` with `ENERGY_TRANSPORT_REF_U = 0.10`, `9b9fb14` `fourier_scales = (1.0, 2.0)` (RunConfig and `FourierMLP` default) |
| architecture | `fourier_mlp_v11_steady_msrff`, **636 169** trainable parameters (log line `network: 636169 parameters (5 layers x 320 wide, n_f 128)`; the eval JSON's `636 553` is the state-dict sum = 636 169 + 384 buffer entries), 11 input columns, frequency buffer first 64 columns sigma 1.0 / last 64 sigma 2.0, float32 — same shapes and `MODEL_ARCH` as ft1-ft6 |
| schedule run | `--tag rans_v11_fresh --device mps --no-terminal-images --audit-every 6000` and no other flag. `run_config.json` is the shipped default ladder: `lr 3e-4`, `lr_stage1 8e-4`, `lr_stage3 8e-5`, `stage_coarse / stage_fine / stage_polish 12000` = **3 x 12 000 = 36 000** steps, each cosine to 5 % of its stage rate, no `--lr`, no `--max-iters`, `warm_start ""`, `resume ""`, `fine_only false`, `audit_every 6000`, `progress_every 5000`, `inference_every 10000`, `snapshot_every 20000`, `seed 0` |
| warm start | **none — from scratch.** No `warm start from` line in `launch.log`; stage 1 starts at iteration 0 with a fresh optimiser, scheduler, balancer and history |
| grid / batch | 192x128x64, cache `distance_grids_v3_192x128x64.npz` in the run; `batch_mu 8`, 8 800 interior (coarse budget 0.6 x = 5 280 in stage 1), 6 400 per window, 3 200 per door, 1 024 per slab plane per mu vector, 1 600 wall — as ft1-ft6 |
| residual scaling | continuity: `clamp(mu_mean, 0.25, 0.50) / 0.50`; open-pane velocity BC: `clamp(mu_max, 0.10, 0.50) / 0.50 x sqrt(open fraction)`; flux / door / slab: `clamp(q_ratio, floor, 0.50) / 0.50` (floors 0.08 / 0.08 / 0.15); energy: `alpha_eff` at `eps_u = ENERGY_EPS_U = 0.02` (wall-damped, momentum keeps `EDDY_EPS_U = 1e-3`) and `R_energy / energy_transport_scale`, the divisor `clamp(sqrt(\|u~\|^2 + 0.02^2) / 0.10, max 1)` on `max_k mu_k > 0`, 1.0 on the all-shut row |
| thermal gate | as ft5 (`FluidMask.shut_inlet_mask`, `INLET_THERMAL_DELTA_M = 0.05`, `windows_t / sqrt(open fraction)`): a shut window holds `theta = theta_room` on the pane and blends to the field over 5 cm |
| RAR | none: 0 `RAR refresh` lines (`rar_every 1000` in the config; every stage sets `rar=False`) |
| device / dtype | `mps`, `torch.float32`, `data_free: true` |
| run period | 2026-12-25 20:26:50 -> 2026-12-26 09:27:40 = 46 850 s = **13.014 h** for 36 000 steps: stage 1 10 818 s (**0.9015 s/step**), stage 2 18 015 s (**1.5013 s/step**), stage 3 18 012 s (**1.5010 s/step**); `loss_history.csv` `seconds` 46 845.2 at step 36 000 |
| artefacts | `run_config.json`, `geometry_manifest.json`, `conditions_initial.png`, `domain_and_samples.png`, `loss.png`, `loss_history.csv` (**75 data rows** at `plot_every 500`), `audit_006000/012000/018000/024000/030000/036000.json` (`audit.json` == `audit_036000.json`), `model_stage1.pth` (12 000), `model_stage2.pth` (24 000), `model_stage3.pth` (36 000), `model_final.pth` (`stage_index 3`, iteration 36 000), `model_latest.pth` (the 20 000 snapshot, 02:47), `progress/iter_005000..035000.png` (7 figures), `inference/iter_010000/020000/030000_mu0.30_Tin16_Tr22.vtu` + `flow.pvd`, `launch.log` (3 625 lines, 3 600 stage rows, **0 RAR lines, 0 WARNING, 0 ERROR**) |
| stage lines | `stage 1 coarse spin-up: ... lr 8.0e-04 -> 4.0e-05, 12 keys` (20:26:55); `stage 2 fine resolution: ... lr 3.0e-04 -> 1.5e-05, 12 keys` (23:27:13); `stage 3 fine polish: ... lr 8.0e-05 -> 4.0e-06, 12 keys` (04:27:28); thermal health at 200: `theta_deviation_noniso 0.0705`, `theta_std_noniso 0.0633`, `theta_response_cold_hot 0.600` |
| field sweep | `PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py outputs/2026-12-25/rans_v11_fresh/model_final.pth --out outputs/evals/2026-12-25_rans_v11_fresh --device mps --export` -> `model_final_eval.json`, `summary.csv`, 12 `.vtu` snapshots. 22 checks, **17 pass, 2 fail** (`A5 wall slope` 0.1926 against `[0.2, 0.6]`, `A13 buoyancy delta w m/s` -9.44e-5 against `> 0.02`), 3 structural (`A11`, `A12` x2), `audit_max_abs_diff 1.32e-07` |
| shut-pane temperature probe | `.hermes/scratch/probe_ft5_lobes.py` on this checkpoint (`.hermes/scratch/probe_fresh_lobes.log`), re-run on `ft6_calib` the same day (`.hermes/scratch/probe_ft6_lobes_recheck.log`) and **on the v7 reference** `outputs/2026-12-21/rans_finetune_5/model_final.pth` through a scratch `git worktree` at `9027706` with its own 12-column `evaluate` (`.hermes/scratch/probe_v7_lobes.py`, `.hermes/scratch/probe_v7_lobes.log`): theta along a line out from each window centre at z = 1.5911 m, `theta_in 0.2` / `theta_room 0.4` (16 / 22 C), three states |
| closure probe | `.hermes/scratch/probe_ft6_calib_terms.py` on this checkpoint under the HEAD constants 0.02 / 0.10 (`.hermes/scratch/probe_fresh_terms.log`): `alpha_eff`, transport scale and normalised `R_energy` at the lobe line, and the squared-residual carry by speed band on the trainer's own `sample_interior` draw (1 200 points, seed 0) |

**Data-free statement.** No measurement or CFD reference exists for this room in this repository.
Everything below is internal consistency, a physics limit, or a comparison with earlier runs of this
project. A checkpoint that passes is internally consistent and admissible, **not** validated.

**Method.** Audit numbers are the run's own `audit_006000.json` .. `audit_036000.json` (the sweep's
recomputation reproduces `audit.json` to 1.3e-7). The loss terms are **not** comparable in level
with ft5 or ft6: `L_energy` is on a third closure (`ENERGY_EPS_U = 0.02`, `ENERGY_TRANSPORT_REF_U
= 0.10`) and the Fourier band changed the flow regularisation, so the shares are within-row
quantities and the field numbers are the comparison. The lobe probe on v7 ran the v7 trainer's
own `evaluate` (its arch is refused by the HEAD `load_checkpoint`), on the same 48 points and the
same three mu states; the v7 model has no hard shut-inlet thermal gate (its shut panes were sealed
by the soft `windows_t` target), so the near-pane row compares two boundary treatments as well as
two training histories. Every cross-run number below is re-read from that run's own JSON/CSV at
the named iteration.

---

## The series at a glance (ft1-ft6_calib, the from-scratch parent, this run, and v7)

| run | what it changed (commits) | schedule | audit A4 | single A4 | half A4 | single leak | 39-pane delivery | sweep pass | verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| ft1_calib | warm-start plan code (`43e6494`..`005fe7d`) | `--lr 3e-4 --lr-stage3 1.2e-4` | 0.5755 | 1.9225 | 1.2496 | 4.68 % | 0.9471-1.0201 | 20/22 | Go (superseded) |
| ft2_calib | continuity on `mu_mean` 0.08, RAR rotation, fine-only defaults | defaults `2e-4` then `1e-4` | 0.5412 | 1.6491 | 1.0428 | 8.77 % | 0.8622-1.0149 | 19/22 | NO-GO (leak) |
| ft3_calib | floor 0.10, open-pane BC parity, `SHUT_PANE_BOOST` | `2e-4` then `1e-4` | 0.5298 | 1.5059 | 0.9451 | 8.04 % | 0.8784-1.0182 | 19/22 | NO-GO (leak + A4) |
| ft4_calib | structural shut-inlet seal, count parity, polish 5e-5 | `2e-4` then `5e-5` | 0.5501 | 1.5832 | 0.9826 | 0.000 % | 0.9284-1.0197 | 20/22 | NO-GO (A4) |
| ft4 (16 000) | the same as ft4_calib, full run | one fine run of the 2-stage plan | 0.5466 | 1.4653 | 0.8841 | 0.000 % | 0.9240-1.0236 | 20/22 | the warm-start baseline |
| ft5_calib | bounded divisors + one RAR-free stage + shut-inlet thermal gate + `windows_t` parity (`5051afc`..`2b22195`) | one stage 1e-4 -> 1.5e-5 | 0.4471 | 1.5521 | 0.8123 | 0.000 % | 0.9628-1.0396 | 20/22 | GO (16k never run) |
| ft6_calib | energy closure: own `eps_u` 0.05 floor, detached velocity, transport divisor (`1d5380e`..`1406189`) | one stage 1e-4 -> 1.5e-5 | 0.4414 | 1.5445 | 0.8061 | 0.000 % | 0.9635-1.0385 | 20/22 | NO-GO (lobes) |
| `2026-12-23/rans_temperature` | the earlier from-scratch 36 000 (the ft4-era code) | 3 x 12 000 | 0.6101 (36k) | 1.9351 | 1.2583 | 17.48 % | 0.6671-1.0041 | 18/22 | superseded |
| **rans_v11_fresh** | RAR off on every stage, `ENERGY_EPS_U 0.02` + `ENERGY_TRANSPORT_REF_U 0.10`, `fourier_scales (1.0, 2.0)` (`cc45b1e`, `a7b0a2d`, `9b9fb14`) | **3 x 12 000 from scratch**, 8e-4 / 3e-4 / 8e-5 | **0.2935** (0.6877 -> 0.4433 at 12k -> 0.3245 at 24k -> 0.2935) | **1.3011** | 0.6794 | **0.000 %** | **0.9566-1.0159** | 20/22 | **GO — new best checkpoint** |

The reference the family has been chasing: v7 `rans_finetune_5` (`fourier_mlp_v7_buoyancy_pressure`,
48 000 steps, 486 217 parameters, `git 9027706`) — audit A4 **0.3617**, FD probe 0.4362, single
1.346, half 0.663, single leak 7.34 %, 39-pane delivery 0.9201-0.9924, A14 0.1757, A5 0.3088
(`outputs/evals/2026-12-21_rans_finetune_5/eval_rans_2026-12-18.json`).

---

## Verdict

**Go on the run, stop there: `rans_v11_fresh` is the best airflow checkpoint of the family — the
first to clear A4 and the first to beat v7 on it — and no same-objective fine-tune should be
launched from it.** Audit A4 0.2935 against the 0.40 gate (v7 0.3617), FD probe 0.2991 (v7
0.4362), `single_window2_mu0.3` 1.3011 (v7 1.3458, ft6 1.5445), 0.000 % shut leak at every audit,
39-pane delivery 0.9566-1.0159 with mean \|ratio - 1\| 0.0137 against v7's 0.0240, and the open
window-2 jet line 16.08-17.14 C — the first checkpoint under the 17.2 C bar v7 itself misses
(18.02 C). What the run did not buy: A14 = 0.1402, below the 0.145 floor for the second
checkpoint running; the shut-window line 17.11-19.08 C at 1.0-2.0 m (0 of 15 rows >= 19.5 C),
which a probe of the reference shows is the family's state, not a v11 regression (v7: 16.33-21.57,
2 of 15); it gave up the warm band at the shut panes that ft6 and v7 hold (16.76-18.58 C at
0.06-0.30 m against 21.72-22.00 / 21.75-22.00); and A5 left its calibrated band from below
(0.1926 against [0.20, 0.60]).

| gate | ft6_calib (4k, warm start) | v7 (48k) | target (recommendation / eval) | **rans_v11_fresh** | verdict |
| --- | ---: | ---: | --- | ---: | --- |
| audit A4 (mu 0.7) | 0.4414 | 0.3617 | <= 0.38-0.40 | **0.2935** | **pass** (below v7) |
| `fd_divergence_ratio_mu0.5` | 0.4027 | 0.4362 | <= 0.39 | **0.2991** | **pass** (below v7) |
| shut leak, 3 shut cases | 0.000 % | 7.34 % (single) | 0.000 % | **0.000 %** (3/3) | **pass** |
| 39-pane delivery | 0.9635-1.0385 | 0.9201-0.9924 | 0.95-1.04 (eval 0.85-1.15) | **0.9566-1.0159** | **pass** (tightest of the family) |
| `single_window2_mu0.3` A4 | 1.5445 | 1.3458 | follow the reference | **1.3011** | **pass** (below v7) |
| `half_open_mu0.6_024` A4 | 0.8061 | 0.6630 | follow the reference | 0.6794 | pass (0.016 above v7) |
| `A14_thermal_response` (audit) | 0.1444 | 0.1757 | >= 0.150 (ft6 gate 0.145) | **0.1402** | **miss** (by 0.0098; independent 0.1521) |
| shut w1,3,4,5,6 at 1.0-2.0 m, `window 2 only 0.8` | 17.20-19.22 (0/15 >= 19.5) | 16.33-21.57 (2/15) | >= 20.5 (rec) / >= 19.5 (ft6 gate) | **17.11-19.08 (0/15)** | **miss** — same as ft6, better floor than v7 |
| shut panes at 0.06-0.30 m, same state | 21.72-22.00 | 21.75-22.00 | no bar; report | **16.76-18.58** | **regression** (new) |
| open w2 line 0.15-2.0 m | 16.05-17.49 | 16.02-18.02 | <= 17.2 | **16.08-17.14** | **pass** (v7 misses) |
| all-open mu 0.3 line 0.15-2.0 m | 16.04-18.30 | 16.02-18.33 | <= 18.5 (ft6 bar; rec 18.0) | **16.07-18.09** | **pass** at 18.5, 0.09 over the 18.0 rec target |
| all-closed line | 22.00 exact | 22.00 exact | 22.00 | **22.00 exact** | **pass** |
| A5 wall slope | 0.3065 | 0.3088 | [0.20, 0.60] (eval) | **0.1926** | **FAIL** (below band) |
| A13 buoyancy delta w | 2.10e-4 | -7.7e-6 | > 0.02 m/s | **-9.4e-5** | FAIL (standing, every run) |
| wall-band rms, cold jet 16/22 C | 0.161 C | 0.066 C | report | **0.111 C** | between ft6 and ft5 (0.065) |
| window BC rms, mu 0.01..1.0 | 0.291-0.310 C | 0.137-0.219 C | report | **0.242-0.392 C** | worse than ft6 at high mu |
| clock | 1.50 s/step | — | 13.2-14.0 h budget | **13.01 h** (0.90 / 1.50 / 1.50 s/step) | **pass** |

What each movement is:

- **The goal metric, cleared for the first time.** A4 0.6877 -> 0.4433 (stage 1) -> 0.3245
  (stage 2) -> 0.2935 (stage 3); the FD probe 0.2991; every sweep corner improved against ft6
  (R1). It is also still descending at 36 000 (0.3117 at 30 000 -> 0.2935), so the gate was cleared
  with room to spare, not by a hair.
- **Boundaries: structural and tight.** 0.000 % shut leakage at all six audits (`A2*` 0.0, `A3`
  0.0), A1 0.9927, A7 1.0089 (min 1.0032), A9 0.9990, case door/win 0.9765-0.9977, and the tightest
  39-pane delivery of the family (R2).
- **Thermal aggregates: A14 drifted further below the floor while the wall band improved.** A14
  0.1402 (ft6 0.1444, ft5 0.1577, ft4 0.1659, v7 0.1757); wall-band rms 0.111 C (ft6 0.161, ft5
  0.065, v7 0.066); window BC rms 0.242-0.392 C (ft6 0.291-0.310, ft5 0.233-0.280, v7 0.137-0.219)
  (R5).
- **The shut-window line: the reference has the same lobes.** At 1.0-2.0 m in front of the shut
  windows the fresh run reads 17.11-19.08 C and v7 reads 16.33-21.57 C (2 of 15 >= 19.5, worst
  row 16.33 at w1 1.5 m). No checkpoint of the family — including the 48 000-step v7 — meets the
  recommendation's >= 20.5 C bar (R3).
- **What the run lost: the warm pane band.** At 0.06-0.30 m from the shut windows the fresh field
  is 16.76-18.58 C where ft6 holds 21.72-22.00 and v7 holds 21.75-22.00 — the cold pocket is now
  attached to the pane. Mechanism and numbers in R4.
- **A5 below its band, A13 standing.** The wall-slope exponent fell through the 0.20 floor at the
  last audit (0.2471 -> 0.1926); A13 is -9.4e-5 m/s as in every v11 run (R5).

---

## Findings

### R1 — The airflow objective: best of the family, first to clear A4, and the corners moved

| case | ft6_calib A4 | **fresh A4** | v7 (48k) A4 | delta vs ft6 | delta vs v7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `all_open_mu0.1` | 0.7825 | **0.6350** | 0.7962 | -18.8 % | -20.2 % |
| `all_open_mu0.3` | 0.5032 | **0.3993** | 0.4630 | -20.6 % | -13.8 % |
| `all_open_mu0.5` | 0.4636 | **0.3676** | 0.3391 | -20.7 % | +8.4 % |
| `all_open_mu0.6` | 0.4550 | **0.3591** | 0.3249 | -21.1 % | +10.5 % |
| `all_open_mu1.0` | 0.5032 | **0.3720** | 0.3883 | -26.1 % | -4.2 % |
| `five_open_w1_shut` | 0.6751 | **0.5090** | 0.4993 | -24.6 % | +1.9 % |
| `half_open_mu0.6_024` | 0.8061 | **0.6794** | 0.6630 | -15.7 % | +2.5 % |
| `single_window2_mu0.3` | 1.5445 | **1.3011** | 1.3458 | -15.8 % | -3.3 % |
| **audit A4 (mu 0.7)** | 0.4414 | **0.2935** | 0.3617 | -33.5 % | -18.8 % |
| **FD probe (mu 0.5)** | 0.4027 | **0.2991** | 0.4362 | -25.7 % | -31.4 % |

Every corner improved against ft6 by 15-26 %; against v7 the run is better at mu 0.1 / 0.3 / 1.0,
`five_open` is a wash, and v7 is still better at `all_open_mu0.5` (0.3391 against 0.3676) and
`all_open_mu0.6` (0.3249 against 0.3591) — the audit's own probe is at mu 0.7, where the fresh run
is 0.068 better. The audit trajectory over the run: A4 0.6877 (6k) -> 0.4433 (12k) -> 0.3920 (18k)
-> 0.3245 (24k) -> 0.3117 (30k) -> 0.2935 (36k); every stage delivered and the last 6 000 steps
still took 0.018 off.

### R2 — Boundaries held everywhere; the delivery band is the tightest of the family

| quantity | ft4 (16k) | ft5_calib | ft6_calib | **fresh** | v7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `shut_abs_ratio`, three shut cases | 0.000 | 0.000 | 0.000 | **0.000** | 0.34 / 0.52 / 7.34 % |
| case-level `win_over_imp` | 0.9484-1.0150 | 0.9670-1.0123 | 0.9680-1.0129 | **0.9638-1.0085** | 0.9331-1.0265 |
| 39-pane delivery | 0.9240-1.0236 | 0.9628-1.0396 | 0.9635-1.0385 | **0.9566-1.0159** | 0.9201-0.9924 |
| pane mean \|ratio - 1\| | — | — | 0.0169 | **0.0137** | 0.0240 |
| panes closer to 1.0 than the parent | — | — | 34 of 39 vs ft5 | **23 of 39 vs ft6, 25 of 39 vs v7** | — |
| A1 / A9 | 0.9880 / 1.0013 | 0.9907 / 1.0014 | 0.9903 / 1.0015 | **0.9927 / 0.9990** | 0.9939 / 0.9783 |
| A7 jet ratio mean / min | 1.0160 / 1.0119 | 1.0132 / 1.0055 | 1.0138 / 1.0059 | **1.0089 / 1.0032** | 0.9867 / 0.9824 |
| `single-window door/win` | 0.9780 | 0.9778 | 0.9760 | **0.9765** | 0.8568 |
| A5 wall slope | 0.3355 | 0.3101 | 0.3065 | **0.1926** | 0.3088 |
| A6 sensitivity mean / min | 0.4807 / 0.4633 | 0.4804 / 0.4689 | 0.4797 / 0.4681 | **0.4829 / 0.4718** | 0.4957 / 0.4790 |
| A8 door shares (spread) | 0.5312 / 0.4688 (0.0127) | 0.5439 / 0.4561 (0.0129) | 0.5433 / 0.4567 (0.0130) | **0.5417 / 0.4583 (0.0200)** | 0.5140 / 0.4860 (0.0089) |
| A10 monotone (worst slope) | 1.0 (0.2314) | 1.0 (0.2404) | 1.0 (0.2405) | **1.0 (0.2419)** | 1.0 (0.2366) |
| mean speed `all_open_mu0.5` | — | 0.5353 | 0.5364 | **0.5378** | — |
| wall/interior speed ratio | 0.5396 | 0.5305 | 0.5266 | **0.5022** | — |
| peak speed `all_open_mu1.0` (m/s) | 15.07 | 15.81 | 15.85 | **18.39** | — |

The 23 panes that sit farther from 1.0 than ft6's do so by at most 0.0139 in |ratio - 1| (largest:
`all_open_mu0.1` window 4, 0.9796 against 0.9935); the lowest pane value is `five_open_w1_shut`
window 4 at 0.9566 (ft6 0.9681, a 0.0115 drop). Against v7 the 14 panes that fall are concentrated at `all_open_mu1.0`
(all six at 0.975-0.983 against 0.980-0.987) and `five_open_w1_shut` (0.9566-0.971 against
0.978-0.979). The peak-speed overshoot grew: 18.39 m/s against the 5 m/s imposed ceiling (3.7x,
and 47 % above `u_ref = 12.51 m/s`), with 4.0 % of the `all_open_mu1.0` sample above `u_max` (ft6
3.3 %); it is a standing v11 defect (ft5 15.81, ft4 15.07), not new, but this run is its worst
value yet. The wall/interior speed ratio fell 0.527 -> 0.502, the same direction as A5 below.

### R3 — The shut-window line: the reference v7 has the same lobes (new probe)

Line probe, `window2_only_mu0.8`, T in C at 1.00 / 1.50 / 2.00 m out from the wall plane
(z = 1.5911 m), 15 shut-window rows per checkpoint:

| shut window | v7 (48k) 1.0 / 1.5 / 2.0 | ft6_calib 1.0 / 1.5 / 2.0 | **fresh 1.0 / 1.5 / 2.0** | fresh - v7 at 1.0 |
| --- | --- | --- | --- | ---: |
| w1 | 16.55 16.33 16.48 | 17.69 17.32 17.20 | 18.31 17.48 17.11 | +1.76 |
| w3 | 18.98 16.95 17.83 | 18.59 18.41 19.00 | 17.82 18.28 18.80 | -1.16 |
| w4 | 17.62 16.96 17.91 | 18.22 18.08 18.17 | 18.13 18.24 18.34 | +0.51 |
| w5 | 18.39 17.43 18.10 | 18.43 17.84 18.12 | 17.84 17.96 18.23 | -0.55 |
| w6 | 18.27 20.54 21.57 | 19.22 18.12 18.81 | 18.33 18.63 19.08 | +0.06 |
| **15-row range** | **16.33-21.57** | 17.20-19.22 | **17.11-19.08** | |
| rows >= 19.5 C | **2/15** | 0/15 | **0/15** | |
| rows >= 19.0 C | 2/15 | 2/15 | 1/15 | |
| open w2 line 0.15-2.0 m | 16.02-18.02 | 16.05-17.49 | **16.08-17.14** | |
| all-open mu 0.3 line 0.15-2.0 m | 16.02-18.33 | 16.04-18.30 | **16.07-18.09** | |
| all-closed | 22.00 at every distance | 22.00 | **22.00 exact** | |

So the "ghost lobes in front of the shut windows" are a property of the whole v7/v11 family, not
an inheritance from gen-1 that the from-scratch run could have avoided: the 48 000-step v7 at the
same points reads 16.33-21.57 C (its w1 at 1.5 m is 16.33 C, 3.7 C below the fresh run's worst
row). The recommendation's final goal "shut windows 1,3,4,5,6 at 1.0-2.0 m >= 20.5 C" is met by
no checkpoint this project has produced; it was set without a probe of the reference. On the
depth profile the fresh run is the healthiest of the three at the jet lines (sharpest open w2 and
all-open line) and slightly better than ft6 at the 1.0 m shut rows' floor (17.11 vs 17.20), but
with the same ceiling deficit — plus the new near-pane problem (R4).

The progress figures tell the same story over time: `progress/iter_005000.png`'s "window 2 only
0.80" panel shows six distinct cold plumes in front of all six windows (the early state every
from-scratch run goes through), and by `iter_035000.png` the distinct plumes at windows 3-6 have
dissolved into one diffuse light-blue band in front of the shut window row, with the open jet at
window 2. Panel T means at 35 000: 20.83 C (all-open mu 0.3), 20.96 C (window 2 only 0.80),
25.07 C (low-speed buoyant) — against 21.15 / 21.29 / 26.06 at 5 000 and ft6's 20.83 / 21.10 /
25.33 at 4 000.

### R4 — The new defect: the cold pocket is attached to the shut panes

Line probe at 0.06-0.30 m from the pane centre, `window2_only_mu0.8` (22 C room reference):

| shut window | v7 0.06 / 0.15 / 0.30 | ft6 0.06 / 0.15 / 0.30 | **fresh 0.06 / 0.15 / 0.30** |
| --- | --- | --- | --- |
| w1 | 22.00 21.98 21.75 | 21.92 21.84 21.38 | **18.02 18.00 18.58** |
| w3 | 22.00 22.00 21.98 | 21.98 21.91 21.38 | **17.16 16.76 17.38** |
| w4 | 22.00 22.00 21.98 | 21.91 21.72 21.08 | **17.34 17.02 17.65** |
| w5 | 22.00 22.00 22.00 | 21.94 21.88 21.64 | **17.51 17.44 17.90** |
| w6 | 22.00 21.99 21.82 | 22.00 21.99 21.97 | **17.42 17.33 17.76** |

The mechanism is the hard shut-inlet thermal gate itself. `evaluate` writes
`theta = theta_room + tanh(d_aperture / 0.05) * (theta_raw - theta_room)`: it pins the pane plane
exactly and is back to the raw field by ~0.15 m (`tanh(3) = 0.995`), so the soft `windows_t`
residual is structurally zero on the pane and nothing pins the band beyond 5 cm. On ft6 and v7 the
raw field near the pane was ~22 C (an inherited warm blanket); the from-scratch network found the
other solution: a raw field of ~16.2 C at 0.06 m and ~16.8 C at 0.15 m (the 0.834 / 0.995 gate
factors invert to 16.2 / 16.8 C), i.e. the cold air the open window-2 jet entrains now reaches the
wall. Nothing in the objective forbids it: `L_windows_t` is 3.54e-5 with `w_windows_t` on its 2.0
floor (0.57 % of the objective), and its residual on a shut pane is zero after the gate.

Consequence for anyone reading the field: the shut-pane temperature is 22.00 C exactly at d = 0
and 16.8-18.0 C 6-30 cm away, i.e. the 5 cm gate is carrying a 5-6 C step. It is an artefact of
the boundary treatment meeting a solution that put cold air there, not a pane BC violation (the
pane value is exact). Whether a 16.8 C band 15 cm in front of a shut window is acceptable is a
modelling decision; it is flagged here because the from-scratch run is the first checkpoint where
the band is not warm, so the earlier thermal numbers were flattered by the warm-start lineage.

### R5 — Thermal aggregates: A14 drifted below the floor again, A5 left its band, the wall band improved

| quantity | ft4 (16k) | ft5_calib | ft6_calib | **fresh** | v7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A14 audit (mu 0.5, 0 / 0.5) | 0.1659 | 0.1577 | 0.1444 | **0.1402** | 0.1757 |
| A14 independent | 0.1783 | 0.1703 | 0.1561 | **0.1521** | 0.1865 |
| A14 trajectory this run | — | — | — | **0.1173 / 0.1272 / 0.1333 / 0.1384 / 0.1406 / 0.1402** (6k..36k) | — |
| cold jet 16/22 C: rms from room (theta) | 0.0705 | 0.0672 | 0.0607 | **0.0602** | 0.0757 |
| cold jet 16/22 C: window-aperture rms (C) | 0.1105 | 0.1007 | 0.1259 | **0.1044** | 0.0620 |
| cold jet 16/22 C: wall-band rms / max (C) | 0.0679 / 0.76 | 0.0650 / 0.73 | 0.1611 / 1.28 | **0.1111 / 0.84** | 0.0660 |
| cold jet 10/25 C: wall-band rms (C) | 0.1702 | 0.1625 | 0.4034 | **0.2773** | 0.1650 |
| window BC rms sweep (mu 0.01..1.0, C) | 0.295-0.334 | 0.2329-0.2802 | 0.2914-0.3101 | **0.242-0.392** | 0.137-0.219 |
| low-mu aperture rms (mu 0.01, C) | 0.3335 | 0.2735 | 0.3037 | **0.3217** | 0.1535 |
| isothermal max abs `theta - theta_room` | 0.0 | 0.0 | 0.0 | **0.0** | 0.0 |
| max principle violation (all 8 scenarios) | 0.0 | 0.0 | 0.0 | **0.0** | 0.0 |
| A11 / A12 | 0.0 | 0.0 | 0.0 | **0.0** | 0.0 |

The bounds, isothermal exactness and structural gates stay exact in all eight scenarios; T stays
in [16.03, 27.97] on the cold/hot pairs and [10.07, 39.93] on the 10/25 and 40/25 pairs. Within the fresh
run: the wall band improved 0.161 -> 0.111 C against ft6 (still 1.7x ft5 and v7), the aperture rms
improved 0.126 -> 0.104, but the window-BC sweep got worse at the high-mu end (mu 1.0: 0.392 C
against ft6 0.291, ft5 0.259, v7 0.219). A14 is the fourth consecutive v11 checkpoint below
0.146: 0.1659 (ft4 16k) -> 0.1577 (ft5) -> 0.1444 (ft6) -> 0.1402 (fresh) as A4 fell 0.5466 ->
0.4471 -> 0.4414 -> 0.2935 — the v11 lineage has been trading thermal separation for divergence
throughout, and this run is the far end of that trade.

**A5 wall slope** (log-log slope of \|u\| against wall distance over 0.05-0.12 m at mu 0.7 all
open) fell through the eval's [0.20, 0.60] band from below: 0.4121 (6k) -> 0.3020 (12k) -> 0.2825
(18k) -> 0.2501 (24k) -> 0.2471 (30k) -> **0.1926** (36k), against 0.31-0.34 for every earlier
checkpoint (ft4 0.3355, ft5 0.3101, ft6 0.3065, v7 0.3088). The band's floor dates from the v8
calibration (script comment: "v8 0.31-0.32"); a smaller exponent means the velocity profile in
that band is flatter, consistent with the wall/interior ratio falling to 0.502 and the peak speed
rising to 18.4 m/s. The eval therefore exits 1 with `A5 wall slope` alongside the standing `A13
buoyancy delta w m/s` (-9.4e-5 m/s; the vertical-structure probe reads w_warm +0.0007 / w_cool
-0.0252 m/s, diff 0.0260, against ft6's +0.0195 and v7's +0.0049 — more vertical warmth
structure than either, but the ring probe A13 is still flat).

### R6 — Loss shares and the energy closure on the fresh field

Shares are `w_k L_k / sum_j w_j L_j` recomputed from the same CSV row (step 36 000: recomputed
total 1.24199e-2 against the row's 1.24349e-2):

| term | ft6_calib 4k share | **fresh 36k share** | fresh raw `L` | fresh weight (floor) |
| --- | ---: | ---: | ---: | ---: |
| continuity | 45.5 % | **31.2 %** | 1.9357e-3 | 2.000 (floor 2.0) |
| windows | 8.7 % | **21.5 %** | 1.3340e-3 | 2.000 (floor 2.0) |
| slab_flux | 5.3 % | **13.7 %** | 1.5856e-3 | 1.076 |
| momentum_y | 8.8 % | **12.1 %** | 1.6372e-3 | 0.917 |
| flux | 0.7 % | **11.6 %** | 4.9866e-4 | 2.891 (floor 0.75) |
| door_flux | 1.8 % | **4.5 %** | 4.4165e-4 | 1.264 |
| energy | 24.6 % | **2.5 %** | 3.3647e-4 | 0.922 (floor 0.5) |
| doors | 0.6 % | 0.9 % | 1.3669e-4 | 0.788 |
| momentum_x | 0.9 % | 0.9 % | 1.3205e-4 | 0.806 |
| windows_t | 2.0 % | 0.6 % | 3.5377e-5 | 2.000 (floor 2.0) |
| momentum_z | 0.4 % | 0.4 % | 3.5879e-5 | 1.500 (floor 1.5) |
| walls_t | 0.7 % | 0.2 % | 4.1700e-5 | 0.571 |

The energy term's share swung: 6.1 % at 6k, 3.2 % at 12k, 3.8 % at 24k, **24.6 % at 30k** (with
`w_energy` 1.67 -> 1.52 -> 3.16) and 2.5 % at 36k (`w_energy` 0.922) — the balancer let the term
move freely inside 0.5-3.2, no floor ever bound it. `w_continuity`, `w_windows`, `w_windows_t` and
`w_momentum_z` sit on their floors throughout; `L_continuity` came down 6.18e-1 (step 1) ->
7.68e-3 (12k) -> 2.67e-3 (24k) -> 1.94e-3 (36k). The window term's share is high at 36k because
`L_windows` (1.33e-3) is on a 2.0 floor, not because its residual is stuck: it fell from 2.43e-1
(step 1) to 2.71e-3 (12k) and 1.39e-3 (24k).

Closure probe on this field under the HEAD constants (`.hermes/scratch/probe_fresh_terms.log`):

| quantity at the lobe line | value |
| --- | --- |
| `alpha_eff` at 0.15 / 0.30 / 0.60 / 1.0 / 1.5 / 2.0 m from a shut pane | 7.4e-6 / 1.4e-5 / 1.8-2.9e-5 / 2.5-6.6e-5 / 3.3e-5-1.2e-4 / 3.6e-5-1.4e-4 |
| transport scale on the shut rows | 0.20 (5x residual, 25x squared ceiling) from 0.15 to 0.60 m; 0.20-0.23 at 1.0-2.0 m where the air is still slow; 0.41-0.81 only at w1 (0.45-0.98 m/s); jet rows 1.00 |
| `R_energy` at the 30 shut-window points | \|R\| 8.5e-4 .. 3.6e-2, mean R^2 **2.04e-4** against the interior sample's own `L_energy` 8.62e-5 in the same state (the lobe carries ~2.4x the state's mean level) |
| interior sample, `window2_only_mu0.8` (1 200 pts, seed 0) | 78.2 % of points below 0.1 m/s carrying **44.5 %** of `L_energy` (mean R^2 4.91e-5); the 0.5-1.0 m/s band 17.3 % |
| interior sample, `all_open_mu0.3` | 60.7 % below 0.1 m/s carrying 9.0 %; 0.5-1.0 m/s band 31.0 % |

The wall damping is why the closure is weakest where the cold pocket sits: `alpha_eff` at 0.15 m
from a pane is 7.4e-6, five times below the room-interior 3.7e-5 the 0.02 floor gives at a
standstill (`l_m` grows with the wall distance), so the energy equation has the least diffusion
exactly in the band the fresh run put 16.8-18.0 C into. The sampler does see the stagnant air
(78 % of the sample is below 0.1 m/s in that state), so this is not a sampling-blind term.

### R7 — Mechanics: the plan's command ran unmodified, 13.01 h, 0 warnings

`--tag rans_v11_fresh --device mps --no-terminal-images --audit-every 6000`: 3 x 12 000 = 36 000
rows, 3 stage lines (`12 keys`), 6 audits at 6 000 .. 36 000, **0 RAR lines, 0 WARNING, 0 ERROR**
(against ft6's one `--max-iters` notice). `run_config.json` is the shipped default ladder (`lr
3e-4`, `lr_stage1 8e-4`, `lr_stage3 8e-5`, stages 12 000 each, `fourier_scales [1.0, 2.0]`,
`max_iters 0`, `warm_start ""`); `model_final.pth` carries `stage_index 3`, iteration 36 000,
`fourier_scales (1.0, 2.0)`; `model_stage1/2/3.pth` exist at 12 000 / 24 000 / 36 000;
`model_latest.pth` is the 20 000 snapshot; `loss_history.csv` has the 75 rows `plot_every 500`
gives; 7 progress figures and 3 `.vtu` (+ `flow.pvd`) were written on cadence. Wall clock 13.014 h
(0.9015 / 1.5013 / 1.5010 s/step) against the recommendation's 13.2-14.0 h budget and the plan's
2026-12-23 extrapolation (12.26 h at 0.833/1.422/1.424); the machine ran the fine stages at the
1.50 s/step seen in ft5/ft6. Step 200 thermal health: `theta_std_noniso 0.0633` (gate >= 0.002),
`theta_response_cold_hot 0.600`.

---

## Recommendation: keep `rans_v11_fresh` as the serving checkpoint; do not launch another same-objective fine-tune

**No — not a full fine-tune from this checkpoint with the present objective.** Three measured
reasons:

1. **The axis a fine-tune would press has already been pressed to the wall, and the axis that is
   failing does not respond to it.** The airflow goal is met with margin (A4 0.2935 against 0.40;
   FD 0.2991 against v7's 0.4362) and the run is still descending, so more steps would buy a
   few hundredths of A4. Meanwhile A14 has fallen monotonically through the v11 lineage as A4 fell
   (0.1659 -> 0.1577 -> 0.1444 -> 0.1402 for A4 0.547 -> 0.447 -> 0.441 -> 0.294), A5 has left its
   band from below, and the near-pane band is cold. A warm restart at 2x the rate with the same
   loss is the same trade again, and it costs 6.7 h (`--fine-only` 16 000 steps at 1.50 s/step) —
   or 1.7 h for a 4 000-step screen that would not answer the question either.
2. **The lobe target it would chase is not a v11 defect.** The reference v7 at 48 000 steps reads
   16.33-21.57 C at 1.0-2.0 m in front of the shut windows (2 of 15 rows >= 19.5), so the >= 20.5 C
   goal in the recommendation has never been met by any checkpoint of this family, v7 included.
   Until a reference (CFD or measurement) says what the steady temperature in front of a shut
   window should be for this room with one 18 C jet and adiabatic walls, a fine-tune towards
   >= 20.5 C is chasing a number with no evidence behind it.
3. **The genuine new defect is structural, not a training shortfall.** The 16.8-18.0 C band at
   0.06-0.30 m from shut panes (against 21.7-22.0 for ft6 and 22.0 for v7) is the equilibrium the
   present objective and the 0.05 m hard thermal gate select when a network starts from scratch;
   it is at the optimum, so 6.7 h of gradient descent at a reset rate will not remove it.
   `windows_t` is structurally zero on the shut pane after the gate and carries 0.6 % of the
   objective.

What to do instead, in order:

| step | what | cost | why |
| --- | --- | --- | --- |
| 1 | adopt `outputs/2026-12-25/rans_v11_fresh/model_final.pth` as the airflow checkpoint (scalar backbone, digital twin flow) | 0 | it is the best flow checkpoint of the family on every gate (A4, FD, single-window, leak, delivery, sharpest jet lines) |
| 2 | decide whether the near-pane band matters for the twin (a 5 C step 6 cm in front of a shut window); if yes, screen a lever | 1.7 h | the only measured thermal regression of this run, and it sits where a scalar sensor near a window would feel it |
| 3 | if the shut-window line matters at all, get a physical reference before spending more compute on it | — | v7 itself fails the bar; the family has no reference |

If step 2 is taken, the screen is one 4 000-step warm start from this checkpoint
(`--fine-only --max-iters 4000 --warm-start outputs/2026-12-25/rans_v11_fresh/model_final.pth
--audit-every 2000 --tag <tag>`, 1.7 h at 1.50 s/step, the same shape as ft5_calib and ft6_calib),
one lever per screen, read on the same three probes as this report. The two measured candidates:

- **The thermal-gate ramp width, `INLET_THERMAL_DELTA_M` 0.05 -> 0.5 m.** The gate is
  `theta_room + tanh(d/0.05) (theta_raw - theta_room)`; at 0.05 m a raw 16.2 C field reads 17.2 C
  at 0.06 m, 16.8 C at 0.15 m and 16.9 C at 0.30 m (the measured hole). At 0.5 m the same raw
  field would read 20.6 / 19.4 / 19.4 C at 0.06 / 0.15 / 0.30 m — the pin reaches 0.3-0.5 m into
  the room along a shut pane, at the cost of a 0.5 m artificial boundary layer rather than 0.05 m.
  One number, revertible, no flow impact (the gate acts on `theta` only), and it changes the BC
  treatment the twin would carry, so it is the user's call.
- **The energy closure's wall damping.** `alpha_eff` at 0.15 m from a wall is 7.4e-6 against
  3.7e-5 in the room interior: the mixing length `l_m` grows with the wall distance, so the
  closure is weakest in the band the cold pocket occupies. A floor on `l_m` (or on `alpha_eff`) in
  the stagnant near-wall band would give the energy residual authority there; it is a physics
  change to the closure and needs the same probe before and after.

If a fine-tune is launched anyway, the watch list, in order, 4 000-step screen or 16 000-step run:

1. **A5 wall slope** at every audit — it went 0.2471 -> 0.1926 in the last 6 000 steps of this run;
   stop if it falls below 0.15 or the peak speed at `all_open_mu1.0` passes 20 m/s.
2. **The near-pane band**, `probe_ft5_lobes.py` at `0.06-0.30 m` on the shut rows: the screen must
   move it above 20 C or the lever is wrong.
3. **A14 audit**: 0.1402 now; a screen that pushes it below 0.135 is washing the field out.
4. **Audit A4**: floor 0.29; stop if a 4 000-step screen ends above 0.32 (the airflow is the
   asset being spent).
5. **Open w2 line 0.15-2.0 m** (16.08-17.14 now): stop if it passes 17.5 C.

---

## Limits of this evaluation

- No measurement or CFD reference exists for this room: every number is internal consistency or a
  comparison with earlier runs. A checkpoint that passes is admissible, not validated.
- Loss levels are not comparable with ft5 or ft6 (`L_energy` is on a third closure, and the
  Fourier band changed the flow regularisation); shares are within-row quantities. `L_flux`,
  `L_slab_flux`, `L_door_flux` and `L_windows` have the same definitions as before but different
  weights.
- The lobe probe is a line at z = 1.5911 m through the window centres, not a volume average; a
  cold pocket at another z or between the windows is not in those numbers (the progress figure at
  z = 1.56 m is the only visual). The v7 probe ran the v7 trainer at `9027706` in a scratch
  worktree on the same 48 points and the same states; the v7 model's `theta` has no hard
  shut-inlet gate (its shut panes were held by the soft `windows_t` target), so the near-pane row
  compares two boundary treatments as well as two training histories.
- A5's calibrated band [0.20, 0.60] dates from the v8 run (0.31-0.32); its floor is a calibration
  choice, not a physics law. The finding is the departure, not proof of a defect.
- A13 fails in every run of this family (v7 -7.7e-6, ft5 1.5e-4, ft6 2.1e-4, fresh -9.4e-5 m/s
  against > 0.02 m/s); the vertical-structure probe is the informative one and it reads more warm/cool
  separation than v7 or ft6.
- The interior attribution is one mu row per state (1 200 points, seed 0), not the training batch;
  `L_energy` there is a single-row mean, smaller than the logged 8-row `L_energy`.
- The 0.05 m thermal gate means the shut-pane temperature is exact at d = 0 by construction; the
  probe's 0.06 m value is the first point outside the pinned plane and reflects the raw field
  through a 0.834 blend factor.

## Artefact index

| path | what |
| --- | --- |
| `outputs/2026-12-25/rans_v11_fresh/` | the synced run (see Provenance) |
| `outputs/evals/2026-12-25_rans_v11_fresh/{model_final_eval.json,summary.csv}` | the sweep (22 checks, 17 pass, 2 fail, 3 structural) |
| `outputs/evals/2026-12-25_rans_v11_fresh/*.vtu` | the 12 exported snapshots (`--export`) |
| `.hermes/scratch/eval_rans_v11_fresh.log` | the sweep console output |
| `.hermes/scratch/probe_fresh_lobes.log`, `.hermes/scratch/probe_ft6_lobes_recheck.log`, `.hermes/scratch/probe_v7_lobes.log` | the shut-pane line probe on this checkpoint, on ft6_calib (recheck), and on the v7 reference |
| `.hermes/scratch/probe_v7_lobes.py` | the v7 probe script (ran inside a scratch `git worktree` at `9027706` against the v7 trainer's 12-column `evaluate`) |
| `.hermes/scratch/probe_ft6_calib_terms.py`, `.hermes/scratch/probe_fresh_terms.log` | the closure probe: alpha, transport scale, `R_energy` at the lobe line and the speed-band attribution of `L_energy` |
| `.hermes/plans/2026-12-25_194743-v11-fresh-36k-from-scratch.md` | the plan for the three pre-launch commits and this run, with its Execution status section |
| `recommendations_for_fresh_14_hour_from_scratch_run_plan.md` | the recommendation that set the three levers and the final goals quoted above |
| `docs/EVAL_2026-12-25_RANS_V11_FT6_CALIB.md` | the ft6 report (the last warm-start screen) |
| `docs/EVAL_2026-12-25_RANS_V11_FT4_FULL_RUN.md` | the ft4 16 000-step report (the warm-start baseline) |
| `docs/EVAL_2026-12-22_RANS_FINETUNE_5.md` | the v7 report (the reference) |
