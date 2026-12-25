# Evaluation of `rans_v11_calib` (v11 steady, 3 x 2 000-step calibration)

Prepared 2026-12-23 22:30 CET from the run directory in this checkout. No local process was
running; the directory was written on another checkout
(`/Users/wb/Documents/Personal/experiments/dt_pinn_training/outputs/2026-12-23/rans_v11_calib`),
`device=mps`, `torch.float32`, `data_free=True`, started 19:27:37 and finished 21:30:34 (2.05 h
wall for 6 000 steps). The copy is current: the newest `launch.log` line (21:30:34) matches the
file mtime (21:30).

## Provenance

| item | value |
| --- | --- |
| run tag / directory | `outputs/2026-12-23/rans_v11_calib` |
| trainer | `training/train_rans_temperature.py`, HEAD `b3f20ae` (trainer landed in `4cbe96d`) |
| architecture | `fourier_mlp_v11_steady_msrff`, 636 169 trainable parameters, 11 inputs |
| schedule actually run | `--max-iters 2000` -> 3 x 2 000 = **6 000** steps (WARNING in the log) |
| schedule configured | coarse 12 000 (lr 8e-4) + fine 12 000 (lr 3e-4) + fine polish 12 000 (lr 8e-5) = 36 000 |
| grid | 192x128x64, cache `distance_grids_v3_192x128x64.npz` |
| batch / points | `batch_mu 8`, 8 800 interior, 6 400 per window, 3 200 per door, 256 per slab, `interior_chunks 1` |
| RAR | `rar_every 1000`, stages 2-3, 1 320 anchors refreshed at 2000 / 3000 / 4000 / 5000 |
| artefacts | `run_config.json`, `geometry_manifest.json`, `conditions_initial.png`, `domain_and_samples.png`, `loss.png`, `loss_history.csv` (15 rows), 4 checkpoints, `progress/iter_005000.png`, `audit.json` == `audit_006000.json` (byte-identical) |
| missing by cadence | no `.vtu` (`inference_every 10 000`) and no mid-run audit (`audit_every 10 000`) — both > 6 000 steps |
| measured cost | 0.833 s/step (stage 1 coarse), 1.425 s/step (stage 2 fine), 1.428 s/step (stage 3 fine) |
| projected 36 000 steps | **12.3 h** on the machine that wrote this log; **28.1 h** on this 32 GB M1 Pro at the v11 benchmark (1.97 / 3.30 / 3.15 s/step) |

**Data-free statement.** No measurement or CFD reference exists for this room in this
repository; everything below is internal consistency, a physics limit, or a comparison with the
earlier runs of this project (`rans_v10_calib`, `rans_finetune_6`, `rans_dynamic_1` (v9), the v8
finetune chain).

**Method.** The 6 000-step audit numbers are the run's own `audit.json`. No audit was written at
2 000 or 4 000 steps, so those two columns were **recomputed locally on CPU** by calling the
trainer's own `audit_field` on `model_stage1.pth` and `model_stage2.pth` (same grid, same
`SNAPSHOT_PARAMS`, same seeds), and are marked "recomputed" wherever they appear. The stage loss
trends come from `launch.log` at its 10-step cadence (200 rows per stage), not from the 15-row
`loss_history.csv`. Checkpoint payload: `model_arch = fourier_mlp_v11_steady_msrff`, `iteration 6000`,
`stage_index 3`, `stage_step 0`, `model_final.pth` present.

---

## Verdict

**GO for the real 3 x 12 000 run, with one stop/go gate at the 10 000-step audit (A4).** The
calibration is a clear step up on every predecessor and shows none of the v9/v10 failure modes
(no causal-floor deadlock, no transient collapse, no collapse at all): the structural gates are
exact, the mass budget is within 1.7 %, the loss falls ~10x inside stage 1 then plateaus at the
cosine end, and the fields drawn at iteration 5 000 are physically coherent. It does **not** yet
pass the v11 sanity ladder, because the divergence gate (`A4 <= 1.0`) is 1.5x over its bar —
2.6x the top of the converged 0.4-0.6 band — and it stopped falling in stage 3.

| gate | stage 1 (2 000) | stage 2 (4 000) | final (6 000) | bar | verdict |
| --- | --- | --- | --- | --- | --- |
| A4_divergence_ratio | 1.758 (recomputed) | 1.551 (recomputed) | 1.543 | <= 1.0, v8 band 0.4-0.6 | **FAIL** |
| A9_door_throughflow_ratio | 0.970 (recomputed) | 0.967 (recomputed) | 0.939 | 0.95-1.05 | **marginal FAIL** |
| A1_flux_ratio | 1.012 (recomputed) | 1.032 (recomputed) | 1.017 | 0.95-1.05 | pass |
| A2/A3/A11/A12 | - | - | 0.0 exactly | exactly 0 | pass |
| A10_monotone (worst slope) | - | - | 1.0 (0.218) | 1.0 | pass |
| stage 1 terms down > 5x | - | - | continuity 8.3x, windows 6.8x, windows_t 5.1x, slab 5.4x, flux 21x, door_flux 203x | > 5x | pass (momentum rose, see R9) |

The full run writes an audit every 10 000 steps (10k / 20k / 30k / 36k), so the trajectory this
calibration could not show comes for free. **Stop rule: if `A4_divergence_ratio` at 10 000 steps
is not <= 1.0 and falling, stop the run and report instead of spending the remaining ~22 h.**
The remedy then is measured, not guessed — see "Launching the real run".

### Full audit written at 6 000 steps (`audit.json`)

| A | value | reading |
| --- | --- | --- |
| A1_flux_ratio | 1.0174 | door outflow / window inflow, +1.7 % |
| A1_door0_ratio / A1_door1_ratio | 0.5435 / 0.4738 | both doors exhausting, sum 1.017 |
| A2_sealed_mask_mean / mean speed / max speed | 0.0 / 0.0 / 0.0 | closed panes exactly still |
| A3_quiescent_max_speed | 0.0 | all windows shut -> exactly zero |
| A4_divergence_ratio | 1.5428 | **the failure** (R1) |
| A5_wall_slope | 0.4415 | between v8 0.32 and v10 calib 0.67 |
| A6_sensitivity_mean / min | 0.4938 / 0.4722 | every window parameter moves the field |
| A7_jet_ratio_mean / min | 0.9253 / 0.9041 | window speed 7-10 % under the imposed profile |
| A8_door0_share / door1_share / spread | 0.5283 / 0.4717 / 0.0139 | symmetric split, stable |
| A9_door_throughflow_ratio | 0.9390 | **6.1 % short of imposed** (R2) |
| A10_monotone / worst_slope | 1.0 / 0.2183 | discharge rises with every mu |
| A11_thermal_bounds_violation | 0.0 | maximum principle holds exactly |
| A12_isothermal_drift / theta_dev | 0.0 / 0.0 | isothermal field exactly isothermal |
| A13_buoyancy_delta_w_ms | 6.2e-5 | sign present, magnitude negligible (R3) |
| A14_thermal_response | 0.1360 | under-response vs v8 0.240 (R4) |

---

## Findings

### R1 — Divergence is the one hard failure, and it has stopped falling

`A4_divergence_ratio = mean|div u~| / mean|u~|` at mu = 0.7 over interior fluid points reads
1.758 -> 1.551 -> 1.543 at 2 000 / 4 000 / 6 000 steps. It fell 12 % in stage 2 and 0.5 % in stage
3. The v8/v10 air family reaches 0.39-0.46 after roughly 48 000 finetune steps (12.7 -> 0.74 ->
0.57 -> 0.46 -> 0.40 over the chain); v9 read 4.34 at 10 000; v10's own calibration read 2.39 at
442 steps. So v11 at 6 000 steps from scratch is 1.6x lower than the v10 calibration's number
(at 13x the steps), 2.6x above the top of the 0.4-0.6 band and 3.9x above `rans_finetune_6`'s
0.39.

This is the whole reason the calibration cannot be called "passed": the other audit numbers are
either exact or close to band, A9 (0.939) being the marginal one. It is not however a flatlined
term: the continuity loss fell 8.3x inside stage 1 (0.057 -> 0.0069 median) before flattening,
and it still holds 35 % of the weighted objective at 6 000 (down from 56 % of a windows-dominated
objective at 2 000).

### R2 — Door throughflow is 6 % short of the imposed condition and drifting down

`A9_door_throughflow_ratio` (measured door outflow divided by the inflow the window boundary
condition *imposes*, not the measured one) reads 0.970 -> 0.967 -> 0.939. A1 of 1.017 says the
flow that *does* enter leaves through the doors; A9 of 0.939 says the windows deliver 6.1 % less
than prescribed. Compare A7 (`jet_ratio_mean` 0.925, min 0.904): the window normal speed is 7-10 %
under the imposed profile at mu = 0.5, consistent with A9. That pair was 0.982 / 0.974 on
`rans_finetune_6` and 0.783 / 0.683 on v10's calibration, so v11 sits between them and near the
bar.
Watch both at 10k; if A9 keeps falling while A1 stays at 1.0 the windows are under-delivering and
the door flux residual is being satisfied by the wrong split.

### R3 — Buoyancy is still effectively absent from the velocity field

`A13_buoyancy_delta_w_ms = 6.2e-5 m/s` (mean w_hot - w_cold in the window_2 jet at mu = 0.08
between theta_in 1.0 and 0.0). Recomputed values at 2 000 / 4 000: -1e-4 / -3e-4 m/s. A buoyant
plume at that speed corner should differ by O(0.05-0.2) m/s. This is not new: `rans_finetune_6`
reads -2e-6 and v10's calibration -0.0159 (wrong sign, still negligible). The `buoyancy_vel` head
is trained from zero and has not acquired a thermal-velocity coupling. Consequence for the scalar
handoff: the room's temperature field moves air only through the momentum equations, not through
the learned buoyant branch, so the 0.08 corner's mixing is likely under-predicted in a way no
audit currently gates on. Inherited, not a regression — but it should be a named limitation.

### R4 — Thermal response amplitude is lower than the v8 family

`A14_thermal_response = 0.136` (RMS(theta - theta_room) at mu = 0.5, theta_in 0, theta_room 0.5);
0.109 -> 0.128 -> 0.136 across the three checkpoints, so it is still growing slowly. Reference:
`rans_finetune_6` 0.240, v10 calibration 0.093. The trend is right and the bounds gate
(`A11 = 0.0`, maximum principle) is exact, so this is amplitude, not admissibility. It should
rise with more steps; if it is still ~0.14 at 10 000 it means the temperature field is
under-response, not under-trained.

### R5 — Stage 3 is flat, and that is the schedule, not a stall

The calibration ran each stage at 2 000 steps, which compressed the intended 12 000-step cosine
into a sixth: lr reached its 5 % floor (4e-6) inside the calibration's stage 3. Per-term first-5
vs last-5 medians of the 10-step log:

| stage | total | cont | win | wint | flux | slab | dflux | momy | en |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.6487 -> 0.0786 | 8.3x | 6.8x | 5.1x | 21x | 5.4x | 203x | 0.02x (rose 52x) | 0.03x (rose 32x) |
| 2 | 0.0751 -> 0.0621 | 1.5x | 1.8x | 2.3x | 1.7x | 0.93x | 2.7x | 1.04x | 2.8x |
| 3 | 0.0506 -> 0.0655 | 1.08x | 0.98x | 1.8x | 2.5x | 1.3x | 1.4x | 1.00x | 0.67x |

(ratios > 1 are reductions; `< 1` are rises). Stage 3 total ends slightly above where it
started because `L_energy` spiked on the last logged row, not because of a trend. In the real
run each stage has 6x the steps at the same top lr, so stage 3 in particular will look different;
do not read this plateau as a converged run.

### R6 — Two of the three largest terms are held at their balancer floors; measured, not changed

Weighted shares of the objective (`w_k L_k / sum_j w_j L_j`, from `loss_history.csv`):

| iteration | continuity | windows | windows_t | energy | slab_flux | momentum_y |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 19.3 % | 51.3 % | 10.4 % | <1 % | 2.8 % | 5.2 % |
| 2 000 | 15.4 % | 56.4 % | 15.3 % | 2.1 % | 5.0 % | 2.0 % |
| 4 000 | 44.7 % | 35.3 % | 7.8 % | 1.6 % | 3.9 % | 3.6 % |
| 6 000 | 35.0 % | 27.1 % | 12.7 % | 14.2 % | 4.1 % | 2.4 % |

Balancer weights across the 15 CSV rows: `w_windows` constant at its floor 2.0 in 15/15 rows,
`w_momentum_z` constant at its floor 1.5 in 15/15, `w_continuity` at its floor 2.0 in 14/15 (one
row 2.415), `w_windows_t` at its floor 2.0 in 13/15. The other eight keys move freely
(`w_energy` 0.5-2.21, `w_momentum_y` 0.5-6.31, `w_doors` 0.25-1.32, `w_walls_t` 0.25-3.69,
`w_flux` 0.75-2.23, `w_slab_flux` 0.75-1.19, `w_door_flux` 0.25-1.33, `w_momentum_x` 0.5-1.0).

The recorded v11 verdict says: change the floors only if the continuity share exceeds 50 % while
A4 is flat. Measured share is 35 %, so **no floor change is proposed**; the record stands. The
fact to carry forward is that the balancer has no downward freedom on the two biggest terms, so
if A4 stays flat at 10 000 the floor is the first thing to re-measure, not re-tune blind.

### R7 — Momentum residuals rise from a near-zero start, and that is now the designed behaviour

Stage 1 medians: momy 4.0e-5 -> 2.1e-3, momx 2.4e-6 -> 2.1e-4, momz 9.3e-6 -> 5.5e-5, energy
3.1e-5 -> 9.9e-4 — all rises of 10-60x. This is the consequence of deleting the potential-flow IC
and the velocity head's zero init in `4cbe96d`: with no physics at step 0 the head starts at the
default Linear init, the residuals start near zero and wake up as the head trains. Absolute
levels stay small (momy 2.6e-3, momx 3.0e-4, momz 8.4e-5, energy 1.0e-3 at 6 000). A future
reader comparing `rans_v11_calib` with a v9/v10 log will see "momentum went up 50x" — it is not a
regression and must not be read as one.

### R8 — The calibration is below both artifact cadences, so it produced neither a `.vtu` nor a mid-run audit

`inference_every = 10 000` and `audit_every = 10 000` against 6 000 steps: the directory has one
progress figure (`iter_005000.png`), no `inference/` directory, and exactly one audit (the final
one, written as both `audit.json` and `audit_006000.json`, byte-identical). The 2 000 and 4 000
columns above were therefore recomputed locally. The full run clears both cadences four times
over — its first audit is the decision point named in the verdict.

### R9 — Residue of the removed IC in the tree (asked about separately, not yet edited)

`training/train_rans_temperature.py:3502` (`slab_flux_residual` docstring) still carries the
clause "(v9: no start-up ramp -- the potential IC carries the full inflow at t = 0+)", naming a
basis that was deleted in `4cbe96d`. `.hermes/scratch/debug_node.py` and
`.hermes/scratch/compare_basis.py` still `from training import potential_flow`. Both are
gitignored scratch and will fail if run; neither is imported by any test or trainer. No other
survivor: the whole-tree sweep for `potential_basis` / `potential_velocity` / `u_pot` finds only
the two docstring mentions that explain what was removed.

### R10 — Field readings at iteration 5 000 (progress figure)

`progress/iter_005000.png`, z = 1.56 m, fixed 0-6 m/s speed scale, three steady scenarios:

| scenario | speed mean | speed max | T mean |
| --- | --- | --- | --- |
| all-open, mu 0.30 | 0.340 m/s | 5.77 m/s | 21.07 C (inlet 16, room 22) |
| window 2 only, 0.80 | 0.152 m/s | 2.96 m/s | 21.67 C |
| low-speed buoyant, 0.08 | 0.097 m/s | 1.89 m/s | 25.66 C (inlet 13, room 28) |

Cold plumes hang under the window row and descend, the doors draw down, the speed fields are
streamer-like rather than blocky, and the three scenario means scale with the opening vector
(0.340 / 0.152 / 0.097). The 0.08 scenario's mean temperature of 25.66 C sits nearer the 28 C
room than the 13 C inlet, which is the low-flow, low-mixing picture R3 warns about: the jet is
cold but the room barely mixes. A10 monotone = 1.0 and its worst ladder slope 0.218 say the
parameter response is monotone everywhere it was swept.

---

## Comparison with the predecessors

| metric | v9 (10k) | v10 calib (442) | **v11 calib (6 000)** | v8/v10 finetune_6 (10k, ~48k chain) |
| --- | --- | --- | --- | --- |
| A4 divergence | 4.34 | 2.39 | **1.54** | 0.39 |
| A1 flux | - | 0.956 | **1.017** | 0.991 |
| A9 door throughflow | - | 0.747 | **0.939** | 0.971 |
| A7 jet ratio mean / min | - | 0.783 / 0.683 | **0.925 / 0.904** | 0.982 / 0.974 |
| A5 wall slope | - | 0.665 | **0.442** | 0.324 |
| A10 monotone / worst slope | - | 1.0 / 0.177 | **1.0 / 0.218** | 1.0 / 0.237 |
| A13 buoyancy delta w (m/s) | - | -0.0159 | **6e-5** | -2e-6 |
| A14 thermal response | - | 0.093 | **0.136** | 0.240 |
| A15 transient collapse | - | 0.986 (collapsed) | n/a (steady) | 0.637 |
| outcome | failed A4 | failed: floor deadlock + steady degeneracy | all gates except A4/A9 | converged band |

The transient question that dominated v9 and v10 is gone with the steady formulation — A15 no
longer exists, and the "steady field" that was a degeneracy under a transient formulation is now
the intended solution. What replaced it as the deciding metric is A4 (and, marginally, A9).

---

## Code and test gate

- `pytest -q` at HEAD `b3f20ae` with the two uncommitted `show_image` edits present: **328 passed,
  3 321 warnings in 147.84 s**. Nothing in the suite touches this run's numbers.
- `ruff check --select E4,E7,E9,F` on `train_rans_temperature.py`, `train_scalars_pinn.py`,
  `scripts/show_image.py`, `tests/test_show_image.py`: **2 errors, both the pre-existing E402
  baseline in `train_scalars_pinn.py`** (its imports sit after the `sys.path` insert by design).
  `ruff format --check` clean.
- The calibration ran with the v11 code (`model_arch fourier_mlp_v11_steady_msrff` in the
  checkpoint, 636 169 parameters), so the checkpoint is evidence for the `4cbe96d` trainer.

---

## Launching the real run

Command (no `--max-iters`; a fresh tag; do not resume from this calibration, whose
`run_config.json` carries `max_iters 2000`):

```
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_full --device mps --no-terminal-images
```

- ETA: **12.3 h** on the machine that ran this calibration; **28.1 h** on this 32 GB M1 Pro at
  the measured v11 benchmark. Budget for one heavy process at a time.
- First checkpoint of no return: the audit at 10 000 steps. Expect `A4 <= 1.0` and falling,
  `A9` in 0.95-1.05, `A2/A3/A11/A12` exactly 0, and the 10-step medians of stage 1 down > 5x in
  continuity / windows / windows_t / flux / slab_flux / door_flux.
- If A4 fails at 10k, the measured levers in order are: (1) lengthen or warm-restart the stage
  — the trend was still descending when the cosine reached 0; (2) lower `floor_continuity` and
  `floor_windows` to 1.0 only once the continuity share is re-measured above 50 % (it is 35 % now
  — the v11 record forbids raising `floor_continuity`); (3) raise `batch_mu` 8 -> 16 (21.37 GB
  peak measured for v11 at batch 8, so 32 GB has headroom, but batch 16 is not yet measured).

## Limits of this evaluation

- 2 000 and 4 000-step audit numbers are CPU recomputations, not the run's own; they used the
  trainer's own `audit_field` and the run's grid cache, and should match what the run would have
  written, but there is no in-run audit to cross-check them against.
- Only one progress figure and three steady scenarios exist, so "parameter response" is evidenced
  by A10's six ladders and by three scenarios, not by a field sweep. An audit at one fixed mu is
  blind to parameter-response failure outside the ternary; the full run's 10k/20k/30k questions
  on the same audit are not a sweep either. A `scripts/eval_field_sweep.py` pass on
  `model_final.pth` would close that if the verdict needs it.
- A13 (buoyancy) has no pass band in the audit; the reading above is a judgement against a
  physical expectation, not a gate the run failed.
- `A5_wall_slope = 0.442` sits between the v8 band (0.30-0.33) and v10's calibration (0.665). The
  record says nearer 1 is the better no-slip slope; no band is defined, so it is reported, not
  judged.
