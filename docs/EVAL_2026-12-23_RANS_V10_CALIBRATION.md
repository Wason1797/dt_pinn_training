# Evaluation of `rans_v10_calib` (v10 MS-RFF + SiLU, 4 x 2 000-step calibration)

Prepared 2026-12-23 14:15 CET from the synced copy of the run directory. The copy was written
~14:02 and its last log line is 14:00:07: the numbers below describe 6 710 of the 8 000 steps.
No local process is running; the directory was produced on the other checkout
(`/Users/wb/Documents/Personal/experiments/dt_pinn_training/outputs/2026-12-23/rans_v10_calib`),
`device=mps`, `torch.float32`, `data_free=True`, started 11:46:36.

The folder the request named (`rans_v10_calibb`) does not exist; the only calibration run is
`outputs/2026-12-23/rans_v10_calib`.

**Schedule actually run.** `max_iters = 2000` overrides every stage length
(`plan_stages`: `lengths = [cfg.max_iters] * 4`), so this is a **4 x 2 000 = 8 000-step**
calibration: 6 710 steps done (84 %), all of it with the committed v10 code at HEAD `a8ab6b2`.

| stage | window | steps started / done | clock | s/step | checkpoint |
| --- | --- | --- | --- | --- | --- |
| 1 | [0, 15] s, coarse | 2 000 / 2 000 | 11:47:11 - 12:17:53 | 0.92 | `model_stage1.pth` |
| 2 | [15, 75] s + replay, coarse | 2 000 / 2 000 | 12:17:55 - 12:49:03 | 0.93 | `model_stage2.pth` |
| 3 | [75, 300] s + replay, fine | 2 000 / 2 000 | 12:49:03 - 13:41:16 | 1.57 | `model_stage3.pth` |
| 4 | steady + replay, fine | 710 / 2 000 | 13:41:16 - 14:00:07 | 1.60 | none yet |

There is no `audit*.json` in the directory: `audit_every = 10 000` and the final audit runs only
after stage 4 finishes, which the copied run had not reached. The audit numbers quoted below were
produced here by calling the trainer's own `audit_field` on `model_stage1/2/3.pth` (same grid,
same `SNAPSHOT_PARAMS`, same seeds). This machine's 32 GB M1 Pro is ~2.6x slower on the same
code (bench 2.3-2.5 s/step coarse, 4.5-6.1 fine), so the full 20 000-step schedule projects to
**~6.6 h** on the calibration machine (7 360 + 3 720 + 6 280 + 6 400 s).

**Data-free statement.** No measurement or CFD reference exists for this room; everything below
is internal consistency, a physics limit, or a comparison with the v8/v9 runs of this project.

---

## Verdict

Your reading is right: **the calibration does not pass its gates, and the 20 000-step launch
should not be started with the current settings.** The v10 *code* is not the problem — the full
test suite passes (373 passed) and the benchmark showed the mechanics working — the problem is
the optimisation dynamics:

1. **The causal front never advances.** `min_w_causal` sits on the 0.15 floor in 43 % / 60 % /
   100 % / 97 % of the logged steps of stages 1-4, and `momentum_y` — the term that was supposed
   to drive the front — has weight 0.15 in the median of *every* stage. Instead of sequencing the
   time bins, the weighting has degenerated into a constant 0.15 on the late bins: the causal
   mechanism is now inert.
2. **The field stays essentially steady.** The velocity shape at 0.5-2 s is within 5 % of its
   300 s shape (`shape_distance` 0.056 / 0.040 / 0.048 at 1 s after stages 1/2/3; gate is
   >= 0.25 **and rising**), interior vorticity at 1 s is only 10-25 % above the irrotational
   potential IC (0.034-0.040 vs 0.031 /s), and the room-mean temperature at 10 s already equals
   its 300 s value (`A15_t10_to_t300_cooling_ratio` 1.03 / 1.06 / 0.98). The time column moves
   the start-up gates but the correction head does not evolve.
3. **The divergence is not controlled.** `A4_divergence_ratio` 2.45 (stage 1) -> 2.27 (stage 2)
   -> **2.85** (stage 3). Target band 0.4-0.6 (v8 `rans_finetune_6` reads 0.39 at 10 000 steps);
   v9 `rans_dynamic_1` read 4.34 at 10 000. So v10 is ~2x better than v9 on the same order of
   steps, ~6x away from the target, and it regressed in stage 3.
4. **The loss declines inside stages 2 and 3 only** (-37 % and -41 % of the logged median) and is
   flat in stage 1 (-9 %) and in the 710 stage-4 steps so far (-3 %). Continuity — the largest
   single term, 30-60 % of the weighted total and held at weight >= 2.0 by the balancer floor —
   barely moves within a stage (-11 % / -42 % / -37 % / -15 %).

A field that is steady in time satisfies the interior PDE at *late* times almost for free: with
the global log-time coordinate, `du/d(t~) = du/ds * ds/d(t~)` and `ds/d(t~)` falls from 0.030 at
s = 0 to 5e-4 at s = 1 (60x smaller). Combined with a flat 0.15 weight on the late bins, the
cheapest way to lower the loss is to make `u` time-independent and let the continuity term (which
is unweighted in time and carries the biggest weight) set the spatial field. That is exactly the
field the audit and the probe measure — a steady, ~2.5-divergent flow that only looks transient
through `g_c(s)` at the very start.

---

## What the run actually produced

### Stage-level loss (launch.log, every 10 steps; first 10 % vs last 10 % of the stage)

| stage | total first -> last | momentum_y | continuity | momentum_x | energy | doors | flux |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.619 -> 0.565 (-9 %) | 2.35e-2 -> 1.35e-2 (-43 %) | 0.225 -> 0.200 (-11 %) | -16 % | -18 % | +169 % | +672 % |
| 2 | 0.599 -> 0.379 (-37 %) | 2.00e-2 -> 1.04e-2 (-48 %) | 0.220 -> 0.128 (-42 %) | -22 % | -20 % | -46 % | +41 % |
| 3 | 0.907 -> 0.536 (-41 %) | 4.60e-2 -> 2.25e-2 (-51 %) | 0.325 -> 0.205 (-37 %) | -22 % | +25 % | -84 % | -44 % |
| 4 (710 steps) | 0.632 -> 0.613 (-3 %) | 4.10e-2 -> 2.30e-2 (-44 %) | 0.270 -> 0.230 (-15 %) | -16 % | -20 % | -70 % | +9 % |

`L_energy` is not a recovery: at iteration 1 it is 5.7e-6 (the isothermal initialisation makes it
vanish), it grows as the thermal field wakes up and settles at 1.5e-3 - 4e-3. Total loss ranges
0.16 - 3.07 inside every stage (the per-step mu draw moves the continuity term).

### Causal weights (per-term last-bin weight, logged every 10 steps)

| stage | minw floor rows | w momentum_x (min/med/max) | w momentum_y | w momentum_z | w energy |
| --- | --- | --- | --- | --- | --- |
| 1 | 85 / 200 | 0.26 / 0.62 / 0.77 | 0.15 / 0.19 / 0.46 | 0.94 / 0.97 / 0.98 | 0.73 / 0.88 / 1.00 |
| 2 | 120 / 200 | 0.26 / 0.56 / 0.76 | 0.15 / 0.15 / 0.57 | 0.87 / 0.94 / 0.95 | 0.15 / 0.36 / 0.92 |
| 3 | 200 / 200 | 0.18 / 0.30 / 0.50 | 0.15 / 0.15 / 0.15 | 0.21 / 0.71 / 0.85 | 0.15 / 0.27 / 0.55 |
| 4 | 69 / 71 | 0.15 / 0.25 / 0.35 | 0.15 / 0.15 / 0.15 | 0.61 / 0.76 / 0.91 | 0.21 / 0.40 / 0.59 |

`CAUSAL_LOSS_REF = 5e-3` with `M_pop = 16` gives a denominator of 0.080; the per-bin sum of the
four weighted terms is ~0.03-0.075 at these residual levels, so the exponent passes the floor
threshold after ~6-10 bins whatever the training does. The floor is now what the weights read,
and a floored weight has zero sensitivity to convergence: the front cannot advance even in
principle.

### Probe (`scripts/probe_v9_dynamics.py`, 2 000 fluid points, all speeds < 2 u_max)

| checkpoint | shape_distance 0 s / 1 s / 10 s | curl_rms 1 s (/s) | jet decay 1 s (m) | t = 0 curl (/s) |
| --- | --- | --- | --- | --- |
| stage 1 | 0.0708 / 0.0556 / 0.0232 | 0.0393 | 1.596 | 0.0313 |
| stage 2 | 0.0498 / 0.0401 / 0.0179 | 0.0337 | 1.582 | 0.0313 |
| stage 3 | 0.0623 / 0.0477 / 0.0174 | 0.0397 | 1.583 | 0.0313 |

Gate: `shape_distance` at 0.5-2 s > 0.25 and rising across stages. Measured: <= 0.056, falling.
`relative_distance` at 1 s is 0.080 / 0.047 / 0.048 — the amplitude departure is equally tiny.
The t = 0 value is identical in all three because t = 0 is the structural potential IC.

### Audit (trainer's `audit_field` on the three saved stage checkpoints)

| gate | stage 1 | stage 2 | stage 3 | v8 reference (`rans_finetune_6`, 10k) | v9 (`rans_dynamic_1`, 10k) |
| --- | --- | --- | --- | --- | --- |
| A4_divergence_ratio | 2.45 | 2.27 | 2.85 | 0.39 | 4.34 |
| A1_flux_ratio | 0.899 | 0.953 | 0.930 | 0.991 | - |
| A5_wall_slope | 0.649 | 0.642 | 0.656 | 0.324 | - |
| A7_jet_ratio_mean | 0.790 | 0.788 | 0.818 | - | - |
| A8_door_share_spread | 0.019 | 0.018 | 0.018 | - | - |
| A10_monotone / A10_worst_slope | 1.0 / 0.115 | 1.0 / 0.143 | 1.0 / 0.172 | - | - |
| A11 / A12 bounds & drift | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| A13_buoyancy_delta_w_ms | 0.0008 | -0.0012 | 0.0008 | - | - |
| A14_thermal_response | 0.093 | 0.100 | 0.103 | - | - |
| A15_t0_flux_ratio | 1.0025 | 1.0025 | 1.0025 | - | - |
| A15_t10_to_t300_cooling_ratio | 1.033 | 1.062 | 0.976 | - | - |

Readings: the structural gates hold (sealed 0, quiescent 0, temperature bounds, monotone
sensitivity, potential IC flux ratio 1.0025, wall slope 0.65 vs v8's 0.32 — closer to the
theoretical 1 is better). The mass budget is 5-10 % short (0.90-0.95 vs 0.99-1.01), the
divergence is 4-7x the target band and worst in stage 3, and the thermal response is a step: all
of the 300 s temperature change is already present at 10 s.

---

## Test suite verdict

`uv run pytest -q` on HEAD `a8ab6b2`: **373 passed, 3 325 warnings in 160.65 s** (the warnings are
pre-existing nan/torch CPU notes, not new). `ruff check --select E4,E7,E9,F` is clean on every
file touched by the v10 work (`training/train_rans_temperature.py`, `scripts/probe_v9_dynamics.py`,
the five new/updated test files); the repo-wide 260 findings are pre-existing in other files.

So the code, the causal-weight unit tests, the 1e-12 autograd equivalence tests, the checkpoint
round-trip and the docs are sound. Nothing in the test suite explains the calibration. What is
wrong is a modelling/optimisation choice, and it reproduces the v9 pattern with a different
constant: **the causal weighting is not moving the time frontier**.

---

## What to change (ordered by expected effect per unit of work)

1. **Stop the run.** Stage 4 is steady-only and cannot change the verdict; the audit numbers it
   would finally write are the same ones computed above. (If the run is still alive on that
   machine it has ~35 min to go; kill it and keep the three stage checkpoints.)

2. **Fix the causal deadlock.** The floor is not the tool for this — it converts the front into a
   constant. Options, cheapest first:
   - raise `CAUSAL_LOSS_REF` 5e-3 -> 5e-2 (or 1e-1): the denominator `M_pop * L_ref` grows 10-20x
     so the exponent stays below the floor threshold for several bins and the weights keep
     responding to convergence. Check on 300 steps that `minw` moves off 0.15 and `w momentum_y`
     rises above it.
   - or lower the floor to 0.02 and keep `eps`; the same effect with a smaller guaranteed share.
   - the gate to watch is unchanged: `minw` must read > 0.5 by the end of stage 1 and the four
     per-term weights must differ.
   Note the v10 constants were chosen from the v9 residual scale; the calibration shows the
   residual scale they meet (`momentum_y` 1e-2 - 5e-2, not 5e-3).

3. **Decouple continuity from the time sequence** — it is the term that dominates the objective
   (30-60 % of the weighted total) while never converging (-11 % to -42 % per stage). Either
   include it in `CAUSAL_TERM_KEYS` (with the floor this is no longer the v9 bin-0-only failure),
   or drop its balancer floor from 2.0 (`floor_continuity`) to something near 1.0 so the momentum
   residual actually gets gradient share. Measure A4 on a short run either way.

4. **Decide the transient question explicitly.** With the global log-time coordinate the
   transient term is 60x smaller at t = 300 s than at t = 0, and the IC is pinned to the potential
   flow, so "time-independent field" is a low-residual solution. If the room should keep evolving
   through 300 s, either weight the transient component of the residual by `1 / ds_dt_tilde` (so
   `du/ds` is what is penalised, the physical derivative stays O(1)), or move the late-time stage
   to a linear time coordinate. This is the root cause of R3 and it is independent of the causal
   fix; do not expect the causal change alone to create a transient.

5. **Only then** rerun the calibration: 4 x 2 000 steps on the fast machine is **~1.2 h** at the
   measured 0.92-1.60 s/step (not 8 h). Gate on: `minw` off the floor and its four per-term
   values distinct, `shape_distance` at 1 s > 0.25 and rising from stage 1 to stage 3,
   `A4_divergence_ratio` <= 1.0 and falling, `A15_t10_to_t300_cooling_ratio` well below 1. The
   full 20 000-step run is ~6.6 h on that machine.

## Open questions / limits of this evaluation

- The audited numbers were computed locally on CPU from the stage checkpoints with the trainer's
  own `audit_field`; they should match what the run would have written at 8 000, but no
  in-run `audit.json` exists to cross-check against.
- Whether "steady until 300 s" is acceptable for this thesis is a modelling decision, not a
  measurement: the room's true thermal response is slow, so a nearly steady late field may be
  physical; the velocity field being steady *within 1 s* is not.
- The 0.15 floor is 3-4x above the values the weights take after the front unlocks, so its
  removal/retuning changes the early-time ordering the v9 evaluation asked for; keep
  `CAUSAL_FLOOR_WARNING_STEPS` so a silent re-collapse is still visible in the log.
