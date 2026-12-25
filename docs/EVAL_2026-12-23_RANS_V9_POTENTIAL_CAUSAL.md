# Evaluation of `rans_dynamic_1` (v9 potential-flow IC + causal time weighting)

Prepared 2026-12-23 10:20 CET from the synced copy of the run directory. HEAD `eabe598`
(2026-12-23 03:02:28), the run started 03:04:11, so the trainer imported both v9 fixes
(`6ac09d5` fixed-scale causal weights, `eabe598` per-direction potential ghosts / basis v2).

**Provenance.** Run `outputs/2026-12-23/rans_dynamic_1`, first launch line
`rans run .../2026-12-23/rans_dynamic_1 on mps (torch.float32), data_free=True`.
Checkpoints evaluated: `model_stage1.pth` (iteration 8 000), `model_stage2.pth` (iteration
16 000); the run has no `model_latest.pth` yet (first snapshot at 20 000). Latest log line
observed here: 2026-12-23 10:11:34, stage 3 step 1720/8000, 2.25 s/step (the run is on another
machine; no local process is expected).

**Schedule actually run.** `run_config.json` carries `max_iters = 8000`, which
`plan_stages` applies to every stage (`lengths = [cfg.max_iters] * 4`), so this is a
**4 x 8 000 = 32 000-step** run, not the 8 000 / 4 000 / 4 000 / 4 000 = 20 000 the v9 plan
quotes; the `stage1_w1..stage3` fields are dead when `max_iters > 0`.

| stage | window | steps | clock | s/step |
| --- | --- | --- | --- | --- |
| 1 | [0, 15] s | 8 000 | 03:05:00 - 06:05:59 | 1.36 (coarse) |
| 2 | [15, 75] s + replay | 8 000 | 06:06:13 - 09:07:11 | 1.36 (coarse) |
| 3 | [75, 300] s + replay | 1 720 / 8 000 | 09:07:41 - (still going) | 2.25 (fine) |
| 4 | steady + replay | 0 / 8 000 | not started | ~2.25 projected |

Projected end: stage 3 at ~14:05, stage 4 at ~19:00 (projection from this stage's 2.25 s/step).

**Data-free statement.** No measurement or CFD reference exists for this room; everything below
is internal consistency or physics-limit evidence.

---

## Verdict

The user's reading is correct and the cause is one defect, not several: **the causal time
weighting collapsed to zero for every bin after the first, in every stage, for the whole run.**
`min_w_causal` reads `0.0000` on all 1 772 logged lines (the v9 acceptance gate requires
`> 0.5`). The interior PDE loss — momentum x/y/z, continuity, energy — has therefore only ever
been enforced on the earliest time bin (currently t < 1.5 s). At 10-300 s the field is driven by
the boundary terms alone, so the velocity stays the potential-flow initial condition, the room
barely cools, and the divergence is never penalised where the audit measures it.

The v9 velocity transient metric that was meant to catch this (`probe_v9_dynamics.py`, shape
distance 0.886 at 10 s) is itself an artefact: 99.94 % of that difference is carried by 20
sample points **outside the room envelope** with speeds of 40-103 m/s. On fluid points the
corrected shape distance is 0.174 (0 s) -> 0.149 (1 s) -> 0.126 (10 s) -> 0 (300 s): the field
starts closest to the potential IC and relaxes monotonically toward the 300 s field, i.e. the
opposite of a developing transient, and below the 0.25 gate the plan set.

No further step of this run changes any of that. Recommend stopping it, fixing the weighting
(and the probe), and relaunching.

---

## Findings

### R1 — Causal weights are locked at zero beyond the first time bin (whole run)

`causal_bin_weights` gives w_m = exp(-eps * sum_{k<m} L_k / (M_pop * CAUSAL_LOSS_REF)) with the
single constant `CAUSAL_LOSS_REF = 1e-3`. The interior residuals on this run sit 1-2 orders of
magnitude **above** that reference, so the exponent is huge from bin 1 onward:

| term | median L, stage 1 (eps 0.5, M 6) | pred. last-bin w | median L, stage 2 (eps 2, M 11) | pred. last-bin w | median L, stage 3 (eps 5, M 16) | pred. last-bin w |
| --- | --- | --- | --- | --- | --- | --- |
| continuity | 6.5e-2 | 2e-12 | 3.7e-2 | 6e-30 | 1.2e-1 | ~e-245 |
| momentum_y | 2.0e-2 | 2e-4 | 1.0e-2 | 1e-8 | 2.1e-2 | 2e-42 |
| momentum_x | 2.9e-3 | 0.30 | 2.5e-3 | 1e-2 | 6.6e-3 | 5e-14 |
| energy | 2.3e-3 | 0.38 | 2.4e-3 | 1.3e-2 | 2.3e-3 | 2e-5 |
| momentum_z | 4.1e-4 | 0.84 | 2.5e-4 | 0.64 | 2.0e-3 | 8e-5 |

(predicted as if the bins were equal at the logged median; the direct instrument is
`min_w_causal` = 0.0000 on all 1 772 lines, every stage, starting at step 10.)

Consequence: continuity is locked to bin 0 from stage 1; momentum_y from stage 1; momentum_x
and energy from stage 2. `min_w_causal` is the minimum over the five terms, so it only ever
showed 0 — momentum_z was still at 0.6-0.8 in stages 1-2 and the single number cannot show that.

This is the mirror image of the mean-normalised exponent that `6ac09d5` replaced. The gate in
the plan (`min_w_causal > 0.5` by the end of the schedule) needs a 16-bin, eps 5 last-bin weight
>= 0.5, which requires L <= 1.5e-4; the reference is 1e-3, and even the previous v8 run's
continuity at 14 500 steps (1.3e-3) was still 8x above anything this gate can pass. The test
suite (`tests/test_rans_v9_causal.py`) only feeds residuals of 1e-4..1e-2, so it passes at
4-5 orders of magnitude above the level the trainer actually sees.

### R2 — The logged interior PDE loss is an early-time statistic (t < 1.5 s), not a mean over the stage

Verified on the stage-2 checkpoint with the trainer's own machinery (real `make_batch` draw,
`interior_residuals`, `scalar_losses` with the stage epsilon):

| stage | continuity weighted | unweighted | momentum_y weighted | unweighted | min w |
| --- | --- | --- | --- | --- | --- |
| 2 | 7.5e-3 | 5.7e-2 | 3.5e-3 | 1.2e-2 | 3e-38 |
| 3 | 9.8e-3 | 7.4e-2 | 3.1e-3 | 2.6e-2 | 0.0 |

Per-bin continuity MSE over one stage-3 batch: bin 0 1.7e-3, bin 2 4.4e-1, bin 10 1.2e-1,
bin 13 5.9e-2, bin 15 2.1e-2 — the loss sees the first bin only and never the 1e-1 bins at
t = 75-300 s. With `s(t) = ln(1 + t/5) / ln(61)`, bin 0 is s < 0.0625, i.e. **t < 1.46 s**.

This also means the logged `cont`, `momy`, `momx`, `en` numbers are not comparable with the v8
numbers at all (different statistic, different IC), and the v9 `total` (0.22 / 0.16 / 0.42) is
not a "worse" version of v8's 5.7e-3 — it is a different quantity.

### R3 — Velocity is the potential-flow IC at every time; temperature barely moves

At `SNAPSHOT_PARAMS` (all six windows mu = 0.30), on the z = 1.56 m plane, 160 x 96 points:

| t | mean speed (m/s) | bulk v_y (m/s) | theta mean (inlet 0.2 / room 0.4) |
| --- | --- | --- | --- |
| 0 s | 0.334 | -0.288 | 0.4000 |
| 1 s | 0.336 | -0.291 | 0.3873 |
| 10 s | 0.336 | -0.281 | 0.3822 |
| 75 s | 0.351 | -0.293 | 0.3812 |
| 300 s | 0.381 | -0.328 | 0.3815 |

(model_stage1.pth; stage2 is the same to 3 digits: 0.334 -> 0.340 -> 0.339 and theta 0.400 ->
0.385 -> 0.384). Mean speed is within 4 % from 0 to 300 s and the bulk downward velocity is
constant to 2 %; the room cools 22.0 -> 21.5 C in 300 s against the previous run's 22.0 -> 20.6
(10 s) -> 19.8 C (300 s). The audit's cooling ratio says the same: A15 t10-to-t300 0.933 vs
0.637 in v8.

The probe's corrected fluid-only shape distances (2000 lattice points, 1695 inside the fluid,
stage 2): 0.174 / 0.158 / 0.149 / 0.140 / 0.135 / 0.126 at 0 / 0.5 / 1 / 2 / 5 / 10 s, 0 at
300 s; mean |u| 0.331 -> 0.334 throughout. A developing transient would *rise* away from the
300 s field at early time and clear 0.25 in the 0.5-2 s band; this decays to 0.13 and the mean
speed never changes.

### R4 — `probe_v9_dynamics.py` samples outside the domain; its 0.886 shape distance is an artefact

`_interior_points` selects lattice nodes with `payload["mask"]["values"] > 0.4`. That buffer is
the **wall-distance magnitude over the padded bounding box**, not the fluid mask; outside the
envelope the distance to the wall is also > 0.4 m and `ell = tanh(d/delta) = 1` there, so the
field is not zeroed and is untrained. Of 2 000 "interior" points **305 are outside the room**
(bounds x -0.72..16.30, y -0.47..9.61 against the room's 0.06..15.53 / -0.01..9.16), with
speeds up to 103 m/s; the top 20 points carry **99.94 %** of the squared difference between the
10 s and 300 s fields, which is where the reported 0.886 comes from. All training samplers and
the audit intersect with the fluid voxels (`_in_fluid`); the probe does not.

This needs fixing before any v9 acceptance claim is made: a max-speed sanity bound (or an
`_in_fluid` filter and a test that every probe point lies in the fluid) would have failed this
probe loudly. On fluid points the metric reads 0.17 at 0 s, 0.13 at 10 s (R3).

### R5 — Divergence: A4 4.34 (audit) / 2.07 (lattice), an order worse than v8

| measurement | v9 (this run) | v8 (`rans_finetune_6`) |
| --- | --- | --- |
| audit `A4_divergence_ratio` @10k (fine scale, mu 0.7) | 4.34 | 0.39 |
| vtu lattice check, mu 0.3 (t=75 s / t=15 s) | 2.07 | 0.59 |
| ...bulk 2 < y < 8 | 1.83 | 0.36 |
| ...door band y < 1 | 2.13 | 0.93 |
| ...window band y > 8 | 3.88 | 2.56 |
| signed volume mean div (1/s) | -0.0072 | -0.0008 |

Note the two audits are at different stage positions (v9 @10k is 2 000 steps into window 2;
v8 @10k is late window 1 of a 12 000-step stage) and v8 was width 256 vs 384 here, so quote the
ratio, not the level. The lattice check is like-for-like at mu = 0.3 on the same inference
lattice (96x64x32, same grid hash).

Mechanism, measured at the stage-2 checkpoint on the trainer's own 2 000-point stratified sample
at mu = 0.30: continuity MSE is 3.0 at t = 0, 0.58 at 1-2 s, 1.5 at 5 s, 2.7 at 10 s, **3.4 at
75 s, 3.3 at 300 s** (residuals divided by `continuity_velocity_scale`). The field is 6x more
divergent at 75 s than at the 1 s bin the loss can see, and the term that is 58 % of the
weighted total (median last 8 log rows, range 21-81 %) is only enforcing the bin it can already
satisfy. The balancer keeps raising its weight (2.0-2.5) because the loss it is shown is stuck.

### R6 — Loss trend: flat, and dominated by a term it cannot fix

| stage | total, first 10 % of lines | last 10 % | fold |
| --- | --- | --- | --- |
| 1 | 0.313 | 0.224 | 1.40 |
| 2 | 0.199 | 0.161 | 1.23 |
| 3 (1 720 steps) | 0.421 | 0.431 | ~1.0, spikes to 9-33 |

Per-term over the stage: continuity 1.33x / 1.13x / 1.00x; momentum_y 1.50x / 0.90x (rising in
stage 2) / 1.50x; momentum_z 1.61x / 2.13x / 1.05x; windows 1.43x / 1.24x / 1.02x; doors 1.92x /
3.12x / 1.45x. Weighted shares (median of the last 8 rows, range): continuity 58 % (21-81),
windows 13 % (3-25), momentum_y 7 % (2-14), doors 7 % (2-13), energy 2.5 % (1.4-10),
momentum_z 0.5 %. The step-to-step spikes in total (up to 33) are continuity at high-mu draws,
because the binned statistic is a mean square over ~4 % near-wall points and scales with the
potential field's amplitude.

### R7 — Bookkeeping / smaller items

* `max_iters = 8000` silently makes every stage 8 000 steps (R "Schedule actually run"). Confirm
  whether 32 000 steps was intended; the config's 8 000 / 4 000 / 4 000 / 4 000 fields do nothing.
* `sealed` is exactly `0.0e+00` on every step (the exact-pane mask holds it by construction) and
  still carries a balancer weight (0.11-0.31). It is dead weight in the balance.
* `A15_t0_inlet_ratio = 0.7483` (flux ratio 1.0025) reproduces the design measurement: at s = 0
  the sampled inlet delivers 75 % of the imposed tapered profile. That was accepted because the
  correction head was meant to absorb it; with the head never trained past bin 0, it is now the
  *permanent* boundary condition of the late-time field and should be re-measured after the fix.
* The checkpoint config stores `geometry_dir = /Users/wb/Documents/Personal/experiments/dt_pinn_training/geometries`,
  which no longer exists on this machine — probing/resuming needs the path redirected to the
  local `geometries/` (my probe script did that; the trainer's own `load_geometry` will fail).
* `audit.json` and `audit_010000.json` are identical (iteration 10 000, written mid stage 2);
  A1 0.989, A7 1.005, A9 0.992, A3 0.0, A2 0.0, A6 0.495, A5 0.61, A10 1.0 (worst slope 0.267),
  A14 0.0997, A15 cooling 0.933. A1/A7/A9 are fine — as expected, because the boundary terms
  are *not* causally weighted and are the only thing driving the late-time field.

---

## Gate table (matched iteration 10 000)

Both audits are at iteration 10 000; v9 is 2 000 steps into window 2, v8 is at the end of window
1, and the A15 keys changed meaning in v9 (t = 0+ inlet/flux gates replace the structural zero),
so quote the direction, not the delta.

| gate | v9 @10k | v8 @10k | verdict |
| --- | --- | --- | --- |
| A1 flux ratio (doors) | 0.989 | 0.991 | unchanged, fine |
| A1 per door | 0.520 / 0.470 | 0.518 / 0.473 | unchanged, fine |
| A2 sealed mean/max speed | 0 / 0 | 0 / 0 | 0 by construction in both |
| A3 quiescent max speed | 0.0 | 0.0 | unchanged |
| A4 divergence ratio | 4.34 | 0.39 | **11x worse** |
| A5 wall slope | 0.61 | 0.32 | worse (further from 1.0) |
| A6 sensitivity mean / min | 0.495 / 0.486 | 0.501 / 0.485 | unchanged |
| A7 jet ratio mean / min | 1.005 / 0.920 | 0.982 / 0.974 | unchanged |
| A8 door shares | 0.522 / 0.478 | 0.525 / 0.475 | unchanged |
| A9 door throughflow ratio | 0.992 | 0.971 | fine |
| A10 monotone / worst slope | 1.0 / 0.267 | 1.0 / 0.237 | unchanged |
| A14 thermal response | 0.100 | 0.240 | **2.4x weaker** |
| A15 cooling ratio t10->t300 | 0.933 | 0.637 | **much weaker cooling** |

v9 added gates: A15 t0 inlet ratio 0.748, t0 flux ratio 1.003.

---

## Recommendations

1. **Stop the run** (before stage 4, ideally now) and relaunch after R1 is fixed. The defect is
   in the weight formula, not in convergence; the remaining ~8.8 h of stages 3-4 repeat the same
   locked dynamics. The two stage checkpoints and the 10k audit remain as evidence.

2. **Fix the causal weighting (R1).** The single `CAUSAL_LOSS_REF = 1e-3` cannot serve five
   terms whose floors differ by two orders of magnitude (continuity 0.06-0.2, momentum_y 0.01-0.02,
   momentum_z 2e-4). Options, in order of preference:
   * per-term reference level (a named constant per interior term, calibrated to the gate that
     term feeds, e.g. continuity to the A4 target) **and** a hard weight floor
     `w_m = max(w_min, exp(...))` with `w_min ~ 0.1-0.2`, so no bin can receive zero gradient;
   * or cap the exponent; or simply keep `CAUSAL_LOSS_REF` near the actual scale (order 1e-2)
     with `eps <= 1` — at eps 5, 16 bins, the gate `w_15 > 0.5` needs L <= 1.5e-4, which this
     trainer has never reached on continuity (v8's best was 1.3e-3).
   * **Do not causally weight `continuity` (or `energy`)** unless the mask-gradient floor is
     accounted for: continuity has to hold at every instant, and the term that A4 measures is
     the one the weighting currently silences.
   * Log the **per-term** last-bin weight, not only the min over the five terms — the single
     number hides that momentum_z was fine while continuity was at 1e-12.
   * Add a test at the measured scale (continuity MSE 0.1, momentum_y 0.02, eps 5, 16 bins) that
     asserts the last populated bin keeps >= the floor, and a run-time guard that warns (or
     stops) when `min_w_causal < 0.05` for more than ~200 steps. The existing tests only use
     residuals 1e-4..1e-2, which is why 346 green tests did not catch this.

3. **Fix the probe (R4)** before reading any transient metric: filter `_interior_points` with
   `fluid_voxels` (as the samplers and audit do), add a test that every probe point is in the
   fluid, and add a sanity bound (max |u| at probe points < ~4 m/s) so out-of-domain points fail
   loudly. With the fix, the current stage-2 checkpoint reads shape distance 0.174 (0 s) / 0.149
   (1 s) / 0.126 (10 s) / 0 (300 s), i.e. below the 0.25 gate.

4. **After the fix, validate on a short run before the 32k commitment.** 1 500-2 000 steps, then:
   `min_w_causal > 0.5` (or the floor chosen), fluid-only shape distance at 0.5-2 s > 0.25 and
   increasing over training, curl RMS rising toward the developed level, and a lattice-check
   divergence ratio near the v8 0.6 over the bulk. Only then launch the long run.

5. **Bookkeeping (R7):** decide the stage lengths (`max_iters` currently overrides all four to
   8 000) and record the intent; drop `sealed` from the balancer key set or document it as
   structural; re-measure A15_t0_inlet_ratio after the fix; make `geometry_dir` resolvable (the
   path stored in the checkpoints no longer exists on this machine).

---

## What was measured, and how

| number | source |
| --- | --- |
| `min_w_causal`, per-term losses, 1 772 lines | parsed from `launch.log` (every `log_every = 10` line) |
| weighted shares, weights | `loss_history.csv` last 8 rows; `sum(w L)` reproduces the logged total to 0.6 % |
| predicted last-bin weights | `causal_bin_weights` formula with the logged per-term medians, `M_pop` from `STAGE_TIME_MIX` |
| weighted vs unweighted losses, per-bin continuity | real `make_batch` + `interior_residuals` + `scalar_losses` on CPU at `model_stage2.pth` |
| continuity MSE vs time (fixed mu 0.3) | `sample_interior` (2 000 pts) + `evaluate` at t = 0, 0.5, 1, 1.45, 2, 5, 10, 75, 300 s |
| speed / theta slices, mean speed, bulk v_y | `evaluate` on a 160 x 96 lattice at z = 1.56 m, `model_stage1/2.pth` |
| corrected shape distance | probe's 2 000 nodes ∩ `fluid_voxels` (1 695 inside), `SNAPSHOT_PARAMS` |
| out-of-domain points, 99.94 % share | same node set, per-point difference energy, top 20 points |
| A4 lattice check, Q(y), band divergence | `scripts/vtu_field_check.py` on both runs' `.vtu` (same 96x64x32 lattice) |
| v8 comparison numbers | `outputs/2026-12-22/rans_finetune_6/{audit.json,loss_history.csv,progress/iter_010000.png}` |
| grid identity | `md5` of `distance_grids_v3_192x128x64.npz` identical in both runs (`dab88fc6...`); manifests differ only by the v9 keys |
