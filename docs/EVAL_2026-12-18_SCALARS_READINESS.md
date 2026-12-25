# Scalar PINN readiness assessment and the v6 airflow version (2026-12-18)

Prepared 2026-12-18 19:08 CET. Repository `/Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training`,
HEAD `c73f70c` (2026-12-18 15:58). Subject checkpoint:
`outputs/2026-12-18/scalars_pinn/model_final.pth` (`scalars_rff_mlp_v1`, iteration 25 000, stage 2).

**Data-free statement.** There is no measured or CFD reference for this room in this repository.
Every gate below is an internal-consistency or physics-limit check. A checkpoint that passes is
internally consistent and physically admissible, **not** validated against the real room.

**Live-run caveat.** A thermal training run was active while this was written
(`training/train_rans_temperature.py`, PID 67387, started 2026-12-18 15:56, v6 architecture,
486 088 parameters; at 19:07 at Stage 1 window 1 `4 710/6 000`, 2.4 s/step). No evaluation
script, test suite, smoke run or inference was executed for this assessment. Every number below
is either read from a file on disk (named in section 8) or is plain arithmetic on the constants
in `training/train_scalars_pinn.py`, labelled as such. The 12-18 scalar audit was **not**
recomputed; section 3 explains why it currently cannot be.

---

## 1. Direct answers

**Is the 2026-12-18 scalar model ready?** No. It fails its own S1 and S2 gates
(`audit_scalars.json`, `all_passed = false`). It is a clear improvement on the 2026-12-16 run
on the CO2 magnitude and the temperature sign, but closed-room moisture accumulation is still
wrong (essentially flat where the source requires +4.1e-4) and the empty-room flush is still
non-monotone.

**Would the new (v6) airflow version make it better?** It should improve the flow-dependent part
of the scalar fields — advection, window exchange, turbulent mixing and buoyancy — and remove an
unphysical theta dependence from the velocity field. It will **not** fix S1/S2, the gates that
block the scalar model: S1 is a quiescent (mu = 0) closed-room test where the flow is exactly
zero in both v5 and v6, and S2's failure is in the scalar network's own room-mean conservation
response. Retrain against v6 once v6 passes its acceptance gates, but the scalar trainer also
needs the changes in section 5 to pass. More scalar iterations alone are not the lever
(section 5.7).

**Is the new airflow version even available yet?** No. The v6 run was at 4 710/20 000 steps at
19:07 (about 10.4 h remaining at the measured 2.44 s/step, i.e. ETA around 05:30 on 2026-12-19,
arithmetic from the log). Two open questions about that launch are in section 4.3.

---

## 2. The 2026-12-18 scalar run, as measured

### 2.1 Provenance

```
checkpoint            outputs/2026-12-18/scalars_pinn/model_final.pth
scalar arch           scalars_rff_mlp_v1  (390 531 parameters per the coupled-scalars reference; not re-counted here)
iteration / stage     25 000 / stage 2 (completed)
run period            2026-12-18 11:47:42 -> 18:39:37 (launch.log)
stages                5 000 warmup (lr 1e-3 -> 5e-4) + 20 000 refine (lr 5e-4 -> 2.5e-5), RAR every 1 000
loss terms            12: pde_{co2,h2o,temp}, win_{co2,h2o,temp}, bc_{co2,h2o,temp}, mass_{co2,h2o}, energy_glob
floors                pde 0.5, window 1.0, bc 0.5, global 1.0  (sum 9 < 12 terms)
flow backbone         outputs/2026-12-18/rans_temperature/model_final.pth
                      fourier_mlp_v5_thermal_branch, 433 989 params, iteration 20 000
flow sha256 (recorded) 63e1f63337ad26773023012efd556997fc92c82ced80e3fed7b4c6d26c21f715
recorded paths        config records /Users/wb/Documents/Personal/experiments/dt_pinn_training/...
                      (stale on this checkout; files live under the repo outputs/)
```

The 12-18 run is the first with the fixes of commits `65ba051` (wider initial-field sampling:
wet CO2 400-2 000 ppm, RH 25-80 %, T 16-30 C), `1caff0f` (anchored scenario rows 0/1/2:
empty-closed, crowded-closed, empty-flush) and `50d01e2` (conservation residual normalised,
empty-room overshoot bound, floors lowered). The 12-16 comparison therefore mixes code changes
with iterations and is not a pure iteration-count comparison.

### 2.2 The six gates (from `outputs/2026-12-18/scalars_pinn/audit_scalars.json`)

```
gate                        measured                   expected / target                 verdict
S1 dCO2 (closed 30 p)       +130.731 ppm               +119.728 ppm                      FAIL, +9.19 % (gate 4 %)
S1 dx_H2O                   -2.521e-06                 +4.106e-04                        FAIL, rel err 1.006 (flat, gate 4 %)
S1 dT                       +0.7191 K                  +1.2593 K (not in S1_pass)        57.1 % of adiabatic source-only
S2 empty flush              pass = false               strict decrease at tau 0, 0.5, 1  FAIL (values not saved, see 5.3)
S3 near/far drop            978.18 / 926.12 ppm        near > far and > 0                PASS
S4 min slopes (per 10 ppl)  CO2 34.90 ppm, x 1.378e-4, T 0.2428 K   all > 0              PASS
S5 RH range                 36.35 - 40.84 %            0 - 100 % unclamped               PASS
S6 t=0 max error            0.0                        < 1e-6                            PASS
all_passed                  false
```

2026-12-16 run (`outputs/evals/2026-12-16_scalars_eval/eval_scalars.json`), for context only:

```
gate    2026-12-16                                   2026-12-18
S1 dCO2 +278.30 ppm (2.32x expected, rel err 1.324)   +130.73 ppm (1.09x, rel err 0.0919)
S1 dx   -1.877e-03 (rel err 5.57)                     -2.52e-06 (rel err 1.006)
S1 dT   -0.529 K (wrong sign)                         +0.719 K (right sign)
S2      fail                                           fail
S3-S6   pass                                           pass
```

### 2.3 Independent arithmetic (this assessment's own recomputation, not the audit code)

Constants from `training/train_scalars_pinn.py`: `SOURCE_CO2 = 5.5 ppm*m3/s`,
`SOURCE_H2O = 1.88619e-5 m3/s`, `SOURCE_HEAT = 70/(1.204*1005) = 0.057850 K*m3/s`;
fluid volume `V = 413.4378 m3` (413.4377749622585 in the 12-16 evals JSON).

```
30 people, 300 s:      CO2 119.728 ppm     x_H2O 4.10599e-04     T 1.25933 K
measured / analytic:   CO2 1.0919          x_H2O -0.00614        T 0.5710
10 people, 300 s:      CO2 39.909 ppm      x_H2O 1.36866e-04     T 0.41978 K
S4 slopes / analytic:  CO2 0.8744          x_H2O 1.0069          T 0.5783
```

Findings from this arithmetic:

1. Moisture is the hard failure: the 30-person closed-room change is zero, while the
   occupancy slope in S4 (a different conditioning state: initial 22 C / 800 ppm instead of
   20 C / 420 ppm) matches the analytic source rate to 0.7 %. The moisture source is learned in
   one part of the conditioning space and absent in another. That is a conditioning/coverage
   defect, not a wrong source constant.
2. CO2 is close but inconsistent in sign of error: +9.2 % at the S1 state and -12.6 % at the S4
   state. The 4 % gate is a real discriminator, not noise.
3. Temperature is a consistent 57.1 % (S1) and 57.8 % (S4) of the adiabatic source-only value in
   two different scenarios. The trainer's own energy balance includes a Robin wall heat loss
   (`wall_loss_t = total_wall_area * GAMMA_WALL * (t_wall - t_room)` in
   `compute_loss_terms`), while `closed_room_expected_delta` used by the S1 gate is adiabatic
   (source only). The gate expectation and the trained physics disagree; temperature is
   currently not part of `S1_pass`, but it should not be reported against the adiabatic value
   without this correction.

### 2.4 Loss trajectory (rows quoted verbatim from loss_history.csv)

```
step    stage  total     pde_co2  pde_h2o  pde_temp  win_co2  win_h2o  win_temp  bc_co2   bc_h2o   bc_temp  mass_co2  mass_h2o  energy_glob
1       1      86.2914   1.18628  1.26811  1.35182   45.0533  20.7309  17.3659   0.060872 0.057398 0.021547 0.599618  0.332687  0.235929
5000    1      8.14698   1.44909  1.73238  0.763821  1.34625  1.5223   0.848096  0.094865 0.154622 0.019448 0.125814  0.207154  0.0882315
5001    2      15.9939   2.53668  3.23087  1.29822   3.06538  3.73858  1.57207   0.090827 0.140485 0.026008 0.106228  0.190942  0.0535709
12500   2      7.27213   1.4044   1.1083   0.699179  1.65695  1.21306  0.963745  0.072728 0.054512 0.017431 0.0306924 0.0225191 0.0166731
20000   2      5.42528   0.941042 0.897643 0.46904   1.22668  1.23247  0.677073  0.044446 0.067431 0.012027 0.011740  0.027831  0.010605
25000   2      6.55219   1.3864   1.0469   0.667341  1.59691  1.54196  0.825397  0.072987 0.060571 0.025416 0.015515  0.013344  0.009897
```

Computed over the CSV (this assessment): median `total` over steps 20 001-21 000 is 6.189 and over
24 001-25 000 is 5.844. All 12 terms fell from step 1 to step 20 000; between 20 000 and 25 000
the PDE terms are flat or up (`pde_co2` 1.12 -> 1.15 median), `mass_*` and `energy_glob` are flat
at ~0.015-0.017, and the only remaining slow decline is the small absolute residual level.
`total` at the final step (6.55) is above the 20 000 row (5.43) — the loss is noisy at this
learning rate, so single rows are not a trend.

### 2.5 Progress images (`outputs/2026-12-18/scalars_pinn/progress/`, 26 PNGs, steps 1..25 000)

Scenario plotted (code, `scalar_progress_scenario`): 15 people, all six windows at mu = 0.5,
outdoor 420 ppm / 16 C / 45 % RH, initial 900 ppm / 50 % RH / 22 C; tau = 1 (300 s), mid-height
slice z = 1.56 m. Panel means read off the PNGs:

```
step     dry CO2 mean   RH mean   T mean     (colour scale, CO2 / T)
1           871.7         49.0     23.3       ~820-900 ppm / 22-25 C
5000        439.7         44.8     16.6       ~400-480 ppm / 15.5-18.5 C
15001       443.7         44.0     16.2       ~400-460 ppm / 15.7-17.3 C
25000       427.8         44.5     16.4       ~400-450 ppm / 15.8-17.0 C   (wet CO2 424.3)
2026-12-16 final: 425.0 / 43.4 / 16.6
```

- The picture is qualitatively sane: the room flushes almost to outdoor conditions by 300 s with
  half-open windows, with a weak CO2/temperature plume in the lower-middle region and lower CO2
  near the window wall. No blow-up, no clipping artefact.
- The spatial structure is weak (CO2 400-450 ppm, T 15.8-17.0 C, RH flat at 44.5 % on a fixed
  0-100 % scale) and the final image is nearly identical to the 2026-12-16 final. The code
  changes of 12-18 did not visibly change this scenario; the improvement is only in the S1/S4
  audit numbers.
- **Figure defect:** every panel is auto-scaled per iteration (see colour range column). The
  progress figure is supposed to be a comparison tool with a fixed colour scale; as drawn, two
  iterations cannot be compared by eye, only by the printed means. Fix proposed in 5.4.

---

## 3. Why the audit cannot be re-run right now

1. The scalar checkpoint records the flow backbone by path and sha256 only
   (`payload["flow"]["sha256"] = 63e1f633...`); it does not store the flow weights.
2. That path, `outputs/2026-12-18/rans_temperature/model_final.pth`, no longer exists on disk.
   The 15:56 v6 launch reused the same `tag`/`run_date` directory: `run_config.json`,
   `launch.log` and `loss_history.csv` there now belong to the v6 run (first line 15:56:04,
   486 088 parameters) and no `.pth` file is present in that directory. The 12-18 v5 run's
   `model_final.pth` is gone. (The two other v5 files on disk, 12-16 final and 12-17 latest, hash
   `3261531e...` and `bcc9f89e...`, not the recorded sha.)
3. Even with the file restored, current HEAD cannot load it: `train_rans_temperature.load_checkpoint`
   refuses any architecture other than `MODEL_ARCH = "fourier_mlp_v6_thermal_mixing"` (it accepts
   v3/v4/v5 only in `warm_start_from`), and `FrozenFlowBackbone` in `train_scalars_pinn.py`
   calls `load_checkpoint`. `scripts/eval_scalars.py` therefore needs the v5-era code plus the
   missing file to reproduce `audit_scalars.json`. (This is a reproducibility note for the
   reviewer, not a request to change the architecture guard.)

---

## 4. The new airflow version (v6) and what reaches the scalar model

### 4.1 What v6 is

Source: `plans/authoritative_thermal_rans_v6_fixes_and_evaluation_protocol.md` and
`.hermes/plans/2026-12-18_134649-thermal-rans-v6-fixes.md`; code at HEAD
`MODEL_ARCH = "fourier_mlp_v6_thermal_mixing"`, 486 088 parameters, 15 transient / 13 steady loss
keys (the soft `thermal_bounds` / `isothermal` penalties are removed).

Four fixes plus one correction:

1. Mixing-fraction thermal head: `theta = theta_room + (theta_in - theta_room) * mu_gate * sigmoid(head)`,
   final layer zero weights with bias -3.0. Maximum principle and isothermal invariance become
   exact by construction (v5 failed A11 2.55 C and A12 theta dev 0.0423 against 0.3 C / 0.02).
2. `mu_gate = tanh(mu / 0.004)` fed into the thermal head, and open/closed window thermal
   residuals balanced 50/50 per mixed parameter row (v5 failed the low-mu aperture BC:
   10.12 C rms at mu = 0.01, target < 3 C; `L_windows_t` drop was 5.26x against >= 10x).
3. A zero-initialised parallel `buoyancy_vel` branch gated by `theta_in - theta_room`, added to
   the velocity before the mask/quiescent gate (v5 failed A13: +0.00138 m/s against > +0.02;
   the probe saw theta ~ 0.50 for both cold and hot jets).
4. Continuity scaled by a detached per-row mu velocity scale, `FLOOR_CONTINUITY = 2.0`
   (v5 failed A4 divergence 0.770 against <= 0.40; single-window A4 3.47).
5. Correction adopted by the plan: the airflow trunk no longer sees the two theta columns
   (`encoded_width = 2*n_f + 7 = 135` instead of 137). In the v5 12-18 checkpoint
   `first.weight[:, -2:]` had norm 1.838 (plan's measurement), so the v5 velocity field carried
   an unphysical dependence on theta.

### 4.2 The scalar model's actual dependence on the flow

`FrozenFlowBackbone.query` calls `evaluate_flow` and returns three detached quantities:
`u_flow` (m/s), `nu_t` (`eddy_viscosity(uvw, wall_distance, ...)`), and `shear_z2` (used for
Richardson damping of vertical diffusivity). In the scalar losses they enter:

```
u_flow      advection in cdr_residual; Danckwerts window BC (window_scalar_residual,
            u_normal_in); global window exchange term (window_areas * u_in_g * (phi_in - phi_room))
nu_t        effective diffusivity D = molecular + nu_t/Sc_t + d_occ (d_occ = 0.008*(N/40)^(1/3))
shear_z2    Richardson-number damping factor 1/(1 + 5*max(0,Ri)) on the vertical diffusion
```

`evaluate` multiplies the raw velocity by `quiescent_gate(mu) * ell`, so at mu = 0 (all windows
shut) the flow velocity is exactly zero and `nu_t = 0.03874*eps_u* l_m/L_ref ~ 1e-6 m2/s` is
negligible in both v5 and v6.

What v6 changes for the scalar model:

```
v6 change                          effect that reaches the scalar model
theta-free airflow trunk           velocity/nu_t no longer pick up the spurious theta dependence
                                   that v5's 137-wide trunk carried; the room-temperature input now
                                   acts only through the new buoyancy branch (gated by dtheta_in)
zero-init buoyancy_vel branch       non-isothermal rooms get a real density-driven velocity; scalar
                                   advection, u_normal at windows and nu_t change, mostly at low mu
mu-gated thermal head, 50/50 BC     changes near-aperture theta (scalar uses u, nu_t only; so only
                                   indirectly via the buoyancy branch and thermal feedback)
mu-scaled continuity, floor 2.0     expects a more divergence-free velocity field, which the scalar
                                   advection/exchange terms inherit directly
```

### 4.3 Verdict on "would the new flow make it better"

- **Yes for the flow-dependent part** of the scalar fields, and it removes a known defect
  (theta-dependent velocity) from the field the scalars ride on. The v5 flow the scalar run used
  failed 8 of 18 multi-case checks (A4, A11, A12 theta dev, A13, low-mu aperture RMS 10.1 C,
  `L_windows_t` drop, inlet delivery range 0.79-1.03, shut-window leak 6.3 %; see
  `docs/EVAL_2026-12-18_RANS_THERMAL.md` section 5.6). Several of those are exactly the
  window/velocity quantities the scalar window BC and exchange term read.
- **No for S1 and S2**, the gates that block the scalar model: S1 is evaluated with all windows
  shut, where the flow is identically zero in both versions; the moisture/CO2 deficits are in
  the scalar network's own 300 s response to the occupant source. S2 (empty-room flush at
  mu = 0.5) is a scalar room-mean conservation/monotonicity failure; the v5 velocity field at
  mu = 0.5 was already close to the imposed flux (win/imp 1.006, door/win 0.958), and nothing
  in v6 is aimed at the scalar conservation terms.
- **Sequence:** v6 must pass its own acceptance table first
  (`plans/authoritative_thermal_rans_v6_fixes_and_evaluation_protocol.md` section 2.4:
  A1/A9 1.0 +/- 0.05, A2/A3 0, A4 <= 0.40, A7 1.0 +/- 0.05, A11 < 0.3 C, A12 theta dev < 0.02,
  A12 drift < 0.03, A13 > +0.02 m/s, A14 > 0.02, low-mu aperture RMS < 3 C, `L_windows_t` drop
  >= 10x, `L_walls_t` < 1e-3). Only then launch the scalar trainer against
  `--flow-checkpoint outputs/<date>/<tag>/model_final.pth`.
- **Two open questions about the running v6 job** (observed in
  `outputs/2026-12-18/rans_temperature/run_config.json` and `launch.log`; raise with whoever
  launched it, do not change it while it runs):
  1. `warm_start` is `""` (fresh run). The plan's Task 14 and the authoritative protocol section
     1 (Fix 1.5) say to warm-start the production run from
     `outputs/2026-12-14/rans_ns_finetune/model_final.pth`, and the EVAL doc section 7.2 records
     that the warm-started 2026-12-16 run reached A4 0.393 while the fresh 2026-12-18 v5 run
     ended at 0.770. A4 is the gate most at risk for a fresh v6 run.
  2. The run writes into the `outputs/2026-12-18/rans_temperature/` directory of the 12-18 v5
     run, which contained the scalar model's recorded flow backbone. A separate tag
     (`rans_temperature_v6`, as the plan's Task 14 example uses) would have kept the two runs
     separately reproducible.

---

## 5. What needs to change in the scalar training before it is ready

Nothing in this section has been applied. Each item is labelled **Not applied**; priorities are
this assessment's ordering.

### 5.1 (P1) Anchor the gate states in the training batch  — Not applied

Evidence:
- S1's moisture change is flat (-2.5e-6 vs +4.106e-4) at the S1 state (30 people, closed,
  initial 20 C / 50 % RH / 420 ppm, outdoor 16 C / 40 % RH), while the S4 moisture slope at the
  S4 state (initial 22 C / 50 % RH / 800 ppm) matches the analytic source rate to 0.7 %
  (section 2.3).
- The only anchored closed-crowded row (row 1, `sample_scenario_setup`) draws its people in
  [15, 40] and its initial field uniformly over the 400-2 000 ppm / 25-80 % RH / 16-30 C
  envelope every step. The 12-18 run's `batch_scenarios = 8`, so one of eight rows is
  crowded-closed (the only row that exercises a source-only accumulation) and it is never at
  the gate state.
- S1 CO2 is also inconsistent (+9.2 % at S1, -12.6 % at S4), same root cause pattern.

Change: add the audit states as fixed scenario rows (S1 closed 30 p at the exact gate state;
the S2 flush at tau 0 / 0.5 / 1 is a property of one scenario; S3 single-window; S4 occupancy
0 / 10 / 20 / 40), alongside the random rows so interpolation is still trained. Keep gate states
and training states separable in the record (e.g. name the rows) so the S1/S2 gates are training
points; hold out interpolated states (other T / RH / people) in the multi-scenario evaluation so
the gates are not purely memorised.

Verify: the S1/S2 numbers at each stored checkpoint (see 5.3) and the multi-scenario means at
interpolated states.

### 5.2 (P2) Strengthen the conservation terms in the objective  — Not applied

Evidence:
- The three conservation terms (`mass_co2`, `mass_h2o`, `energy_glob`) are ~0.013-0.016 at
  step 25 000 against window terms of 1.34-1.60 (CSV rows, 24 001-25 000 medians). The balancer
  weights by relative progress with floors; the floor for the global terms is `floor_global = 1.0`,
  which equals the balancer's `base_weight = 1.0`, so it only binds if the balancer wants to put
  less than 1.0 on them. The 12-16 run used floors pde 2.0 / window 4.0 / bc 1.5 / global 3.0
  (sum 31.5 over 12 terms, i.e. floors dominated the weights); the 12-18 fix set lowered them to
  0.5 / 1.0 / 0.5 / 1.0 (sum 9 < 12, balancer free) although the 12-16 evaluation had recommended
  *raising* `floor_global`. With S1/S2 still failing under the lower floor, that trade should be
  re-measured: e.g. raise `floor_global` to 1.75-2.0 (trimming another floor so the sum stays
  < 12), or add the source-balance residual as its own term so the window-exchange normalisation
  cannot dilute the source. The current `global_conservation_residual` divides the whole residual
  by `max(1, t_ref*Q_in/V)` — 1.0 for closed rows, ~16.6 for all windows at mu = 0.5
  (Q = 22.96 m3/s from the 12-18 flow eval) — so the open-window terms are attenuated ~16x while
  the closed-room gate is not.
- This is a hypothesis with a clear test: the same 25 000-step run with only this change and
  S1/S2 measured at 5 k intervals.

### 5.3 (P3) Make the audit a measurable trend and store the gate detail  — Not applied

Evidence:
- Only `audit_scalars.json` exists (no `audit_<iteration>.json`); the audit runs once, at the end
  (`audit_on_end = True`; there is no `audit_every` in `ScalarConfig`). "Have the iterations
  made it more accurate" cannot be answered for S1/S2 from disk — the code fixes between 12-16
  and 12-18 are visible in the numbers, but the within-run trend of the gates is not.
- `S2_pass` is stored but the three field means at tau = 0, 0.5 and 1 are not. The failing field
  and the magnitude of the non-monotonicity are therefore not recoverable from the 12-18 file
  (the 12-16 failure was CO2 1400 -> 411.7 -> 414.9 ppm and T 28 -> 16.45 -> 16.70 C, from the
  12-16 eval document).
- `S1_expected_temp_c` (1.259 K) is not stored and temperature is not in `S1_pass` even though
  `S1_delta_temp_c` is recorded and currently reads 57 % of an expectation that ignores the
  trainer's own wall-loss term (section 2.3).

Change: add `audit_every` (e.g. 5 000), write `audit_<iteration>.json` as well as
`audit_scalars.json`; store `S2` means for all three fields at the three tau values; store the
expected temperature and the wall-loss accounting; report the gate table in the log at each
audit. Consider whether the S2 strict `>` should carry a small tolerance once the measured
non-monotonicity magnitude is visible — do not change the gate before recording it.

### 5.4 (P4) Fix the progress-figure colour scaling  — Not applied

Evidence: `plot_scalars_progress` sets `co2_lo/hi` and `temp_lo/hi` from the current iteration's
min/max (lines 2496-2501): CO2 range 820-900 at iter 1 vs 400-450 at iter 25 000, temperature
22-25 vs 15.8-17.0. The progress-figure contract requires one fixed range across panels and
iterations so two steps are comparable.

Change: fix per-field ranges (e.g. from the sampled envelope: dry/wet CO2 380-1 500 ppm or
0.8-1.4x the scenario bounds, T 10-35 C, RH 0-100 %) and keep the mean in the title.

### 5.5 (P5) Provenance and bookkeeping  — Not applied

- Add `data_free: bool = True` to `ScalarConfig` so `run_config.json` carries what the checkpoint
  payload already carries (`payload["data_free"] = True`, line 2070).
- Keep one run directory per experiment: the 15:56 v6 launch reused the 12-18 v5 directory and
  left the scalar checkpoint's recorded flow backbone missing (section 3). For the scalar run,
  use a new tag/run date and do not overwrite a flow run's directory.
- `cfg.geometry_dir` and `cfg.flow_checkpoint` recorded in the scalar checkpoints point at
  `/Users/wb/Documents/Personal/experiments/dt_pinn_training/...`, which does not exist on this
  machine; `scripts/eval_scalars.py` calls `load_geometry(cfg.geometry_dir)` directly and will
  raise before the audit. Either resolve paths relative to the repo or record and use the
  repo-relative path (the 12-18 thermal eval doc documents the same stale path).
- Current HEAD cannot reload the 12-18 scalar checkpoint's backbone (section 3): keep the v5
  flow checkpoint and the v5-era code path if that checkpoint is to remain evaluable.

### 5.6 (P6) Diagnose the moisture-source conditioning gap  — Not proposed as a code change yet

Evidence: section 2.3 item 1 (S4 slope 100.7 % of analytic, S1 change ~0). The conditioning
includes the 25 anchor values of each field plus `x_in`; the network's x_H2O head may have
learned the occupancy source as a function of the anchor state in one region only.

Suggested measurement (cheap, CPU, no training): evaluate the trained scalar model on closed,
30-person scenarios over a grid of initial T (18, 20, 22, 24 C) and initial wet CO2
(420, 800, 1 200 ppm) with the closed-room analytic delta as the target, and print the
room-mean x_H2O change per grid point. That locates the region where the moisture source
response collapses and says whether 5.1/5.2 are sufficient. Requires the flow backbone or a
v6 retrain (section 3).

### 5.7 (P7) Iterations are not the lever  — Observation

From the CSV (section 2.4): totals fall from 86.3 at step 1 to 8.15 at 5 000 and 5.42 at 20 000,
then 5.84 (median, 24 001-25 000) at 25 000; PDE terms are flat or slightly up in the last
5 000 steps; conservation terms are flat at ~0.015-0.017 since about step 20 000. Extending this
run is unlikely to move the moisture result from ~0 to < 4 % error on its own. A longer stage 2
is worth measuring only after 5.1-5.3 change what the loss is asked to fit.

---

## 6. Acceptance definition for the next scalar run ("ready")

A scalar checkpoint is ready for the digital-twin boundary only when all of the following hold
at the same time (not previously achieved by any run in this repo):

1. Flow backbone: the v6 acceptance table passes in full (section 4.3) and the checkpoint's
   recorded sha256 matches the scalar payload.
2. S1-S6: `all_passed = true`, with
   - S1: CO2 and moisture within 4 % of the closed-room source-only analytic delta, and the
     temperature delta reported against the same balance including the wall-loss term (or
     explicitly recorded as not gated);
   - S2: strictly decreasing room means at tau 0 -> 0.5 -> 1 for all three fields, with the
     means stored;
   - S3-S6 pass as today.
3. Multi-scenario means re-run from the checkpoint, not only the six gates: closed 30 people at
   tau = 0 / 1, empty flush at tau = 0 / 0.5 / 1, 15 people half open vs closed, cold-dry and
   hot-humid outdoor air, occupancy sweep 0 / 10 / 20 / 40 people (the 12-16 evaluation's
   `eval_scalars_scenarios.json` structure). Check the occupancy increments against the
   analytic source rate and monotone decay for the flush. The 12-18 run has no such table.
4. Gates recomputed at two independent sample counts/seeds (e.g. 256 and 1 024 points) showing
   the pass is not sample noise; the audit stores the trend at `audit_every` multiples.
5. Provenance: new run tag, `run_config.json` carries `data_free`, geometry/flow paths resolvable
   on the evaluation machine, and the flow checkpoint retained.

---

## 7. What this assessment does and does not establish

Established from disk:
- The 12-18 scalar checkpoint fails S1 (CO2 +9.19 %, moisture flat) and S2 (non-monotone); S3-S6
  pass; the loss terms fell steadily over the run and plateaued in the last 5 000 steps.
- The scalar checkpoint's recorded flow backbone (v5, sha 63e1f633...) is missing from disk and
  the current code refuses v5 checkpoints; the audit could not be recomputed within this
  assessment.
- The active v6 run is a fresh (no warm start) 486 088-parameter run at Stage 1 window 1
  4 710/6 000 at 19:07, 2.4 s/step; the plan specifies a warm start from
  `outputs/2026-12-14/rans_ns_finetune/model_final.pth`.
- The S1 vs S4 moisture discrepancy and the 57 % temperature ratio are arithmetic on the audit
  file and the trainer's constants, not the audit's own verdict columns.

Not established:
- Why S2 fails (the failing field/means were not saved).
- Whether the v6 flow will reach A4 <= 0.40 without the warm start; no v6 evaluation exists yet.
- Whether anchoring the gate states (5.1) or raising the conservation weight (5.2) fixes S1/S2 —
  both are hypotheses with a stated test.
- Any agreement with the real room: no measurement or CFD reference exists.

---

## 8. Provenance and reproduction index

```
file                                                          use here
outputs/2026-12-18/scalars_pinn/audit_scalars.json             S1-S6 numbers (section 2.2)
outputs/2026-12-18/scalars_pinn/loss_history.csv               exact rows quoted in 2.4; medians computed
outputs/2026-12-18/scalars_pinn/run_config.json                config/floors/stages (2.1)
outputs/2026-12-18/scalars_pinn/launch.log                     run period 11:47:42 -> 18:39:37; flow sha prefix
outputs/2026-12-18/scalars_pinn/progress/iter_*.png            reads at 1, 5 000, 15 001, 25 000 (2.5)
outputs/2026-12-16/scalars_pinn/progress/iter_025000.png       prior-run final image (2.5)
outputs/evals/2026-12-16_scalars_eval/eval_scalars.json        2026-12-16 gate numbers (2.2)
docs/EVAL_2026-12-16_RANS_V5_AND_SCALARS.md                    12-16 verdict and scenario table
docs/EVAL_2026-12-18_RANS_THERMAL.md                           v5 flow failures (sections 4.2, 5.6)
outputs/evals/2026-12-18_rans_temperature/eval_rans_2026-12-18.json   v5 flow numbers
outputs/2026-12-18/rans_temperature/launch.log, run_config.json     active v6 run state (19:07)
plans/authoritative_thermal_rans_v6_fixes_and_evaluation_protocol.md  v6 fixes and acceptance table
.hermes/plans/2026-12-18_134649-thermal-rans-v6-fixes.md       v6 implementation plan (tasks 12-14)
training/train_scalars_pinn.py                                  source constants, sampling, losses, audit
training/train_rans_temperature.py                              v6 architecture, evaluate/quiescent gate,
                                                                eddy_viscosity, LossBalancer
scripts/eval_scalars.py                                         the repo evaluator (needs flow checkpoint)
```

Re-derive the arithmetic in 2.3 with:

```
python -c "
S_H2O=(50/3600/1000)/0.018015*(8.314462618*298.15/101325); S_HEAT=70/(1.204*1005); V=413.4377749622585
print(30*5.5*300/V, 30*S_H2O*300/V, 30*S_HEAT*300/V)
print(10*5.5*300/V, 10*S_H2O*300/V, 10*S_HEAT*300/V)"
```

Evaluate a future scalar checkpoint (once a v6 flow is accepted and its tag is distinct):

```
.venv/bin/python scripts/eval_scalars.py \
  --flow-checkpoint outputs/<date>/<flow-tag>/model_final.pth \
  --scalars-checkpoint outputs/<date>/<scalar-tag>/model_final.pth \
  --output outputs/evals/<date>_scalars_eval/eval_scalars.json
```

`scripts/eval_scalars.py` loads `cfg.geometry_dir` from the checkpoint, which on this checkout
is the stale `/Users/wb/Documents/Personal/experiments/...` path; see 5.5 before running it.
