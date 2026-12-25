# RANS transient collapse and scalar-run status (2026-12-22)

Prepared 2026-12-22 17:20 CET, repository
`/Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training`, HEAD `d847326`.

**Provenance.** Airflow checkpoint `outputs/2026-12-21/rans_finetune_5/model_final.pth`
(`fourier_mlp_v7_buoyancy_pressure`, iteration 48 000, four stages of 12 000). Scalars
checkpoint `outputs/2026-12-22/scalars_pinn/model_latest.pth` (`scalars_rff_mlp_v2`, iteration
11 000, `stage_index = 2`). Both read at 17:15 CET on 2026-12-22.

**Live-run caveat.** The 2026-12-22 scalar run is **not running**: its `launch.log` stops at
2026-12-22 15:20:20 (stage 2 refine, 6 051/20 000, total step 11 053), no process was alive at
17:14, and no `model_final.pth` or `model_interrupted.pth` exists. It is a stopped checkpoint,
not a finished run, and it is only 11 000 of 25 000 steps into its schedule. No training
process was active during this evaluation; the scalar audit was run on CPU
(`scripts/eval_scalars.py`, 256 samples, about 10 s) and wrote
`outputs/evals/2026-12-22_scalars_pinn/eval_scalars.json`.

**Data-free statement.** There is no measurement or CFD reference for this room in this
repository. Every gate below is an internal-consistency or physics-limit check. A checkpoint
that passes is internally consistent and physically admissible, **not** validated.

---

## 1. What is trained

### 1.1 Airflow / thermal RANS (`training/train_rans_temperature.py`)

| item | value |
| --- | --- |
| architecture | `fourier_mlp_v7_buoyancy_pressure`, 486 217 parameters, float32 |
| input (N, 12) | `x~, y~, z~, tau, mu_1..mu_6, theta_in, theta_room` (`to_features`, line 3119) |
| encoding | Fourier lift on the three spatial columns only, `n_f = 64`, trainable frequencies `(3, 64)`; `tau` and the six `mu` columns are concatenated **raw** (`FourierMLP.encode`, 2462-2468) |
| window information | **none**: the 12 columns carry no window index, so the same `f(x, mu, tau)` is used for all three transient windows and the steady stage |
| output (N, 5) | `u~, v~, w~, p~, theta` |
| closure | mixing-length eddy viscosity `nu_t = 0.03874 * \|u\| * l_m / L_ref`, `l_m = (H/10) tanh(kappa d / (H/10))` (2735-2752); skew-symmetric advection |
| stages | 4 x 12 000 steps (`--max-iters 12000` in `run_config.json` overrides the 6 000 / 4 000 / 4 000 / 6 000 defaults): window 1 [0, 15] s, window 2 [15, 75] s, window 3 [75, 300] s, steady 300 s |
| time scaling | `d_tau = dt * U_ref / L_ref` per window = 24.257 / 97.029 / 363.860 (`Scales.dt_tau`, 1634) |
| run period | 2026-12-21 14:21:29 -> 2026-12-22 05:50:47 = 55 753 s / 48 000 = 1.16 s/step on mps |
| warm start | `outputs/2026-12-20/rans_finetune_4/model_final.pth` (fourth finetune generation) |

Loss terms (15 in the transient stages, 13 in the steady stage where `ic` and `ic_t` are dropped,
`stage_keys` 4200-4202; reductions in `scalar_losses`, 3424):

| term(s) | reduction |
| --- | --- |
| `momentum_x/y/z` | mean square of the momentum residual (includes the transient term `du_dtau / dt_tau`, 2851) |
| `continuity` | mean square of `div u~` |
| `energy` | mean square of the theta residual (includes `dtheta_dtau / dt_tau`, 2920) |
| `windows` | mean square over three components, scaled by `(U_ref / u_max)^2 = 6.260` |
| `windows_t`, `walls_t` | mean square |
| `doors` | mean square over `[p~, du/dn_x, du/dn_y, du/dn_z]` |
| `flux`, `slab_flux`, `door_flux` | mean square of the normalised mass imbalances |
| `sealed` | mean L1 norm over the three components |
| `ic` | mean L1 norm of `u(tau=0) - u_prev(tau=1)` (3048-3060) |
| `ic_t` | mean square of `theta(tau=0) - theta_prev` |

Weights: ReLoBraLo relative-progress balancer with floors (ft5: `floor_continuity 2.0`,
`floor_windows 2.0`, `floor_momentum 0.5`, `floor_momentum_z 1.5`, `floor_energy 0.5`,
`floor_flux 0.75`, `floor_door_flux 0.25`, `floor_slab_flux 0.75`, `floor_windows_t 2.0`,
`floor_walls_t 0.25`).

### 1.2 Coupled scalars (`training/train_scalars_pinn.py`)

| item | value |
| --- | --- |
| architecture | `scalars_rff_mlp_v2`, 390 678 parameters (`cond_dim 89`, `n_rff 48`, width 256, 4 layers) |
| fields | dry CO2, water-vapour mole fraction, temperature |
| flow backbone | `outputs/2026-12-21/rans_finetune_5/model_final.pth`, sha256 `bbe05f6d25f48fbf...`, always queried at `tau = 1` (`FrozenFlowBackbone`, lines 732-770) |
| stages | 5 000 warmup (lr 1e-3 -> 5e-4, 2 000-step ramp) + 20 000 refine (lr 5e-4 -> 2.5e-5), 8 scenarios per step, 4 096 / 8 192 interior points, RAR every 1 000 (pool 12 000, fraction 0.15), audit every 5 000 |
| loss terms (12) | `pde_{co2,h2o,temp}` (CDR residual, advection-normalised), `win_{co2,h2o,temp}` (window exchange, gated by `tanh(tau / 0.02)`), `bc_{co2,h2o,temp}` (walls and doors), `mass_{co2,h2o}` and `energy_glob` (room-mean conservation) |
| floors | pde 0.5, window 0.75, bc 0.5, global 1.75 (sum 10.5 < 12) |
| run period | 2026-12-22 12:22:05 -> 15:20:20 = 10 691.6 s / 11 053 steps = 0.967 s/step average (1.00 s/step at the end) |

---

## 2. Findings

### Problem 1 — The transient is learned in stage 1 and destroyed by the stage-2 handoff

This is the answer to "why does the RANS model produce the steady state immediately, tau0 ~ tau1".

Stage-by-stage probe of `rans_finetune_5` (`.hermes/scratch/probe_tau_stages.py`, 1 200 interior
points drawn on the 192x128x64 mask, `mu = 0.3`, `theta_in = 0.2` (16 C), `theta_room = 0.4`
(22 C), CPU, float32):

| checkpoint | iteration / stage | speed mean tau 0 | tau 0.5 | tau 1 | T mean tau 0 -> 1 (C) | mean abs du/dtau (m/s per unit tau) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| `model_stage1.pth` | 12 000 / window 1 | **0.0005** | 0.3255 | 0.3337 | 22.00 -> 20.66 | 0.0257 |
| `model_stage2.pth` | 24 000 / window 2 | **0.3330** | 0.3333 | 0.3314 | 20.68 -> 20.69 | 0.0041 |
| `model_stage3.pth` | 36 000 / window 3 | 0.3314 | 0.3332 | 0.3327 | 20.70 -> 20.67 | 0.0028 |
| `model_final.pth` | 48 000 / steady | 0.3306 | 0.3325 | 0.3310 | 20.78 -> 20.70 | 0.0034 |

At the end of stage 1 the transient is **correct**: `tau = 0` is at rest (0.0005 m/s, max
0.021 m/s) at 22.00 C and `tau = 1` is the developed field at 20.66 C. After stage 2 it is
gone: `tau = 0` already carries the full 0.33 m/s field. Stage 4 does not create the collapse;
it only removes the last trace (du/dtau 0.0041 -> 0.0034 m/s per unit tau).

Final tau sweep of the same checkpoint (`.hermes/scratch/probe_transient_ft5.log`, same 1 200
points, window-1 parameterisation):

| tau | speed mean (m/s) | speed max (m/s) | T mean (C) | T min (C) |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.3306 | 3.985 | 20.78 | 16.03 |
| 0.10 | 0.3328 | 3.986 | 20.75 | 16.03 |
| 0.25 | 0.3332 | 3.978 | 20.74 | 16.03 |
| 0.50 | 0.3325 | 3.960 | 20.74 | 16.02 |
| 0.75 | 0.3319 | 3.944 | 20.72 | 16.02 |
| 1.00 | 0.3310 | 3.927 | 20.70 | 16.02 |

The speed is flat to 0.1 % across the whole window, and `T min` is 16.03 C at `tau = 0` — the
cold inlet jet is already in the room at the initial instant.

**Mechanism, in code.**

1. **One shared `tau` column for three windows.** The network input is
   `[x~, y~, z~, tau, mu_1..mu_6, theta_in, theta_room]`, `tau` being the window-local time in
   [0, 1] (`to_features`, 3119-3145; `evaluate` rebuilds the linked vector as
   `[x_tilde, tau, features[:, 4:]]`, 2641-2647). There is no window index, so the same function
   `f(x, mu, tau)` must serve window 1's initial condition (rest, 22 C at `tau = 0`) **and**
   windows 2 and 3's initial conditions (`tau = 0` = the previous window's field at `tau = 1`,
   `make_batch` 4411-4442, `previous_model` evaluated at `tau = 1`). The three targets collide
   at the same network input.
2. **The stage-2 handoff is what overwrites it.** Entering stage 2 the model is still at rest
   at `tau = 0` while the window-2 target at `tau = 0` is the developed field: `L_ic` jumps
   from 6.14e-5 at iteration 12 000 to 4.90e-2 at 12 001 (x 800; `w_ic` re-warms to 0.25 and
   climbs to 1.00 by 24 000), then settles at 3.89e-4 by 24 000. The least-conflict solution is
   a tau-flat field at the steady state: the probe measures exactly that (`tau = 0` speed
   0.0005 -> 0.3330 m/s, `|du/dtau|` 0.0257 -> 0.0041). Once flat, window 3's handoff is
   satisfied trivially by the flat field.
3. **Stage 4 locks it in.** In the steady stage `make_batch` pins `tau` to 1 for every row
   (4285-4286), the momentum and energy residuals drop the transient term (`dt_tau = None`,
   2851 / 2920), and `stage_keys` removes `ic` and `ic_t` (15 -> 13 terms, 4200-4202). For the
   last 12 000 steps nothing in the loss depends on `tau < 1`, so the effect of the `tau`
   column just decays.
4. **Amplifiers.** `tau` enters linearly (raw column), so `du/dtau` is small relative to the
   spatial variation from initialisation; the warm start from ft4 began from an already-flat
   field; the transient coefficient is `1/dt_tau` = 0.041 / 0.0103 / 0.00275 for windows 1/2/3,
   i.e. 1-3 orders below the steady momentum terms.

**Consequence.** Every `tau` in [0, 1] returns the 300 s field, so any time-dependent consumer
(the digital twin's flow time series, step-change filling, the `.vtu` timeline) gets the steady
state at t = 0. This does **not** affect the scalar stage: `FrozenFlowBackbone` hard-codes
`tau = 1` (line 763) and discards the flow's theta and p. The scalar model has a working
transient of its own (Section 2.3, S2/S6).

### Problem 2 — The RANS physics gates that still fail on ft5

Quoted from `docs/EVAL_2026-12-22_RANS_FINETUNE_5.md` (recomputed audit, `audit.json`, HEAD
`9027706`):

| gate | ft5 | target | verdict |
| --- | ---: | --- | --- |
| A1 flux / A7 inlet / A9 door | 0.9939 / 0.9867 / 0.9783 | 1 +/- 0.05 | pass |
| A4 divergence at mu 0.7 | 0.3617 | <= 0.40 | pass |
| A13 buoyancy delta w | -7.7e-6 m/s | > +0.02 m/s | **FAIL** |
| total shut-window inflow (single window_2, mu 0.3) | 7.34 % of Q_imp | <= 5 % | **FAIL** |
| single-window door/win | 0.857 | 0.85-1.15 | pass, lower edge |
| A10 / A14 / A11 / A12 / A2 / A3 | 1.0 / 0.176 / 0 / 0 / 0 / 0 | — | pass |

The A13 mechanism is already diagnosed in that report: the v7 thermal-pressure branch holds the
buoyancy hydrostatically (`dp/dz` -0.0204 / +0.0189 against a buoyancy term of -0.0202 /
+0.0201), so the vertical momentum residual collapsed 15-25x while `w` is unchanged
(-0.00977 / -0.00978 m/s for a 10 C and a 40 C inlet; plume centroids hot 1.59 m, cold 1.60 m).

### Problem 3 — The scalar model fails S1 at iteration 11 000; S2-S6 pass

`scripts/eval_scalars.py --flow-checkpoint outputs/2026-12-21/rans_finetune_5/model_final.pth
--scalars-checkpoint outputs/2026-12-22/scalars_pinn/model_latest.pth --device cpu`, output
`outputs/evals/2026-12-22_scalars_pinn/eval_scalars.json`. `all_passed = false`.

S1 closed room, 30 people, 300 s (`S1_pass` requires all three below their tolerance):

| quantity | measured | expected | rel err | gate | verdict |
| --- | ---: | ---: | ---: | --- | --- |
| dCO2 | +120.15 ppm | +119.73 ppm | 0.35 % | < 4 % | pass |
| dx_H2O | +3.934e-4 | +4.106e-4 | 4.19 % | < 4 % | **FAIL** (0.19 pp) |
| dT | +0.834 C | +0.743 C (Robin) | 12.2 % | < 10 % | **FAIL** |

Trend across the three checkpoints on record (all improving toward the analytic value):

| checkpoint | step | dCO2 (ppm / rel err) | dx_H2O (rel err) | dT (K / rel err) |
| --- | ---: | --- | --- | --- |
| `audit_005000.json` | 5 000 | 112.31 / 6.20 % | 3.778e-4 / 7.98 % | 0.9821 / 32.18 % |
| `audit_010000.json` | 10 000 | 115.25 / 3.74 % | 4.407e-4 / 7.33 % | 0.9967 / 34.15 % |
| `eval_scalars.json` | 11 000 | 120.15 / 0.35 % | 3.934e-4 / 4.19 % | 0.8336 / 12.19 % |

Passing gates at iteration 11 000:

| gate | numbers | verdict |
| --- | --- | --- |
| S2 empty-room flush (tau 0 / 0.05 / 0.2 / 1) | CO2 1400 -> 847 -> 460 -> 431 ppm; x 0.0261 -> 0.0075; T 28.0 -> 17.4 C, monotone | pass |
| S3 selective window_4 | near drop 977.5 ppm, far drop 919.9 ppm | pass |
| S4 occupancy slope per 10 people | CO2 36.08 ppm (analytic 39.9), h2o 1.305e-4 (analytic 1.369e-4), T 0.233 K | pass |
| S5 RH bounds | 36.78 - 40.02 % | pass |
| S6 tau = 0 reproduces phi0 | max error 0.0 | pass |

Scalar loss trajectory (`loss_history.csv`): stage 1 (5 000 steps) mean total 0.971, last 500
mean 0.584; stage 2 last 200 mean 0.553 (`pde_co2` 0.193, `pde_h2o` 0.110, `pde_temp` 0.077,
`win` 0.031/0.031/0.017, `bc` 0.033/0.033/0.019, `mass_co2` 0.018, `mass_h2o` 0.017,
`energy_glob` 0.013). Weights: the two mass terms sit on the 1.75 floor (1.85-1.87) and
`energy_glob` at 1.77; the rest 0.83-0.98. The scalar losses are not comparable with the
2026-12-13 run (v2 rescaled the advection terms).

### Problem 4 — The scalar run stopped at step 11 053 without a shutdown record

Facts: `launch.log` last line 2026-12-22 15:20:20, "Stage 2 refine | 6051/20000"; last CSV row
step 11 053 (stage_step 6 052, `seconds` 10 691.6); `model_latest.pth` written 15:19 at
iteration 11 000, `stage_index = 2`; `model_stage1.pth` written 13:39; no `model_final.pth`, no
`model_interrupted.pth`, no shutdown log line, no process alive at 17:14. The launched code
included the SIGINT/SIGTERM handler (commit `d847326`, 11:32, before the 12:22 launch), so a
handled stop would have written `model_interrupted.pth` and a log line. The process died
without a catchable signal (hard kill, OOM) or the handler could not run.

---

## 3. Recommendations (all NOT APPLIED)

The purpose of R1/R2 is to make the three transient windows representable at all: the current
12-column contract cannot hold three different initial conditions at the same input.

### R1 (primary) — Replace window-local `tau` with one global convective time `t~` over the 300 s horizon

What: keep the same 12-column layout, but column 3 carries
`t~ = t_window_start_tilde + tau_local * dt_tau_m`, i.e. `t~ = t * U_ref / L_ref` in
[0, 485.146], with joins at 24.257 s and 121.287 s of convective time. The three transient
stages then supervise three intervals of **one continuous trajectory** instead of three
separate functions that collide.

Why the physics is unchanged: the residual already uses `du_dtau / dt_tau` (2851) and
`dtheta_dtau / dt_tau` (2920), and with `t~ = t~_start + tau_local * dt_tau_m` the derivative
`d/d(t~) = (1/dt_tau_m) du/d(tau_local)` is exactly that term. Feed `du_d(t~)` and pass
`dt_tau = 1.0` for the transient stages; **neither residual function changes**
(`momentum_residual`, `energy_residual` keep their current form).

What changes:
- `Scales`: `d_tau` already exists (1634); add the cumulative joins
  `t~_join = [0, 24.257, 121.287, 485.146]` (derived from `d_tau`, not entered by hand).
- `to_features` (3119): the third value passed in is `t~`; the column order and `FEATURE_DIM = 12`
  are unchanged, but the meaning changes, so `MODEL_ARCH` must bump (e.g.
  `fourier_mlp_v8_global_time`) and `load_checkpoint` must refuse v7 files by name.
- `make_batch` (4280-4286): draw `tau_local` in the stage's interval as now (same warps,
  `tau_power`, budgets) and store `t~ = join[stage.window-1] + tau_local * d_tau[stage.window-1]`.
  Steady stage: `t~ = 485.146`.
- Initial condition (4411-4442): window 1 keeps its zero-velocity / `theta_room` IC at `t~ = 0`.
  Windows 2 and 3 no longer need a separate IC: their `t~ = join` is the same point where the
  previous interval ends, so continuity is automatic for a continuous network. Drop the `ic` and
  `ic_t` rows for windows 2-3 (or keep them as a frozen-anchor regulariser — the target would
  then be the frozen previous model evaluated at the **join** `t~`, the same point, so a
  converged model already satisfies it). `stage.transient` still gates the transient term; the
  steady stage is unchanged (`dt_tau = None`, 13 keys).
- Ramp (3865-3866, 3922-3923): replace the `if stage.window == 1: tanh(5 tau)` special case with
  one global function `tanh(5 * t~ / 24.257)`, which is 0 at `t~ = 0` and 0.9999 by the first
  join (no per-stage branch).
- Downstream feature builders must write `485.146` in column 3 instead of `1.0`: the scalar
  `FrozenFlowBackbone` (763), `inference/14_inference_scalars.py`, `scripts/eval_field_sweep.py`,
  `.hermes/scratch/eval_rans_2026-12-18.py`, `probe_*` scripts, and the tests that pin a
  `tau` in [0, 1]. A scalar checkpoint records the flow sha256 and `eval_scalars.py` refuses a
  mismatch, so the scalar model must be retrained against the new flow checkpoint.
- Tests to add before the run: (a) `t~` maps the three windows onto contiguous intervals with no
  overlap and the joins match `cumsum(d_tau)`; (b) `d/d(t~)` fed with `dt_tau = 1.0` equals the
  old `du_dtau / dt_tau` on the same field (a gate comparing the two evaluations); (c) the
  ramp is continuous at `t~ = 24.257` and 1 thereafter.

Acceptance, measured with `.hermes/scratch/probe_tau_stages.py` extended to the join times
(1 200 points, mu 0.3, 16 C in / 22 C room):
- end of stage 1: speed at `t~ = 0` < 0.01 m/s, T mean at `t~ = 0` = 22.0 C;
- end of stage 2: speed at `t~ = 0` still < 0.01 m/s (window 1's IC survives the window-2
  stage — this is the check the current run fails at 0.333 m/s); the field at `t~ = 24.257`
  is continuous (evaluate just below and just above the join, difference ~ 0) and near the
  developed 0.33 m/s; same at `t~ = 121.287`;
- end of stage 3: same three checks;
- end of stage 4: measure whether the transient survived 12 000 steady steps. This is the open
  risk: stage 4 supervises only `t~ = 485.146` (standing decision: stage 4 unchanged), so it
  may re-flatten. Record the end-of-stage-3 and final numbers before deciding; if stage 4
  erases it, the choice is either to accept a time-collapsed final checkpoint (and export the
  stage-3 checkpoint for time-dependent serving, accepting its slightly worse steady gates) or
  to change stage 4 to include a small share of non-final times — which reopens the standing
  decision and should be the user's call, not a silent edit.

Cost estimate: code change in one trainer + feature builders + tests, then one fresh flow run
(48 000 steps x ~1.2-1.4 s/step on mps = 16-19 h) and one fresh scalar run (25 000 x 1.0 s =
~7 h), because the arch bump invalidates the current scalar checkpoint's backbone fingerprint.

### R2 (alternative) — Keep local `tau` and add a window index input

What: add a window-id column (one-hot over the three windows plus a steady id, or a single 0..3
scalar) to the input, `FEATURE_DIM = 12 -> 13` (or 15). Each window then has its own function
`f_w(x, mu, tau)` with its own `tau = 0` IC, and the existing `ic`/`ic_t` handoff terms carry
the join `f_{w+1}(0) = f_w(1)`. Trade-off: the join is again a loss that can be traded off
(as it just was), whereas R1 makes it structural; R2 keeps the per-window `dt_tau` code path
unchanged and needs no change to `momentum_residual`/`energy_residual` either. Same arch bump,
same downstream feature-builder changes, same retrain requirement.

### R3 (no-flow-change fallback) — Stop serving the flow transient

If neither R1 nor R2 is authorised, pin every flow consumer to `tau = 1` and document the flow
model as a steady-300 s surrogate (the audit and the scalar backbone already only read `tau = 1`).
This keeps the twin from advertising a time series it cannot produce.

### R4 — Scalars run: resume rather than restart, then re-evaluate S1

Resume from `model_latest.pth` (iteration 11 000, `stage_index` 2) with the trainer's
`--resume` path; 13 949 refine steps remain at 1.00 s/step (~3 h 53 min) to the 25 000-step
end. Re-run `scripts/eval_scalars.py` at the end (not mid-stage). The three S1 numbers are all
moving toward the analytic value; moisture is 0.19 pp outside its gate and temperature 2.2 pp
outside, so the check to make is whether both cross by 25 000 steps. If temperature stalls
around 10-12 %, the Robin expectation versus the trainer's wall-loss term is the first thing to
re-examine (`closed_room_expected_delta_robin` vs `wall_loss_t`), not more steps.

### R5 — Flow gates left open on ft5

Unchanged from `docs/EVAL_2026-12-22_RANS_FINETUNE_5.md` recommendations 2-3: the only
residual-driven gate is the single-window mass gap (door/win 0.857 -> >= 0.9, total shut
inflow 7.34 % -> <= 5 %); A13 is not reachable by more iterations of the current objective
(hydrostatic rest state) and needs a formulation decision. Any R1/R2 rerun should keep both
targets in its evaluation.

### R6 — Investigate the stops

The scalar run died at 15:20:20 with no interrupted checkpoint. Check the macOS unified log or
`memory_pressure`/OOM record around 15:20 and whether the launch was a `nohup caffeinate` run
with the SIGINT/SIGTERM handler in place (`d847326` was committed at 11:32, before the 12:22
launch). Until this is understood, the same silent stop can happen again.

---

## 4. What this report does and does not establish

Established by measurement: the stage at which the transient is lost (end of stage 1 -> end of
stage 2), the flatness of the final checkpoint across tau, the code-level cause (shared tau
without a window index, contradictory IC targets at tau = 0, steady stage pinning tau = 1), the
nonzero L_ic at the stage-2 boundary, the S1/S2-S6 status of the scalar checkpoint at iteration
11 000 and its S1 trend, and the stopped state of the scalar run.

Not established: the tau probe is one mu / one thermal condition / window-1 parameterisation
on 1 200 points (the flatness was confirmed at a second probe, six tau values, same scene); the
scalar evaluation is at 11 000 of 25 000 steps and 256 audit points; and no recommendation has
been applied or tested, so the R1/R2 cost and the stage-4 survival are predictions, not
measurements. The stage-4 question (does a real transient survive 12 000 steady steps?) can
only be answered by the rerun.

---

## 5. Artefact index

| what | file |
| --- | --- |
| airflow final checkpoint | `outputs/2026-12-21/rans_finetune_5/model_final.pth` |
| airflow stage checkpoints (1-3) | `outputs/2026-12-21/rans_finetune_5/model_stage{1,2,3}.pth` |
| airflow audit + trajectory | `outputs/2026-12-21/rans_finetune_5/audit.json`, `audit_010000.json`, `audit_020000.json`, `audit_030000.json`, `audit_040000.json`, `audit_048000.json` |
| airflow loss history | `outputs/2026-12-21/rans_finetune_5/loss_history.csv`, `launch.log` |
| airflow evaluation report | `docs/EVAL_2026-12-22_RANS_FINETUNE_5.md` |
| airflow evaluation JSON + VTUs + figures | `outputs/evals/2026-12-21_rans_finetune_5/` |
| stage-by-stage tau probe (this session) | `.hermes/scratch/probe_tau_stages.py` |
| final tau sweep probe + log | `/Users/wb/.hermes/cache/scratch/probe_transient_ft5.py`, `.hermes/scratch/probe_transient_ft5.log` |
| scalars run directory | `outputs/2026-12-22/scalars_pinn/` (`run_config.json`, `launch.log`, `loss_history.csv`, `progress/`, `model_latest.pth`, `model_stage1.pth`, `audit_005000.json`, `audit_010000.json`, `audit_scalars.json`) |
| scalars evaluation JSON | `outputs/evals/2026-12-22_scalars_pinn/eval_scalars.json` |
| scalars evaluator | `scripts/eval_scalars.py` |
| trainers | `training/train_rans_temperature.py`, `training/train_scalars_pinn.py` |
