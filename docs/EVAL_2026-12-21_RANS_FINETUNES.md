# Evaluation of the 2026-12-19 / 2026-12-20 thermal RANS finetune chain

Date: 2026-12-21. Produced from the final checkpoints in

- `outputs/2026-12-19/rans_finetune/model_final.pth` — iteration 20 000
- `outputs/2026-12-19/rans_finetune_2/model_final.pth` — iteration 20 000
- `outputs/2026-12-20/rans_finetune_3/model_final.pth` — iteration 20 000
- `outputs/2026-12-20/rans_finetune_4/model_final.pth` — iteration 48 000

All four are `fourier_mlp_v6_thermal_mixing`, 486 088 parameters, float32, `data_free = true`.
The chain is a warm-start lineage: the 2026-12-18 `rans_temperature` (v5) model -> ft1 -> ft2 -> ft3 -> ft4.
Every run is a full second curriculum (stage 1 at iteration 0 with a fresh optimiser, scheduler,
balancer and history; lr reset to 5e-4 at window 1). ft4 is the only one with a longer schedule:
`--max-iters 12000` makes all four stages 12 000 steps (48 000 total) against
6 000 / 4 000 / 4 000 / 6 000 for the others. Wall clock: 6 h 21, 6 h 22, 6 h 26, 15 h 20.

Stage 4 is the steady stage (`t = 300 s`, 13 loss keys: `ic` and `ic_t` dropped, no transient
term); stages 1-3 are the transient windows [0, 15], [15, 75], [75, 300] s (15 keys). No
Traceback, error or non-finite loss line in any launch.log; the step-200 thermal health gate passed
in all four (`theta_std_noniso` 0.080 / 0.086 / 0.104 / 0.115).

## Method

The 2026-12-18 multi-case evaluator `.hermes/scratch/eval_rans_2026-12-18.py` was run unchanged
against each run directory (`--run ... --out outputs/evals/<date>_<tag>`):

- airflow: 9 cases (all closed, all open at mu 0.1/0.3/0.5/0.6/1.0, five open, half open, single
  window_2) at tau = 1, isothermal 22 C; fluxes through every patch and door, speed statistics,
  autograd divergence A4; FD divergence cross-check at mu = 0.5;
- thermal: 8 scenarios (3 isothermal, 2 cold/hot 4 K jets, 2 extreme 30 K jets, warm inlet / cold
  room) on 1 500 interior points; bounds, wall-band and aperture residuals; window thermal BC
  sweep at mu 0.01..1.0 (single window_2, 10 C in / 25 C room);
- the audit was recomputed with the current code and reproduced each `audit.json` to
  max abs diff <= 3.6e-7 (geometry loaded from the repo's `geometries/`; the checkpoint records the
  stale host path `~/Documents/Personal/experiments/...`, which does not exist here).

Extra probes for this review (`/Users/wb/.hermes/cache/scratch/`, logs in `.hermes/scratch/`):
the A13 momentum budget at the probe, wall-band vs interior speed, the single-window per-patch
fluxes, the tau sweep (transient check), the A10 ladder, and the ft4 case figures.

Reproduce:

```bash
cd /Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training
PYTHONPATH=. uv run python .hermes/scratch/eval_rans_2026-12-18.py --run outputs/2026-12-20/rans_finetune_4 \
  --out outputs/evals/2026-12-20_rans_finetune_4 --no-export
PYTHONPATH= uv run python /Users/wb/.hermes/cache/scratch/probe_finetunes.py
PYTHONPATH= uv run python /Users/wb/.hermes/cache/scratch/probe_transient.py
PYTHONPATH= uv run python /Users/wb/.hermes/cache/scratch/probe_a10.py
PYTHONPATH= uv run python /Users/wb/.hermes/cache/scratch/render_ft4_cases.py
```

## 1. Verdict

ft4 is the best checkpoint of the chain, and the chain improves on almost every airflow number
that moved. Three physicality problems remain or worsened:

1. **Buoyancy is still absent from the velocity field** (A13 `+0.00023 m/s` against a `> 0.02 m/s`
   target). The thermal contrast at the probe is now large (theta 0.105 cold vs 0.893 hot), so the
   earlier "no contrast at the probe" excuse is gone: the momentum equation is simply violated
   there by the full buoyancy term (measured, section 3) and the hot plume does not rise.
2. **The final checkpoints no longer carry the transient.** At tau = 0 the model already returns
   the steady 300 s field (speed mean 0.331 of 0.332 m/s at tau = 1, T mean 20.95 of 20.88 C); the
   window-1 initial condition (rest, 22 C) is violated. ft4, with the longer steady stage, is the
   flattest of the four.
3. **Single-window mass conservation fails** (door/win 0.797; 13.4 % of the imposed inflow enters
   through the five shut windows in total). The evaluator's per-window leak check passes (3.2 %)
   and hides the collective leak.

Borderline: A4 0.4003 at the audit's mu = 0.7 (gate `<= 0.40`), and A4 1.39 in the single-window
case, 0.79 at mu = 0.1. The longer run improved A4 monotonically across the chain.

## 2. Gate table across the chain (audit recomputed, matches audit.json)

| gate | ft1 (20k) | ft2 (20k) | ft3 (20k) | ft4 (48k) | target | ft4 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| A1 flux ratio | 0.9987 | 1.0032 | 1.0007 | 0.9954 | 1 +/- 0.05 | pass |
| A4 divergence | 0.7400 | 0.5657 | 0.4592 | 0.4003 | <= 0.40 | **fail (borderline)** |
| A5 wall slope | 0.332 | 0.313 | 0.296 | 0.294 | diagnostic (~1.0) | weak, falling |
| A6 sensitivity mean/min | 0.468/0.451 | 0.474/0.457 | 0.479/0.464 | 0.488/0.473 | diagnostic | rising slowly |
| A7 inlet fidelity mean/min | 1.0042/0.9983 | 0.9973/0.9910 | 0.9944/0.9914 | 0.9891/0.9868 | 1 +/- 0.05 | pass |
| A9 door throughflow | 1.0004 | 0.9980 | 0.9926 | 0.9821 | 1 +/- 0.05 | pass |
| A11 max-principle viol | 0 | 0 | 0 | 0 | < 0.3 C | pass (structural) |
| A12 isothermal theta dev / drift | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | < 0.02 / < 0.03 | pass (structural) |
| A13 buoyancy delta w | -0.00026 | -0.00017 | +0.00012 | +0.00023 | > +0.02 m/s | **fail (87x short)** |
| A14 thermal response | 0.1210 | 0.1334 | 0.1431 | 0.1641 | > 0.02 | pass |
| A3 quiescent max speed | 0 | 0 | 0 | 0 | exactly 0 | pass |
| A2 sealed-pane speed | 0 | 0 | 0 | 0 | 0 | pass |
| A8 door share spread | 0.019 | 0.016 | 0.013 | 0.010 | symmetric | fine |
| A10 monotone | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | false negative (section 3.6) |

A11/A12 are now exact by construction: the v6 trunk never sees `theta_in`/`theta_room` and the
mixing-fraction head is bounded, so they can no longer fail unless the architecture changes. They
are no longer evidence that the thermal physics is learned.

## 3. Multi-case results and issues

### 3.1 Airflow sweep (win\_over\_imp / door\_over\_win)

| case | ft1 | ft2 | ft3 | ft4 |
| --- | --- | --- | --- | --- |
| all open mu 0.1 | 0.760 / 1.239 | 0.829 / 1.176 | 0.870 / 1.114 | 0.922 / 1.038 |
| all open mu 0.3 | 1.007 / 0.977 | 1.004 / 0.981 | 1.001 / 0.979 | 0.992 / 0.971 |
| all open mu 0.5 | 1.003 / 0.970 | 0.997 / 0.976 | 0.993 / 0.976 | 0.989 / 0.973 |
| all open mu 0.6 | 1.003 / 0.966 | 0.998 / 0.972 | 0.994 / 0.973 | 0.989 / 0.975 |
| all open mu 1.0 | 0.974 / 0.952 | 0.975 / 0.955 | 0.979 / 0.953 | 0.982 / 0.958 |
| five open, w1 shut | 0.969 / 0.959 | 0.975 / 0.962 | 0.978 / 0.960 | 0.982 / 0.963 |
| half open mu 0.6 | 1.007 / 0.949 | 0.999 / 0.959 | 0.993 / 0.965 | 0.988 / 0.966 |
| single window_2 mu 0.3 | 1.038 / 0.764 | 1.066 / 0.735 | 1.073 / 0.738 | 1.048 / 0.797 |

- Inlet delivery range across all cases: 0.714-1.023 (ft1), 0.804-1.018, 0.848-1.012, 0.908-0.995
  (ft4) — the 0.85 floor is now met everywhere, driven by the mu = 0.1 corner (was 0.760 overall
  in ft1).
- A4 per case, ft4: closed 0.000, mu 0.1 0.788, mu 0.3 0.475, mu 0.5 0.373, mu 0.6 0.361,
  mu 1.0 0.449, five open 0.557, half open 0.744, single window 1.392. Divergence is still 2-3.5x
  worse than the audit at low opening counts.
- Speed stays monotone in mu (mean 0.106 -> 0.338 -> 0.666 -> 1.082 m/s); the room is exactly still
  with all windows shut; shut-pane flux is zero.
- Wall band is slower than the interior at both mu 0.5 and mu 1.0, but the ratio creeps up with
  each generation: 0.592 -> 0.600 -> 0.610 -> 0.645 (A5 falling 0.332 -> 0.294). The wall layer
  is weakening slightly.
- Peak speed at mu = 1.0 is 13.3 m/s in ft4 (14.3 in ft1), at (2.14, 0.16, 0.61) m — the door_0
  aperture throat, not a spurious internal jet. It is expected from continuity: six windows total
  10.55 m2 against 4.22 m2 of doors, so `U_ref = 12.51 m/s`; the peak is 1.06 x U_ref and the mean
  door speed is 10.2 m/s.
- FD vs autograd divergence at mu = 0.5: 0.730 / 0.808 (ft1), 0.566 / 0.625, 0.468 / 0.540,
  0.439 / 0.373 (ft4). The two readings agree to 10-18 % and the ratio now flips sides (FD is
  larger than autograd in ft4), so neither is a clean confirmation of the other.

### 3.2 Single-window mass conservation (ft4, window_2 mu 0.3, Q\_imp 2.28 m3/s)

- open window_2 delivers 2.088 m3/s (delivery 0.915 of imposed);
- the five shut windows carry 0.057, 0.061, 0.057, 0.073, 0.057 m3/s **inward** each
  (0.305 m3/s total = 13.4 % of Q_imp; 19.0 / 17.6 / 17.0 / 13.4 % across the chain);
- the doors pass 1.908 m3/s, i.e. door/win 0.797: 0.49 m3/s (20 %) of what enters is unaccounted
  for; A4 = 1.392 there.
- The evaluator's `leak` column is the max over single shut patches (3.2 %), so the "shut window
  < 5 %" check passes while the room breathes 13 % of its imposed flow through the closed windows.
- All other cases are fine: five-open leak 0.34 %, half-open 0.26 %, door/win 0.96-0.98.

### 3.3 Thermal scenarios (ft4; mean T / rms from room / min / max / wall rms / aperture rms, C)

| scenario | ft1 | ft2 | ft3 | ft4 |
| --- | --- | --- | --- | --- |
| iso 19 / 25 / 34 | exact | exact | exact | exact |
| cold jet 16 in / 22 room | 21.32 / 1.65 / 16.01 / 22.00 / 0.19 / 0.23 | 21.23 / 1.76 / 16.03 / 22.00 / 0.14 / 0.18 | 21.13 / 1.87 / 16.02 / 22.00 / 0.11 / 0.14 | 20.85 / 2.11 / 16.02 / 22.00 / 0.07 / 0.09 |
| cold jet 10 in / 25 room | 23.31 / 4.11 / 10.03 / 25.00 / 0.48 / 0.56 | 23.07 / 4.39 / 10.06 / 25.00 / 0.34 / 0.45 | 22.84 / 4.67 / 10.06 / 25.00 / 0.28 / 0.35 | 22.13 / 5.28 / 10.05 / 25.00 / 0.18 / 0.22 |
| hot jet 40 in / 25 room | 26.69 / 4.11 / 25.00 / 39.97 / 0.47 / 0.57 | 26.93 / 4.39 / 25.00 / 39.93 / 0.34 / 0.45 | 27.16 / 4.67 / 25.00 / 39.93 / 0.28 / 0.36 | 27.86 / 5.27 / 25.00 / 39.95 / 0.19 / 0.22 |
| warm inlet 34 / cold room 16 | 18.03 / 4.94 / 16.00 / 33.97 / 0.57 / 0.68 | 18.32 / 5.27 / 16.00 / 33.92 / 0.41 / 0.54 | 18.60 / 5.61 / 16.00 / 33.92 / 0.34 / 0.42 | 19.43 / 6.33 / 16.00 / 33.94 / 0.22 / 0.26 |

- Window thermal BC is now met down to mu = 0.01: aperture rms 0.57 -> 0.49 -> 0.34 -> 0.22 C
  (the 2026-12-18 v5 run read 10.1 C there). Wall-band residual falls 0.48 -> 0.18 C in the
  strongest case. Bounds hold in every scenario and every exported 96x64x32 volume (T range
  16.01..22.00, 10.04..25.00, 25.00..39.96 C etc.), isothermal volumes are constant to float32.
- The volume-mean drifts further from the room with each generation (cold 10/25: 23.31 -> 22.13 C,
  rms 4.11 -> 5.28 C; 16/22: 21.32 -> 20.85 C, rms 1.65 -> 2.11 C) while the aperture and wall
  residuals shrink. With only a weak wall sink and no reference, this is not a pass/fail by
  itself, but it is the number that moved most in ft4 and should be a deliberate decision (the
  steady mean is set by how much wall heat exchange the field actually uses).

### 3.4 Buoyancy (the A13 failure, measured)

At the audit probe (window_2, mu = 0.08, 1.5 m inward, 64-point ring, theta_room = 0.5):

| quantity (ft4) | theta_in = 0 (10 C) | theta_in = 1 (40 C) |
| --- | ---: | ---: |
| theta at probe | 0.105 | 0.893 |
| w at probe | -0.01286 m/s | -0.01262 m/s |
| buoyancy term Ri\_0 (theta - theta\_room) | -0.0193 (-0.390 m/s2) | +0.0192 (+0.388 m/s2) |
| dp/dz (tilde) | +0.0009 | +0.0009 |
| vertical momentum residual (mean / rms, tilde) | +0.0202 / 0.0202 | -0.0183 / 0.0183 |

- The probe now carries a real thermal contrast (theta 0.105 vs 0.893, i.e. ~24 C), unlike the v5
  run (0.50 vs 0.48). The vertical momentum residual there equals the **negative of the buoyancy
  term**: advection ~ 0, dp/dz ~ 0.001, viscosity small, so nothing balances buoyancy and the
  field does not respond (w identical for 10 C and 40 C inlet; delta w +0.00023 m/s, 87x below
  0.02 m/s). The buoyancy branch (`dtheta_in * buoyancy_vel`, zero-init) contributes
  ~2e-5 in tilde velocity units.
- Warm-minus-cool vertical velocity on the cold-jet case is the right sign but shrinking with the
  chain: +0.0236 (ft1), +0.0204 (ft2), +0.0121 (ft3), +0.0077 m/s (ft4).
- Plume vertical centroid in the ft4 exported volumes (points with |T - T_room| > 1 C):
  hot 1.61 m, cold 1.61 m; window centre z = 1.59 m, room 0-3.14 m. No rise, no sinking.
- The buoyancy term is in the residual (`momentum_residual`, Ri\_0 = 0.0488) and the probe residual
  is not small: it is ~0.02 tilde, which is exactly the buoyancy force. In the final stage-4 loss
  the vertical momentum term sits at ~1e-4 through all four runs (ft1 9.97e-5, ft4 9.90e-5) and
  does not fall. This is the remaining physics failure, and it is now a training/objective
  problem (the low-speed buoyant rows keep their full buoyancy residual), not a missing thermal
  contrast.

### 3.5 Transient: the final checkpoints have no filling stage

Evaluated for window 1 at mu = 0.3, theta_in = 0.2 (16 C), theta_room = 0.4 (22 C), 1 200 interior
points:

| checkpoint | speed mean tau 0 -> 1 (m/s) | T mean tau 0 -> 1 (C) | T std at tau 0 (C) |
| --- | --- | --- | --- |
| ft1 | 0.2826 -> 0.3077 | 21.39 -> 21.34 | 1.46 |
| ft2 | 0.3152 -> 0.3195 | 21.31 -> 21.25 | 1.52 |
| ft3 | 0.3229 -> 0.3284 | 21.21 -> 21.16 | 1.61 |
| ft4 | 0.3331 -> 0.3315 | 20.95 -> 20.88 | 1.73 |

At tau = 0 (window-1 initial condition) the model already returns the developed field: ft4 mean
speed 0.333 m/s and max 4.23 m/s at tau = 0 (the IC is the zero field) and T is already 20.95 C with
std 1.73 C rather than 22.0 C uniform. The run's own inference snapshots agree: ft4
`iter_010000_t015`, `iter_020000_t075`, `iter_030000_t300`, `iter_040000_t300` all read mean speed
0.343 m/s, T mean 21.04 / 21.00 / 20.98 / 20.91 C.

Mechanism: stage 4 is the steady stage and is the last stage. It drops the transient term and the
`ic`/`ic_t` losses (15 -> 13 keys, `stage_keys`), and its field is trained at tau = 1 only, so
nothing constrains the tau dependence any more; the model settles to the steady field at every
tau. Because the steady stage is the longest (6k default, 12k in ft4), ft4 is the flattest of the
four. Any use of the model for a time-dependent prediction (digital-twin `/predict/series`,
step-change filling) currently gets the 300 s field at t = 0.

### 3.6 A10 monotone: threshold false negative

The audit writes `A10_monotone = 0.0`, `A10_worst_slope = 0.0` in all four runs. Reproduced on
ft4: each one-window ladder (one mu 0 -> 1, other five at 0.7, door median discharge) is strictly
linear and positive, 13.05 -> 16.90 m3/s in every ladder, slope +3.85 m3/s per unit mu. But
`a10_monotone` first requires span/mean >= 0.30, and the span/mean is 0.257, so it returns
`reason = "Q_win barely moves"` with `swept = []`. The gate cannot pass a one-window ladder whose
total is dominated by five windows fixed at 0.7; the sweep's own monotone check (mean speed
0.106 -> 0.338 -> 0.666 -> 1.082 m/s) passes. Either lower the spread threshold for a
one-parameter ladder or hold the other five at 0.

### 3.7 Loss-gate notes on warm starts

`L_windows_t` "drop >= 10x" fails in every finetune (2.26 / 1.40 / 1.34 / 1.70x) but the gate is a
fresh-run criterion: the runs start warm at 4.6e-4 .. 8e-5 and end at 2.0e-4 .. 3e-5, i.e. 45x
(ft1) to 300x (ft4) below the v5 run's 9.0e-3. `L_walls_t` passes in all (9e-5, 7e-5, 5e-5, 6e-5).
Stage-4 mean total falls 1.26e-2 -> 1.08e-2 -> 9.46e-3 -> 9.23e-3 (ft1 -> ft4), with continuity
1.76e-3 -> 1.05e-3, energy 5.2e-4 -> 2.1e-4, windows 1.03e-3 -> 2.7e-4, windows\_t 2.9e-4 ->
7.1e-5 and doors 3.0e-4 -> 1.5e-4; vertical momentum stays ~1e-4.

## 4. What is established and what is not

Established by measurement on these checkpoints: the airflow convergence improvements above, the
window/wall thermal boundary behaviour (BC residuals 0.22 C at mu = 0.01), the exact bounding of
T, the single-window mass imbalance and shut-window inward leak, the absent buoyancy response and
its momentum-residual signature, and the collapsed tau dependence.

Limits: data-free (no measurement or CFD reference — consistency only, not accuracy); evaluation
at tau = 1 only for the sweep; 96x64x32 inference lattice (cannot resolve the 0.12 m wall layer);
the A13 probe is one geometry (window_2, mu 0.08, 1.5 m inward) and the audit's A4 is sampled at
mu = 0.7; the 2026-12-18 v5 parent is not present on this machine, so chain comparisons are to
audits recorded in the previous report.

## 5. Recommendations (agreed 2026-12-21; revised by the v7 Option B review)

Revised 2026-12-21 after review: `thermal_rans_v7_option_b_implementation_plan.md` supersedes the
first draft of items 1-4 and 7. The constraints stand: the residual functions are not changed (no
per-window or per-row normalisation of `windows`, `flux`, `slab_flux`, `door_flux`, and nothing
reshaped inside `momentum_residual` / `continuity` / `energy_residual`), and stage 4 is not
changed. Stage 4's `previous_model` is the end of window 3 (t = 300 s), so keeping `ic` there pins
tau = 0 to that field, cements a flat field and spends 3,200 IC rows on it; every downstream
consumer (`train_scalars_pinn.py`, `audit_field`, `export_snapshot`) queries tau = 1.

1. **Buoyancy (A13): add the thermal pressure p' (Option B).** In v6 the pressure head reads only
   the theta-free trunk, so no theta-dependent pressure gradient exists; the only theta-dependent
   momentum term was the velocity, whose divergence cannot stay zero. v7 adds a 4th zero-init
   output to `buoyancy_vel`, `p' = (theta_in - theta_room) * buoy[:, 3]`, added to the pressure
   head (isothermal rows unchanged, A12 stays exact; parameter count 486,088 -> 486,217). A v6
   warm start copies all weights and leaves the new row zero, so step 0 is bit-identical to ft4.
   Raise only `floor_momentum_z` from 0.5 to 1.5 (steady floor sum 11.0 < 13); the balancer held
   momentum_z at 0.9-0.95 unaided while the probe residual equalled the buoyancy term. Acceptance:
   A13 > +0.02 m/s, warm-minus-cool vertical velocity > +0.02 m/s on the cold-jet case, hot plume
   centroid above the window centre and cold below it.
2. **Stage 4 stays as it is.** Do not add `ic`/`ic_t` back and do not add a tau = 0 gate to the
   evaluation.
3. **Single-window mass gap: sampler and gates only.** `sample_parameters` already draws 1-2 open
   windows on the forced buoyant row (mu 0.03-0.15) and 2-3 windows on the second sparse row, so a
   single open window above mu 0.15 was never drawn in an 8-row batch. Sparse row 1 becomes one
   open window at mu uniform in [0.2, 1.0]. The evaluator gains a total shut-window inflow gate
   (sum of per-patch magnitudes / Q_imp <= 5 %) beside the per-patch max, and a single-window
   door/win gate (0.85-1.15 at window_2 mu 0.3).
4. **A10 gate.** The one-parameter ladder is linear and rising and its exact span/mean is 0.25
   against the 0.30 spread floor, so the gate returned "Q_win barely moves" (ft4 measured 0.257,
   ladder 13.05 -> 16.90 m3/s, slope +3.85). Lower the default spread to 0.15 and pin a rising and
   a flat ladder in tests.
5. **A11/A12.** Record them as structural guarantees of the v6/v7 head (bounded mixing fraction,
   theta-free trunk), checked at 1e-6, not as evidence that the thermal physics is learned.
   Evidence gates: A4, A13, A14, the multi-case sweep, A10.
6. **Wall thermal closure — a decision, not a code tweak.** Unchanged from the first draft: the
   strong-contrast room mean moves toward the inlet with each generation (cold 10/25: 23.3 -> 22.1
   C, rms from room 4.1 -> 5.3 C) while the wall and aperture residuals shrink; with only a weak
   wall condition at theta_room (`floor_walls_t = 0.25`) the steady mean is set by how much wall
   exchange the field happens to use. If the intended room stays near theta_room, that closure
   needs a stated wall heat-transfer coefficient rather than a weak penalty.
7. **Next run and its acceptance gates.** One more warm start without items 1-4 will move A4 only
   (0.4003 against a 0.40 gate); it will not move A13 (0.0002 m/s in all four runs). Carry 1-4,
   run the 100-step production-grid probe, then require: A1/A7/A9 at 1 +- 0.05; A4 <= 0.40 at the
   audit's mu = 0.7; A10_monotone = 1.0; A11/A12 structural; A13 > +0.02 m/s with the plume
   centroid ordering; A14 > 0.02; single-window (window_2, mu 0.3) door/win 0.85-1.15 with total
   shut-window inflow <= 5 % of Q_imp. The evaluator's `L_windows_t drop >= 10x` is a fresh-run
   gate and reads FAIL on a warm start (ft1-ft4: 1.30-2.26x; absolute value 45-300x below the v5
   run), so judge the run by the gates above rather than by `all_passed`.

## 6. Artefact index

| artefact | path |
| --- | --- |
| evaluation script (2026-12-18, unchanged) | `.hermes/scratch/eval_rans_2026-12-18.py` |
| per-run results (JSON + logs) | `outputs/evals/2026-12-19_rans_finetune/`, `..._rans_finetune_2/`, `outputs/evals/2026-12-20_rans_finetune_3/`, `outputs/evals/2026-12-20_rans_finetune_4/` |
| ft4 multi-case figures (8 PNG, terminal-printed) | `outputs/evals/2026-12-20_rans_finetune_4/figs/` |
| ft4 12 case volumes (133 383 points each) | `outputs/evals/2026-12-20_rans_finetune_4/*.vtu` |
| extra probes (script + log) | `/Users/wb/.hermes/cache/scratch/probe_{finetunes,transient,a10}.py`, `.hermes/scratch/*.log` |
| run directories | `outputs/2026-12-19/rans_finetune/`, `rans_finetune_2/`, `outputs/2026-12-20/rans_finetune_3/`, `rans_finetune_4/` |
