# Evaluation of rans_finetune_5 (v7 thermal RANS, 2026-12-21)

Date: 2026-12-22. Subject checkpoint: `outputs/2026-12-21/rans_finetune_5/model_final.pth`
(`fourier_mlp_v7_buoyancy_pressure`, 486 217 parameters, float32, iteration 48 000, four stages of
12 000 steps), warm-started from `outputs/2026-12-20/rans_finetune_4/model_final.pth`
(`fourier_mlp_v6_thermal_mixing`), run 2026-12-21 14:21 -> 2026-12-22 05:50 (15 h 29 min on mps,
55 753 s / 48 000 steps = 1.16 s/step average). `data_free = true`; no non-finite or Traceback line
in `launch.log`; the final audit was recomputed with the current code (HEAD `9027706`) and matches
`audit.json` to 2.7e-7.

There is no measurement or CFD reference for this room in this repository: every gate is an
internal-consistency or physics-limit check. A passing checkpoint is physically admissible, not
validated.

## Method

- Multi-case evaluator `.hermes/scratch/eval_rans_2026-12-18.py` (with the 2026-12-21 gates):
  9 airflow cases (all closed, all open at mu 0.1/0.3/0.5/0.6/1.0, five open, half open, single
  window_2) at tau = 1, isothermal 22 C; 8 thermal scenarios; window thermal BC sweep at
  mu 0.01..1.0; buoyancy probe (window_2 mu 0.08, 1.5 m inward, 64-point ring); FD divergence
  cross-check at mu = 0.5 (500 points); 12 VTU volumes (96x64x32, 133 383 points each).
- Probes (`.hermes/scratch/`, scripts in `/Users/wb/.hermes/cache/scratch/`): momentum budget at
  the A13 probe (`probe_finetune5.py`), tau sweep at window 1 mu 0.3 (`probe_transient_ft5.py`),
  plume centroids, peak-speed location and 8 case figures (`render_ft5_cases.py`).
- Scalar backbone load test: `training.train_scalars_pinn.FrozenFlowBackbone` on this checkpoint.

Reproduce:

```bash
cd /Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training
PYTHONPATH=. uv run python .hermes/scratch/eval_rans_2026-12-18.py \
  --run outputs/2026-12-21/rans_finetune_5 --out outputs/evals/2026-12-21_rans_finetune_5
PYTHONPATH= uv run python /Users/wb/.hermes/cache/scratch/probe_finetune5.py
PYTHONPATH= uv run python /Users/wb/.hermes/cache/scratch/probe_transient_ft5.py
PYTHONPATH= uv run python /Users/wb/.hermes/cache/scratch/render_ft5_cases.py
```

## 1. Verdict

**Physical enough? Not yet, for two reasons, and the main one got worse in a subtle way.**

1. **Buoyancy is still absent from the velocity field, and the v7 p' branch now hides it in the
   residual.** A13 = -7.7e-6 m/s against `> 0.02 m/s` (ft4: +0.00023; no improvement in five runs).
   The momentum budget at the probe shows why the residual no longer complains: dp/dz is now
   -0.0204 / +0.0189 (tilde) against a buoyancy term of -0.0202 / +0.0201, so the vertical
   momentum residual collapsed from rms 0.0202 / 0.0183 (ft4) to 0.0007 / 0.0014 — the pressure
   gradient carries the buoyancy **hydrostatically** and w stays at -0.00977 / -0.00978 m/s for a
   10 C and a 40 C inlet. The buoyancy head itself shows what was learned:
   `buoyancy_vel.4.weight` row max |w| = [0.0009, 0.0022, 0.0007, **0.2047**] — the three velocity
   rows stayed at ~0.002 while the pressure row grew to 0.205. Plume centroid: hot 1.59 m, cold
   1.60 m (window centre 1.59 m); w inside the plume -0.0008 m/s, equal outside.
2. **Single-window mass gap is halved but still above the gate:** total shut-window inflow 7.34 %
   of Q_imp (ft4 13.4 %; gate <= 5 %), door/win 0.857 (ft4 0.797; gate 0.85-1.15, passes at the
   lower edge), A4 = 1.346 in that case.

Everything that improved: A4 0.4003 -> **0.3617** (now passes <= 0.40), A10 **1.0** (the
threshold fix works), A14 0.164 -> 0.176, wall/aperture thermal residuals lower (0.16-0.20 C),
single-window shut inflow 13.4 % -> 7.3 %, doors/win 0.797 -> 0.857.

**Ready to train the scalars model? No against the written gate list (two gates fail: A13 and
total shut-window inflow, plus the plume-ordering criterion). Mechanically it loads:** the
`FrozenFlowBackbone` test loads the checkpoint and `query` returns finite `u_flow` (m/s), `nu_t`
(m^2/s) and `shear_z2` at tau = 1 (the backbone always queries tau = 1, so the collapsed tau
dependence does not block the scalar stage). The five scalar fixes planned from the 2026-12-18
readiness assessment were applied on 2026-12-18 20:06-20:10 (commits `d7e6310` .. `e741b2b`;
`SCALAR_MODEL_ARCH = scalars_rff_mlp_v2`), the scalar test files pass (41 passed) and a `--smoke`
run against this checkpoint completes (4 steps, backbone sha256 `bbe05f6d...`, audit writes the
S2 means). No scalar run has been launched with the v2 code yet; the launch is held by the flow
acceptance table (section 4), not by scalar code.

**Should you fine-tune more for divergence? No — not for divergence, and not on the current
objective for A13.** A4 at the audit condition is already past the gate (0.3617); the places
where divergence is bad (single-window 1.35, half-open 0.66, mu 0.1 0.80) are the weak-flow
corners that carry the same single-window mass defect (door/win 0.857, 7.3 % shut inflow), and
the FD cross-check at mu 0.5 (0.436) is unchanged from ft4 (0.439). More iterations of the current
loss cannot fix A13 either: at the probe the vertical momentum residual is already ~0.001, so
there is nothing left for the gradient to descend — the field sits in a steady, hydrostatic,
quiescent equilibrium that satisfies the residual with dp/dz balancing buoyancy. Breaking that
needs a change in the formulation (or accepting it as a documented limitation), not more steps.
If another flow run is wanted, its measurable target is the single-window mass gap (door/win to
>= 0.9, total shut inflow <= 5 %), which is also the worst A4 case.

## 2. Gate table (audit, recomputed)

| gate | ft4 (v6, 48k) | ft5 (v7, 48k) | target | ft5 |
| --- | ---: | ---: | --- | --- |
| A1 flux ratio | 0.9954 | 0.9939 | 1 +/- 0.05 | pass |
| A4 divergence (mu 0.7) | 0.4003 | 0.3617 | <= 0.40 | pass |
| A5 wall slope | 0.294 | 0.309 | diagnostic (~1.0) | weak, still falling |
| A6 sensitivity mean/min | 0.488/0.473 | 0.496/0.479 | diagnostic | flat/slow |
| A7 inlet fidelity mean/min | 0.9891/0.9868 | 0.9867/0.9824 | 1 +/- 0.05 | pass |
| A9 door throughflow | 0.9821 | 0.9783 | 1 +/- 0.05 | pass |
| A11 max-principle violation | 0 | 0 | < 0.3 C | pass (structural) |
| A12 isothermal theta dev / drift | 0 / 0 | 0 / 0 | < 0.02 / < 0.03 | pass (structural) |
| A13 buoyancy delta w | +0.00023 | -0.0000077 | > +0.02 m/s | **FAIL** |
| A14 thermal response | 0.1641 | 0.1757 | > 0.02 | pass |
| A3 quiescent max speed | 0 | 0 | exactly 0 | pass |
| A2 sealed-pane speed | 0 | 0 | 0 | pass |
| A8 door share spread | 0.010 | 0.0089 | symmetric | fine |
| A10 monotone | 0.0 (false negative) | 1.0 | 1.0 | pass |
| single-window door/win (new) | 0.797 | 0.857 | 0.85-1.15 | pass (lower edge) |
| total shut-window inflow (new) | 0.134 | 0.0734 | <= 0.05 | **FAIL** |
| shut-window per-patch max leak | 0.032 | 0.0216 | <= 0.05 | pass |
| inlet delivery range | 0.908-0.995 | 0.920-0.992 | 0.85-1.15 | pass |
| low-mu aperture rms | 0.22 C | 0.154 C | < 3 C | pass |
| L_walls_t final | 6e-5 | 6.7e-6 | < 1e-3 | pass |
| L_windows_t drop | 1.70x | 4.08x | >= 10x (fresh run) | warm start, see 3.6 |

Audit trajectory (10k / 20k / 30k / 40k / 48k): A4 0.418 / 0.428 / 0.435 / 0.377 / 0.362;
A13 +2.3e-5 / -2.4e-4 / -4.3e-4 / +1.7e-4 / -7.7e-6; A14 0.190 / 0.177 / 0.176 / 0.174 / 0.176;
A10 = 1.0 at every audit. A4 rose through stage 2-3 and fell only in the last 12 000 steps; A13
never leaves +/- 4.5e-4 in any audit.

## 3. Multi-case results

### 3.1 Airflow sweep (win/imp / door/win, A4, shut inflow)

| case | ft4 win/imp / door/win | ft5 win/imp / door/win | ft5 A4 | ft5 shut_tot |
| --- | --- | --- | ---: | ---: |
| all closed mu 0 | 0 / 0 | 0 / 0 (speed 0) | 0.000 | 0 |
| all open mu 0.1 | 0.922 / 1.038 | 0.933 / 1.029 | 0.796 | 0 |
| all open mu 0.3 | 0.992 / 0.971 | 0.990 / 0.969 | 0.463 | 0 |
| all open mu 0.5 | 0.989 / 0.973 | 0.986 / 0.974 | 0.339 | 0 |
| all open mu 0.6 | 0.989 / 0.975 | 0.985 / 0.976 | 0.325 | 0 |
| all open mu 1.0 | 0.982 / 0.958 | 0.984 / 0.959 | 0.388 | 0 |
| five open, w1 shut | 0.982 / 0.963 | 0.983 / 0.965 | 0.499 | 0.0034 |
| half open mu 0.6 | 0.988 / 0.966 | 0.985 / 0.968 | 0.663 | 0.0052 |
| single window_2 mu 0.3 | 1.048 / 0.797 | 1.026 / 0.857 | 1.346 | 0.0734 |

- Speed stays monotone in mu (mean 0.110 / 0.336 / 0.670 / 1.099 m/s); max 12.86 m/s at mu 1.0.
- Peak speed in the exported mu 1.0 volume: 13.55 m/s at (2.14, 0.16, 0.61) m, the door_0
  throat, 0.474 m from the wall; 1.08 x U_ref (12.51 m/s) as expected from the area ratio.
- FD vs autograd divergence at mu 0.5: FD 0.436 (500 pts; ft4 0.439), 1 500-point autograd case
  value 0.339, audit 0.3617 at mu 0.7. ft1..ft4 FD: 0.730 / 0.566 / 0.468 / 0.439.
- Wall band (near < 0.4 m vs far > 0.8 m): ratio 0.666 at mu 0.5 and 0.679 at mu 1.0 (ft4: 0.645 /
  0.663) — the wall layer keeps weakening slowly.

### 3.2 Single-window mass conservation (window_2 mu 0.3, Q_imp 2.283 m3/s)

- open window_2 delivers 2.176 m3/s (delivery 0.953 of imposed);
- the five shut windows carry 0.022 / 0.032 / 0.034 / 0.049 / 0.029 m3/s = 0.168 m3/s total
  (7.34 % of Q_imp; ft4: 0.305 m3/s, 13.4 %; the per-patch max is 2.2 %, passes);
- doors pass 2.008 m3/s (1.004 + 1.004), door/win 0.857 (ft4 0.797); 0.335 m3/s of the inflow is
  unaccounted for; A4 = 1.346 there.

### 3.3 Thermal scenarios (mean C / rms from room / wall-band rms / aperture rms)

| scenario | ft4 | ft5 |
| --- | --- | --- |
| iso 19 / 25 / 34 C | exact | exact (dev 0) |
| cold 16 in / 22 room | 20.85 / 2.11 / 0.07 / 0.09 | 20.67 / 2.27 / 0.07 / 0.06 |
| hot 28 in / 22 room | - | 23.32 / 2.27 / 0.07 / 0.06 |
| cold 10 in / 25 room | 22.13 / 5.28 / 0.18 / 0.22 | 21.68 / 5.68 / 0.16 / 0.16 |
| hot 40 in / 25 room | 27.86 / 5.27 / 0.19 / 0.22 | 28.29 / 5.66 / 0.17 / 0.16 |
| warm 34 in / cold 16 room | 19.43 / 6.33 / 0.22 / 0.26 | 19.97 / 6.80 / 0.20 / 0.19 |

- Bounds hold in every scenario (violation 0.000 C); window BC sweep rms 0.154 (mu 0.01) to
  0.219 C (mu 1.0), target 12.1-12.2 C measured 12.0-12.3 C; gamma 0.851-0.863.
- The room-mean drift toward the inlet continues (cold 10/25: 22.13 -> 21.68 C, rms 5.28 -> 5.68)
  while the wall/aperture residuals shrink — the wall-closure decision of the 2026-12-21 report
  section 5.6 is now visible in a second generation and still open.

### 3.4 Buoyancy budget at the A13 probe (window_2 mu 0.08, 1.5 m inward, 64-point ring)

| quantity | ft4 cold / hot | ft5 cold / hot |
| --- | ---: | ---: |
| theta at probe | 0.105 / 0.893 | 0.086 / 0.912 |
| w (m/s) | -0.01286 / -0.01262 | -0.00977 / -0.00978 |
| buoyancy Ri_0(theta-theta_room) (tilde) | -0.0193 / +0.0192 | -0.0202 / +0.0201 |
| dp/dz (tilde) | +0.0009 / +0.0009 | **-0.0204 / +0.0189** |
| vertical momentum residual mean / rms (tilde) | +0.0202 / 0.0202, -0.0183 / 0.0183 | -0.0001 / 0.0007, -0.0012 / 0.0014 |
| delta w hot - cold (m/s) | +0.00023 | -0.000008 |
| warm-minus-cool w, cold-jet case (m/s) | +0.0077 | +0.0049 |

- The p' branch did what it was designed to do to the *residual*: dp/dz now equals the buoyancy
  term and the vertical momentum residual fell 15-25x. It did not make the flow buoyant: the
  plume does not rise (hot centroid 1.59 m, cold 1.60 m; w in plume -0.0008 m/s both) and the
  theta sweep of w is flat (-0.00977 ... -0.00978 m/s over theta_in 0..1).
- Evidence that the learned branch is a pressure, not a velocity: row max |w| of
  `buoyancy_vel.4.weight` = [0.0009, 0.0022, 0.0007, 0.2047] (rows 0-2 velocity, row 3 p');
  the velocity response shrinks generation over generation (+0.0236 / +0.0204 / +0.0121 / +0.0077
  / +0.0049 m/s warm-minus-cool, ft1..ft5).

### 3.5 Transient

Window 1, mu 0.3, theta_in 0.2 (16 C), theta_room 0.4 (22 C), 1 200 interior points:

| checkpoint | speed mean tau 0 -> 1 (m/s) | T mean tau 0 -> 1 (C) |
| --- | --- | --- |
| ft4 | 0.3331 -> 0.3315 | 20.95 -> 20.88 |
| ft5 | 0.3306 -> 0.3310 | 20.78 -> 20.70 (std 1.80) |

Unchanged: at tau = 0 the model already returns the steady field (IC is rest, 22 C uniform). The
scalar backbone queries tau = 1 only, so this does not block the scalar stage; the twin's
time-dependent prediction remains unusable.

### 3.6 Loss gates and trajectory

- `L_windows_t` 4.08x drop (first 4.33e-5, stage-1 end 7.47e-5, last 1.06e-5) — the fresh-run
  gate fails, the absolute value is 850x below the v5 run's 9.0e-3 and 7x below ft4's 7.1e-5.
- `L_walls_t` final 6.7e-6 (pass).
- Stage-4 mean terms (raw, ft4 -> ft5): total 9.23e-3 -> 9.19e-3; vertical momentum 1.0e-4 ->
  5.6e-5; continuity 1.05e-3 -> 9.2e-4; energy 2.1e-4 -> 1.8e-4; windows 2.7e-4 -> 2.5e-4;
  windows_t 7.1e-5 -> 3.5e-5; doors 1.5e-4 -> 1.3e-4.
- Weights at the end: `w_momentum_z` 1.500 (the floor binds on every logged row), `w_continuity`
  2.0, `w_windows` 2.0, `w_windows_t` 2.0, `w_energy` 1.75, `w_flux` 0.80, `w_doors` 0.97. The
  weighted total is therefore not comparable to ft4 (the floor raises it); the halved raw
  vertical momentum is the p' balance, not a flow improvement.

## 4. Scalar-readiness checklist (flow side)

Acceptance table from `docs/EVAL_2026-12-18_SCALARS_READINESS.md` section 4.3 plus the gates the
2026-12-21 report added:

| requirement | ft5 | verdict |
| --- | ---: | --- |
| A1 / A9 at 1 +/- 0.05 | 0.9939 / 0.9783 | pass |
| A2 / A3 zero | 0 / 0 | pass |
| A4 <= 0.40 at audit mu 0.7 | 0.3617 | pass |
| A7 at 1 +/- 0.05 | 0.9867 | pass |
| A11 < 0.3 C; A12 dev < 0.02, drift < 0.03 | 0 / 0 / 0 | pass (structural) |
| A13 > +0.02 m/s and plume ordering | -7.7e-6; hot 1.59 / cold 1.60 m | **FAIL** |
| A14 > 0.02 | 0.1757 | pass |
| low-mu aperture rms < 3 C | 0.154 C | pass |
| L_windows_t drop >= 10x | 4.08x (abs 1.06e-5) | fresh-run gate only |
| L_walls_t < 1e-3 | 6.7e-6 | pass |
| single-window door/win 0.85-1.15 | 0.857 | pass (lower edge) |
| total shut-window inflow <= 5 % | 7.34 % | **FAIL** |

Mechanical check: `FrozenFlowBackbone(checkpoint)` loads (`fourier_mlp_v7_buoyancy_pressure`,
sha256 prefix `bbe05f6d25f48fbf`), and `query` at tau = 1 returns finite `u_flow`, `nu_t`,
`shear_z2`. The backbone consumes only the velocity field and its gradients (not pressure or
temperature); the theta-dependence of that velocity is now at the 1e-5 m/s level (section 3.4).
The scalar trainer is mechanically ready: the v2 fixes (conditioning gate, flow-adapted time
gate, advection normalisation, floor 1.75, Robin S1 expectation, S2 means, periodic audits, fixed
plot ranges) are committed and a smoke run with this backbone passes. What is still outstanding
from the readiness document is the P6 moisture-conditioning diagnostic sweep (needs a trained v2
scalar checkpoint) and the P1 gate-state anchoring, which the coupled-scalar plan deliberately
dropped (the S1/S2/S4 states stay held out).

## 5. What this establishes and does not

Established by measurement: the airflow/thermal improvements in section 2; the hydrostatic
mechanism that makes the momentum residual small while the velocity stays non-buoyant (section
3.4); the remaining single-window mass leak; the collapsed tau dependence; the continued
room-mean drift with the wall closure unchanged.

Limits: data-free (consistency only); sweep at tau = 1 only; the A13 probe is one geometry
(window_2, mu 0.08, 1.5 m inward) and A4 is sampled at mu = 0.7 (audit) while per-case values are
worse at low flow; the 96x64x32 inference lattice cannot resolve the 0.12 m wall layer; the v6
parent is not loadable with current code, so ft4 numbers are quoted from
`docs/EVAL_2026-12-21_RANS_FINETUNES.md`.

## 6. Recommendations

1. Do not fine-tune again "for divergence": the audit gate passes, and the bad divergence
   corners are the single-window mass defect.
2. The only residual-driven gate left is the single-window mass gap (door/win 0.857 -> >= 0.9,
   total shut inflow 7.34 -> <= 5 %; A4 1.35 there). If another flow run is authorised, that is
   its target.
3. A13 cannot be reached by more iterations of the current objective: residual training has
   found the hydrostatic rest state and the p' branch removed the only penalty against it. Either
   accept the non-buoyant flow as a documented limitation (then the scalar backbone is usable on
   every other gate) or change the formulation so a quiescent hydrostatic balance is not a
   solution — a residual/objective change, which currently conflicts with the standing constraint.
4. Decide the wall thermal closure (section 3.3): the room mean moves toward the inlet every
   generation while the wall and aperture residuals shrink.
5. The scalar v2 fixes are already committed; the only thing holding the scalar run is the flow
   acceptance table above (A13 and total shut-window inflow). Amend readiness criterion 1 if the
   flow is to be accepted with those two gates failing, or hold the scalar launch until they pass.

## 7. Artefact index

| artefact | path |
| --- | --- |
| evaluation JSON | `outputs/evals/2026-12-21_rans_finetune_5/eval_rans_2026-12-18.json` |
| 12 VTU volumes (133 383 points each) | `outputs/evals/2026-12-21_rans_finetune_5/*.vtu` |
| 8 case figures + list | `outputs/evals/2026-12-21_rans_finetune_5/figs/` |
| evaluator log + probes | `.hermes/scratch/{eval_ft5,probe_ft5,probe_transient_ft5,render_ft5}.log` |
| probe scripts | `/Users/wb/.hermes/cache/scratch/{probe_finetune5,probe_transient_ft5,render_ft5_cases}.py` |
| run directory | `outputs/2026-12-21/rans_finetune_5/` (audit at 10k/20k/30k/40k/48k) |
| evaluator (with 2026-12-21 gates) | `.hermes/scratch/eval_rans_2026-12-18.py` |
