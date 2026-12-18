# Evaluation of the 2026-12-16 thermal v5 RANS and coupled scalar checkpoints

Date: 2026-12-16 (evaluated 2026-12-17).
Reproduce with:

```bash
.venv/bin/python .hermes/scratch/eval_rans_latest.py
.venv/bin/python .hermes/scratch/eval_scalars_latest.py
```

Checkpoints evaluated:

- Flow: `outputs/2026-12-16/rans_temperature/model_final.pth`
  (`fourier_mlp_v5_thermal_branch`, 433 989 params, iteration 20 000, stage 4)
- Scalars: `outputs/2026-12-16/scalars_pinn/model_final.pth`
  (`scalars_rff_mlp_v1`, iteration 25 000, stage 2)

The scalar checkpoint's recorded flow fingerprint matches the v5 flow checkpoint, so the pair is
consistent. All evaluations were run on CPU. There is no measurement/CFD reference in this
repository; every number below is an internal-consistency or physics-limit check.

Wrote:

- `.hermes/scratch/eval_rans_latest.json`
- `outputs/evals/2026-12-16_scalars_eval/eval_scalars.json`
- `outputs/evals/2026-12-16_scalars_eval/eval_scalars_scenarios.json`

---

## 1. Thermal RANS v5 — findings

### 1.1 Verdict

**Partially fixed.** The temperature collapse is gone: the field trains, responds to
`theta_in`/`theta_room`, and the airflow field is retained. It does **not** yet meet the plan's
acceptance criteria: buoyancy coupling is effectively absent, the maximum-principle violation is
8x the target, the isothermal drift is ~2x the target, and the thermal boundary losses have not
reached their targets.

### 1.2 Audit at iteration 20 000

| gate | v5 value | target | status |
| --- | --- | --- | --- |
| A1 flux ratio (parent 0.9805) | 0.9838 | within ~2 % of parent | pass |
| A4 divergence ratio | 0.3930 | <= 0.40 | pass (marginal) |
| A7 jet ratio mean (parent 0.9836) | 0.9846 | within ~2 % of parent | pass |
| A11 thermal bounds violation | **2.416 °C** | < 0.3 °C | **fail** (8x) |
| A12 isothermal theta deviation | **0.0361** (1.08 °C) | < 0.02 | **fail** (2x) |
| A13 buoyancy delta w | **-0.00073 m/s** | > +0.02 m/s | **fail** (no positive response) |
| A14 thermal response | 0.0891 | > 0.02 | pass |
| L_windows_t, step 1 -> 20 000 | 0.1045 -> 0.0164 | >= 10x drop | **fail** (6.4x) |
| L_walls_t at end | **1.28e-3** | < 1e-3 | **fail** (marginal) |

Airflow is preserved; the temperature boundary terms improved but plateaued above their targets.
The trainer's own 20 000 `.vtu` (`inference/iter_020000_t300_mu0.30_Tin16_Tr22.vtu`) has
`temperature_c` 15.60–22.12 °C (mean 21.61, std 1.13), versus the flat 24.98–25.02 °C of the
collapsed v4 run.

### 1.3 Multi-scenario temperature evaluation

1 500 fluid points, tau = 1, all six windows at mu = 0.30:

| scenario | theta mean +/- std | rms(theta - theta_room) | T range [°C] | max abs dev from room |
| --- | --- | --- | --- | --- |
| iso 19 °C (0.3, 0.3) | 0.301 +/- 0.005 | 0.006 | 18.7–20.1 | 1.13 °C |
| iso 34 °C (0.8, 0.8) | 0.798 +/- 0.005 | 0.006 | 33.0–34.1 | 1.02 °C |
| cold jet 16 in / 22 room (0.2, 0.4) | 0.387 +/- 0.037 | 0.039 | 16.2–22.1 | 5.78 °C |
| hot jet 28 in / 22 room (0.6, 0.4) | 0.416 +/- 0.046 | 0.049 | 21.9–29.6 | 7.63 °C |
| cold jet 10 in / 25 room (0.0, 0.5) | 0.467 +/- 0.091 | 0.097 | 11.9–25.1 | 13.11 °C |
| hot jet 40 in / 25 room (1.0, 0.5) | 0.533 +/- 0.091 | 0.097 | 24.9–38.2 | 13.22 °C |

The cold and hot jets now separate correctly and move towards the inlet temperature. Weaknesses:

- The extremal cases (10 °C and 40 °C inlet) do not reach the inlet temperature (11.9 and 38.2 °C);
  the logit slope at `theta_room` extremes is already known to be ~5.7x smaller than at mid-range.
- Isothermal fields are not flat: ±1.0–1.1 °C deviation, matching audit `A12 = 0.036` in theta.

### 1.4 Multi-scenario airflow evaluation

Iso 22 °C, tau = 1:

| scenario | mean speed (m/s) | max speed (m/s) | p99 (m/s) | theta std |
| --- | --- | --- | --- | --- |
| all closed mu = 0.0 | 0.000 | 0.000 | 0.000 | 0.0022 |
| all open mu = 0.1 | 0.109 | 1.648 | 1.127 | 0.0031 |
| all open mu = 0.3 | 0.325 | 4.401 | 3.254 | 0.0040 |
| all open mu = 0.6 | 0.644 | 8.212 | 6.312 | 0.0041 |
| all open mu = 1.0 | 1.034 | 12.578 | 9.987 | 0.0049 |
| half open (3 of 6 at mu = 0.6) | 0.313 | 4.438 | 3.149 | 0.0038 |

The airflow field behaves as expected: exactly still when closed, linear in mu, and half-open matches
mu ~ 0.3. The airflow side of the fixed model is healthy.

### 1.5 Buoyancy probe

Audit-style low-speed `window_2` probe (mu = 0.08, theta_room = 0.5):

- cold jet (`theta_in = 0.0`): theta mean 0.431 +/- 0.042, T 20.9–24.4 °C, mean w = -0.0231 m/s
- hot jet (`theta_in = 1.0`): theta mean 0.569 +/- 0.046, T 25.5–29.3 °C, mean w = -0.0238 m/s
- `A13 = w_hot - w_cold = -0.00073 m/s`

The thermal field is actually present near the probe (cold and hot differ by ~0.14 in theta), but
the velocity field barely responds and the sign is slightly negative. Buoyancy coupling is the main
missing physics.

### 1.6 Possible fixes — RANS

Ordered by expected value:

1. **Buoyancy coupling / A13** (highest priority).
   - Check `momentum_residual`'s buoyancy term (`residual - Ri_0 (theta - theta_room) e_z`, lines
     ~2762–2770) for sign and for the magnitude of `Ri_0` actually used by the trainer; verify
     against a synthetic warm-jet test where `dw/dz` must be positive (warm fluid rises).
   - Check whether `theta_room` passed into `evaluate` is the room baseline and not a detached
     stale value; the audit A13 probe uses low speed (mu = 0.08) where buoyancy dominates inertia.
   - Add explicit low-speed warm/cold jet batches to sampling and/or ramp a buoyancy weight through
     the stages; the current sampling is dominated by higher-speed jets.
2. **Isothermal drift / A12 (`0.036` in theta, ~1.08 °C).**
   - Add an explicit isothermal consistency term to the loss: when `theta_in == theta_room`
     (the trainer already samples an isothermal anchor), penalise `(theta - theta_room)^2` on
     interior points with a floor. The warm boundary terms alone do not force the interior exactly.
   - Alternatively provide the temperature head with `theta_in - theta_room` explicitly (e.g. a
     gated residual path), while keeping the room baseline.
3. **Maximum-principle violation / A11 (2.42 °C).**
   - Tighten `THETA_HEAD_MIN/MAX` to the physical `[0, 1]` sampling envelope (currently
     `[-0.05, 1.05]` = 8.5–41.5 °C allows 1.5 °C of overshoot; the observed 2.4 °C comes from the
     logit path near the extremes).
   - Add an interior penalty for exceeding `[min(theta_in, theta_room), max(theta_in, theta_room)]`
     (or a soft maximum-principle residual) in the energy/thermal loss; clamp is not enough for
     training gradients.
4. **Thermal loss floors (`L_windows_t` 6.4x, `L_walls_t` 1.28e-3).**
   - Extend the thermal stages or raise the walls/windows thermal weights (and `floor_windows_t` /
     `floor_walls_t`) after the airflow is frozen; the temperature head only starts learning at
     step ~200 and 20k steps is not enough to bring the boundary terms another 1.5–2x down.
   - Restrict `sample_parameters`'s `theta_in`/`theta_room` range to the indoor envelope
     (e.g. 15–30 °C instead of 10–40 °C) or upweight the indoor range: the loss is currently
     dominated by 10 °C / 40 °C extremes that are hardest to learn and unlikely in operation.
5. **Logit-slope asymmetry at extreme rooms.** If the indoor range is kept wide, replace the
   per-point sigmoid offset with a room-temperature-anchored parameterisation whose sensitivity
   does not vanish at `theta_room in {0, 1}` (e.g. scale the head by `4 p (1-p)` or normalise by
   `p(1-p)` at the room baseline). Rejected earlier for the mixing-fraction reason, but a
   per-point Jacobian correction does not bound theta to `[theta_in, theta_room]`.

---

## 2. Coupled scalar model — findings

### 2.1 Verdict

**Fails its own S1/S2 gates.** S3–S6 pass and the model responds qualitatively to ventilation,
occupancy and outdoor conditions, but closed-room accumulation is wrong in magnitude and sign for
heat and moisture, and the empty-room flush overshoots ambient and rebounds instead of decaying
monotonically. Do not treat it as validated.

### 2.2 S1–S6 gates (recomputed locally, samples = 256)

| gate | result |
| --- | --- |
| S1 closed-room accumulation | **fail**: delta CO2 278.3 ppm vs expected 119.7 (rel err 1.32); delta x_H2O -0.00188 vs expected +0.000411 (rel err 5.57); delta T -0.529 °C (should warm) |
| S2 empty-room flushing | **fail**: not monotone for CO2/temp (CO2 1400 -> 411.7 -> 414.9; T 28 -> 16.45 -> 16.70 °C) |
| S3 selective window | pass: near drop 990.1 ppm > far drop 937.8 ppm |
| S4 occupancy monotonicity | pass: min slopes CO2 31.70, x_H2O 2.03e-4, T 0.237 |
| S5 psychrometric bounds | pass: RH 27.23–38.75 % |
| S6 hard t=0 | pass: max error 0.0 |
| `all_passed` | **false** |

### 2.3 Multi-scenario room means (500 interior points, tau = 300 s)

| scenario | dry CO2 (ppm) | T (°C) | RH (%) |
| --- | --- | --- | --- |
| closed 30 people, tau = 0 | 420.0 | 20.00 | 50.0 |
| closed 30 people, tau = 300 s | 695.2 (+275) | 19.46 (-0.54) | 43.2 (-6.8) |
| empty flush, tau = 0 | 1400.0 | 28.00 | 70.0 |
| empty flush, tau = 150 s | 411.7 | 16.45 | 34.6 |
| empty flush, tau = 300 s | 414.9 | 16.70 | 33.5 |
| 15 people, half open | 424.7 +/- 10.9 | 16.61 | 43.4 |
| 15 people, closed | 959.4 +/- 168.6 | 22.54 | 46.8 |
| outdoor 5 °C / 30 % RH, open mu = 0.8 | 422.0 | 5.90 | 27.3 |
| outdoor 32 °C / 80 % RH, open mu = 0.8 | 419.9 | 31.57 | 81.7 |

Occupancy sweep, windows closed, initial 800 ppm / 22 °C / 50 % RH, tau = 300 s:

| people | dry CO2 (ppm) | T (°C) | RH (%) |
| --- | --- | --- | --- |
| 0 | 819.5 | 21.99 | 45.6 |
| 10 | 850.6 | 22.23 | 45.7 |
| 20 | 882.9 | 22.46 | 45.8 |
| 40 | 950.6 | 22.91 | 45.9 |

### 2.4 Possible fixes — scalars

1. **Closed-room source balance (S1 and the occupancy sweep).**
   - The global conservation residual exists (`global_conservation_residual`, 3 fields, floors
     `floor_global = 3.0`) and the trainer already forces row 1 of every batch to be a crowded
     closed room (`sample_scenario_setup`). Yet at 0 people the closed room drifts from 800 to
     819.5 ppm, and at 30 people the heat/moisture deltas are negative. Verify the sign and
     magnitude of the source in `cdr_residual` and `global_conservation_residual` against the
     analytic closed-room solution (`closed_room_expected_delta`): a direct unit test where a
     uniform field with `mu = 0` and `N = 30` must produce `dC/dt = N Q / V` in all three fields
     would catch a sign/scale error before training.
   - Increase `floor_global` / its weight and report `mass_co2`, `mass_h2o`, `energy_glob` in the
     progress log and final audit; total loss at step 25 000 is still 18.1 with `pde_*` ~0.7–1.4,
     so the conservation terms are not dominating the fit.
2. **Initial-field distribution mismatch (S1/S2).**
   - `sample_scenario_coefficients` draws initial means from 900–1500 ppm, x_H2O 0.009–0.014,
     T 18–26 °C, while the audit gates (and indoor reality) include 420 ppm and 28 °C / 70 % RH
     initial fields. Either widen the sampling to include 400–1600 ppm, 30–80 % RH-equivalent
     x_H2O and 16–30 °C, or change the audit scenarios to the trained envelope; the current gates
     test out-of-distribution extrapolation.
3. **S2 non-monotone decay / overshoot below ambient.**
   - After fixing conservation, check `global_conservation_residual`'s `window_exchange` term and
     the `tau` conditioning: the model reaches 411.7 ppm at tau = 0.5 (below ambient 420) and
     rebounds to 414.9 at tau = 1. A penalty on the room-mean decaying monotonically / a
     `d(phi)/d(tau)` sign check for empty rooms (or the same analytic closed-form check with
     `mu > 0`) would catch this.
   - The empty-flush audit uses initial 1400 ppm, 28 °C, 70 % RH, which is outside the trained
     initial range in both T and humidity; widen the training sampling before retuning.
4. **Audit / training parity.**
   - Keep S1/S2 as gates, but add the exact analytic checks (a uniform field, known `mu` and `N`)
     to the unit tests so a future trainer change cannot silently invert a source sign. Also
     store the active-mask occupancy density vs. the `n_people` sum in a diagnostic: the
     source uses `occupancy.density`, while closed-room accumulation uses `n_people`; verify both
     integrate to the same total source.
5. **Ventilation response is already good** (half-open vs closed 425 vs 959 ppm; outdoor cold/hot
   tracks outdoor conditions). Do not retune the window/outdoor conditioning while fixing the
   conservation terms.

---

## 3. Recommended next step

1. Fix the scalar model's closed-room conservation first (analytic unit test + inspect source
   sign/units + raise `floor_global`), then re-run `scripts/eval_scalars.py` and the scenario
   script; the flow backbone is adequate for this.
2. In parallel, fix the RANS buoyancy coupling and isothermal/maximum-principle residuals: the
   airflow and the temperature response are working, so the remaining gap is the buoyancy force
   (A13), the interior thermal constraints (A11/A12), and longer/weighted thermal training
   (L_windows_t/L_walls_t).
3. Re-evaluate both with the same scripts; accept the flow model only when A11 < 0.3 °C,
   A12 < 0.02, A13 > +0.02 m/s and L_windows_t drops >= 10x, and accept the scalar model only
   when all S1–S6 pass plus the multi-scenario conservation checks above.
