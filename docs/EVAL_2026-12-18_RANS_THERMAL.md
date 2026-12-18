# Evaluation of the 2026-12-18 fresh thermal RANS run (`rans_temperature`)

Date: 2026-12-18. Checkpoint:
`outputs/2026-12-18/rans_temperature/model_final.pth`
(iteration 20 000, `fourier_mlp_v5_thermal_branch`, 433 989 parameters, dtype float32).

This document records the independent multi-case evaluation of that checkpoint and the
recommendations that follow from it. The run is **data-free**: there is no measurement or CFD
reference for this room in this repository, so every number below is an internal-consistency or
physical-limit check, not a claim that the field matches the real room. Reproduction script and
artefacts:

- `.hermes/scratch/eval_rans_2026-12-18.py` (gitignored workspace; current trainer code)
- `.hermes/scratch/eval_rans_2026-12-18.log`
- `outputs/evals/2026-12-18_rans_temperature/eval_rans_2026-12-18.json`
- `outputs/evals/2026-12-18_rans_temperature/*.vtu` (12 exported case volumes, 133 383 points each)

---

## 1. Verdict

**Not physically acceptable yet; partially physical.** 10 of 18 checks pass.

Solid: mass conservation and closed-room quiescence; inlet flux response and monotonicity in
inlet opening; the temperature field is no longer collapsed and responds to the inlet/wall
temperatures.

Failing: buoyancy coupling is effectively absent (A13, `+0.00138 m/s` against a target of
`> +0.02 m/s`); the thermal field violates the maximum principle by up to 2.55 °C (A11, target
`< 0.3 °C`) and isothermal invariance by 1.27 °C in theta (A12 theta dev 0.0423, target `< 0.02`);
the window thermal boundary condition is missed at low openings (10.1 °C rms at `mu = 0.01`);
airflow divergence A4 is 0.770 against `<= 0.40`; `L_windows_t` falls 5.3× against a 10× target.

The two headline caveats are stated here and repeated in section 6:

1. This is a **fresh** run (`warm_start = ""`). The comparison numbers from the 2026-12-16
   checkpoint come from a **warm-started** run built on the 2026-12-14 airflow parent, and that
   earlier run predates the 2026-12-17 fixes. The two runs are not like-for-like on airflow
   convergence.
2. The mechanism explanations in section 7 are **inferences from the code and the measured
   fields**, not directly measured training gradients. They are labelled as such and each has a
   concrete check that would confirm or refute it.

---

## 2. Checkpoint provenance and "latest fixes" check

| item | value |
| --- | --- |
| checkpoint | `model_final.pth`, `model_arch = fourier_mlp_v5_thermal_branch` |
| iteration / params | 20 000 / 433 989 (6×256 FourierMLP, `n_f = 64`, in 12 → out 5) |
| `warm_start` / `resume` | empty / empty (fresh run from scratch) |
| config vs current `RunConfig` defaults | identical except machine-specific `geometry_dir` and `run_date` |
| thermal floors in checkpoint config | `floor_energy 0.5`, `floor_windows_t 2.0`, `floor_walls_t 0.25`, `floor_thermal_bounds 0.5`, `floor_isothermal 0.5` |
| loss keys / logging | 17 keys in stage-1 log; `grep "Logging error"` in `launch.log` = 0; no Traceback |
| 200-step health line | `theta_deviation_noniso 0.1889`, `theta_std_noniso 0.0451`, `theta_response_cold_hot 0.5966` (passes `>= 0.002` gate) |
| run times | 2026-12-18 00:53:52 → 07:57:26 |

The latest trainer commit is `397ad27` (2026-12-17 16:32), "fix(thermal): smooth ic_t, preserve
warmup weight ratios, re-centre momentum force scale"; HEAD `b4c2fb0` after it is docs-only.
The checkpoint does not record a git hash, so inclusion of those fixes is inferred from the
checkpoint's `config`, the 17 loss keys (including `L_thermal_bounds` and `L_isothermal`), the
floors above and the 200-step health log — all match the current trainer's defaults.

`run_config.json` records the training host's `geometry_dir`
(`/Users/wb/Documents/Personal/experiments/dt_pinn_training/geometries`), which is stale on this
machine. Evaluation loaded `training.train_rans_temperature.GEOMETRY_DIR` locally and the run's
own `distance_grids_v3_192x128x64.npz`. Re-running `audit_field` with the current code on the
local geometry reproduced `audit.json` to `max |diff| = 3.58e-6` across all 24 numbers, so the
local geometry, mask and grid are compatible with the checkpoint.

Comparison with the 2026-12-16 run is confounded in two ways and should not be read as a
before/after of the 2026-12-17 fixes:

| property | 2026-12-16 | 2026-12-18 |
| --- | --- | --- |
| warm start | `outputs/2026-12-14/rans_ns_finetune/model_final.pth` | none (fresh) |
| `floor_thermal_bounds` / `floor_isothermal` in config | absent | 0.5 / 0.5 |
| `floor_energy` / `floor_windows_t` / `floor_walls_t` | 2.0 / 4.0 / 1.0 | 0.5 / 2.0 / 0.25 |
| start time | 2026-12-16 08:32 (before the 2026-12-17 commits) | 2026-12-18 00:53 |

---

## 3. Method

The evaluation script loads the checkpoint with the current `load_checkpoint`, samples:

- 1 500 interior fluid points (seed 0) for volume statistics, Jacobians and temperature cases;
- 500 wall-band points from `wall_surface_pool` (the latest 26-connected dilated sampler);
- 600 points per patch (6 windows + 2 doors) for fluxes, and 300 points per window aperture
  for the thermal boundary residual.

Airflow cases sweep all six inlets at `mu = 0, 0.1, 0.3, 0.5, 0.6, 1.0`, plus five-open, half-open
and single-window cases. For each case it reports the imposed inflow
`Q_imp = sum_k area_k * mu_k * u_max * mean(frame_weight)`, measured window and door fluxes,
`Q_win/Q_imp`, `Q_door/Q_win`, shut-window leak, speed statistics, and the audit's autograd
divergence ratio `A4 = mean|div u~| / mean|u~|`. A central-difference divergence is also computed
at `mu = 0.5` on 500 points as an independent cross-check.

Thermal cases run at `tau = 1`, all windows at `mu = 0.3`, and report `theta` statistics, physical
`T = 10 + 30*theta` (°C), rms and max deviation from `theta_room`, maximum-principle violation in
°C, wall-band residual, and window-aperture residual. The aperture target uses the **current**
fixed constant `QUIESCENT_DELTA = 0.004`:
`target = gamma * theta_in + (1 - gamma) * theta_room`,
`gamma = tanh(mu_k / QUIESCENT_DELTA) * frame` (tau = 1, ramp = 1).

Buoyancy is probed two ways: the audit's A13 ring (window_2 at `mu = 0.08`, 1.5 m inward, 64
points, `theta_in = 0` vs `1`, `theta_room = 0.5`), extended to a five-point `theta_in` sweep, and
the warm-minus-cool mean vertical velocity on the cold/hot jet cases.

Reproduce:

```bash
cd /Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training
PYTHONPATH=. .venv/bin/python .hermes/scratch/eval_rans_2026-12-18.py
```

The script runs on CPU in about 9 s and rewrites the JSON, CSV-like logs and the 12 `.vtu`
snapshots under `outputs/evals/2026-12-18_rans_temperature/`.

---

## 4. Audit numbers (recomputed with current code)

`audit_field(..., samples=3000)` reproduced `audit.json` to 3.6e-6; the values below are the
recomputed ones and equal the run's own at the precision shown.

| gate | value | target / note | status |
| --- | --- | --- | --- |
| A1 flux ratio | 0.99895 | 1.0 ± 0.10 | pass |
| A1 door shares | 0.5199 / 0.4791 | symmetric split, spread 0.0200 | — |
| A2 sealed-pane speed | mean 0, max 0 m/s | zero leakage | pass |
| A3 quiescent max speed | 0.0 m/s | exactly zero | pass |
| **A4 divergence ratio** | **0.76997** | `<= 0.40` | **fail** (1.92×) |
| A5 wall slope | 0.3982 | diagnostic, ~1.0 expected | low |
| A6 sensitivity mean / min | 0.4339 / 0.4103 | diagnostic (parent 0.514 / 0.479) | attenuated |
| A7 inlet fidelity mean / min | 1.00653 / 0.9699 | ~1.0 | pass |
| A9 door throughflow ratio | 1.00303 | ~1.0 | pass |
| A10 monotone | 0.0 | already 0 in the 2026-12-16 run; not an acceptance gate | — |
| **A11 max-principle violation** | **2.5484 °C** | `< 0.3 °C` | **fail** (8.5×) |
| A12 isothermal drift | 0.01234 | `< 0.03` | pass |
| **A12 isothermal theta dev** | **0.04226** (1.27 °C) | `< 0.02` | **fail** (2.1×) |
| **A13 buoyancy delta w** | **+0.00138 m/s** | `> +0.02 m/s` | **fail** (14× short) |
| A14 thermal response | 0.09318 | `> 0.02` | pass |

Independent checks: A12 drift 0.0119, A12 theta dev 0.0396 (1500 interior points, `mu = 0.5`,
iso 0.2/0.8); A14 0.1075; autograd A4 at `mu = 0.5` 0.868, central-difference A4 at `mu = 0.5`
0.816 (two routes agree within 6 %).

---

## 5. Multi-case results

### 5.1 Airflow cases (isothermal 22 °C, `theta_in = theta_room = 0.4`, tau = 1)

| case | Q_imp | Q_win | Q_door | win/imp | door/win | leak | speed mean / max / p99 m/s | A4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| all closed mu 0.0 | 0.00 | 0.00 | 0.00 | — | — | 0.000 | 0.000 / 0.000 / 0.000 | 0.000 |
| all open mu 0.1 | 4.566 | 4.143 | 4.214 | 0.907 | 1.017 | 0 | 0.107 / 2.465 / 1.483 | 2.354 |
| all open mu 0.3 | 13.698 | 13.489 | 13.324 | 0.985 | 0.988 | 0 | 0.311 / 5.811 / 3.944 | 1.078 |
| all open mu 0.5 | 22.830 | 22.965 | 21.996 | 1.006 | 0.958 | 0 | 0.524 / 8.861 / 6.008 | 0.868 |
| all open mu 0.6 | 27.396 | 27.482 | 26.219 | 1.003 | 0.954 | 0 | 0.627 / 10.395 / 7.126 | 0.832 |
| all open mu 1.0 | 45.659 | 43.373 | 40.956 | 0.950 | 0.944 | 0 | 0.982 / 15.847 / 10.892 | 0.868 |
| five open, w1 shut | 37.986 | 35.253 | 33.396 | 0.928 | 0.947 | 0.161 | 0.781 / 13.421 / 9.043 | 1.241 |
| half open mu 0.6 [0,2,4] | 13.597 | 13.488 | 12.522 | 0.992 | 0.928 | 0.335 | 0.290 / 5.814 / 3.676 | 1.648 |
| single window2 mu 0.3 | 2.283 | 2.336 | 2.150 | 1.023 | 0.920 | 0.144 | 0.073 / 1.316 / 0.993 | 3.468 |

(Fluxes in m³/s, speeds in m/s. `mu = 0.5` row shown because the audit uses `mu = 0.7` for A4
and `mu = 0.5` for A1/A7/A12; its A4 0.868 is the same field as the FD cross-check 0.816.)

Findings:

- Closed room is exactly still (A3); speed rises monotonically with opening
  (0.107 → 0.311 → 0.627 → 0.982 m/s).
- Multi-window mass balances are good: `win/imp` 0.907–1.023 and `door/win` 0.920–1.017 except
  the all-open `mu = 1.0` case (`door/win` 0.944, `win/imp` 0.950).
- Per-window delivery range across all cases is 0.792–1.026. The minimum is the single open
  window at `mu = 0.3` (window_2 delivers 0.792 of the imposed aperture flux); shut windows in
  that case leak 0.144 m³/s, i.e. **6.3 % of imposed inflow** (the 5 % leak bar is exceeded only
  in this single-window case; five-open leaks 0.42 %, half-open 2.5 %).
- Divergence is not converged: A4 is 0.832–0.868 at `mu 0.6–1.0`, 1.08 at `mu 0.3`, 2.35 at
  `mu 0.1` and 3.47 for a single window. The audit's `mu = 0.7` value is 0.770.
- A5 wall slope 0.398 and A6 sensitivity 0.434 (min 0.410) are diagnostics, not formal gates
  in the latest acceptance list; both are below the warm-started 2026-12-16 values (A5 0.278,
  A6 0.473/0.451) in the direction of A6, but the confound in section 2 applies.

### 5.2 Thermal cases (tau = 1, all windows mu = 0.3, 1 500 interior points)

| scenario | theta mean ± std | rms(room) θ / °C | T min–mean–max °C | max dev °C | max-principle viol °C | wall rms °C | aperture rms °C |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| iso 19 (0.3, 0.3) | 0.301 ± 0.004 | 0.0037 / 0.11 | 18.60 – 19.02 – 20.03 | 1.03 | 1.03 | 0.06 | 0.36 |
| iso 25 (0.5, 0.5) | 0.500 ± 0.003 | 0.0030 / 0.09 | 24.22 – 24.99 – 25.99 | 0.99 | 0.99 | 0.06 | 0.13 |
| iso 34 (0.8, 0.8) | 0.798 ± 0.004 | 0.0047 / 0.14 | 33.04 – 33.95 – 34.51 | 0.96 | 0.96 | 0.07 | 0.50 |
| cold jet 16 in / 22 room | 0.387 ± 0.038 | 0.0397 / 1.19 | 15.81 – 21.62 – 22.08 | 6.19 | 0.19 | 0.54 | 0.89 |
| hot jet 28 in / 22 room | 0.415 ± 0.044 | 0.0465 / 1.40 | 21.89 – 22.45 – 29.43 | 7.43 | 1.43 | 0.61 | 0.99 |
| cold jet 10 in / 25 room | 0.468 ± 0.091 | 0.0964 / 2.89 | 11.53 – 24.05 – 25.13 | 13.47 | 0.13 | 1.44 | 2.65 |
| hot jet 40 in / 25 room | 0.534 ± 0.090 | 0.0958 / 2.87 | 24.90 – 26.01 – 38.26 | 13.26 | 0.11 | 1.41 | 2.77 |
| warm inlet 34 / cold room 16 | 0.244 ± 0.123 | 0.1309 / 3.93 | 15.95 – 17.32 – 35.74 | 19.74 | 1.74 | 1.75 | 2.27 |

Additional 133 383-point `.vtu` snapshots (`inference_dims = 96×64×32`, same parameters):

| snapshot | T min–mean–max °C | T std °C | speed mean / max m/s |
| --- | --- | ---: | --- |
| iso22 closed mu 0.0 | 21.50 – 21.99 – 22.71 | 0.04 | 0.000 / 0.000 |
| iso22 open mu 0.3 | 21.27 – 22.01 – 24.07 | 0.10 | 0.328 / 6.036 |
| iso22 open mu 1.0 | 20.63 – 22.00 – 23.43 | 0.11 | 1.023 / 16.565 |
| iso19 open mu 0.3 | 18.53 – 19.02 – 21.11 | 0.12 | 0.328 / 6.030 |
| iso34 open mu 0.3 | 32.78 – 33.95 – 34.82 | 0.14 | 0.328 / 6.054 |
| cold jet 16/22 mu 0.3 | 15.63 – 21.63 – 22.13 | 1.13 | 0.328 / 6.029 |
| hot jet 28/22 mu 0.3 | 21.87 – 22.44 – 29.80 | 1.33 | 0.328 / 6.039 |
| cold jet 10/25 mu 0.3 | 11.36 – 24.09 – 25.18 | 2.72 | 0.327 / 6.016 |
| hot jet 40/25 mu 0.3 | 24.84 – 25.97 – 38.45 | 2.67 | 0.327 / 6.038 |
| buoyant hot window2 mu 0.08 | 24.73 – 25.23 – 35.48 | 0.96 | 0.046 / 0.927 |
| buoyant cold window2 mu 0.08 | 14.04 – 24.82 – 25.23 | 1.01 | 0.046 / 0.970 |
| SNAPSHOT_PARAMS mu 0.3, 16/22 | 15.63 – 21.63 – 22.13 | 1.13 | 0.328 / 6.029 |

The run's own `inference/iter_020000_t300_mu0.30_Tin16_Tr22.vtu` reads
`temperature_c 15.63 – 21.63 – 22.13 °C` (std 1.126), non-constant as required.

Findings:

- The global temperature field is no longer collapsed: cold and hot jets separate, the extreme
  cases approach 10/40 °C (11.5/38.3 °C), and the means sit near the room value.
- **Maximum principle fails locally.** In the isothermal interior sample the max deviation is
  ~1 °C at mu 0.3 (e.g. 18.6–20.0 °C around 19 °C), and the full 133k snapshot of an isothermal
  22 °C room spans 21.27–24.07 °C at mu 0.3 (2.07 °C overshoot) and 20.63–23.43 °C at mu 1.0.
  The closed isothermal 22 °C snapshot spans 21.50–22.71 °C. These are consistent with the
  audit's A11 2.55 °C at the audit's own five `(theta_in, theta_room)` probes.
- **Isothermal invariance fails.** The audit's A12 theta deviation is 0.0423 (1.27 °C) at
  `mu = 0.5` iso 0.2/0.8; the 1 500-point check gives 0.0396 (1.19 °C). The velocity drift part
  of A12 passes (0.0123 < 0.03).
- **Thermal wall band** is close to `theta_room` in isothermal cases (0.06–0.07 °C rms) and
  worse in strong-gradient cases (0.54–1.75 °C rms), which is a finite-penalty weak-wall
  residual, not zero.

### 5.3 Buoyancy probe (window_2 mu = 0.08, 1.5 m inward, 64 ring points, theta_room = 0.5)

| theta_in | T_in °C | theta at probe mean ± std | w mean m/s | speed mean m/s |
| ---: | ---: | --- | ---: | ---: |
| 0.00 | 10.0 | 0.5030 ± 0.0030 | -0.00721 | 0.0634 |
| 0.25 | 17.5 | 0.5007 ± 0.0012 | -0.00689 | 0.0634 |
| 0.50 | 25.0 | 0.4980 ± 0.0003 | -0.00655 | 0.0634 |
| 0.75 | 32.5 | 0.4966 ± 0.0016 | -0.00620 | 0.0634 |
| 1.00 | 40.0 | 0.4983 ± 0.0037 | -0.00583 | 0.0634 |

- A13 `w_hot - w_cold = +0.00138 m/s` (target `> +0.02 m/s`); linear slope
  `d(w)/d(theta_in) = +0.0014 m/s` over the full 30 °C inlet range.
- The **temperature at the probe is essentially the room value for both cold and hot inlets**
  (mean 0.498–0.503, std <= 0.004), so the buoyancy source `Ri_0 * (theta - theta_room)` is
  near zero there. This is the field-side reason A13 cannot be positive; the momentum
  force-scale re-centring alone cannot create the missing `theta - theta_room` contrast.
- Warm-minus-cool mean vertical velocity is inconsistent across cases: cold jet 16/22
  `w_warm - w_cool = +0.0199 m/s` (warm fraction 0.35), hot jet 28/22 `-0.0087 m/s`
  (warm fraction 0.74). A positive buoyancy response would have the same sign in both.

### 5.4 Window thermal boundary condition at low openings

Single open window (`window_2`), 10 °C inlet into a 25 °C room, 300 aperture points, current
`QUIESCENT_DELTA = 0.004`; the target mean is across the aperture including the frame taper
(`gamma` mean ~0.86):

| mu | mean gamma | target mean T °C | measured mean T °C | rms residual °C |
| ---: | ---: | ---: | ---: | ---: |
| 0.01 | 0.851 | 12.23 | 22.01 | **10.12** |
| 0.03 | 0.863 | 12.06 | 21.78 | **10.06** |
| 0.08 | 0.863 | 12.06 | 21.16 | **9.45** |
| 0.15 | 0.863 | 12.06 | 20.23 | **8.53** |
| 0.30 | 0.863 | 12.06 | 18.18 | **6.54** |
| 0.60 | 0.863 | 12.06 | 14.91 | **3.54** |
| 1.00 | 0.863 | 12.06 | 12.82 | **2.48** |

At low openings the aperture temperature stays near the room temperature despite the boundary
condition asking for ~12 °C on average (10 °C core), and it only approaches the target near
fully open. This is a direct statement of the boundary residual, independent of the buoyancy
probe: the low-speed inlet thermal BC is not satisfied.

### 5.5 Loss history gates

| quantity | value | target | status |
| --- | ---: | ---: | --- |
| `L_windows_t` iteration 1 → 20 000 | 0.04707 → 0.008953 (5.26×) | >= 10× drop | **fail** |
| `L_windows_t` stage-1 end (iter 6 000) → 20 000 | 0.01407 → 0.008953 (1.57×) | — | plateaued |
| `L_walls_t` final | 4.541e-4 | `< 1e-3` | **pass** |
| `L_thermal_bounds` final | 2.894e-6 | — | tiny mean-square, yet A11 2.55 °C |
| `L_isothermal` final | 8.820e-6 | — | tiny mean-square, yet A12 theta dev 0.042 |
| final weights (selected) | `w_windows_t 2.005`, `w_thermal_bounds 0.500`, `w_isothermal 0.500` | — | — |

`L_windows_t` is still about 0.009 at the end of stage 4 and was not trending down over the last
6 000 steps (0.0085 at iter 14 001 → 0.0090 at 20 000, with a spike to 0.041 at 19 800). The
2026-12-16 run started at a different value (0.1045 → 0.0164, 6.4×) under a different warm start
and floor configuration, so the ratios are not directly comparable.

### 5.6 Check summary

| check | value | target | result |
| --- | --- | --- | --- |
| A1 mass balance | 0.99895 | 1 ± 0.10 | pass |
| A3 quiescent max speed | 0.0 m/s | 0 | pass |
| A4 divergence (audit mu 0.7) | 0.76997 | <= 0.40 | **fail** |
| A7 inlet fidelity mean | 1.0065 | 1 ± 0.05 | pass |
| A11 max-principle violation | 2.548 °C | < 0.3 °C | **fail** |
| A12 isothermal theta dev | 0.04226 | < 0.02 | **fail** |
| A12 isothermal drift | 0.01234 | < 0.03 | pass |
| A13 buoyancy delta w | +0.00138 m/s | > +0.02 m/s | **fail** |
| A14 thermal response | 0.09318 | > 0.02 | pass |
| L_windows_t drop | 5.26× | >= 10× | **fail** |
| L_walls_t final | 4.541e-4 | < 1e-3 | pass |
| cold jet rms from room | 0.0397 | >= 0.02 | pass |
| cold jet T min | 15.81 °C | < 20 °C | pass |
| hot jet T max | 29.43 °C | > 22 °C | pass |
| isothermal max abs theta dev | 0.03425 (1.03 °C) | < 0.02 | **fail** |
| airflow speed monotone in mu | 0.107, 0.311, 0.627, 0.982 | strictly increasing | pass |
| inlet delivery range | 0.792 – 1.026 | 0.85 – 1.15 | **fail** (single-window case) |
| shut-window leak ratio | 6.29 % | <= 5 % | **fail** (single-window case) |

---

## 6. Assessment: what is and is not established

Established directly by measurement:

- The fresh 20 000-step run with the current trainer config does not meet the thermal
  acceptance criteria (A11, A12 theta dev, A13, L_windows_t drop, isothermal max deviation).
- The airflow side meets mass conservation, closed-room quiescence, monotonic speed response,
  and inlet fidelity at the audit's `mu = 0.5` query, but not the divergence gate A4 and not the
  single-window delivery/leak targets.
- The window thermal BC is violated at low openings (10.1 °C rms at `mu = 0.01`), and the
  isothermal field overshoots its bounds locally.
- A13's failure coincides with a near-zero temperature contrast at the probe
  (`theta` ~0.50 for both cold and hot jets), so the missing ingredient is thermal contrast in
  the low-speed jet, not only the momentum residual scaling.

Limits of this assessment:

- No measured or CFD reference exists; physicality here is internal consistency and
  PDE/boundary-limit behaviour only.
- A11/A12 use finite probes (3 000 audit points at specified `(theta_in, theta_room, mu)`; the
  multi-case run uses 1 500 interior points). Local extrema can exceed the sampled values; the
  133k `.vtu` snapshots report true maxima on the exported point set, which are larger (e.g.
  2.07 °C on the iso22 mu 0.3 snapshot). The failure directions are consistent across all
  probes, not an artefact of one draw.
- The A13 probe is one geometric configuration (window_2, `mu = 0.08`, 1.5 m inward); it is the
  audit's own definition, and the warm/cool vertical-velocity check on the jet cases is
  inconsistent in sign, so buoyancy is not merely under-sampled at the probe.
- The 2026-12-18 vs 2026-12-16 comparison is confounded by warm start, floor values and the
  added bounds/isothermal penalties (section 2). Only the current checkpoint's absolute numbers
  are used for the verdict; historical numbers are context.

---

## 7. Recommendations

### 7.1 On "use this as a warm start and train again"

Warm-starting this checkpoint is reasonable for the **airflow continuation** (a fresh 20k run
ended at A4 0.770 while the warm-started 2026-12-16 run reached 0.393), but it is not the fix for
the thermal verdict. With the same sampler and losses, another 20k run is expected to reproduce
the same failure: the current losses `L_thermal_bounds` and `L_isothermal` are already ~3e-6 and
~9e-6 while the corresponding maximum/RMS gates fail by 8.5× and 2.1×, and `L_windows_t` is
flat at ~0.009 in stage 4 while the low-mu aperture residual is 10 °C. Changing the weights or
adding steps does not change what those terms measure.

Recommended order: fix the objective first, verify on a short reduced run, then warm-start from
this checkpoint (or keep it as the airflow initialisation) for the next full run.

### 7.2 Trainer changes to make before the next full run

1. **Stop diluting the low-opening window thermal BC in `windows_t`.** (Priority: high;
   hypothesis to verify.) In `make_batch`, each parameter row is evaluated on all six inlet
   patches with equal points, and `boundary_residuals` forms a mean-square over every row and
   patch. A row with one open window has 1 open patch and 5 closed patches (target
   `theta_room`), so at most 1/6 of its window points carry the open-window BC; the parameter
   mix has 2 sparse rows out of `batch_mu = 8`, only one of which is the forced low-speed
   buoyant row. Proposed fix: mask closed-window patches out of `windows_t` per row (or weight
   each patch residual by `mu_k > 0` / by open-window count), and include low-opening rows with
   explicit large `theta_in - theta_room` contrast. Verify with the
   `window_bc_mu_sweep` metric in this evaluation: the low-mu aperture residual should fall from
   ~10 °C to the same order as the `mu = 1` residual (2.5 °C before further work).

2. **Make the maximum principle and isothermal invariance actually binding.** (Priority: high;
   two options for the reviewer.) The energy equation in this trainer is source-free
   (`energy_residual` has advection, diffusion and `theta-theta_room` skew terms only; wall is
   `theta_room`, window blends `theta_in/theta_room`, door is zero-normal-gradient), so the
   exact maximum principle is `min(theta_in, theta_room) <= theta <= max(theta_in, theta_room)`
   everywhere. Option A: parameterise
   `theta = theta_room + (theta_in - theta_room) * sigmoid(head)` (or a blend bounded by the
   two temperatures). That would make A11 and A12 theta dev exactly zero; it requires bumping
   `MODEL_ARCH` and a warm-start adapter that copies the airflow trunk into the new head shape
   (the existing `load_airflow_into_thermal` pattern; the airflow-only warm start is unaffected).
   Note the earlier rejection of a mixing-fraction head was for the scalar trainer's internal
   heat source; verify that the flow trainer's energy equation has no source before adopting
   it here. Option B: keep the bounded-logit head but replace the volume-mean squared
   `thermal_bounds` / `isothermal` losses with a local/maximum penalty (or raise their weight
   enough to dominate the weak terms). Current evidence: those losses are ~1e-5 while A11/A12
   fail, so Option B needs a measured reduction in the violation itself, not just loss
   weighting.

3. **Re-check buoyancy after 1 and 2, before adding a separate buoyancy loss.** (Priority:
   medium; dependent.) The A13 probe has almost no `theta - theta_room` contrast at `mu = 0.08`
   (section 5.3), so fixing the low-speed inlet thermal BC is the prerequisite. Then measure the
   same `theta_in` sweep and the warm-vs-cool vertical velocity. If A13 is still short after
   the contrast exists, inspect `momentum_force_scale` at the low-speed row (currently ~0.61 at
   `mu = 0.08` against 4.0 at `mu = 1`, i.e. it amplifies the low-speed residual by only 1.6×
   relative to the `mu = 0.5` reference) and consider an explicit low-speed buoyancy weight or
   extra low-speed stages. Do not tune this blind before the thermal contrast is present.

4. **Airflow divergence and convergence budget.** (Priority: medium.) A4 0.770 fails the `<=
   0.40` gate, but the same fresh-model comparison is confounded by warm start: the warm-started
   2026-12-16 run ended at 0.393. After the thermal objective is fixed, warm-start the next run
   from this 2026-12-18 checkpoint (or from the 2026-12-14 airflow parent for the trunk) and
   keep enough steady-stage steps to re-check A4 at the audit's `mu = 0.7` query and in the
   multi-case sweep. The low-mu/single-window divergence numbers (2.35 / 3.47) should be read
   alongside the same gate.

5. **Minor, after 1–4.** Single-window delivery 0.792 and shut-window leak 6.3 % at `mu = 0.3`,
   A5 wall slope 0.398, and the `L_windows_t` plateau should be re-measured on the next run;
   none of these should be tuned independently before the thermal BC and bounds fixes land.

### 7.3 Pre-launch verification checklist for the next run

Run in this order, on CPU / reduced grid before committing to a 20k production run:

1. Reduced 200-step reproduction of the current failure (window aperture residual vs `mu`,
   isothermal max deviation, A13 probe) to show the proposed trainer change moves the metric in
   the right direction.
2. Production-grid `--max-iters 10` (or warm-start probe) to confirm the 200-step thermal
   health gate still passes and airflow gates `A1`/`A7` are preserved.
3. After the full run, run
   `.hermes/scratch/eval_rans_2026-12-18.py --run outputs/<date>/<tag> --out outputs/evals/<date>_<tag>`
   (parameterise the default RUN path or pass `--run`; the script accepts both) and require the
   check table in section 5.6 to pass, in particular:
   - `A11 < 0.3 °C`, `A12 theta dev < 0.02`, `A13 > +0.02 m/s`;
   - `A4 <= 0.40` at audit `mu = 0.7` and finite-difference agreement;
   - `L_windows_t` drop >= 10× and `L_walls_t < 1e-3`;
   - low-mu aperture residual consistent with the target (reported per `mu`), and isothermal
     `.vtu` ranges not exceeding the room value.
4. Only after all of the above, point `train_scalars_pinn.py` at the new flow checkpoint
   (the scalar checkpoint is tied to the flow file's sha256; none was trained on this one).

---

## 8. Artefact index

| artefact | path |
| --- | --- |
| evaluation script | `.hermes/scratch/eval_rans_2026-12-18.py` |
| full stdout | `.hermes/scratch/eval_rans_2026-12-18.log` |
| structured results | `outputs/evals/2026-12-18_rans_temperature/eval_rans_2026-12-18.json` |
| case volumes | `outputs/evals/2026-12-18_rans_temperature/*.vtu` |
| run directory | `outputs/2026-12-18/rans_temperature/` |
| training log | `outputs/2026-12-18/rans_temperature/launch.log` |
| trainer audit | `outputs/2026-12-18/rans_temperature/audit.json` |
