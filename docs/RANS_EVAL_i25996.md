# Evaluation of `rans_ns2` at iteration 25 996

The run was stopped by SIGINT on 2026-12-14 at 09:15:57, mid stage 4. This file records what that
snapshot is worth: the trainer's own final audit, a fresh 11-case field sweep of the same checkpoint,
the stage-4 loss trend, and the reading that ties them together. Every number was measured; the two
places where a number is an inference are marked.

- checkpoint: `outputs/2026-12-13/rans_ns2/model_interrupted.pth` (`== model_latest.pth`, iteration 25 996)
- audit: `…/audit_025996.json`, written by the run itself one second after the stop
- sweep: `outputs/evals/rans_ns2_i25996/summary.csv` plus 11 `.vtu`/`.png` pairs
- cross-check sweep at `mu = 0.5`: `outputs/evals/rans_ns2_i25996_mu05/`
- model, loss and training technique: `docs/RANS_MODEL_AND_TRAINING.md`

There is no `model_final.pth`, and stage 4 (the steady parametric stage) stopped at step **1 996 of
8 000** — 25 % done. That single fact governs how everything below should be read.

---

## 1. The audit, three snapshots

`audit_field` at `mu = 0.5·1`, `tau = 1`, 3 000 samples per patch, no reference data. Run 2's values are
from `outputs/2026-12-12/rans_ns/audit.json` (its final audit at 24 246); run 3's from 20 000.

| gate | 25 996 | 20 000 | run 2 final | verdict at 25 996 |
| --- | --- | --- | --- | --- |
| A1 door outflow / window inflow | **1.067** | 1.012 | 0.699 | pass, 6.7 % over |
| A1 per-door share | 0.587 / 0.480 | 0.522 / 0.490 | 0.365 / 0.334 | 8.8 % asymmetric |
| A2 sealed mean speed (m/s) | 1.83e-03 | 8.48e-04 | 1.62e-03 | pass, doubled |
| A2 sealed max speed (m/s) | 6.58e-03 | 4.18e-03 | 5.79e-03 | pass |
| A2 sealed mask mean | 0.0449 | 0.0449 | 0.0443 | mask property, unchanged |
| A3 max speed, all windows shut | **0.000** | 0.000 | 0.000 | pass, exact |
| **A4** divergence `mean\|∇·ũ\| / mean\|ũ\|` | **1.475** | 5.105 | 1.195 (9.25 pre-fix) | 3.5× better, not 0 |
| **A5** wall shear slope | **0.611** | 0.708 | 0.492 | worse, target 1.0 |
| **A6** sensitivity mean / min | **0.514 / 0.479** | 1.014 / 0.854 | 0.549 / 0.504 | regressed |
| A7 inlet fidelity mean / min | 0.931 / 0.826 | 0.912 / 0.880 | 0.948 / 0.900 | 7 % low |
| A9 door throughflow / imposed | **0.991** | 0.920 | — | best of the series |
| A8 door share | 0.544 / 0.456 | 0.488 / 0.512 | 0.510 / 0.490 | 8.8 % asymmetric |
| A8 spread | **0.029** | 0.107 | 0.018 | 3.6× steadier |

Reading: the two gates that are conservation statements moved the right way and moved a lot — A4 by
3.5×, A9 to 0.991 — and the door split became stable across `mu` for the first time. The two gates that
measure *response to the input* moved the wrong way: A6 halved, A5 fell to 0.611.

---

## 2. The field itself, 11 cases

`scripts/eval_field_sweep.py` at 300 s. `Q_imp` is the inflow the boundary condition imposes, `Q_win`
and `Q_door` the flux measured through the apertures, `win/imp` inlet fidelity (the audit's A7), `div`
the audit's A4, `rms` its root mean square (what the loss trains), `wall/int` the mean speed within
0.40 m of a wall over the mean beyond 0.80 m.

| case | Q_imp m³/s | Q_win | Q_door | win/imp | door/win | leak m³/s | max m/s | p50 | wall/int | div | rms | at 24 000: win/imp · door/win · max · div |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v = 1 m/s | 9.09 | 1.37 | 8.19 | 0.151 | **5.965** | – | 5.48 | 0.13 | 0.81 | 3.15 | 4.31 | 0.483 · 0.362 · 3.38 · 5.44 |
| v = 2 m/s | 18.14 | 12.36 | 17.81 | 0.681 | 1.441 | – | 8.46 | 0.30 | 0.58 | 1.59 | 3.12 | 0.984 · 0.873 · 6.16 · 2.67 |
| v = 3 m/s | 27.39 | 25.24 | 26.26 | **0.921** | 1.040 | – | 11.14 | 0.44 | 0.53 | 1.40 | 3.00 | 0.639 · 1.169 · 7.43 · 2.66 |
| v = 4 m/s | 36.27 | 13.96 | 29.31 | 0.385 | 2.100 | – | **13.17** | 0.49 | 0.49 | 1.58 | 2.84 | 0.106 · 0.813 · 2.37 · 5.57 |
| v = 5 m/s | 45.57 | 3.63 | 6.71 | 0.080 | 1.848 | – | 4.99 | 0.36 | 0.60 | 2.62 | 4.68 | 0.056 · 0.565 · 3.13 · 5.21 |
| 1 shut | 37.75 | 4.78 | 15.02 | 0.127 | 3.140 | 0.86 | 10.04 | 0.39 | 0.53 | 2.19 | 4.09 | 0.045 · 1.753 · 4.46 · 5.14 |
| 2 shut | 30.32 | 5.43 | 15.63 | 0.179 | 2.880 | 0.91 | 8.31 | 0.41 | 0.56 | 2.11 | 3.75 | 0.103 · 0.536 · 3.03 · 5.31 |
| 3 shut | 22.79 | 2.22 | 7.29 | 0.097 | 3.286 | 0.44 | 5.83 | 0.26 | 0.75 | 3.05 | 5.04 | 0.073 · 0.580 · 3.47 · 7.45 |
| 4 shut | 15.13 | 2.44 | 8.72 | 0.161 | 3.571 | 0.45 | 4.38 | 0.27 | 0.73 | 2.71 | 4.39 | 0.249 · 0.175 · 2.35 · 5.25 |
| 5 shut | 7.47 | 1.21 | 4.34 | 0.162 | 3.590 | 0.20 | 2.81 | 0.18 | 0.86 | 3.31 | 5.21 | 0.317 · 0.872 · 3.88 · 5.48 |
| all shut | 0 | 0 | 0 | – | – | 0 | 0.00 | 0 | – | 0 | 0 | 0 · – · 0 · 0 |

Per-inlet delivery at `v = 5 m/s` is `0.06 0.10 0.03 0.13 0.11 0.05` of what each window was told to
carry; at `v = 3 m/s` it is `0.98 0.93 0.91 0.90 0.83 0.99`, the most even of any case.

### The two checks that matter most

The script reports its own assertions, and the two monotonicity ones both fail:

```
faster inlet -> faster field                   NO    max speed 5.48 < 8.46 < 11.14 < 13.17 > 4.99
faster inlet -> more mass                      NO    Q_win 1.37 < 12.36 < 25.24 > 13.96 > 3.63
inlets deliver what the BC asks (0.85-1.15)    NO    range 0.08-0.92
what enters leaves (0.85-1.15)                 NO    range 1.04-5.97
every window shut -> still air                 ok    max speed 0.0000 m/s
wall band slower than the interior             ok    10 of 10 cases
divergence: audit A4 / finite difference            1.19-1.31, mean 1.25
```

Asked for 5 m/s per window, the field delivers **less** air than at 3 m/s — 3.63 m³/s against 25.24.
The response inverts, which is a stronger statement than low fidelity: the model is not a ventilation
model over its input box. At `v = 1 m/s` it also *sources* air, the doors passing 8.19 m³/s against
1.37 delivered by the windows.

The `a shut window carries no flux` line that the script prints as **NO** is a false negative: the check
is `all(value < 0.05 for value in leaks)` and the all-shut row's ratio is `0/0 = NaN`, which fails the
comparison while `max(leaks)` still reports the true worst, 0.030. The real worst leak is 0.91 m³/s,
3.0 % of that case's imposed inflow — inside the 5 % bar. The script should drop the zero-imposed row.

### The two evaluation paths agree

Sweeping at exactly `mu = 0.5` reproduces the audit: `win/imp` 0.934 against A7 0.931, `door/win` 1.063
against A1 1.067, divergence 1.44 against A4 1.475, all-shut exactly zero. The audit and the sweep are
two views of one field, so the divergence reading and the mass statements below are not artefacts of
one measurement route.

---

## 3. Stage 4, the part that ran

Medians over each bucket of 11 logged steps (one log line per 10 steps).

| steps | total | continuity | windows | door_flux | slab_flux | s/step |
| --- | --- | --- | --- | --- | --- | --- |
| 10–110 | 0.562 | 0.027 | 0.110 | 0.081 | 0.025 | 4.94 |
| 500–600 | 0.275 | 0.022 | 0.110 | 0.023 | 0.0052 | 4.94 |
| 1 000–1 100 | 0.195 | 0.011 | 0.100 | 0.0094 | 0.0035 | 4.93 |
| 1 500–1 600 | 0.181 | 0.011 | 0.094 | 0.0055 | 0.0027 | 5.08 |
| 1 890–1 990 | **0.138** | 0.0087 | 0.082 | 0.0039 | 0.0018 | 5.19 |

Over 2 000 steps: total −4.1×, continuity −3.1×, `door_flux` −21×, `slab_flux` −14×, and the window
term the only one that barely moved (−1.3×). That ratio is the whole story of this snapshot, and §4 is
what it looks like in the field.

---

## 4. What the steady stage bought, and what it paid

Bought:

- divergence: A4 5.105 → 1.475, and across the sweep 4.5–11.8 → 2.8–5.2 (rms). First snapshot in the
  series where continuity is within ~2× of respectable.
- door stability: A8 spread 0.107 → 0.029; the two doors split the outflow the same way for every `mu`.
- A9 (doors against the *imposed* inflow) 0.920 → 0.991, best in the series.
- mid-range inlet fidelity: `v = 3 m/s` 0.639 → 0.921, per-window spread 0.52–0.71 → 0.83–0.99.

Paid:

- fidelity away from `mu = 0.5`: the peak moved from 2 m/s to 3 m/s and the ends collapsed to 0.151
  (v = 1) and 0.080 (v = 5). The 24 000 "good spot at 2 m/s" was a property of that checkpoint, not a
  trend; there is no monotone `mu` response in either snapshot.
- doors against windows: 1.04–5.97 over the speed cases, from 0.36–1.17 at 24 000.
- peak speed: 13.17 m/s at a 4 m/s inlet, 11.14 at 3 m/s; 0.7 % of the volume above twice the largest
  imposed speed.
- A6 1.014 → 0.514, A5 0.708 → 0.611, A2 sealed-pane mean speed doubled.

### The mechanism (inference, with the numbers that support it)

Every peak in the sweep sits at `y = 0.16 m, x = 2.14 m` — inside `door_0`, the door plane. The extra
momentum is manufactured at the door, not in the room. The loss explains it: `door_flux` holds the
doors to the inflow the boundary condition **imposes** (floor weight 3.0, 14 % of the total at 25 500),
while the window term (weight 0.89, no floor) delivers as little as 8 % of that. At `v = 4 m/s` the
doors are asked to pass 36.3 m³/s while the windows carry 14.0, and the cheapest way to obey is a
concentrated jet through the aperture. The control case confirms it: at `mu = 0.5`, where the windows
do deliver, `door/win` is 1.06 and nothing is pathological.

The same reading covers A6. The model had memorised the `mu = 0.5` response (A6 = 1.014 at 20 000) and
gave the sensitivity back as it moved off that point. 6 000 untrained steps is most of the answer.

---

## 5. Verdict

Usable as a diagnostic, not as a model.

Solid: mass balance at the operating point (A1 1.067, A9 0.991), an exactly still room when every
window is shut (A3 0.000), the lowest divergence of the series, the steadiest door split, and two
independent evaluation paths that agree to ~1 %.

Not solid: one velocity function that is right at `mu ≈ 0.5` and wrong at both ends, with the response
inverting between 3 and 5 m/s; a door jet that creates air at 3× the inlet speed; no-slip still 30 %
short (A5 0.611); sealed panes leaking 3 % of the imposed inflow; and a wall profile that is 49–86 % of
the interior speed across the sweep.

Two things not to do with this checkpoint: register it in the twin — `digital_twin/model/registry.py`
still serves the parked `openings` files and this architecture has no adapter or `input_layout`
contract — and quote any number from it outside `mu ≈ 0.5`.

## 6. If it is resumed

```bash
.venv/bin/python training/rans_train.py --tag rans_ns2_resume \
  --resume outputs/2026-12-13/rans_ns2/model_interrupted.pth
```

That continues stage 4 at step 1 996 carrying its Adam and cosine state and the frozen previous-window
field out of the checkpoint; the remaining 6 004 steps are about 8.7 h at 5.2 s/step.

Two details about where the artefacts land, because there is no `--run-date` flag: the output directory
is `outputs/<today>/<tag>`, so a resume today writes into a **second** directory rather than continuing
`2026-12-13/rans_ns2`. `loss_history.csv` is opened in append mode only when the target file already
exists and the run is a resume, so the resumed segment gets its own history, its own `launch.log`, its
own `audit_*.json`, and its own `model_stage*.pth` — nothing is overwritten, and any comparison across
the join has to read both directories. Naming it `rans_ns2_resume` makes that explicit rather than
letting two runs share a stem.

One change is worth making first, and it is a code change rather than a setting: `door_flux` normalises
by the inflow the boundary condition imposes, so it keeps trading window fidelity for door throughput —
`floor_door_flux` (3.0) could go to 0.0, or the term could be normalised by the *measured* window flux.
Without one of those, the remaining 6 000 steps will keep paying the same price.

## 7. Nothing here is externally validated

The model is data-free: no measurement set and no CFD reference exists for this room in this
repository. Every statement above is internal consistency. The audit bounds what the field *is*; only
a measurement or a CFD comparison would say whether the room's real flow looks like this.
