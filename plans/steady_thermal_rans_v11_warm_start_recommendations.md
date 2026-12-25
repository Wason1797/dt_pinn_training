# Warm-Start Recommendations for `outputs/2026-12-23/rans_temperature` (`v11`)

## Verdict: Warm-Start from `model_final.pth` After Applying 4 Targeted Fixes

**Yes — warm-start from `outputs/2026-12-23/rans_temperature/model_final.pth`, but change four settings first.** Running another generation with the exact same configuration will repeat the Stage 3 plateau (`A4 = 0.600 → 0.610`) and cannot fix the field sweep's failing corners, because three of the four failures are structural bottlenecks in the sampler and loss scaling rather than a lack of steps.

---

## 1. Why Warm-Starting Worked Before — and Why Stage 3 Stalled Here

| Interval | LR Band | `A4` (`mu = 0.7`) | Change | What Happened |
| --- | --- | ---: | ---: | --- |
| `0 → 10k` (Stage 1 coarse) | `8e-4 → 9.1e-5` | `0.8556` | — | Fast initial drop (`total` `2.35 → 0.0130`) |
| `10k → 20k` (end S1 + S2 fine/RAR) | `3e-4 → 8.6e-5` | `0.6649` | **`-22.3%`** | Best `total` of the run (`0.00912` at `20k`) |
| `20k → 30k` (end S2 + half S3) | `8e-5 → 4.2e-5` | `0.5996` | **`-9.8%`** | Final useful progress while `lr ≥ 4e-5` |
| `30k → 36k` (tail of S3) | `4.2e-5 → 4.0e-6` | `0.6101` | **`+1.8%`** | Dead tail — `L_slab_flux` and `L_energy` drifted up |

Warm-starting `3–6` times lowered `A4` in the earlier `ft3 → ft4 → ft5` chain because it **reheated the learning rate** back into the productive `1e-4–3e-4` band (escaping the dead `< 4e-5` cosine tail) and **reset `LossBalancer`'s `L_init` baseline** so terms that had already fallen `10–40×` (`continuity`, `windows`) stopped being pinned to their floors.

Doing a *blind* warm start at the current defaults, however, hits two traps:
* **LR shock:** Starting Stage 1 at `8e-4` on a converged field kicks weights out of the basin (in `ft6`, `5e-4` jumped total loss `5×` and regressed `A4` from `0.362` to `0.391`).
* **Unpatched blind spots:** The field sweep shows `A4 = 1.31` at `all_open mu 0.1` (`win/imp = 0.715`), `A4 = 1.26` at `half_open`, and **`17.5%` collective shut-window inflow** (`A4 = 1.94`) at `single window 2, mu 0.3` — none of which an unchanged warm start fixes.

---

## 2. Four Settings to Change Before Warm-Starting

All four changes keep `MODEL_ARCH = "fourier_mlp_v11_steady_msrff"` and all network shapes (`5 × 320`, `636,169` params) untouched, so `warm_start_from()` loads `outputs/2026-12-23/rans_temperature/model_final.pth` directly.

### Change 1: Raise `points_per_slab` from `256` to `1,024` (Fixes the `39%` `slab_flux` Noise Wall)
* **Problem:** In Stage 3, `L_slab_flux` ate **`39.0%` of the entire weighted objective** (`w_slab_flux` climbed from `0.75` to `1.97–2.21`) and drifted upward (`2.41e-3 → 3.02e-3`).
* **Cause:** With $A_{\text{slab}} / q_{\text{ref}} = 11.08$ and typical jet cross-plane velocity spread $\sigma_v \approx 0.8\text{–}1.3\text{ m/s}$ (`1.8 m/s` at the door throat), the irreducible Monte Carlo sampling variance at $M = 256$ random points per plane is:
  $$\operatorname{Var}(R_{\text{slab}}) = \left(\frac{A_{\text{slab}}}{q_{\text{ref}}}\right)^2 \frac{\sigma_{\tilde{v}}^2}{M} \approx 2.0\times 10^{-3}\text{ to }5.2\times 10^{-3} \quad (\text{and } \sim 9.9\times 10^{-3}\text{ at the throat}).$$
  Because `L_slab_flux` cannot fall below its variance floor, ReLoBraLo interprets it as stalled, inflates `w_slab_flux` above `2.0`, and starves `continuity` and `momentum`.
* **Fix:** Raise `points_per_slab: 256 → 1024` in `RunConfig`. This cuts the Monte Carlo variance floor **`4×`** (down to `0.5e-3–1.3e-3`) inside the derivative-free forward pass at minimal MPS overhead.

### Change 2: Patch the Two Sampling Holes in `sample_parameters(8)` (Fixes `all_open mu 0.1` & `3–5 Open`)
* **Problem:** Across all `288,000` vectors in the 36k run, `sample_parameters()` drew **`0` all-open cases with `max(mu) ≤ 0.1`** and **`0` cases with `3, 4, or 5` open windows**.
* **Fix:** In `batch_mu = 8` (currently `4` Sobol + `2` sparse + `1` shut anchor + `1` high corner), repurpose two of the four Sobol rows so every batch includes:
  1. **1 low-speed all-open row:** all 6 windows drawn from `Uniform(0.05, 0.25)` (directly covers `all_open mu 0.1` and `0.3`).
  2. **1 partial-open row:** `active ~ randint(3, 6)` windows open (`3`, `4`, or `5` open) with `mu ~ Uniform(0.15, 1.0)` (directly covers `half_open` and `five_open`).

### Change 3: Normalize Velocity `window_residual` at Low `mu` (Fixes `17.5%` Shut-Window Leak & `0.715` Delivery)
* **Problem:** `momentum`, `continuity`, and `windows_t` already reweight low-`mu` and mixed open/shut rows (`momentum_force_scale`, `continuity_velocity_scale`, `balanced_window_weights`), whereas velocity `window_residual` does not. On a `single window 2, mu = 0.3` row, a `3.5%` leak on each of the 5 shut windows (`17.5%` total leak) contributes only `1.10e-4` to `L_windows` — **`14.5×` weaker** than a `5%` error on a `mu = 0.8` window (`1.60e-3`).
* **Fix:** Divide `residuals["windows"]` by the detached `continuity_velocity_scale` factor (`clamp(mu_max, min=0.10) / 0.5`, capped at `5×` residual / `25×` squared boost) and weight mixed open/shut rows with `balanced_window_weights(drive)` (matching `windows_t`).

### Change 4: Use a Warm-Start LR Schedule & Skip Coarse Spin-Up
* **Problem:** Warm-starting from `model_final.pth` does not need `12,000` coarse steps (`5,280` points, no RAR) at `8e-4`, nor `6,000` steps below `4e-5`.
* **Fix:** Run warm-started fine-tunes **strictly on the fine budget (`8,800` interior pts + RAR)** with gentler reheated cosine rates:
  * **Stage 1 (`8,000` steps, fine + RAR):** `3e-4 → 3e-5` (reheats into the band that dropped `A4` by `-22.3%` in Gen 1 without the `8e-4` shock).
  * **Stage 2 (`8,000` steps, fine + RAR):** `1.2e-4 → 1.5e-5` (polishes `A4` and `A14` without wasting `4.75 h` below `4e-5`).
* **Total cost:** **`16,000` fine steps (`~6.3 h` on M5 at `1.42 s/step`)** — nearly half the wall clock of a 36k run, with zero coarse regression.

---

## 3. What to Leave Alone (and What to Accept)

* **Keep `FLOOR_CONTINUITY = 2.0` and all other balancer floors unchanged:** `continuity` sat at `27.0%` weighted share (well below the `50%` trigger to lower it), and once `points_per_slab = 1024` deflates `w_slab_flux`, `continuity` and `momentum` will automatically recover gradient share.
* **Keep the `5 × 320` MS-RFF + `SiLU` architecture:** The `5k → 20k → 35k` progress figures show smooth, sharp jets and coherent cooling plumes with no sign of capacity limits.
* **Accept `A13` buoyancy (`-2.5e-4 m/s`) as a documented limitation:** Across four generations (`ft4`, `ft5`, `ft6`, `v11`), `buoyancy_vel` stays near zero because `p'` absorbs the hydrostatic balance while `momentum_z` is `< 1%` of total loss. Fixing it requires a different formulation, not more steps.

---

## 4. Recommended Next Step (2-Hour Screen First)

Apply the four changes above, then screen the warm start for `~2 h` before committing to the `6.3 h` generation:

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft1_calib --device mps --no-terminal-images \
  --warm-start outputs/2026-12-23/rans_temperature/model_final.pth \
  --max-iters 2000
```

Evaluate the calibration checkpoint with the v11 field sweep:

```bash
PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py \
  outputs/<date>/rans_v11_ft1_calib
```

### Go / No-Go Gates at the End of the 2-Hour Screen

| Metric | Current (`model_final.pth`) | 2h Screen Go Gate |
| --- | ---: | ---: |
| `A4` at `mu = 0.7` | `0.610` | **`≤ 0.50`** and still falling |
| `L_slab_flux` median | `2.8e-3–3.3e-3` | **`< 1.2e-3`** (confirms `M = 1024` broke the noise wall) |
| `all_open mu 0.1` inlet delivery (`win/imp`) | `0.715` | **`≥ 0.85`** (with `door/win ≤ 1.15`) |
| Single-window collective `shut%` | `17.5%` | **`≤ 8%`** (on track for `< 5%` over full `16k`) |
| `A1 / A9` mass balance | `0.984 / 0.977` | Stay in **`0.95 – 1.05`** |
| `A2 / A3 / A11 / A12` structural gates | `0.0` | Stay **`0.0`** exactly |

If all gates move as expected, launch the full `16k` fine warm-start (`rans_v11_ft1`, `~6.3 h` on M5). If `A4` lands around `0.45`, one second `16k` pass (`rans_v11_ft2`) should bring it cleanly into the `< 0.40` band alongside `ft5`.

---

## Amendments after evaluating the code and the 36 000-step run (2026-12-24)

Measured before implementing; see `.hermes/plans/2026-12-24_113713-v11-warm-start-four-changes.md`.
All five code changes are implemented and committed (`43e6494`, `6ac65f8`, `f9eb0f3`, `b7cec57`,
`005fe7d`); the calibration and full runs are to be launched on another machine.

1. **Cosine floor is 5 % of the stage rate** (`eta_min = stage.lr * 0.05`): "3e-4 -> 3e-5" was
   really 3e-4 -> 1.5e-5 and "1.2e-4 -> 1.5e-5" was 1.2e-4 -> 6e-6. Fixed by `Stage.eta_min`
   with floors 3e-5 and 2.5e-5 (clamped to <= lr) for the fine-only schedule
   (`FINE_ONLY_ETA_FLOORS`).
2. **`balanced_window_weights` is NOT applied to the velocity window residual.** On a
   single-window row it splits the squared residual 50/50 open/shut against today's 1/6 : 5/6
   count share, lowering the shut share. Measured on the 36 000-step checkpoint (8 vectors,
   1 600 points per window): the shut panes hold **3.0 %** of sum r^2, the open panes 97.0 %.
   The window divisor is split instead: open rows by `mu_max` (floor 0.10), shut rows by
   `mu_mean` (floor 0.05); `flux` / `door_flux` / `slab_flux` by
   `clamp(q_in/q_ref, floor)/0.5` (floors 0.08 and 0.15).
3. **A warm start does not un-pin a balancer floor** (floors are clamped every `update()`); a
   fresh balancer re-baselines `r_init` only. Floors stay (continuity share 27 %, trigger 50 %).
4. **`--max-iters 2000` on the two-stage plan is 2 x 2000 = 4 000 steps (~1.6 h).**
5. **The sweep command takes the checkpoint**: `scripts/eval_rans_thermal.py
   outputs/<date>/<tag>/model_final.pth`, and needs `PYTHONPATH=.` when invoked from the repo root.
6. **Six slab planes** (four room planes, y = 0.45, `DOOR_PLANE_Y + THROAT_DEPTH`); node counts at
   192x128x64: 9 576 / 9 576 / 9 632 / 9 632 / 8 261 / 8 344 (**55 021** nodes). M = 1024 costs
   6 x 8 x 1024 = 49 152 forward rows per step. **Task 1.4 benchmark run on the 32 GB M1 Pro
   (2026-12-24, `--max-iters 30 --points-per-slab 1024`, log at `outputs/bench_slab1024.log`):**
   stage means **2.23 / 3.49 / 3.46 s/step** coarse / fine / fine (90 steps in 276.7 s of training,
   287.27 s wall including the grid build), peak memory footprint **23.26 GB**, 0 swaps, exit 0,
   A2/A3/A11/A12 exactly 0, no NaN. Against the M = 256 v11 baseline on the same machine
   (1.97 / 3.30 / 3.15 s/step, 21.37 GB, 263.46 s) that is **+13 % / +5.7 % / +9.8 %** and
   **+1.9 GB**: inside the adopt rule (fine <= 3.6 s/step, peak <= 26 GB) -> keep
   `--points-per-slab 1024`. Projected on this machine at 3.47 s/step fine: screen 4 000 steps
   ~3.9 h, full 16 000 steps ~15.4 h (at ~1.45 s/step on the M5: ~1.7 h and ~6.9 h).
7. **The 17.5 % single-window shut inflow is in sampled support** (22 543 single-window vectors
   with max mu <= 0.3 were drawn by the gen-1 sampler): a residual the objective holds, not a
   sampling hole.
8. **Phase 0 Q1 — the slab floor is Monte Carlo variance, not bias** (8 vectors, 20 seeds,
   `.hermes/scratch/probe_v11_warm_start_claims.py`, exact census over every fluid node):

   | M (per plane, per mu) | unscaled mean +/- sd | slab_scale-weighted (floor 0.15) |
   | ---: | ---: | ---: |
   | 256  | 2.861e-03 +/- 8.16e-04 | 3.646e-03 |
   | 512  | 1.626e-03 +/- 6.20e-04 | 1.853e-03 |
   | 1024 | 6.524e-04 +/- 2.10e-04 | 8.425e-04 |
   | 2048 | 2.981e-04 +/- 1.11e-04 | 4.246e-04 |
   | exact 100 % census | 3.217e-05 | 1.073e-04 |

   mean(1024)/mean(256) = 0.23 (1/M predicts 0.25) and the census sits 9x below M = 2048: adopt
   `--points-per-slab 1024`. Phase-2 sampler batch: census 3.530e-05 / 1.280e-04, M = 1024
   5.533e-04 / 8.601e-04 -> **`L_slab_init_scaled` = 8.60e-04**, so the screen gate on the logged
   (scaled) `L_slab_flux` is **<= 0.85 x 8.60e-04 = 7.31e-04 and not rising**, with the unscaled
   probe reading `< 1.0e-3` as the direct comparison against gen 1.
9. **FPC**: the finite-population factor at M = 1024 is 0.876 (throat) / 0.893 (mid-room) —
   10.7-12.4 % below the with-replacement variance, already active on the production grid because
   8 192 < 8 261; per-row sampling (`rows=batch_mu`) keeps it active for M > N / rows and on coarse
   grids.
10. **Sampler support after the change** (288 000 rows): open-count histogram {0: 36 000 (the
    isothermal anchor), 1: 54 123, 2: 26 877, 3: 8 968, 4: 9 127, 5: 8 905, 6: 144 000}; all six
    open with max mu <= 0.1: 6 089 draws (2.11 %), <= 0.3: 29 864 (10.37 %).

The warm-start invocation is:

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft1 --device mps --no-terminal-images \
  --warm-start outputs/2026-12-23/rans_temperature/model_final.pth \
  --fine-only --lr 3e-4 --lr-stage3 1.2e-4 \
  --stage-fine 8000 --stage-polish 8000 \
  --audit-every 8000 --points-per-slab 1024
```
