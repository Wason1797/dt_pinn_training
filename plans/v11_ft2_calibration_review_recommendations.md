# Review & Recommendations for `rans_v11_ft2_calib`

## Verdict: Agree with NO-GO for the 16k Run — Patch Both Shut *and* Open Window Parity First

The `rans_v11_ft2_calib` evaluation is thorough and its **NO-GO** call is right:

* **What worked:** The `mu_mean` continuity divisor and rotating 4-case RAR broke the 40,000-step plateau on sparse corners. Audit `A4` ($\mu = 0.7$) dropped `0.5755 → 0.5611 → 0.5412` (passing the `≤ 0.555` gate; FD cross-check `0.5328 → 0.4888`), `half_open` `A4` fell `1.250 → 1.043` (`-16.6%`), and `single_window2` `A4` fell `1.923 → 1.649` (`-14.3%`) at zero extra step cost (`1.479 s/step`).
* **Why we must stop:** `single_window2_mu0.3` collective shut-window inflow doubled (`4.69% → 8.77%`, tripping the `> 6.5%` stop gate and pushing sweep failures from `2 → 3`), and **open-pane delivery at `single_window2_mu0.3` fell from `0.979 → 0.862`** — just `1.4%` above the `0.85` failure bar.

---

## 1. Critical Gap in the Report's Recommendation #1

The evaluation report recommends strengthening **only** the shut-pane divisor (`4×` squared weight via a `0.25` reference) while leaving open panes untouched. **That fix is incomplete and risks failing the `0.85` delivery gate in a 16k run:**

Look at the squared residual weights ($1 / \text{scale}^2$) currently competing on `single_window2_mu0.3` ($\mu_{\max} = 0.30, \mu_{\text{mean}} = 0.05$) and `half_open_mu0.6_024` ($\mu_{\max} = 0.60, \mu_{\text{mean}} = 0.30$):

| Case | `continuity` (`mu_mean`, floor `0.08`) | `windows` **open** (`mu_max`, floor `0.10`) | `windows` **shut** (`mu_mean`, floor `0.05`) | Observed `ft1 → ft2` Boundary Drift |
| --- | ---: | ---: | ---: | --- |
| `all_open_mu0.6` | `0.69` | `0.69` (`1:1`) | — | Delivery `0.994 → 0.995` (rock solid) |
| `half_open_mu0.6_024` | **`2.78`** | **`0.69`** (`4×` weaker than cont) | `2.78` | Open deliveries fell `0.967/0.988/0.958 → 0.927/0.945/0.896`; shut `0.87% → 2.96%` |
| `single_window2_mu0.3` | **`39.1`** | **`2.78`** (`14×` weaker than cont) | `100.0` | Open delivery fell **`0.979 → 0.862`** (`r²` jumped **`4.99×`**); shut **`4.69% → 8.77%`** |

Because `interior_continuity_scale` switched to $\mu_{\text{mean}}$ while `window_velocity_scale`'s **open-pane** branch stayed on $\mu_{\max}$, continuity now outguns the open-pane velocity BC by **`4×` on `half_open`** and **`14×` on `single_window2`**. Boosting only the shut panes (`100 → 400`) will pull `shut%` back down, but it leaves the open pane at `2.78` against `39.1` continuity — allowing open-pane delivery to drift below `0.85`.

---

## 2. Recommended Fixes Before the Next 4,000-Step Screen

All three adjustments are small, localized to `training/train_rans_temperature.py`, and preserve `MODEL_ARCH = "fourier_mlp_v11_steady_msrff"` checkpoint compatibility:

### Fix 1 — Put Open-Pane `window_velocity_scale` on `mu_mean` Parity
In `window_velocity_scale(features, drive)`:
* Replace `low_speed_velocity_scale(features)` ($\mu_{\max}$) on the open-pane branch with `interior_continuity_scale(features)` ($\mu_{\text{mean}}$, floor `CONTINUITY_MU_MEAN_FLOOR`).
* **Effect:** Every all-open case ($\mu_{\text{mean}} = \mu_{\max}$) is **100% unchanged**. On `half_open` (`0.69 → 2.78`) and `single_window2` (`2.78 → 25.0–39.1`), the open-pane BC now matches interior continuity **1:1**, directly stopping the `0.979 → 0.862` delivery slide.

### Fix 2 — Strengthen the Shut-Pane Divisor (`2.8×–4×` Squared)
In `window_velocity_scale(features, drive)`:
* Add `LOW_SPEED_SHUT_REF = 0.25` (or `0.30` for `2.8×` squared if you want to be conservative on `windows` share) and compute the shut branch as:
  ```python
  shut = torch.clamp(mu_mean, min=LOW_SPEED_SHUT_FLOOR) / LOW_SPEED_SHUT_REF
  ```
* **Effect:** Gives the shut panes `4×` stronger squared weight (`100 → 400` on `single_window2`, `2.78 → 11.1` on `half_open`), pulling `shut_abs_ratio` back below `5.0%` without affecting all-open rows.

### Fix 3 — Gently Raise `CONTINUITY_MU_MEAN_FLOOR` from `0.08` to `0.10`
* **Effect:** Caps the single-window continuity boost at `25.0×` squared instead of `39.1×` (still **`9×` stronger** than `ft1_calib`'s `2.78×`, while leaving `half_open` at full `2.78×` parity). This keeps `continuity + windows` from crowding out `momentum_y` (`10.0%` share) and `slab_flux` (`9.1%` share) when Fix 1 and Fix 2 increase `L_windows`.

### What to Leave Untouched
* **Do not release balancer floors (`FLOOR_CONTINUITY = 2.0`, `FLOOR_WINDOWS = 2.0`):** Agree with the report — `continuity` is `42.9%` and falling, and releasing both floors does not shift their relative ratio.
* **Keep `--fine-only` defaults (`2e-4 → 3e-5`, `1e-4 → 2.5e-5`, `points_per_slab = 1024`) and rotating 4-case RAR:** All worked cleanly at `1.48 s/step`.

---

## 3. Execution Sequence & Go / No-Go Gates

### Step 1 — Run a 4,000-Step Screen (`~1.64 h` on M5) from `rans_v11_ft2_calib`
Warm-start from `rans_v11_ft2_calib/model_final.pth` so you **keep** its `0.5412` audit `A4` and `1.043` / `1.649` sparse-corner divergence gains while pulling the boundary back in:

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft3_calib --device mps --no-terminal-images \
  --warm-start outputs/2026-12-24/rans_v11_ft2_calib/model_final.pth \
  --fine-only --max-iters 2000 --audit-every 2000
```

Evaluate with the field sweep:

```bash
PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py \
  outputs/<date>/rans_v11_ft3_calib/model_final.pth --device cpu
```

### Go / No-Go Gates for `rans_v11_ft3_calib` (4,000 Steps)

| Metric | `ft2_calib` (4k) | Go Gate (`ft3_calib`) | Stop / Re-plan |
| --- | ---: | --- | --- |
| `single_window2_mu0.3` `shut_abs_ratio` | `8.77%` | **`≤ 5.0%`** | `> 6.0%` |
| `single_window2_mu0.3` open-pane delivery | `0.862` | **`≥ 0.92`** (reversing the slide) | `< 0.88` |
| `half_open_mu0.6_024` `shut_abs_ratio` | `2.96%` | **`≤ 1.5%`** | `> 2.5%` |
| Audit `A4` ($\mu = 0.7$, `audit_004000.json`) | `0.5412` | **`≤ 0.530`** and lower at `4k` than `2k` | `≥ 0.545` (stalled/regressed) |
| `single_window2_mu0.3` `A4` | `1.649` | **`≤ 1.60`** (holds/improves gain) | `> 1.75` |
| `half_open_mu0.6_024` `A4` | `1.043` | **`≤ 1.00`** | `> 1.10` |
| Family sweep failing checks | `3` | **`2`** (`A4`, `A13` only) | `> 2` |
| `windows` / `continuity` weighted shares | `25.3%` / `42.9%` | Both **`< 50%`** | Either `> 55%` with `A4` flat |

### Step 2 — Launch the Full 16,000-Step Run (`~6.5 h` on M5, Only If Green)

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft3 --device mps --no-terminal-images \
  --warm-start outputs/<date>/rans_v11_ft3_calib/model_final.pth --fine-only
```