# v11 Single-Window & Partial-Open Divergence Plan

Target file: `training/train_rans_temperature.py` (plus `tests/test_equation_fixes.py`, `tests/test_rans_temperature_training.py`, `tests/test_rans_v11_engine.py`, `docs/build_model_docs.py`)
Base checkpoint: `outputs/2026-12-24/rans_v11_ft1_calib/model_final.pth` (`fourier_mlp_v11_steady_msrff`, `636,169` params, audit `A4 = 0.5755`, `all_open_mu0.1` delivery `0.999`, `single_window2_mu0.3` `shut% = 4.69%`)

## 1. Code Audit: What to Change vs. What to Leave Alone

Auditing `training/train_rans_temperature.py` against `EVAL_2026-12-24_RANS_V11_FT1_CALIB.md` identifies **two root-cause mechanisms** keeping `single_window` (`A4 = 1.923`) and `half_open` (`A4 = 1.250`) divergence frozen, plus **four tempting candidates** that should be left untouched in this pass:

| Area in `train_rans_temperature.py` | Measured Diagnosis | Verdict |
| --- | --- | --- |
| **1. `interior_residuals()` continuity divisor (`L3823`)** | Divides `continuity` by `low_speed_velocity_scale` ($\mu_{\max}$), even though room mean speed scales with **$\mu_{\text{mean}}$** ($\text{mean\_speed} / \mu_{\text{mean}} = 1.01\text{–}1.10\text{ m/s}$ across every open sweep case). That leaves `half_open` at **$0.233\times$** ($4.3\times$ weaker) and `single_window2_mu0.3` at **$0.030\times$** ($33.4\times$ weaker) $A_4^2$ weight — so `single_open` contributes only **$5.7\%$** of $L_{\text{continuity}}$ despite $3\times$ worse divergence. | **Adopt (Change 1):** Dedicated `interior_continuity_scale` using $\mu_{\text{mean}}$ ($\text{floor} = 0.08$), leaving `low_speed_velocity_scale` ($\mu_{\max}$) intact for open window panes. |
| **2. RAR `score_points()` (`L6055–6066`)** | Scores **only two symmetric all-open cases** (`[0.15]*6` and `[0.90]*6`). None of the `1,320` RAR anchors ($15\%$ of every interior batch) are ever placed on open/shut shear layers or single-jet wakes. | **Adopt (Change 2):** Add an alternating half-open case and a rotating single-window case ($\sim 6\text{ s}$ extra per `1,000` steps, $< 0.4\%$ wall-clock cost, symmetric across all 6 inlets). |
| **3. Warm-start LR & stage log (`L6152`)** | In the screen, Stage 2 ($1.2\times 10^{-4} \to 2.5\times 10^{-5}$) reduced `A4` by **$2.8\times$ more per unit LR** than Stage 1 ($3\times 10^{-4} \to 3\times 10^{-5}$), and `rans_v11_ft1_calib/model_final.pth` is already aligned to the Phase 3 objective (`total = 5.84e-3`). Stage startup log does not print `eta_min`. | **Adopt (Change 3):** Launch from `rans_v11_ft1_calib` at `--lr 2e-4 --lr-stage3 1.0e-4` and log `eta_min` on stage startup. |
| **4. `momentum_force_scale()` (`L3761`)** | Also uses $\mu_{\max}$, so `single_window` at $\mu = 0.8$ gets $\text{scale} = 2.56$. However, switching to $\mu_{\text{rms}}$ multiplies $L_{\text{momentum}}$ by **$6\times$** on Sobol, **$10\times$** on `partial`, and **$16\times$** ($p_{95} = 36\times$) on `single_open` while `momentum_y` is already **$19.8\%$** of weighted loss. | **Skip for now.** Changing both continuity and momentum scales at once risks crowding out `windows` / `slab_flux`. Hold as a follow-up lever only if single-window `A4` still stalls. |
| **5. `sample_parameters(8)` `anchor` row (`L1526`)** | `1` of `8` rows ($12.5\%$ of compute) is $\mu = 0$, where `11/13` terms are structurally `0` (only $p(\mathbf{x}; 0) = 0$ is trained). | **Skip.** `tests/test_rans_audit_fixes.py:133` pins the anchor row at $n = 8$, and removing it leaves $p(\mathbf{x}; \mu = 0)$ unsupervised. |
| **6. `window_velocity_scale()` (`L3726`) & `door_residual()` (`L2856`)** | Open window panes already hit `0.947–1.020` delivery and shut panes hit `4.69%`; `door_residual` mixes $\tilde{p}$ ($\propto \mu^2$), $\partial \mathbf{u}/\partial n$ ($\propto \mu$), and $\partial \theta/\partial n$ ($\propto \Delta\theta$) so a single divisor would distort $\partial \theta/\partial n$. | **Skip.** Both are healthy (`L_doors = 1.1e-4`, `1.6%` share). |
| **7. `FourierMLP` airflow `mu_gate` (`L2390`)** | The temperature head receives a binary $\tanh(\mu / 0.004)$ open/shut gate while the airflow trunk only sees raw $\mu$. | **Skip (v12 only).** Changing input dimensions breaks `warm_start_from()` compatibility with `fourier_mlp_v11_steady_msrff`. |

---

## 2. Implementation Plan

All changes preserve `MODEL_ARCH = "fourier_mlp_v11_steady_msrff"` and checkpoint compatibility with `rans_v11_ft1_calib/model_final.pth`.

### Phase 1 — `interior_continuity_scale` ($\mu_{\text{mean}}$, floor `0.08`)

**Expected impact (verified across 2,000 simulated `sample_parameters(8)` batches):**
* Leaves all six-window open cases ($\mu = 0.1$ to $1.0$) **$100\%$ unchanged** ($\mu_{\text{mean}} == \mu_{\max}$).
* Lifts `half_open_mu0.6_024` continuity $A_4^2$ weight from $0.233\times \to 0.932\times$ (**$4.0\times$**, full parity with all-open).
* Lifts `single_window2_mu0.3` continuity $A_4^2$ weight from $0.030\times \to 0.421\times$ (**$14.0\times$**), raising `single_open`'s share of $L_{\text{continuity}}$ from **$5.7\% \to 43.6\%$** and `partial`'s from **$16.3\% \to 22.0\%$**, while keeping noisy `buoyant` rows bounded at **$5.5\%$** (unlike $\text{floor} = 0.05$, which inflates `buoyant` to $12.1\%$).
* On step 1 of warm-start, $L_{\text{continuity}}$ will jump $\sim 3.9\times$ (putting `continuity` temporarily around $\sim 55\text{–}60\%$ of total weighted loss during the 100-step balancer warmup, then falling back into $\sim 30\text{–}40\%$ as `single_open` and `partial` `A4` drop).

#### T1.1 — Add failing unit test first
In `tests/test_equation_fixes.py`, add:

```python
def test_interior_continuity_scale_uses_mu_mean_with_floor():
    module = train_rans_temperature
    features = torch.zeros((5, 11), dtype=torch.float64)
    features[0, 3:9] = 0.5  # all-open mu=0.5 -> mu_mean=0.5 -> scale=1.0
    features[1, 3:9] = 0.0  # shut anchor -> guarded to 1.0
    features[2, 3:9] = torch.tensor([0.6, 0.0, 0.6, 0.0, 0.6, 0.0])  # half-open -> mu_mean=0.3 -> 0.6
    features[3, 3] = 0.3  # single-window mu=0.3 -> mu_mean=0.05 -> clamped to 0.08 -> 0.16
    features[4, 3] = 0.6  # single-window mu=0.6 -> mu_mean=0.10 -> 0.20
    scale = module.interior_continuity_scale(features)
    expected = torch.tensor(
        [1.0, 1.0, 0.6, 0.16, 0.20], dtype=torch.float64
    ).reshape(-1, 1)
    assert torch.allclose(scale, expected, atol=1e-12)
    assert not scale.requires_grad
```

Also update `tests/test_rans_v11_engine.py` where `_reference_interior_residuals` divides `continuity(interior)` by `low_speed_velocity_scale(features)` $\to$ `interior_continuity_scale(features)`.

#### T1.2 — Implement `interior_continuity_scale`
In `training/train_rans_temperature.py`:
1. Next to `LOW_SPEED_SCALE_FLOOR = 0.10` (`L3703`), add:
   ```python
   CONTINUITY_MU_MEAN_FLOOR = 0.08  # interior continuity floor on mu_mean (max 6.25x / 39x squared)
   ```
2. Immediately after `low_speed_velocity_scale` (`L3724`), add:
   ```python
   def interior_continuity_scale(features: torch.Tensor) -> torch.Tensor:
       """(N, 1) detached per-row continuity divisor based on mu_mean, normalized to 1.0 at mu=0.5.

       Room mean speed scales linearly with total inflow (mean_speed / mu_mean ~ 1.01-1.10 m/s
       across all open cases), not with mu_max. Using mu_max left half_open 4.3x weaker and
       single_window 33x weaker on A4^2; mu_mean leaves every all-open case unchanged while
       bringing partial-open rows to parity. Floor 0.08 matches Q_RATIO_FLOOR and bounds the
       low-speed buoyant sparse row; mu_max == 0 returns 1.0.
       """
       mu_max = features[:, 3:9].amax(dim=1, keepdim=True)
       mu_mean = features[:, 3:9].mean(dim=1, keepdim=True)
       scale = (
           torch.clamp(mu_mean, min=CONTINUITY_MU_MEAN_FLOOR)
           / MOMENTUM_FORCE_SCALE_REF_MU
       )
       return torch.where(mu_max > 0.0, scale, torch.ones_like(scale)).detach()
   ```
   Update `low_speed_velocity_scale`'s docstring (`L3716`) to state it divides only the open-window rows of `window_velocity_scale`.
3. In `interior_residuals()` (`L3823`), change:
   ```python
   "continuity": continuity(interior) / interior_continuity_scale(features),
   ```

---

### Phase 2 — Rotating 4-Case RAR Scorer (`score_points`)

#### T2.1 — Extract pure helper + test rotation symmetry
Add a top-level helper so it is directly unit-testable:

```python
def rar_scoring_cases(refresh_index: int) -> Tuple[np.ndarray, ...]:
    """Four (1, 8) parameter rows for RAR scoring: 2 all-open + alternating half-open + rotating single."""
    half = np.zeros((1, PARAM_DIM), dtype=np.float64)
    half[0, (refresh_index % 2) : 6 : 2] = 0.60
    half[0, 6:8] = (0.20, 0.50)

    single = np.zeros((1, PARAM_DIM), dtype=np.float64)
    single[0, refresh_index % 6] = 0.40
    single[0, 6:8] = (0.20, 0.50)

    return (
        np.array([[0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.05, 0.50]], dtype=np.float64),
        np.array([[0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.95, 0.50]], dtype=np.float64),
        half,
        single,
    )
```

Add a unit test in `tests/test_rans_temperature_training.py` verifying that over `refresh_index in range(6)`:
* Every inlet `0..5` is active `3` times in `half` and `1` time in `single` (exact symmetry, zero single-inlet bias).
* All `4` arrays have shape `(1, 8)` with values in $[0, 1]$.

#### T2.2 — Wire into `main()`
1. Next to `rar_anchors: np.ndarray | None = None` (`L6031`), add `rar_refresh_count = 0`.
2. Inside `score_points()` (`L6055–6066`), replace the static 2-tuple `rar_cases` with `rar_cases = rar_scoring_cases(rar_refresh_count)`.
3. Right after `rar_anchors = refine_by_residual(...)` (`L6191–6194`), increment `rar_refresh_count += 1`.

---

### Phase 3 — Minor Hygiene & Docs

1. **Stage startup log (`L6152`):** Log `eta_min` explicitly:
   ```python
   log.info(
       "stage %d %s: warm Adam, fresh scheduler/balancer, lr %.1e -> %.1e, %d keys",
       index + 1,
       stage.label,
       stage.lr,
       eta_min,
       len(keys),
   )
   ```
2. **Stale comment (`L103`):** Fix `636 745 trainable parameters` $\to$ `636 169 trainable parameters`.
3. **Model docs:** Update `docs/build_model_docs.py` (continuity scale uses `mu_mean`, floor `0.08`; RAR scores 4 rotating cases) and regenerate `docs/rans-thermal.html` so `tests/test_model_docs.py` stays green.
4. **Gate before running:**
   ```bash
   .venv/bin/python -m ruff format training/train_rans_temperature.py tests/test_equation_fixes.py tests/test_rans_temperature_training.py tests/test_rans_v11_engine.py
   .venv/bin/python -m ruff check training/train_rans_temperature.py tests/test_equation_fixes.py tests/test_rans_temperature_training.py tests/test_rans_v11_engine.py --select E4,E7,E9,F
   .venv/bin/python -m pytest -q
   ```

---

## 3. Execution Sequence & Go / No-Go Gates

### Step 1 — Quick 4,000-Step Screen (`~1.6 h` on M5)
Warm-start from `rans_v11_ft1_calib/model_final.pth` (confirm the exact date folder on the M5: `2026-12-24` vs. `2026-12-23`) at the gentler learning rates:

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft2_div_calib --device mps --no-terminal-images \
  --warm-start outputs/2026-12-24/rans_v11_ft1_calib/model_final.pth \
  --fine-only --lr 2e-4 --lr-stage3 1.0e-4 \
  --max-iters 2000 --audit-every 2000 --points-per-slab 1024
```

Evaluate with the v11 field sweep:
```bash
PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py \
  outputs/<date>/rans_v11_ft2_div_calib/model_final.pth --device cpu
```

| Metric | Current (`rans_v11_ft1_calib`) | `4k` Screen Go Gate | Stop / Re-examine |
| --- | ---: | --- | --- |
| `single_window2_mu0.3` `A4` | `1.923` | **$\le 1.45$** (clear downward break) | $> 1.75$ (still flat) |
| `half_open_mu0.6_024` `A4` | `1.250` | **$\le 1.00$** | $> 1.15$ |
| `A4` at $\mu = 0.7$ (`audit_004000.json`) | `0.5755` | **$\le 0.54$** and lower at `4k` than `2k` | $\ge 0.58$ (all-open regressed) |
| `all_open_mu0.1` `win/imp` & `door/win` | `0.999` / `1.020` | Hold **`0.90–1.10`** | Any regression outside `0.85–1.15` |
| `single_window2_mu0.3` `shut%` | `4.69%` | Hold **$\le 5.0\%$** | Drift above `6.5%` |
| `continuity` weighted share (last CSV row) | `30.7%` | **$< 55\%$** | $> 60\%$ while `A4` stalls ($\to$ lower `floor_continuity` to `1.0`) |

### Step 2 — Full 16,000-Step Run (`~6.6 h` on M5, Only If Screen Passes)
Warm-start directly from the passing screen checkpoint so the `4,000` steps are kept:

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft2 --device mps --no-terminal-images \
  --warm-start outputs/<date>/rans_v11_ft2_div_calib/model_final.pth \
  --fine-only --lr 2e-4 --lr-stage3 1.0e-4 \
  --stage-fine 8000 --stage-polish 8000 \
  --audit-every 8000 --points-per-slab 1024
```

* **Target outcomes at `16,000` steps:** Audit `A4 <= 0.45` (pushing toward `<= 0.40`), `half_open` `A4 <= 0.85`, `single_window` `A4 <= 1.15`, while preserving all `20/22` already-passing sweep gates (`delivery` $\in [0.85, 1.15]$, `shut% <= 5%`, exact structural zeros).