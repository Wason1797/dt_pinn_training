# Path B Improvement Plan — Minimal Physical Polish (`scalars_v5_full` $\to$ `scalars_v5_1`)

**Prepared:** 2026-12-28

**Baseline:** `outputs/2026-12-27/scalars_v5_full` (`scalars_rff_mlp_v5`, step `25,000`, `6.45 h`, `0.90 s/step` median, `0` errors)

**Source Evaluation:** `EVAL_2026-12-28_SCALARS_V5_FULL_RUN.md`

**Constraint:** **Zero PDE, architecture, or `LossBalancer` floor reformulation.** Keep `SCALAR_MODEL_ARCH = "scalars_rff_mlp_v5"`, all 3-D CDR/Robin equations, `FrozenFlowBackbone` (`rans_v12_base`), `d_z`/`w_buoy` coupling, and floors (`0.5 / 0.75 / 0.5 / 1.75`) unchanged.

**Objective:** Close the two verified residual defects from `EVAL_2026-12-28_SCALARS_V5_FULL_RUN.md` — **R6 (empty-room drift)** and **R7 (late-time flush lag)** — with **three minimal, quantitatively validated edits** (`~10` lines of trainer code) while resolving the **S1 temperature reference** without post-hoc goalpost moving.

## 1. Context From the 25,000-Step Audit & Three Newly Validated Findings

At step `25,000`, `scalars_v5_full` passed **`S2–S7`** (including exact `0.0 / 0.0 / 0.0` on `S7`, `S1` $\text{CO}_2$ `2.21%`, `S1` $\text{H}_2\text{O}$ `0.76%`, and Stage-2 `pde_temp` `max/median = 3.36x`), missing only `S1` temperature (`0.8950 K` vs. `0.7813 K` 1-D slab, `+14.54%`) while carrying two non-gated residual defects. Re-checking every mechanism from first principles uncovered **three critical findings that directly govern what Path B must — and must not — touch**:

### Finding 1 — Do **NOT** Swap `S1` to `0.9759 K` Before Fixing Empty-Room Drift (R2 + R5 + R6 Interaction)

`EVAL_2026-12-28_SCALARS_V5_FULL_RUN.md` proved that the isotropic 3-D diffusion-Robin solve gives **`0.9759 K`** (`0.9645 K` at CAD wall area `486.8 m^2`), and adding vertical Richardson damping `d_z` alone raises it to **`1.0918 K`**. However, simulating the **complete** closed-room PDE inside `train_scalars_pinn.py` (`d_z` **and** `w_buoy` active simultaneously on a 3-D room box matching $A_{\text{wall}} / V$ and the 30 localized occupant spots at $z = 1.2\text{ m}$) reveals why `scalars_v5_full`'s source response actually landed near **`0.792 K`**:

| 3-D Closed-Room PDE Configuration (30 spots, 300 s, adiabatic = `1.2593 K`) | Mean $\Delta T$ | Wall Loss | Advection Integral | Physical Mechanism | 
| ----- | ----- | ----- | ----- | ----- | 
| Isotropic 3-D diffusion-Robin (no `d_z`, no `w_buoy`) | `0.965 K` (`0.976` mask) | `-0.295 K` | `0.000 K` | Slow diffusion ($\sqrt{\alpha_{\text{eff}} t} = 1.48\text{ m}$; $\sqrt{2\alpha_{\text{eff}} t} = 2.09\text{ m}$) delays wall heating | 
| `+ d_z` Richardson damping only (no `w_buoy`) | `1.099 K` (`1.092` mask) | `-0.160 K` | `0.000 K` | Floor insulated (`d_z` cut $6\times$ at `0.003 K/m`, halved at `0.0006 K/m`) | 
| **Trainer's actual PDE (`d_z + w_buoy * dT/dz`)** | **`0.741 K`** | **`-0.259 K`** | **`-0.260 K`** | `w_buoy` ($\mathrm{Pe} \approx 4.85$) heats ceiling + non-conservative boundary defect | 
| Strictly conservative buoyancy ($\partial_z(w T) + d_z$, wall-tapered) | **`0.725 K`** | **`-0.534 K`** | **`0.000 K`** | Rising plume heats ceiling (`+2.04 K`), doubling ceiling Robin loss | 

* **Why this matters for Path B:**

  1. **Both** the trainer's actual PDE (`~0.741 K`) and a strictly conservative buoyancy-driven 3-D room (`~0.725 K`) pull $\Delta T$ back into the **`0.73–0.82 K`** band — right next to the existing 1-D slab reference (`0.7813 K`) — because buoyant plumes lift warm occupant air straight to the ceiling (`141.5 m^2`, `30%` of wall area) in `~65 s` instead of waiting for stagnant diffusion.

  2. **Continuum caveat in the trainer's `w_buoy` term (recorded, not reformulated):** Because $\mathbf{u}_{\text{total}} = \mathbf{u}_{\text{flow}} + w_{\text{buoy}}\mathbf{e}_z$ adds a non-divergence-free vertical speed with $w_{\text{buoy}} \ne 0$ at the ceiling/floor, integrating $w_{\text{buoy}}(T)\partial_z T$ over $V$ yields a non-zero boundary defect $-\frac{1}{H}\int_{x,y}[F(T_{\text{ceil}}) - F(T_{\text{floor}})] \approx -0.26\text{ K}$ (where $F(T) = \frac{2}{3}C_b\sqrt{g L_b/\langle T_v\rangle}\vert{}T - \langle T\rangle\vert{}^{3/2} \ge 0$), creating mild tension between `pde_temp` (`~0.74 K`) and `energy_glob` (`~0.96 K`).

  3. **Decisive consequence:** In `scalars_v5_full`, `S1` $\Delta T = 0.8950\text{ K}$ equals **`~0.792 K` source response + `+0.103 K` empty-room drift**. Once Path B eliminates the `+0.103 K` empty-room drift, `S1_delta_temp_c` is expected to settle around **`0.78–0.84 K`** — **passing the existing `0.7813 K`** $\pm 10\%$ **(`[0.703, 0.859] K`) slab gate cleanly** (just as `v5_screen` did at `0.8212 K`, `+5.10%`), whereas swapping `S1` to `0.9759 K` first would cause a drift-free model to *fail* low (`-14%` to `-19%`). **Therefore, Path B keeps `S1_expected_temp_c = 0.7813 K` as the gate and logs the isotropic 3-D `0.9759 K` only as a provenance note.**

### Finding 2 — Why Row 0 Drifted (`+6.02 ppm`, `+0.103 K`) & the Hidden 24-Point Wall MC Noise Trap (R6)

On an empty shut room ($N = 0, \mu = 0$, `800 ppm / 22.00 C`), `scalars_v5_full` drifted to `806.02 ppm / 22.103 C` at `300 s`, which is the exact reason `S4`'s `0 -> 10` $\text{CO}_2$ slope read `34.71` (`840.74 - 806.02`) despite $N = 10$ hitting `840.74 ppm` (`+0.83 ppm` off analytic `839.91`). Two coupled training mechanisms caused this drift:

1. **Row 0 was unscaled (`1.0`) in `shut_accumulation_scale`:** Because `is_shut_occupied = (q_in_m3_s <= 1e-6) & (n_people > 0.0)` excluded `n_people == 0`, a `+6.02 ppm` / `+0.103 K` drift over `300 s` contributed just **`0.17%`** of `mass_co2` (`2.69e-3`), **`0.36%`** of `energy_glob` (`4.12e-4`), and **`0.03%`** of `mass_h2o` (`1.61e-3`).

2. **Row 0 was never flat in training — creating *two* side effects:** Although `train_scalars_pinn.py:1416` comments `# row 0: empty closed-room anchor (must stay flat)`, `sample_scenario_coefficients` still injected random spatial perturbations ($\pm 32\text{ ppm}$ $\text{CO}_2$, $\pm 0.83\text{ K}$ $T$ median half-spread, plus `25%` random blobs). Consequently:

   * `extremum_principle_penalty`'s $N = 0$ ceiling (`p0_max`) **never fired** on a `+6 ppm / +0.10 K` drift (the drift stayed buried inside the $\pm 32\text{ ppm} / \pm 0.83\text{ K}$ envelope).

   * **Noise trap if you blindly scale a non-uniform Row 0 by `1/0.22`:** On `24` random wall points (`wall_global_points`), a $\pm 0.7\text{ K}$ spatial perturbation produces a Monte Carlo std of `0.143 K` on `t_wall.mean()`. Dividing that MC noise by `0.22` ($20.7\times$ in $L^2$) would inject **`19.4%` of `energy_glob`** as pure sampling noise!

* **Minimal, Noise-Free Fix (Lever 1):** Make Row 0 strictly uniform (`coefficients[0, :, 1:] = 0.0`, `blob_amplitudes[0] = 0.0` — matching its own `# must stay flat` comment; non-uniform shut rooms remain covered by Row 1 and `~1,200` shut Sobol draws across `25k` steps) **and** extend `shut_accumulation_scale` to all shut rooms (`q_in_m3_s <= 1e-6`, returning `SHUT_ACCUMULATION_FLOOR = 0.22` when `n_people == 0`). On a uniform Row 0, `wall_g` MC noise is **identically `0.0`**, `global_conservation_residual` gets a $20.7\times$ $L^2$ boost (`3.5%` of `mass_co2`, `7.4%` of `energy_glob`), and `extremum_principle_penalty`'s $N = 0$ lower **and** upper bounds (`p0_min == p0_max`) immediately clamp any drift in either direction.

### Finding 3 — Why `S2` Stalled at `448.5 ppm / 17.32 C` (`+28.5 ppm / +0.55 K` Above True Empty Equilibrium) (R7)

First, note the minor correction to `EVAL_2026-12-28_SCALARS_V5_FULL_RUN.md`: empty-room `S2` ($N = 0, T_{\text{room}} = 28^\circ\text{C}$) has a true well-mixed equilibrium of **`420.0 ppm / 16.77 C`** (not `423.5 ppm / 16.42 C`, which is the 15-person progress equilibrium), so `17.32 C` is `+0.55 K` high (and Progress `16.89 C` is `+0.47 K` high). Two distinct, quantified mechanisms cause that lag:

1. **Linear hinge floor-repulsion at `W = 5.0`:** An analytical Gaussian force balance between $w_{\text{pde}} W \frac{\partial}{\partial \mu} \mathbb{E}[u + u^2]$ and $w_{\text{glob}} \frac{\partial}{\partial \mu} \left(\frac{\mu - \text{eq}}{\Delta}\right)^2$ using the checkpoint's measured spatial spreads ($\sigma_{\text{CO}_2} = 21.3\text{ ppm}$, $\sigma_T = 0.24\text{–}0.33\text{ K}$) predicts:

   * At **`W = 5.0`**: `S2` $\text{CO}_2$ balances at **`453.8 ppm`** (measured: `448.5 ppm`; Progress measured: `453.7 ppm`) and Progress $T$ gains an upward floor cushion (`T_min = 16.46 C`, `+0.46 K` unused margin above `16.0 C`; `CO2_min = 427.3 ppm`, `+7.3 ppm` unused margin above `420 ppm`).

   * At **`W = 2.0`**: the upward bias shrinks substantially (`S2` $\text{CO}_2$ balance drops `7.6 ppm` toward `446 ppm`; Progress $T$ drops toward `16.52 C`), while the hinge remains $\sim 180\times$ **stronger** than `v5_screen`'s inert `W = 1.0` square (`18.1%` $T$ share and `2.2%` $\text{CO}_2$ share on the unguarded `5k` state).

2. **Early-transient** $L^2$ **dominance in `bulk_tau` (**$U^{1.3}$**):** On `S2`, `global_conservation_residual`$^2$ is `1.1e-2`–`1.7e-2` at $\tau = 0.025\text{–}0.125$, versus just `6.7e-4` at $\tau = 1.0$ ($17\times\text{–}25\times$ weaker). Sampling `bulk_tau = rng.random() ** 1.3` packs `29.0%` of global-budget draws into $\tau < 0.2$ and leaves only `41.3%` in $\tau > 0.5$ (`15.8%` in $\tau > 0.8$). Changing **`bulk_tau` alone** to uniform `rng.random()` ($U^{1.0}$) — while keeping `interior_tau`, `window_tau`, `door_tau`, and `wall_tau` at $U^{1.3}$ so early jet transients ($Q_{\text{eff}} = 20.1\text{ m}^3/\text{s}$ over `0–15 s`) stay sharp — gives global conservation **`+21%` more** $\tau > 0.5$ **steps** (`41.3% -> 50.0%`), **`+27%` more** $\tau > 0.8$ **steps** (`15.8% -> 20.0%`), and **`-41%` fewer** early-transient spikes ($\tau < 0.1$: `17.0% -> 10.0%`).

## 2. Minimal Code Changes (`scalars_v5_1`, Zero PDE or Arch Changes)

Only **three tiny, orthogonal edits** in `training/train_scalars_pinn.py` (plus one cross-host helper in `scripts/eval_scalars.py` and synced tests/docs). Everything else stays at commit `11bab67` (`scalars_rff_mlp_v5`).

### Lever 1 — Zero-Noise Flat Empty-Room Anchor & `shut_accumulation_scale` for All Shut Rooms (`R6` + `S4` + `S1-T`)

1. **In `shut_accumulation_scale` (`training/train_scalars_pinn.py:1160–1184`):** Extend the divisor from occupied shut rooms only to **all** shut rooms (`q_in_m3_s <= 1e-6`), so `n_people == 0` hits `SHUT_ACCUMULATION_FLOOR = 0.22` ($20.7\times$ $L^2$ boost on empty-room drift). Guard scalar `n_people` inputs via `torch.as_tensor(...)` so unit tests or callers passing a Python `int`/`float` do not trigger a `TypeError` in `torch.clamp`:

   ```python
   people = torch.as_tensor(n_people, dtype=q_in_m3_s.dtype, device=q_in_m3_s.device)
   is_shut = q_in_m3_s <= 1e-6
   expected_norm = (
       (t_ref / float(volume_m3)) * people * float(source_rate) / float(delta_phi)
   )
   ratio = torch.clamp(
       expected_norm / SHUT_ACCUMULATION_REF, min=SHUT_ACCUMULATION_FLOOR, max=1.0
   )
   return torch.where(is_shut, ratio, torch.ones_like(ratio)).detach()
   ```

2. **In `sample_scenario_setup` (`training/train_scalars_pinn.py:1442–1463`):** Make anchor Row 0 (`params[0, :6] = 0.0`, `people[0] = 0`) strictly uniform so it actually matches its own `# must stay flat` comment, eliminating the 24-point `wall_g` MC noise (`19.4% -> 0.0%`) and activating `extremum_principle_penalty`'s $N = 0$ ceiling on any positive drift:

   ```python
   coefficients[0, :, 1:] = 0.0
   # ... after blob_amplitudes loop:
   blob_amplitudes[0] = 0.0
   ```

   *(Pre-edit check: grep `tests/` for `sample_scenario_setup` to confirm no test asserts non-zero Row 0 perturbations.)*

### Lever 2 — Trim Linear Hinge Weight (`5.0 -> 2.0`) to Remove the `+0.46 K / +7 ppm` Floor Cushion (`R7`)

* **In `training/train_scalars_pinn.py:1702`:** Change `EXTREMUM_PENALTY_WEIGHT = 5.0` to **`EXTREMUM_PENALTY_WEIGHT = 2.0`** (keeping the exact `mean(u + u^2)` hinge form and pooled cloud).

* Update its comment block with the `scalars_v5_full` measurement (`S7` cleared with `+7.27 ppm` / `+0.46 K` excess cushion and `+0.47 K` upward Progress-$T$ bias at `5.0`).

### Lever 3 — Unwarp `bulk_tau` to Uniform $U(0, 1)$ for Late-Time Equilibrium Coverage (`R7`)

* **In `make_scalar_batch` (`training/train_scalars_pinn.py:1617`):** Change:

  ```python
  tau_b = float(rng.random() ** 1.3)
  ```

  to:

  ```python
  tau_b = float(rng.random())
  ```

  Leave `interior_tau`, `window_tau`, `door_tau`, and `wall_tau` at `rng.random(...) ** 1.3` so early-transient PDE and jet resolution (`0–15 s`) remain untouched. Sync `make_scalar_batch`'s one-line docstring (`"Time is warped towards early transients: tau = U^1.3"`) to note that `bulk_tau` is uniform $U(0, 1)$.

### Hygiene Commit (Audit Provenance & Cross-Host Eval, Zero Training Impact)

* **Keep `S1_expected_temp_c` on the existing 1-D slab (`0.7813 K`)**; optionally record `S1_expected_temp_3d_iso_c = 0.9759` (only when `grids.domain.dims == (192, 128, 64)`) strictly as an informational provenance key alongside `S1_expected_temp_0d_c` (`0.7430 K`) and `S1_expected_temp_adiab_c` (`1.2593 K`), explicitly noting that the isotropic 3-D value omits `d_z` and `w_buoy`.

* **Fix `scripts/eval_scalars.py` geometry fallback:** If `cfg.geometry_dir` does not exist on the evaluating host, fall back to `GEOMETRY_DIR` so cross-host evaluation runs without a manual symlink.

## 3. Verification & Unit-Test Sync (TDD Order)

1. **`tests/test_scalars_physics.py`:**

   * Update `test_shut_accumulation_scale_equalises_h2o_and_temp_with_co2`: change the empty-shut assertion (`n_people = 0, q_in = 0`) from `== 1.0` to `== pytest.approx(SHUT_ACCUMULATION_FLOOR, rel=1e-6)` while keeping open-room (`q_in = 1.0` and `1e-3`) `== 1.0`.

   * Update `test_extremum_principle_penalty_is_zero_at_tau0_and_flags_a_trough`: pin `EXTREMUM_PENALTY_WEIGHT == 2.0`.

2. **`tests/test_scalars_training.py`:**

   * Add a 5-line test pinning that `sample_scenario_setup` produces a uniform Row 0 (`coefficients[0, :, 1:] == 0`, `blob_amplitudes[0] == 0`, `n_people[0] == 0`, `window_mus[0] == 0`).

   * Verify `bulk_tau` has no pinned `** 1.3` distribution assertion.

3. **`docs/build_model_docs.py` + `docs/coupled-scalars.html`:**

   * Update the `coupled-scalars` page for `EXTREMUM_PENALTY_WEIGHT = 2.0`, uniform Row 0 + empty-shut `0.22` scaling, uniform `bulk_tau`, and the `w_buoy`/`d_z` 3-D `S1` caveat (noting $\sqrt{\alpha_{\text{eff}} t} = 1.48\text{ m}$ at $t = 300\text{ s}$, $\alpha_{\text{eff}} = 7.29\times 10^{-3}\text{ m}^2/\text{s}$, vs. $\sqrt{2\alpha_{\text{eff}} t} = 2.09\text{ m}$); rebuild and pass `tests/test_model_docs.py`.

4. **Pre-launch gate:**

   * Full `PYTHONPATH= .venv/bin/python -m pytest -q -p no:cacheprovider`, `.venv/bin/ruff format --check`, `.venv/bin/ruff check --select F` (exits `0`; if running the broader repo selector `--select E4,E7,E9,F`, expect the pre-existing `E402` `sys.path` import lines in `train_scalars_pinn.py`), and 4-step CPU `--smoke` into scratch `--output-root` (`EXIT 0`).

## 4. Launch & Explicit Go / No-Go Gates (`scalars_v5_1`)

Launch directly at `25,000` steps (`~6.45 h` on MPS; `audit_every = 5000` gives a live `1.25 h` check-in at step `5,000` and a Stage-2 check at step `10,000` without burning a throwaway compressed screen):

```bash
cd /Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training
caffeinate -i .venv/bin/python training/train_scalars_pinn.py \
  --flow-checkpoint outputs/2026-12-26/rans_v12_base/model_final.pth \
  --tag scalars_v5_1 --device mps --no-terminal-images \
  > outputs/launch_scalars_v5_1.log 2>&1
```

* **Launch environment note:** This foreground command fits an agent harness using a persistent background terminal session. If launching from an interactive shell or SSH session on the training host, wrap it with `nohup ... &` and verify `outputs/2026-12-26/rans_v12_base/model_final.pth` is synced in that directory first.

### Live Watchlist (`audit_005000` / `audit_010000`) & Promotion Gates (`audit_025000`)

| Gate / Metric | `v5_full @25k` Baseline | `v5_1 @10k` Check | **`v5_1 @25k` Target** | 
| ----- | ----- | ----- | ----- | 
| **`all_passed` (`S1–S6`) + `S7_pass`** | `False` (`S1-T` only) + `True` | `S2–S6` `True`, `S7` near `0` | **`True` + `True` (all 7 green)** | 
| **`S1`** $\Delta\text{CO}_2$ **/** $\Delta x$ **/** $\Delta T$ **(slab `0.781 K`)** | `2.21% / 0.76% / 14.54%` (`0.895 K`) | `< 8% / < 8% / < 15%` | **`< 4.0% / < 4.0% / < 10.0%` (`0.78–0.85 K`)** | 
| **Empty-room drift at `300 s` (**$N=0$**, R6)** | `+6.02 ppm / +0.103 K` | probe at `25k` | **`<= 2.0 ppm / <= 0.03 K`** | 
| **`S4`** $\text{CO}_2$ **min slope / 10p (`39.91` analytic)** | `34.71` (`-13.0%`) | `>= 33.0` | **`>= 37.0` (within `7%` of analytic)** | 
| **`S2` flush** $\text{CO}_2$ **/** $T$ **at** $\tau = 1$ **(`420 / 16.77` eq)** | `448.5 ppm / 17.32 C` | `<= 465 ppm / <= 18.0 C` | **`<= 440 ppm / <= 17.0 C`** | 
| **`S7` `max_under_co2` / `max_under_temp`** | `0.0 ppm / 0.0 K` (`+7.3 / +0.46` cushion) | `<= 5.0 ppm / <= 0.05 K` | **`<= 2.0 ppm / <= 0.01 K` (ideally `0.0 / 0.0`)** | 
| **Stage-2 `pde_temp` `max / median`** | `3.36x` | `< 10x` | **`< 10x` (`<= 1.0 s/step`)** | 

## 5. Caveats & Risk Controls

* **If `W = 2.0` allows tiny `S7` dips (`1–5 ppm` / `0.02–0.05 K`) at `audit_005000` (end of Stage 1, `lr = 5e-4`):** Do **not** abort at `5k` — wait for `audit_010000` (after Stage-2 RAR kicks in); only stop (`Ctrl-C`, safe checkpoint via `install_stop_handlers`) if `max_under_temp_c > 0.20 K` at step `10,000`.

* **Physical ceiling of `S2` flush (`R7`):** In a 3-D room with 6 windows on one wall and 2 doors on the opposite wall, a small non-zero recirculation lag (`~10–20 ppm`) at `300 s` can be physically real even under exact PDE solution; the target is closing the hinge/sampling bias (`448.5 -> <= 440 ppm`, `17.32 -> <= 17.0 C`), not forcing a 0-D uniform box.

* **Non-conservative `w_buoy` term (`-0.26 K` continuum defect):** Deliberately left untouched to honor the zero-PDE-reformulation rule. If `scalars_v5_1` clears `S1–S7` cleanly with `S1` $\Delta T \in [0.76, 0.85]\text{ K}$ and empty-room drift `<= 2 ppm / 0.03 K`, promote it as the data-free twin baseline and defer any conservative buoyancy refactor ($\nabla\cdot(w_{\text{buoy}}\phi)$ + wall taper) until external CFD or real-room sensor validation shows it is needed.

* **Data-free scope:** Passing all 7 gates establishes strict internal physical and numerical consistency, not empirical validation against measured room data.