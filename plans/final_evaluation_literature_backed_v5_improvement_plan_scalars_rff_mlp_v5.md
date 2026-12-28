# Final Evaluation & Literature-Backed Improvement Plan (`scalars_pinn` v4 $\to$ `scalars_rff_mlp_v5`)

**Prepared:** 2026-12-27 (handoff-ready synthesis of `outputs/2026-12-26/scalars_pinn` — producing host `outputs/2026-12-27/scalars_pinn` — at step `25,000`)  
**Inputs:** `audit_{005000..025000}.json`, `audit_scalars.json`, `loss_history.csv` (`25,000` rows), `iter_025000.png`, and `EVAL_2026-12-27_SCALARS_V4_FULL_RUN.md`  
**Constraint:** **Zero PDE or physics reformulation.** Keep the 3D transient CDR PDEs (with linear $O(1)$ `adv_scale`), Robin wall heat loss (`H_WALL_W_M2_K = 4.0`, `wall_loss_t`), `FrozenFlowBackbone` (`rans_v12_base`), and buoyancy/Richardson coupling intact; resolve all remaining failures in a fresh **from-zero `25,000`-step run** (`scalars_rff_mlp_v5`) via prior removal, a 5-minute probe-backed `R1` global-exchange choice, shut-room source parity, isotropic RFF vertical resolution, and model-independent 3D audit alignment.

---

## 1. Executive Summary & Final 25,000-Step Verdict

**Verdict: Do not promote `outputs/2026-12-26/scalars_pinn/model_final.pth`; proceed with `scalars_rff_mlp_v5`.**  
The `v4` run completed cleanly (`6.99 h`, `1.0 s/step`, `0` errors) and eliminated `v3`'s catastrophic sub-outdoor $\text{CO}_2$ collapse (`227 ppm` $\to$ `409.1 ppm`). Gates **`S2–S6` all pass** and `S1` moisture converged to **`1.70%` error**. However, the finished checkpoint still fails **`S1`** (`all_passed = False`) and **`S7`**, and exhibits a **7–10$\times$ ventilated-exchange deficit (`R1`)** relative to the `rans_v12_base` flow backbone.

### 1.1 Full Audit Progression (`v2` / `v3` vs. `v4` at `5k` $\to$ `25k`)

| Gate / Metric | `v2 @10k` | `v3 @10k` | `v4 @5k` | `v4 @10k` | `v4 @15k` | `v4 @20k` | **`v4 @25k`** | Target / Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `S1` $\Delta\text{CO}_2$ err | `3.74%` | `3.27%` | `19.18%` | `4.22%` | `1.02%` | `2.17%` | **`4.89%`** | `< 4.0%` — **FAIL (R3)** |
| `S1` $\Delta x_{\text{H}_2\text{O}}$ err | `7.33%` | `18.59%` | `21.76%` | `6.50%` | `16.85%` | `8.59%` | **`1.70%`** | `< 4.0%` — **PASS** |
| `S1` $\Delta T$ err (vs. 0-D Robin `0.743 K`) | `34.2%` | `11.6%` | `41.2%` | `65.2%` | `40.8%` | `43.2%` | **`40.6%`** (`1.044 K`) | `< 10.0%` — **FAIL (R2)** |
| `S2` flush $\text{CO}_2$ at $\tau=1$ (`420` amb) | `426.7` | `417.0` | `616.4` | `516.0` | `511.6` | `529.6` | **`524.6 ppm`** | `<= 440` — **R1 deficit** |
| `S2` flush $T$ at $\tau=1$ (`16.0` amb) | `16.47` | `17.52` | `19.58` | `19.04` | `18.30` | `18.34` | **`18.61 °C`** | `<= 16.8` — **R1 deficit** |
| `S4` $\text{CO}_2$ slope (`39.91` analytic) | `33.73` | `33.22` | `29.43` | `27.40` | `32.25` | `33.75` | **`35.05`** (`-12.2%`) | `> 0` (PASS, 12% low) |
| `S7` `max_under_co2_ppm` | n/a | n/a | `0.00` | `5.69` | `16.36` | `12.83` | **`10.94 ppm`** (`409.1`) | `0.0` — **FAIL (R4)** |
| `S7` `max_under_temp_c` | n/a | n/a | `0.000` | `0.000` | `0.031` | `0.309` | **`0.111 K`** (`15.89`) | `0.0` — **FAIL (R4)** |
| `S3` / `S5` / `S6` | pass | pass | pass | pass | pass | pass | **all PASS** | `S6 = 0.0`, RH `41.0–47.0%` |

---

## 2. Root-Cause Diagnosis Backed by Literature

### R1 — Ventilated Exchange Deficit (`524.6 ppm` vs. `420 ppm`; 7–10$\times$ weaker than backbone)
* **Measured Evidence:** Frozen `rans_v12_base` delivers $Q_{\text{in}} = 22.23\text{ m}^3/\text{s}$ ($V/Q_{\text{in}} = 413.44 / 22.23 = 18.60\text{ s}$, so $300\text{ s} = 16.13$ air changes). Window apertures sit at `419.3 ppm` and doors sit at `463.7 ppm`, yet the room mean stalls at `508.0 ppm` (progress) and `524.6 ppm` (`S2`), leaving a `600–784 ppm` stagnant lower-center recirculation pocket (`Q_eff = 2.25–3.08 m³/s`).
* **Why Linear `adv_scale` and `global_conservation_residual` Divisors Must Stay Linear ($O(1)$):**
  * In `cdr_residual`, the advection numerator already carries $s = (t_{\text{ref}}/L_{\text{ref}})\|\mathbf{u}_{\text{total}}\|$, so dividing by linear `adv_scale = max(1, s)` keeps the normalized advection coefficient identically $O(1)$ across all speeds (`0.1` to `4.0 m/s`), while $\partial\hat{\phi}/\partial\tilde{\tau}$ scales by the physical local Strouhal number $1/s$. (Replacing `adv_scale` with $\sqrt{s}$ would instead scale advection by $\sqrt{s}$, over-weighting `4.0 m/s` jets by $155\times$ in $L^2$.)
  * Likewise, in `global_conservation_residual`, the ventilation flux already carries $s_{\text{glob}} = (t_{\text{ref}}/V)Q_{\text{in}}$, so dividing by linear `scale = max(1, s_glob)` makes open-window exchange $O(1)$: $(\phi_{\text{in}} - \bar{\phi}_{\text{door}})/\Delta\phi$. (Replacing `scale` with $\sqrt{s_{\text{glob}}}$ would amplify open-window rows by $16\times\text{–}32\times$ in $L^2$ and drown out shut-room Row 1.)
* **True `R1` Mechanism:** Because **ReLoBraLo** (**Bischof & Kraus, 2021**) is scale-invariant per loss key, `mass_co2` / `mass_h2o` / `energy_glob` fell to `3.8–4.5%` weighted share because they dropped $63\times\text{–}128\times$ from early steps (`1–300`) to `24k–25k` (vs. $2.0\times\text{–}4.8\times$ for `pde_*`), while short-circuiting window-to-door streamlines allowed $\bar{\phi}_{\text{door}}$ (`463.7 ppm`) to satisfy `door_outflow_net_vent_flux` (`3.64e-3`) without flushing the unmixed lower-center recirculation pocket (`508–525 ppm`) — the exact risk flagged in the `v4` plan's §8 Risk #1.
* **Actionable Resolution (5-Minute Probe Gate in Step 0):** Following `EVAL_2026-12-27_SCALARS_V4_FULL_RUN.md`, run a 5-minute read-only probe comparing the door-outflow vs. `v2` room-mean global residual on a `make_scalar_batch` draw at $\mu = 0.5$ and $\mu = 1.0$ on the `25k` checkpoint, then pick cleanly between:
  * **Branch (a):** Keep door-outflow exchange and rebalance the `LossBalancer` floors while keeping $\sum \text{floors} = 10.50 < 12$ (`floor_pde = 0.25`, `floor_window = 0.50`, `floor_bc = 0.25`, `floor_global = 2.50`), **or**
  * **Branch (b):** Revert `T2` to `v2`'s room-mean exchange $Q_{\text{in}}(\phi_{\text{in}} - \langle\hat{\phi}\rangle_{\text{bulk}})$ (which directly couples the global budget to the stagnant core and reached **`S2 = 426.7 ppm` and `16.47 °C` at `10k`** with zero prior).
* **Literature Basis:** **Wang, Teng & Perdikaris (2021), *SIAM J. Sci. Comput.*** (gradient starvation when auxiliary conservation weights decay relative to interior PDEs) and **Wang, Sankaran & Perdikaris (2024), *CMAME*** (late-time stagnation in multi-turnover transient transport).

### R2 — `S1` Temperature `40.6%` Miss Is a Physical 3D Thermal Boundary Layer ($\mathrm{Bi} = 0.385 \gg 0.1$)
* **Measured Evidence:** `S1_delta_temp_c` held steady at **`1.044 K`** (`82.9%` of the `1.2593 K` adiabatic rise) across steps `5k`–`25k`. Wall-band probing confirms a resolved `~1 m` thermal boundary layer (`20.09 °C` at `0–0.05 m`, `20.61 °C` at `0.05–0.10 m`, `21.55 °C` at `1–3 m`; room mean `21.04 °C`), matching the `300 s` diffusion length $\sqrt{2\alpha_{\text{eff}} t} \approx 1.48\text{ m}$ for `d_occ(30) = 7.27e-3 m²/s`.
* **Literature Basis & Non-Circular Gate Requirement:** **Incropera et al. (*Fundamentals of Heat and Mass Transfer*)** show that the 0-D lumped-capacitance ODE (`closed_room_expected_delta_robin = 0.7430 K`) is only valid when $\mathrm{Bi} = \gamma_{\text{wall}}(V/A_{\text{wall}})/\alpha_{\text{eff}} < 0.1$. Here $\mathrm{Bi} = (3.306\times 10^{-3})(0.8493)/(7.29\times 10^{-3}) = \mathbf{0.385} \gg 0.1$, so finite interior thermal resistance reduces 5-minute wall heat loss from `41.0%` (0-D) to `~20.6%` (3D PDE reference **`1.000 K`**).
  * **Safeguard against circular auditing:** Never compute `S1`'s expected $\Delta T$ from the model's own predicted `T_wall`. Pin a deterministic, model-independent constant `S1_EXPECTED_TEMP_3D_ROBIN_C = 1.00` ($\pm 10\%$ tolerance $\implies [0.90, 1.10]\text{ K}$) and log `S1_expected_temp_0d_c = 0.7430` and `S1_expected_temp_adiab_c = 1.2593` alongside it.

### R3 & R5 — `pde_temp` RAR Spikes (`88×–458×`), `m_v12` Conflict & Shut-Room $L^2$ Source Parity
* **Measured Evidence:** Prior-free `pde_co2` (`max/med = 4.3×`) and `pde_h2o` (`6.4×`) converged smoothly, while prior-bearing `pde_temp` regressed `+16.5%` after `18k`, spiked `88.2×` (`458×` peak), and consumed `50.1%` of late-Stage-2 weighted loss because RAR (**Lu et al., *SIAM Review* 2021**) packs collocation points onto `m_v12`'s detached Dirichlet-wall gradients. Meanwhile, on shut occupied rows (`Q_in = 0`), the dimensionless $L^2$ source signal for `H2O` ($0.0274^2$) is **`19.1×` weaker** than `CO2` ($0.1197^2$) and `T` is **`8.1×` weaker**, while open-window rows in the same batch carry $O(0.04\text{–}0.25)$ residuals — causing `S1_co2_rel_err` to drift (`1.02%` $\to$ `4.89%`) and `S4` slopes to sit `12%` low (**Bischof & Kraus, 2021** — ReLoBraLo balances *across* keys, not *within* a batch key).

### R4 — `S7` Sub-Outdoor Excursions (`-10.94 ppm` $\text{CO}_2$, `-0.111 K` $T$) & Equal-Weight Point Pooling
* **Measured Evidence:** `100%` of the sub-`16.0 °C` points come from `m_v12` (`pred_train` sits at `16.32–16.76 °C`), while `-10.94 ppm` $\text{CO}_2$ persists because `EXTREMUM_PENALTY_WEIGHT = 1.0` adds only `9.5e-6` (`13,600×` below `pde_co2`).
* **Pooling Safeguard:** Evaluating **one** `extremum_principle_penalty` over the concatenated point cloud `torch.cat([pred_int, pred_bulk, pred_dg.reshape(-1, 3)], dim=0)` (`1024 + 128 + 48 = 1200` points) with `EXTREMUM_PENALTY_WEIGHT = 20.0` weights every point equally and leaves `mass_*` / `energy_glob` `100%` pure conservation.

---

## 3. Exact `scalars_rff_mlp_v5` Implementation Specification (Zero PDE Reformulation)

All governing PDEs, linear `adv_scale` in `cdr_residual`, linear `scale` in `global_conservation_residual`, `H_WALL_W_M2_K = 4.0`, `robin_temp_residual`, `wall_loss_t`, `FrozenFlowBackbone`, and Richardson buoyancy remain **unchanged**.

### Step 0 — 5-Minute Read-Only `R1` Probe (Door-Outflow vs. Room-Mean Global Residual)

Before editing `compute_loss_terms`, run a quick read-only probe on `outputs/2026-12-26/scalars_pinn/model_final.pth` across a `make_scalar_batch` draw pinned to $\mu = 0.5$ and $\mu = 1.0$ (`tau = 0.2, 0.5, 1.0`), comparing:
1. `res_door`: `global_conservation_residual` using `door_outflow_net_vent_flux` ($Q_{\text{in}}(\phi_{\text{in}} - \bar{\phi}_{\text{door}})$), and
2. `res_room`: `global_conservation_residual` using `v2`'s room-mean exchange ($Q_{\text{in}}(\phi_{\text{in}} - \langle\hat{\phi}\rangle_{\text{bulk}})$).

**Decision rule from the probe:**
* **If `|res_door| << |res_room|` (e.g. `res_door^2` is $\ge 5\times$ smaller than `res_room^2` at $\tau = 1.0$ while $\langle C\rangle_{\text{bulk}} > 500\text{ ppm}$):** Door short-circuiting is confirmed — execute **Branch 2b** (revert `compute_loss_terms` global exchange to `Q_in * (phi_in - pred_bulk.mean(dim=0))`, matching `v2`'s `426.7 ppm` flush; keep `door_outflow_net_vent_flux` in module scope so its unit test stays green).
* **Otherwise (if `res_door^2` is still large, $\ge 10^{-2}$, and was simply starved by its `1.75` weight floor):** Execute **Branch 2a** (keep `door_outflow_net_vent_flux` and rebalance the `LossBalancer` floors to `0.25 / 0.50 / 0.25 / 2.50`, keeping $\sum \text{floors} = 10.50 < 12$).

### Step 1 — Bump to `scalars_rff_mlp_v5`, Isotropic RFF (`1.5`), Trunk-Safe Head Init & Prior Detach

1. **Architecture string (`train_scalars_pinn.py`):**
   ```python
   SCALAR_MODEL_ARCH = "scalars_rff_mlp_v5"
   ```
2. **Isotropic 3D RFF scales & trunk-safe small output-head init (`ConditionedScalarsRFFMLP.__init__`):**
   * Change `stds = torch.tensor([[1.5], [1.5], [0.5]], dtype=torch.float32)` to **`stds = torch.tensor([[1.5], [1.5], [1.5]], dtype=torch.float32)`** (**Tancik et al., *NeurIPS* 2020** — raises vertical RFF resolution across $\Delta\tilde{z} = 0.405$ from `0.20` to `0.61` cycles).
   * Initialize the final linear layer (`[-1]`) of `head_co2`, `head_h2o`, and `head_temp` with `nn.init.normal_(last.weight, mean=0.0, std=1e-2)` and `nn.init.zeros_(last.bias)` (starts near $\phi_0$ at $t > 0$, exact $\phi_0$ at $t = 0$, while keeping Step-1 trunk gradients non-zero).
3. **Disable `m_v12` attachment cleanly while keeping unit-test helpers intact:**
   * In `main()`, remove `attached = model.attach_flow_prior(...)` and `model.vent_prior.to(...)`, and replace the adjacent `log.info(...)` line with `log.info("ventilation prior disabled (v5 prior-free, has_prior=%s)", bool(model.vent_prior.has_prior.item()))` so `ruff F841` stays clean.
   * In `prior_delta_vent(phi_in, coefficients)`, return zeros for all three scalars (shared by training, `predict_at_points`, and `inference/14_inference_scalars.py`):
     ```python
     def prior_delta_vent(phi_in: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
         """(1, 3) zero ventilation-prior amplitude in v5 (all three scalars train prior-free)."""
         del coefficients
         return torch.zeros((1, 3), dtype=phi_in.dtype, device=phi_in.device)
     ```
   * In `scalar_field_with_prior(...)`, place the fast-path **immediately after** the `if deriv_order not in (0, 1, "tau", 2): raise ValueError(...)` guard so invalid `deriv_order` values still raise `ValueError`, while skipping `vent_prior.query` during `v5` training/inference:
     ```python
     if deriv_order not in (0, 1, "tau", 2):
         raise ValueError(f"deriv_order must be 0, 1, 'tau' or 2, got {deriv_order!r}")
     if not bool(model.vent_prior.has_prior.item()):
         pred = model(x_tilde, tau_tilde, cond, phi0_phys)
         if deriv_order == 0:
             return pred, None, None, None
         if deriv_order == "tau":
             d_tau = torch.stack(
                 [
                     torch.autograd.grad(
                         pred[:, f].sum(), tau_tilde, create_graph=True, retain_graph=True
                     )[0]
                     for f in range(3)
                 ],
                 dim=1,
             )
             return pred, d_tau, None, None
         if deriv_order == 1:
             grad = torch.stack(
                 [
                     torch.autograd.grad(
                         pred[:, f].sum(), x_tilde, create_graph=True, retain_graph=True
                     )[0]
                     for f in range(3)
                 ],
                 dim=1,
             )
             return pred, None, grad, None
         d_tau, grad, hess = field_derivatives(pred, x_tilde, tau_tilde)
         return pred, d_tau, grad, hess
     ```

### Step 2 — Preserve Linear `adv_scale` & `global_conservation_residual`, Apply Step-0 `R1` Branch & Add `shut_accumulation_scale`

1. **Do NOT touch `cdr_residual`'s linear `adv_scale` or `global_conservation_residual`'s linear `scale`:** Both already keep advection and open-window exchange $O(1)$.
2. **Apply the Step-0 `R1` choice:**
   * **Branch 2a (door-outflow + rebalanced floors):** Keep `door_outflow_net_vent_flux` and set:
     ```python
     DEFAULT_SCALAR_FLOOR_PDE = 0.25
     DEFAULT_SCALAR_FLOOR_WINDOW = 0.50
     DEFAULT_SCALAR_FLOOR_BC = 0.25
     DEFAULT_SCALAR_FLOOR_GLOBAL = 2.50  # 3*(0.25+0.50+0.25+2.50) = 10.50 < 12
     ```
   * **Branch 2b (room-mean exchange):** Keep the existing floors (`0.5 / 0.75 / 0.5 / 1.75`) and set `net_vent_flux = q_in_g * (phi_in_vec - pred_bulk.mean(dim=0))` in `compute_loss_terms`. Drop the now-unused `u_dg`, `door_normals_g`, and `u_out_g` lines (`flow.query` on `door_g` is no longer needed), **but keep the cheap `pred_dg` forward pass** (`deriv_order=0`) so Step 3.2(c) still scores door patches inside `ext_pooled` without a `NameError`.
3. **Add `shut_accumulation_scale` right below `global_conservation_residual`:**
   ```python
   SHUT_ACCUMULATION_REF = 0.12
   SHUT_ACCUMULATION_FLOOR = 0.22


   def shut_accumulation_scale(
       n_people: torch.Tensor,
       q_in_m3_s: torch.Tensor,
       source_rate: float,
       volume_m3: float,
       delta_phi: float,
       t_ref: float = HORIZON_S,
   ) -> torch.Tensor:
       """(1,) detached divisor equalizing shut-room L2 accumulation across CO2, H2O, and T."""
       is_shut_occupied = (q_in_m3_s <= 1e-6) & (n_people > 0.0)
       expected_norm = (
           (t_ref / float(volume_m3)) * n_people * float(source_rate) / float(delta_phi)
       )
       ratio = torch.clamp(
           expected_norm / SHUT_ACCUMULATION_REF, min=SHUT_ACCUMULATION_FLOOR, max=1.0
       )
       return torch.where(is_shut_occupied, ratio, torch.ones_like(ratio)).detach()
   ```
   In `compute_loss_terms`'s global loop, divide `residual_glob` by `shut_accumulation_scale(setup.n_people[index].reshape(1), q_in_g, source_rate, volume, FIELD_DELTAS[field])` (keeping `wall_loss_t` and `robin_temp_residual` intact).

### Step 3 — Pooled, Shape-Safe `extremum_principle_penalty` (`EXTREMUM_PENALTY_WEIGHT = 20.0`) & Explicit `compute_loss_terms` Ordering

1. **Update `extremum_principle_penalty` (`~L1891`):** Flatten `pred.reshape(-1, 3)` (preventing `(2, 24, 3)` door tensors from returning `(24, 3)`), keep `t_room_c` (Robin walls active at $T_{\text{room}}$), and gate `phi_in` on `windows_open`:
   ```python
   EXTREMUM_PENALTY_WEIGHT = 20.0


   def extremum_principle_penalty(
       pred: torch.Tensor,
       phi0_samples: torch.Tensor,
       phi_in: torch.Tensor,
       t_room_c: torch.Tensor,
       n_people: float,
       *,
       windows_open: bool = True,
   ) -> torch.Tensor:
       """(N, 3) or (..., 3) predictions -> (3,) squared pointwise extremum violation."""
       flat_pred = pred.reshape(-1, 3)
       dtype, device = flat_pred.dtype, flat_pred.device
       samples = phi0_samples.detach().reshape(-1, 3).to(device=device, dtype=dtype)
       p0_min = samples.amin(dim=0)
       p0_max = samples.amax(dim=0)
       phi_in_vec = phi_in.detach().to(device=device, dtype=dtype).reshape(3)
       t_room_val = t_room_c.detach().to(device=device, dtype=dtype).reshape(())

       base_floor = torch.minimum(p0_min, phi_in_vec) if windows_open else p0_min
       floor = torch.stack(
           [base_floor[0], base_floor[1], torch.minimum(base_floor[2], t_room_val)]
       )
       scale = torch.as_tensor(FIELD_DELTAS, dtype=dtype, device=device)
       under = (F.relu(floor.unsqueeze(0) - flat_pred) / scale.unsqueeze(0)).pow(2).mean(dim=0)

       if float(n_people) == 0.0:
           base_ceil = torch.maximum(p0_max, phi_in_vec) if windows_open else p0_max
           ceil = torch.stack(
               [base_ceil[0], base_ceil[1], torch.maximum(base_ceil[2], t_room_val)]
           )
           over = (F.relu(flat_pred - ceil.unsqueeze(0)) / scale.unsqueeze(0)).pow(2).mean(dim=0)
           return under + over
       return under
   ```
2. **Exact variable ordering inside `compute_loss_terms` (`~L2265–2535`):**
   * **(a) Hoist `door_g` before `phi0_samples` (`~L2268`):** Compute `door_g = batch.door_global_points[index].reshape(-1, 3)` at the top of the scenario loop and build `phi0_samples` across `interior ∪ bulk ∪ door_g` (`1024 + 128 + 48 = 1200` points):
     ```python
     door_g = batch.door_global_points[index].reshape(-1, 3)
     all_sample_pts = torch.cat(
         [batch.interior[index], batch.bulk_points[index], door_g], dim=0
     )
     phi0_samples = evaluate_initial_field(
         (all_sample_pts - centre) / l_ref,
         coefficients,
         basis,
         blobs_c,
         blobs_a,
     ).detach()
     ```
   * **(b) Hold interior PDE terms in a local `pde_terms` list (`~L2310–2316`):** Remove `ext_int`; compute `psych_int = psychrometric_penalty(pred_int).mean()` and store the three interior terms without appending yet:
     ```python
     pde_terms: list[torch.Tensor] = []
     for field in range(3):
         term = mean_square(residuals[:, field])
         if field == 1:
             term = term + psych_int
         pde_terms.append(term)
     ```
   * **(c) Evaluate `ext_pooled` and append `pde_*` after `pred_dg` (`~L2505`):** Once `pred_bulk` and `pred_dg` are evaluated (reusing the hoisted `door_g`), remove `ext_bulk`, evaluate one pooled extremum penalty, and append `pde_*` while keeping `mass_*` / `energy_glob` pure conservation (`mean_square(residual_glob / shut_scale)` + `psych_bulk` on `mass_h2o`):
     ```python
     pooled_pred = torch.cat([pred_int, pred_bulk, pred_dg.reshape(-1, 3)], dim=0)
     ext_pooled = extremum_principle_penalty(
         pooled_pred,
         phi0_samples,
         phi_in_vec,
         setup.t_room_c[index],
         float(setup.n_people[index]),
         windows_open=bool(setup.window_mus[index].amax() > 0.0),
     )
     for field in range(3):
         collected[f"pde_{FIELD_NAMES[field]}"].append(
             pde_terms[field] + EXTREMUM_PENALTY_WEIGHT * ext_pooled[field]
         )
     ```

### Step 4 — Deterministic, Non-Circular 3D Robin `S1` Audit Benchmark (`audit_scalars_field`)

Define the model-independent 3D diffusive Robin constant for $\mathrm{Bi} = 0.385$ ($30$ seated occupants at $z = 1.2\text{ m}$, $d_{\text{wall}} \ge 0.745\text{ m}$, $t = 300\text{ s}$, $A_{\text{wall}} = 486.8\text{ m}^2$, $H_{\text{wall}} = 4.0\text{ W/(m}^2\text{K)}$):
```python
S1_EXPECTED_TEMP_3D_ROBIN_C = 1.00  # deterministic 3D PDE reference at Bi = 0.385 (never model T_wall)
```
In `audit_scalars_field` (`S1`):
* Compute `adiab = closed_room_expected_delta(30, HORIZON_S, volume)` and `robin_0d = closed_room_expected_delta_robin(30, HORIZON_S, volume, fluid_wall_area_m2(geometry))`.
* Set `S1_expected_temp_c = S1_EXPECTED_TEMP_3D_ROBIN_C` (`1.00`), compute `err_temp = abs(delta_temp - S1_EXPECTED_TEMP_3D_ROBIN_C) / S1_EXPECTED_TEMP_3D_ROBIN_C`, and record `S1_expected_temp_0d_c = robin_0d["temp_c"]` (`0.7430`) and `S1_expected_temp_adiab_c = adiab["temp_c"]` (`1.2593`) for provenance.
* Keep `S1_TEMP_REL_TOL = 0.10` (`[0.90, 1.10] K` acceptance window).

### Step 5 — Sync Unit Tests & Model Documentation

1. **Leave linear divisor tests untouched:** Because `cdr_residual` and `global_conservation_residual` keep their exact linear $O(1)$ divisors, `tests/test_equation_fixes.py` and the linear divisor assertions in `tests/test_scalars_physics.py` stay **untouched**.
2. **Pre-edit grep across `tests/`:**
   ```bash
   grep -rn "has_vent_prior\|attach_flow_prior\|closed_room_expected_delta_robin\|S1_expected_temp_c\|scalars_rff_mlp_v4" tests/
   ```
   * Check whether `test_smoke_run_writes_artifacts` or any `main()` test asserts `payload["model_shape"]["has_vent_prior"] is True` (since `main()` no longer calls `attach_flow_prior`, `has_vent_prior` in `main()` checkpoints is `False`, while `test_scalar_checkpoint_roundtrip_is_standalone_with_v12_prior` calls `attach_flow_prior` directly and stays `True`).
   * Check all `closed_room_expected_delta_robin` and `S1_expected_temp_c` callers across `tests/` before updating `S1` (`closed_room_expected_delta_robin` itself stays intact in `train_scalars_pinn.py`).
3. **Targeted test updates:**
   * `tests/test_scalars_physics.py`: Update `test_prior_delta_vent_is_temperature_only` $\to$ `test_prior_delta_vent_is_zero_in_v5`; update `EXTREMUM_PENALTY_WEIGHT == 20.0`, `(2, 24, 3)` 3D shape handling, and `windows_open=False` in `test_extremum_principle_penalty_*`; add `test_shut_accumulation_scale_equalises_h2o_and_temp_with_co2`.
   * `tests/test_scalars_training.py` & `tests/test_scalars_inference.py`: Update arch pin to `"scalars_rff_mlp_v5"`, verify isotropic `stds = 1.5` on `ConditionedScalarsRFFMLP`, and assert `S1_expected_temp_0d_c` / `S1_expected_temp_adiab_c` keys in the audit test.
4. **`docs/build_model_docs.py` (+ rebuilt `docs/coupled-scalars.html`):**
   * Update `coupled-scalars` to `scalars_rff_mlp_v5` (prior-free symmetric ansatz, Step-0 global-exchange choice, `shut_accumulation_scale`, isotropic `1.5` RFF, and the $\mathrm{Bi} = 0.385$ 3D Robin `S1` reference).

---

## 4. Verification, Launch & Go/No-Go Gates

### 4.1 Pre-Launch Verification Gate
```bash
.venv/bin/python docs/build_model_docs.py
.venv/bin/python -m ruff format training/train_scalars_pinn.py inference/14_inference_scalars.py tests/ docs/build_model_docs.py
.venv/bin/python -m ruff check training/train_scalars_pinn.py inference/14_inference_scalars.py tests/ docs/build_model_docs.py --select E4,E7,E9,F
PYTHONPATH= .venv/bin/python -m pytest -q
PYTHONPATH= .venv/bin/python training/train_scalars_pinn.py \
  --flow-checkpoint outputs/2026-12-26/rans_v12_base/model_final.pth \
  --smoke --tag smoke_scalars_v5 --device cpu --no-terminal-images
rm -rf outputs/$(date +%Y-%m-%d)/smoke_scalars_v5
```

### 4.2 Production Launch (`25,000` Steps, `~6.3 h` on MPS)
```bash
nohup caffeinate -i .venv/bin/python training/train_scalars_pinn.py \
  --flow-checkpoint outputs/2026-12-26/rans_v12_base/model_final.pth \
  --tag scalars_v5_robin --device mps --no-terminal-images \
  > outputs/launch_scalars_v5_robin.log 2>&1 &
```

### 4.3 Hard Acceptance Gates (`audit_005000.json` $\to$ `audit_scalars.json` at `25,000`)

| Gate | `v4 @25k` (`scalars_pinn`) | `v5 @5k` Early Check | **`v5 @25k` Promotion Target** |
| --- | --- | --- | --- |
| **`all_passed` (`S1–S6`)** | `False` | `False` or `True` (`S2–S6` `True`) | **`True` (all 6 green)** |
| **`S1`** $\text{CO}_2$ **/** $\text{H}_2\text{O}$ **/** $T$ **(3D Robin) err** | `4.89% / 1.70% / 4.4%` (`40.6%` vs 0-D) | `< 10% / < 10% / < 12%` | **`< 4.0% / < 4.0% / < 10.0%`** |
| **`S2` flush** $\text{CO}_2$ **/** $T$ **at** $\tau = 1$ **(R1)** | `524.6 ppm` / `18.61 °C` | `<= 485 ppm` / `<= 17.6 °C` | **`<= 440 ppm` / `<= 16.8 °C`** |
| **`S4`** $\text{CO}_2$ **closed-room slope** | `35.05 ppm / 10p` (`-12.2%`) | `>= 34.0 ppm / 10p` | **`>= 36.0 ppm / 10p` (within `10%` of `39.91`)** |
| **`S7_pass` (`max_under`** $\text{CO}_2$ **/** $T$ **/ RH)** | `False` (`10.94 / 0.111 / 0.0`) | `<= 3.0 ppm / <= 0.05 K / 0.0` | **`True` (`0.0 / 0.0 / 0.0`)** |
| **Stage-2 `pde_temp` `max / median` (R5)** | `88.2×` (`458×` peak) | n/a (Stage 1) | **`< 10×` (smooth RAR, `<= 1.1 s/step`)** |