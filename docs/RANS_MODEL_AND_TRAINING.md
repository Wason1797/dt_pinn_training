# The room RANS PINN — model, loss, training, and the state of the run

Written 2026-12-14 08:56 CET from the live run `outputs/2026-12-13/rans_ns2` (process still writing:
iteration 25 770 of 32 000). Every number below was read from the run directory, the checkpoint
evaluation beside it, or the trainer (`training/rans_train.py`) at commit `222628a`. Where a number is
an interpretation rather than a measurement it says so.

The thirteen older "family" models (01–13, one network per 39/40-column layout) are **parked** under
`training/old_protocols/`. This document is about the one model currently being trained.

---

## 1. What is being trained

A 3D incompressible **RANS** PINN for one room, **data-free**: the only inputs are the geometry (STL
export) and six window inlet speeds. There is no measurement set and no CFD reference in this
repository, so nothing here is validated against observation — the audit bounds what the field *is*,
not what the room *does*.

| item | value |
| --- | --- |
| room bounding box | 15.472 × 9.168 × 3.136 m (444.8 m³) |
| inlets | 6 windows on the `y = 8.836 m` plane, 1.7587 m² each, 10.5522 m² total |
| outlets | 2 doors on the `y = 0.095 m` plane, 2.1088 m² each, 4.2176 m² total |
| sealed panes | `window_0` (x = 2.397) and `window_7` (x = 15.212), inlet area, no flow |
| L_ref | 7.7359 m (half the long dimension) |
| U_ref | 12.5101 m/s = u_max · A_inlet / A_door = 5.0 · 10.5522 / 4.2176 |
| Re_0 | 6.4091 × 10⁶ (ν = 1.51e-5 m²/s, air at 20 °C) |
| time horizon | 0 … 300 s, cut into windows at 15 s and 75 s |
| d_tau per window | 24.257 / 97.029 / 363.860 convective times |
| domain | eroded flood fill on a 192 × 128 × 64 distance grid, pad 0.05 m, 1 voxel of smoothing |

The flow is driven by a **window velocity condition with a frame taper and a start-up ramp**:

```
u·n = mu_k · (u_max/U_ref) · tanh(d_edge / 0.05) · tanh(5·tau)        (ramp in window 1 only)
```

`mu_k ∈ [0,1]` is inlet *k*'s speed over `u_max = 5 m/s`; `d_edge` is the in-plane distance to the
aperture's nearest edge, so the mean aperture speed is 0.857 of the nominal. The doors carry **no
velocity target** — they are a traction condition `-p n + 2 ν_eff S n` plus a penalty that fires only
on backflow (`u·n < 0`).

---

## 2. The model

`ModifiedFourierNet` — **448 004 trainable parameters**, 6 layers × 256 wide, Fourier lift with n_f = 64.

```
input (N, 10) = x̃, ỹ, z̃, τ, μ₁ … μ₆                       (positions are metres → m via L_ref)
  ↓  learnable frequency matrix 10 × 64   (spatial rows ×3.0, parameter rows ×0.5)
  ↓  angle = 2π · features @ frequencies
  ↓  encoded = [sin(angle), cos(angle)]                       (N, 128)
  ├→ stream1 = AdaptiveGELU(W₁ · encoded)                     (N, 256)
  └→ stream2 = AdaptiveGELU(W₂ · encoded)                     (N, 256)
hidden₀ = (1 − g₀(p)) · stream1 + g₀(p) · stream2 ,  p = W·encoded
hiddenᵢ = (1 − gᵢ(h)) · stream1 + gᵢ(h) · stream2 ,  h = Linear(hiddenᵢ₋₁)     i = 1…5
  ↓
velocity head: Linear(256 → 3)                     → u, v, w
pressure head: Linear(256 → 64) → SiLU → Linear(64 → 1) → p
```

Three things about it are load-bearing:

* **The gates are per-layer, per-unit, and nonlinear in the state.** `gᵢ` is an `AdaptiveGELU` (GELU
  with a learnable per-unit slope, initialised to 1). So the network chooses, layer by layer, how much
  of the Fourier detail survives — the standard "modified Fourier feature network" trick, here as a
  weighted mix of two fixed streams rather than as a residual connection.
* **No-slip is enforced structurally, not by a penalty alone.** The velocity is multiplied by a soft
  mask `ℓ(x) = tanh(d_wall / 0.12)` built from a `grid_sample` of the distance grid, so `u → 0` at
  every wall by construction and `ν_t → 0` there too (below). Pressure is not masked.
* **The closure is algebraic, not learned.** `ν_eff = 1/Re_0 + ν_t` with Chen & Xu's mixing-length model

  ```
  ν_t = 0.03874 · sqrt(|u|² + 1e-6) · l_m / L_ref ,   l_m = (H/10)·tanh(κ·d_wall /(H/10)),  κ = 0.41
  ```

  The `tanh` saturation replaces `min(κd, 0.1H)` so `dν_t/dx` is continuous, and the mixing length
  vanishes on the wall. All four `nu_floor_*` are 0.0 in this run, i.e. the equation is the one with
  the true laminar `1/Re_0 = 1.56e-7`.

Differentiation is `torch.autograd.grad` with a live graph: 3 passes for the Jacobian, 9 more for the
Laplacian, 3 for `du/dτ`. Everything is `float32` on MPS (there is no float64 kernel on Metal).

---

## 3. What the loss is made of

Eleven residuals, each reduced to one scalar, combined as `L = Σ_k w_k · L_k`. Coordinates and
velocities in the residuals are **non-dimensional** (`x̃ = (x − x_c)/L_ref`, `ũ = u/U_ref`) so no term
mixes metres with m/s.

| key | residual | reduction |
| --- | --- | --- |
| `momentum_x,y,z` | `(1/Δτ)·∂ũᵢ/∂τ̃ + ũⱼ ∂ũᵢ/∂x̃ⱼ + ∂p̃/∂x̃ᵢ − 2(∂ν_eff/∂x̃ⱼ)S̃ᵢⱼ − ν_eff(∇²ũᵢ + ∂(∇·ũ)/∂x̃ᵢ)` (the transient term only in windows 1–3) | mean **square**, per component |
| `continuity` | `∇·ũ` | mean **square** |
| `windows` | `ũ − (u_max/U_ref)·μ_k·frame·ramp·n_in` | mean **L1 norm over the 3 components** |
| `doors` | `−p̃n + 2ν_eff S̃·n − ½Θ₀(ũ·n)·\|ũ\|²·n` | mean L1 |
| `sealed` | `ũ` on the two closed panes | mean L1 |
| `flux` | `ΣÃ_in·⟨ũ·n⟩ − ΣÃ_out·⟨ũ·n⟩`, `Ã = A/L_ref²` | mean square |
| `slab_flux` | `(Ã_plane·⟨−ṽ⟩ − q_in) / q_ref` on **6** y-planes (7.5, 5.5, 3.5, 1.5, 0.45, 0.2446 m) | mean square |
| `door_flux` | `(Q_door^net − q_in) / q_ref` | mean square |
| `ic` | `ũ(τ=0) − ũ_prev` from a **frozen deepcopy** of the previous window's network | mean L1 |
| | | (`ic` exists only in windows 1–3, so 11 terms transient / 10 steady) |

Boundary and IC terms are L1 over the three components on purpose: a boundary that is 0.1 m/s wrong
everywhere must not be cheaper than one that is 1 m/s wrong in one place. The flux statements are
squared and normalised by `q_ref` (the plug inflow of a fully open window) because the unnormalised
version carries a gradient 201× weaker than `slab_flux` at the same residual size.

### The weighting

**ReLoBraLo** (Bischof & Kraus, relative progress): each step, `r = L_s/(T·L_prev)`, `λ = K·softmax(r)`,
and `w ← α(ρ w + (1−ρ)λ_init) + (1−α)λ_prev` with `ρ = 1` w.p. `β`. `α = 0.95`, `β = 0.99`,
`T = 1.0`. Weights sum to K by construction, so the scheme is scale-invariant: a term dropping
tenfold is pushed *less* (it is making progress), a flat term is pushed *more*.

Three **floors** override the balancer where a term is flat because it is being ignored, not because
it is solved: `continuity 5.0`, `door_flux 3.0`, `slab_flux 3.0` (`flux` floor 0.0). Every stage gets
a **fresh** Adam, cosine scheduler and balancer.

### Measured loss (raw values, `loss_history.csv`; `total` is the weighted sum)

| iteration | total | continuity | windows | momentum_y | slab_flux | door_flux | ic | lr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 5.047e+01 | 9.369e+00 | 3.201e-01 | 2.636e-01 | 4.790e-01 | 2.060e-01 | 2.747e-01 | 1.0e-03 |
| 5 000 | 6.274e-02 | 6.365e-03 | 7.085e-02 | 6.830e-03 | 1.214e-03 | 7.806e-04 | 7.957e-03 | 6.5e-04 |
| 12 000 | 2.715e-02 | 1.529e-03 | 2.046e-02 | 8.341e-03 | 8.916e-04 | 5.033e-04 | 1.929e-03 | 5.0e-05 |
| 18 000 | 1.841e-02 | 7.485e-04 | 2.204e-02 | 8.982e-03 | 2.557e-03 | 2.112e-04 | 3.487e-03 | 2.5e-05 |
| 24 000 | 2.323e-02 | 8.935e-04 | 1.209e-02 | 7.404e-03 | 1.295e-03 | 3.257e-04 | 4.024e-03 | 2.5e-05 |
| 25 500 | 1.714e-01 | 8.531e-03 | 9.392e-02 | 6.509e-03 | 3.938e-03 | 7.981e-03 | 0 | 4.6e-04 |

Loss drop per stage: **1 860× in stage 1** (50.47 → 0.0272), 64× in stage 2 (1.174 → 0.0184), 2.2× in
stage 3 (0.0514 → 0.0232), and stage 4 started at 1.122 and sits at 0.171 after 1 500 steps.

Where the weighted total actually goes (share of `L` at iteration 25 500):

```
windows      48.9 %   (raw 9.39e-02, w 0.89)
continuity   24.9 %   (raw 8.53e-03, w 5.00 — the floor, pinned all run)
door_flux    14.0 %   (raw 7.98e-03, w 3.00 — floor)
slab_flux     6.9 %   (raw 3.94e-03, w 3.00 — floor)
momentum_y    4.2 %   (raw 6.51e-03, w 1.12)
doors 1.1 %, sealed 0.2 %, momentum_x 0.3 %, momentum_z 0.1 %
flux          0.1 %   (raw 1.43e-04, w 0.92)
```

`flux` is effectively **dead**: raw 1.2e-07 at the end of the transient stages and 1.4e-04 early in the
steady stage, 0.1 % of the weighted total either way, even though the balancer raised its weight to
2.7–6.4 during the transient stages. This is why `slab_flux` and `door_flux` exist as normalised
replacements.

---

## 4. How it is trained

Four stages, each with a **fresh** optimiser, scheduler and balancer. 32 000 steps total.

| stage | window | t range | steps | interior points | mu | lr |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | window 1 | 0 … 15 s | 12 000 | 1 200 (coarse) | fixed 0.5 | 1.0e-03 |
| 2 | window 2 | 15 … 75 s | 6 000 | 1 200 (coarse) | fixed 0.5 | 5.0e-04 |
| 3 | window 3 | 75 … 300 s | 6 000 | 6 400 (fine) | fixed 0.5 | 5.0e-04 |
| 4 | steady | t = 300 s | 8 000 | 6 400 (fine) | **sampled**, 8 vectors/step | 5.0e-04 |

Techniques, each of which exists because a measurement asked for it:

* **Frozen initial conditions.** Window *m+1* starts from `copy.deepcopy(model).eval()` of the network
  at the end of window *m*, evaluated at `τ = 1`. Using the live model instead moves the target every
  step and the join loss chases it to zero while the field forgets where it started.
* **Time warping per window.** `τ = U^(1/p)` with `p = (1, 2, 3)`: window 1 is 0.8 turnovers and keeps
  a uniform draw, window 3 is 12 turnovers and puts half its points in the first eighth of its span
  (median τ = 0.125).
* **Stratified interior sampling** — 30 % bulk / 35 % inlet jet cones (16° half angle, drawn to the
  measured far wall, not a fixed 5 m) / 25 % door balls (3 m radius) / 10 % aperture edge bands
  (0.10–0.40 m off the plane). Shares are 0.61×/0.77×/1.26× of the measured volumes, so the jet and
  the far field get more than proportional weight. Any stratum that cannot deliver its share after
  fluid filtering is topped up from the bulk pool **and logged**.
* **Parameter sampling 70/20/10**: 70 % scrambled Sobol over `[0,1]⁶`, 20 % "sparse" (half of those
  exactly one inlet open, the rest 2–3), 10 % the all-closed anchor. In six dimensions a uniform draw
  lands below 0.05 on every window with probability 1.6e-8, so without these strata neither the
  quiescent case (audit A3) nor the single-inlet modes would ever be trained.
* **Structured boundary batches.** `mu` is grouped before patch before point, so the two mass
  statements read their sums with one `reshape(B, patch, point)` instead of an index scatter. The
  budgets in `run_config.json` are per **step**, not per mu vector.
* **Chunked gradient accumulation.** The interior batch is split into 4 chunks, each backward pass
  scaled by `len(chunk)/len(interior)`, so the summed gradient equals the full-batch gradient while
  peak memory is one chunk (measured: a 2 400-point slice peaks at 14 GB, a 4 800-point one at 21 GB,
  because 15 backward passes each keep their intermediates).
* **Cosine LR within a stage**, `eta_min = 5 %` of the stage rate, fresh each stage. (`lr_decay
  0.999947` is still in the config but is not what runs.)
* **Gradient clipping** at norm 10, Adam `betas = (0.9, 0.999)`.

Not used, despite being in the config: **RAR is not wired into the loop.** `refine_by_residual()` is
implemented and tested, but active refinement needs an interior pool that survives steps, and the loop
re-draws its interior every step. `rar_every`/`rar_pool`/`rar_fraction` are read by nothing.

---

## 5. The run as it stands

`outputs/2026-12-13/rans_ns2`, started 2026-12-13 09:38:25 on MPS, still running at 08:56 the next day.

| fact | value |
| --- | --- |
| progress | iteration 25 770 / 32 000 (stage 4, step 1 770 / 8 000) |
| wall clock so far | 22.9 h |
| step time | 2.35 s (stages 1–2) → **5.37 s (stage 3)** → 5.15 s (stage 4) |
| projected total | ~32 h (the schedule was costed at ~27.6 h) |
| remaining | ~8 h 54 min at 5.15 s/step |
| device / dtype | `mps`, float32 |
| checkpoint cadence | `model_latest.pth` every 20 000 steps, `model_stage<N>.pth` per stage |

Step time doubles the moment the interior budget goes from 1 200 to 6 400 points — the cost is almost
entirely the 15 backward passes per interior point.

### The audit (`audit.json`, gates A1–A9)

The audit is the physicality gate: 3 000 samples per patch, no reference data, evaluated at
`mu = 0.5·1` and `τ = 1`. It costs ~40 s and runs every 10 000 steps. History is kept as
`audit_<iteration>.json`.

| gate | meaning | target | 10 000 | 20 000 | verdict at 20 000 |
| --- | --- | --- | --- | --- | --- |
| A1 | door outflow / window inflow | 1.0 | 1.090 | **1.012** | pass |
| A1 | per-door share (door0 / door1) | 0.5 / 0.5 | 0.581 / 0.509 | 0.522 / 0.490 | pass |
| A2 | sealed-pane mean speed | 0.0 m/s | 8.08e-04 | 8.48e-04 | pass |
| A2 | sealed-pane max speed | 0.0 m/s | 5.24e-03 | 4.18e-03 | pass |
| A2 | sealed-pane mask mean | 0.0 | 0.0449 | 0.0449 | the mask itself leaks 4.5 % |
| A3 | max speed, every window shut | 0.0 m/s | 0.0 | **0.0** | pass |
| **A4** | divergence, `mean\|∇·ũ\| / mean\|ũ\|` | 0.0 | 5.313 | **5.105** | **fail** |
| **A5** | wall shear slope, `d ∈ [0.05, 0.12] m` | 1.0 | 0.673 | **0.708** | **fail** |
| A6 | sensitivity, `μ_k 0.2 → 1.0`, mean | 1.0 | 1.220 | 1.014 | pass |
| A6 | minimum over the six inlets | 1.0 | 0.914 | 0.854 | warn |
| A7 | measured inlet speed / imposed, mean | 1.0 | 0.863 | 0.912 | 9 % low |
| A7 | minimum over the six inlets | 1.0 | 0.802 | 0.880 | 12 % low |
| A9 | door throughflow / **imposed** inflow | 1.0 | 0.939 | 0.920 | 8 % low |
| A8 | door 0 / door 1 share | 0.5 / 0.5 | 0.509 / 0.491 | 0.488 / 0.512 | pass |
| A8 | spread between the doors | 0.0 | 0.195 | 0.107 | warn |

There are three runs in this series, and the comparison matters because the field changed size, not just
shape. A4 is quoted **corrected** (commit `6b7e975` removed a `L_ref = 7.7355` factor that inflated
every earlier reading; the raw old numbers are in parentheses):

| gate | run 1 `2026-12-11/rans_ns` (final, 20 474 steps) | run 2 `2026-12-12/rans_ns` (final, 24 246) | run 3 `2026-12-13/rans_ns2` (20 000) |
| --- | --- | --- | --- |
| A1 flux ratio | 0.075 | 0.699 | **1.012** |
| A3 quiescent max speed | 1.193 m/s | 0.0 | **0.0** |
| A4 divergence (corrected) | 1.638 (12.67) | 1.195 (9.25) | **5.105** |
| A5 wall slope | 0.752 | 0.492 | 0.708 |
| A6 sensitivity mean / min | 0.678 / 0.641 | 0.549 / 0.504 | **1.014 / 0.854** |
| A7 inlet ratio mean / min | 1.003 / 0.987 | 0.948 / 0.900 | 0.912 / 0.880 |
| A8 door share | 0.499 / 0.501 | 0.510 / 0.490 | 0.488 / 0.512 |
| A8 spread | 0.112 | 0.018 | 0.107 |

Run 1 is the one `docs/rans_audit_assessment_20000.mmd` reviews; that document quotes its **20 000**
audit instead of its final one — A1 0.066, A3 1.055 m/s, A4 13.63 (raw, i.e. 1.762 corrected). The two
structural changes landed between run 2 and run 3: **A1 0.699 → 1.012** and **A6 0.55 → 1.01**, i.e. the
doors now pass what the windows admit and the response to opening a single inlet is no longer compressed
by 45 %. A4 moved the other way by 4.3× and A8's door symmetry got 6× noisier (see §6).

There is no audit at 24 000 (stage 3's end) — the cadence is every 10 000. The next one is at 30 000.
A2's sealed-mask mean differs between run 1 (0.0665) and runs 2–3 (0.0443 / 0.0449) because the distance
grid was rebuilt — run 1's cache file predates `GRID_CACHE_VERSION` (its name carries no version, the
current one is `distance_grids_v2_…`); the velocity readings are comparable, the mask values are not.

### Independent field evaluation (`outputs/evals/rans_ns2_model_stage3`)

`scripts/eval_field_sweep.py` on `model_stage3.pth` (iteration 24 000, the end of window 3), 300 s,
`mu_k = v/5`. `Q_imp` is the inflow the boundary condition imposes, `Q_win`/`Q_door` the flux measured
through the apertures. `wall/int` is the mean speed within 0.40 m of a wall over the mean beyond
0.80 m. `div` is `mean|∇·ũ|/mean|ũ|`, `rms` its root mean square (the loss trains the square), `FD`
the same quantity by central differences on the exported lattice.

| case | open | Q_imp m³/s | Q_win | win/imp | door/win | leak m³/s | max speed | p50 | wall/int | div | rms | FD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v = 1.0 m/s | 6 | 9.09 | 4.39 | 0.483 | 0.362 | 0 | 3.38 | 0.32 | 0.77 | 5.44 | 9.24 | 4.52 |
| v = 2.0 m/s | 6 | 18.14 | 17.85 | **0.984** | 0.873 | 0 | 6.16 | 0.40 | 0.66 | 2.67 | 4.52 | 2.28 |
| v = 3.0 m/s | 6 | 27.39 | 17.51 | 0.639 | **1.169** | 0 | 7.43 | 0.37 | 0.67 | 2.66 | 4.46 | 2.31 |
| v = 4.0 m/s | 6 | 36.27 | 3.84 | 0.106 | 0.813 | 0 | 2.37 | 0.32 | 0.83 | 5.57 | 9.86 | 4.50 |
| v = 5.0 m/s | 6 | 45.57 | 2.54 | **0.056** | 0.565 | 0 | 3.13 | 0.33 | 0.82 | 5.21 | 8.45 | 4.30 |
| 1 shut | 5 | 37.75 | 1.69 | 0.045 | 1.753 | 0.34 | 4.46 | 0.34 | 0.77 | 5.14 | 8.98 | 4.12 |
| 2 shut | 4 | 30.32 | 3.13 | 0.103 | 0.536 | 0.45 | 3.03 | 0.34 | 0.79 | 5.31 | 9.27 | 4.32 |
| 3 shut | 3 | 22.79 | 1.67 | 0.073 | 0.580 | 0.18 | 3.47 | 0.26 | 0.79 | 7.45 | 11.76 | 6.30 |
| 4 shut | 2 | 15.13 | 3.76 | 0.249 | 0.175 | 0.91 | 2.35 | 0.34 | 0.84 | 5.25 | 8.14 | 4.35 |
| 5 shut | 1 | 7.47 | 2.37 | 0.317 | 0.872 | 0.76 | 3.88 | 0.34 | 0.86 | 5.48 | 8.92 | 4.55 |
| all shut | 0 | 0 | 0 | – | – | 0 | 0.00 | 0 | – | 0 | 0 | – |

Per-window delivery is as uneven as the totals are: at `v = 5 m/s` the six inlets deliver
`0.01, 0.01, 0.03, 0.10, 0.07, 0.11` of what they were told to carry; at `v = 2 m/s`
`1.03, 0.93, 0.81, 0.85, 1.07, 1.22`.

---

## 6. The problems we are having

**1. The inlet condition is only honoured near `mu = 0.5`, and the audit only ever samples `mu = 0.5`.**
This is the headline. Stages 1–3 train with `mu` **fixed at 0.5** (`make_batch`: `np.full((batch_mu, 6),
0.5)` unless the stage is parameterised); only stage 4 samples it. So the checkpoint at 24 000 delivers
98 % of its imposed inflow at `v = 2 m/s` and **5.6 % at `v = 5 m/s`**. A7 = 0.91 looks healthy because
A7 is evaluated at exactly the one mu the transient stages were trained at, and that is true of *every*
run in this series — no completed run has ever been measured away from `mu = 0.5`. Two things follow.
The audit is not a gate on a six-dimensional parameter space: one vector cannot fail it. And the sweep
of §5 is of `model_stage3.pth`, the end of window 3, *before* the parametric steady stage has trained —
so the high-`mu` collapse may be an untrained region rather than a defect, and it is unmeasured either
way. Re-running `eval_field_sweep.py` on `model_final.pth` is the first thing to do when this run
finishes; if `win/imp` at 3–5 m/s is still below ~0.5, the model only works over half its input box.

**2. A4, the divergence, is not converging — it regressed.** `mean|∇·ũ|/mean|ũ| = 5.10` at 20 000
against 5.31 at 10 000: a 4 % improvement over 10 000 steps, and 4.3× worse than run 2's 1.195 at
24 246 (on the corrected scale, see §5). For a divergence-free field this quantity is 0. The continuity
term is the one term the balancer is not allowed to trade away (floor 5.0, pinned the whole run), and
its raw mean square is still 8.5e-3 — rms 0.092 in dimensionless derivative units. The field is now
carrying ~15× more air than run 2 did (A1 0.699 → 1.012), so this is not like-for-like: a much stronger
interior flow with the same 6 400 interior points is a harder continuity problem. But nothing in the
current schedule is pushing the divergence down, and the measurement across three runs is monotone in
the wrong direction.

**3. The wall boundary is soft, and 30 % short.** A5 = 0.708 against a target of 1.0. The mask alone
would give exactly 1.0 near the wall (`tanh(d/0.12) ≈ d/0.12`), so the network is flattening the
profile faster than the mask does. Independently, the mean speed within 0.40 m of a wall is 66–86 % of
the interior mean — no-slip is not being resolved at this grid (192 × 128 × 64 ⇒ 8.1 × 7.2 × 5.0 cm
cells).

**4. Sealed panes leak.** A2's mean is 8.5e-4 m/s (passes) but individual shut windows carry up to
**0.91 m³/s** (case "4 shut", 6.0 % of the imposed inflow) and 0.76 m³/s (10.2 % in the "5 shut"
case). The mask's mean over a sealed pane is 0.0449 — a known compromise: shifting the distance field
to seal the panes exactly was measured to cost the inlet apertures 22 % of their peak mask at this
resolution and trips the `0.95` floor that `assert_patch_is_open` enforces.

**5. Velocities exceed the imposed maximum, and by a lot.** At `v = 1 m/s` the field reaches 3.38 m/s;
at `v = 3 m/s` it reaches 7.43 m/s, 2.5× the largest speed any boundary condition asks for. 5.9–9.2 %
of the volume is above 1 m/s in the mid-speed cases. A correct isothermal displacement-ventilation
field has no mechanism to exceed its own inlet speed. Whatever is producing this (jet entrainment
without the momentum sink, or the pressure head acting as a free energy source) is a physics problem,
not a training problem.

**6. Doors and windows disagree about the mass balance at mid speed.** At `v = 3 m/s` `door/win = 1.169`
— the doors pass more air than the windows admit, which is impossible. A1 at `mu = 0.5` reads 1.012 and
therefore hides it.

**7. The `flux` term contributes nothing.** Raw 1.2e-07, weight 2.7, share of the loss 0.0 %. It is
carried, logged, and balanced, and it has no gradient to speak of. The two normalised replacements
(`slab_flux`, `door_flux`) were introduced for exactly this and are the terms doing the work.

**8. RAR is not active.** The config carries `rar_every 20000/rar_pool 100000/rar_fraction 0.15` and the
trainer's own comment says "do not describe this run as using RAR". Residual-based resampling is the
standard remedy for a field that plateaus while every residual is still large, which is this run's
situation.

**9. The loss is not the verdict, and it is currently ambiguous.** The total fell 1 860× in stage 1, but
the field at 10 000 and 20 000 is nearly identical in shape — it stopped reorganising and is only
refining locally. The stage-4 restart at 1.122 is the parametric `mu` draw arriving, not an
instability.

**10. Cost.** 5.15 s/step on MPS in the fine stages against a schedule costed at ~27.6 h; the run will
take ~32 h. The interior budget is capped at 6 400 points by unified memory (~14 GB in use, 21 GB
measured for a 4 800-point slice before chunking), and a 192³ grid would raise the distance-grid cost
quadratically. Any of proposals P2/P3 from `docs/rans_audit_assessment_20000.mmd` (more points, or a
continuity weight held above the balancer) buys into that wall.

**11. Nothing to validate against.** Data-free means every statement above is internally consistent and
externally unverifiable. The audit bounds the field; only a measurement or CFD comparison would say
whether the room's real flow looks like this.

**12. And it is not the model the twin serves.** `digital_twin/model/registry.py` still lists the parked
`openings` checkpoints (`openings_L6_W512_i01000/026000/030000`, `openings-no-ocupancy-60000`,
`openings-ventilation-tanh-l6-w412`). The RANS checkpoint has no adapter, no `input_layout` contract for
serving, and no entry in the dashboard's Models page — registering it is a separate piece of work
(`references/pinn-checkpoints.md` in the `dt-monitoring-server-dev` skill).

---

## 7. Where each number comes from

| what | file |
| --- | --- |
| every setting the run used | `outputs/2026-12-13/rans_ns2/run_config.json` |
| patch areas, centres, normals, scales | `…/geometry_manifest.json` |
| the loss, every term, every weight | `…/loss_history.csv` (one row per 500 steps) |
| the audit, newest and archived | `…/audit.json`, `…/audit_010000.json`, `…/audit_020000.json` |
| the console log, per-10-step lines | `…/launch.log` |
| independent field evaluation | `outputs/evals/rans_ns2_model_stage3/summary.csv` |
| the sweep script (untracked at the time of writing) | `scripts/eval_field_sweep.py` |
| the trainer and every constant | `training/rans_train.py` |
| the review of run 1 | `docs/rans_audit_assessment_20000.mmd` |
| the two earlier runs, for comparison | `outputs/2026-12-11/rans_ns/`, `outputs/2026-12-12/rans_ns/` |
| failure catalogue of the parked families | `docs/agents/TRAINING_FAILURE_MODES.md` |

Reproduce:

```bash
.venv/bin/python training/rans_train.py --tag <tag>                 # 32 000 steps, ~32 h on MPS
python scripts/eval_field_sweep.py outputs/<date>/<tag>/model_final.pth
python scripts/loss_trend.py outputs/<date>/<tag>
```

Caveat on every table above: the run is live. Numbers were read at 08:56 on 2026-12-14 at iteration
25 770; the audit at 30 000 and `model_final.pth` at 32 000 do not exist yet, and the sweep in §5 is of
`model_stage3.pth`, not of the model this run will finish with.
