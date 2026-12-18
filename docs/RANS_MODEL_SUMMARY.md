# Room airflow RANS PINN — model, mathematics and techniques

Summary of the model trained by `training/rans_train.py` (source: HEAD `f14f931`, 2026-12-14) and
the run configuration in `outputs/2026-12-14/rans_ns_finetune/run_config.json`. This describes the
current `fourier_mlp_v3` trainer; the earlier `docs/RANS_MODEL_AND_TRAINING.md` documents an older
run (`rans_ns2`, gated dual-stream network, 448 004 parameters) and its numbers are superseded.

The model is **data-free**: its only inputs are the room geometry (STL export) and six window inlet
opening fractions. No measurements or CFD reference exist in this repository, so the audit described
below checks internal physical consistency only, not agreement with reality.

---

## 1. The physical problem

A 3D incompressible **RANS** flow in one sealed room, driven by six window inlets and relieved by two
door outlets.

| Quantity | Value |
| --- | --- |
| Room bounding box | 15.472 × 9.168 × 3.136 m (≈ 444.8 m³) |
| Inlets | 6 windows on the `y = 8.836 m` plane, 1.7587 m² each, 10.5522 m² total |
| Outlets | 2 doors on the `y = 0.095 m` plane, 2.1088 m² each, 4.2176 m² total |
| Sealed panes | `window_0` and `window_7` (outermost windows), same aperture size, zero flow |
| Reference length | `L_ref = 7.7359 m` (half the long dimension) |
| Reference speed | `U_ref = u_max · A_inlet / A_door = 5.0 × 10.5522 / 4.2176 = 12.5101 m/s` |
| Reynolds number | `Re_0 = U_ref L_ref / ν = 6.409 × 10⁶` with `ν = 1.51e-5 m²/s` |
| Time horizon | 0 … 300 s, split into windows at 15 s and 75 s |
| Distance grid | 192 × 128 × 64 nodes, pad 0.05 of the span, 1 voxel Gaussian smoothing |
| Fluid domain | 1 067 194 fluid nodes, 6-connected flood fill on the distance grid |

The horizon is divided into three transient windows — `[0, 15]`, `[15, 75]`, `[75, 300]` s — plus a
steady state at `t = 300 s`. Their convective lengths are
`Δτ = Δt · U_ref / L_ref = (24.257, 97.029, 363.860)`.

### Non-dimensionalisation

Everything the network and residuals see is dimensionless:

```
x̃ = (x − x_c) / L_ref
ũ = u / U_ref
p̃ = p / (ρ U_ref²)                 (ρ = 1.204 kg/m³ used when exporting Pa)
τ = (t − t_lo) / (t_hi − t_lo)     local time in [0, 1] inside each window
Δτ = (t_hi − t_lo) U_ref / L_ref   the window's convective length
ν̃_eff = ν_eff / (U_ref L_ref) = 1/Re_0 + ν̃_t
```

The network's physical outputs are `u = U_ref ũ` (m/s) and `p = ρ U_ref² p̃` (Pa).
The local `τ` is used instead of a global time because each window has its own length and its
transient term is divided by its own `Δτ`.

---

## 2. Network architecture (`FourierMLP`, `fourier_mlp_v3`)

A single plain Fourier-lifted MLP with split velocity and pressure heads. **382 788 trainable
parameters**, 6 dense layers of width 256, `n_f = 64`.

```
input  (N, 10) = [x̃, ỹ, z̃, τ, μ₁, …, μ₆]
   │
   ├─ spatial lift:  B ∈ R^(3 × 64) learnable, init U(−3, 3)
   │                 angle = 2π · x̃ B                          (N, 64)
   │                 encoded = [sin(angle), cos(angle), τ, μ₁…μ₆]   (N, 135)
   │
   ├─ h₀ = AdaptiveGELU( Linear(135 → 256)(encoded) )
   ├─ hᵢ = AdaptiveGELU( Linear(256 → 256)(hᵢ₋₁) )             i = 1 … 5
   │
   ├─ velocity head: Linear(256 → 3)  → raw u, v, w
   └─ pressure head: Linear(256 → 64) → SiLU → Linear(64 → 1) → p
```

Key design points:

* **Fourier features only on space.** The 64 learnable frequencies act on `(x̃, ỹ, z̃)` only; `τ` and
  the six `μ_k` are concatenated verbatim (linear input). Giving time or parameters their own
  trainable frequencies was found to invert the inlet response and was removed.
* **One matmul per layer.** The earlier gated dual-stream network (four matrix multiplies per layer
  plus per-layer gates) was replaced by this plain stack: measured 0.206 s versus 1.032 s per
  6 400-point derivative pass on MPS, with the same input/output contract.
* **`AdaptiveGELU`** is GELU with one learnable slope per unit, initialised to 1 (plain GELU at
  initialisation).
* **Velocity is masked structurally**, not left to a penalty:
  `ũ(x, μ) = ψ(μ) · ℓ(x) · raw_uvw(x, τ, μ)`
  with the wall layer and quiescent gate defined below. Pressure is not masked.

### Structural constraints inside the forward pass

**Wall mask.** `d_wall(x)` is the wall distance sampled trilinearly from the smoothed distance grid
to the **cut** envelope (openings removed) and capped by the exact point-to-rectangle distance to
the two sealed panes. The velocity multiplier is

```
ℓ(x) = tanh( d_wall(x) / δ_wall ),        δ_wall = 0.12 m
```

So `ℓ = 0` exactly on every wall and sealed pane and `ℓ → 1` inside the room; `dν_t/dx` is
continuous because `l_m → 0` on the wall as well. A grid-sample trilinear interpolation is
differentiable, so the mask's gradient contributes correctly to the residual.

**Quiescent gate.**

```
ψ(μ) = tanh( Σ_k μ_k / 0.02 )
```

Exactly zero when all six windows are shut (audit A3 is exactly 0, not small), `0.987` when a
single window is at `μ = 0.05`, and `1 − 5e-22` at any window at `μ ≥ 0.5`. It is a function of
the parameter vector only and costs no autograd pass. The gate multiplies velocity, not pressure.

### Turbulence closure

Algebraic mixing-length eddy viscosity (Chen & Xu), also evaluated on dimensionless fields:

```
ν̃_t = 0.03874 · |ũ|_ε · l_m / L_ref
l_m = (H/10) · tanh( κ · d_wall / (H/10) ),      κ = 0.41, H = 3.136 m
|ũ|_ε = sqrt(|ũ|² + ε_u²),                       ε_u = 1e-3
ν̃_eff = 1/Re_0 + ν̃_t
```

The physical eddy viscosity exported to snapshots is `ν_t = ν̃_t · U_ref · L_ref` in m²/s.
All four `nu_floor_*` settings are 0, i.e. the laminar term is the true `1/Re_0 = 1.56e-7`. The
tanh saturation replaces `min(κd, 0.1H)` so the derivative is continuous and `ν_t → 0` on walls.

### Automatic differentiation

The residuals are evaluated with `torch.autograd.grad` in float32 on MPS (the equation unit tests run
in float64 on CPU):

* Jacobian `J_ij = ∂ũ_i/∂x̃_j`: 3 backward passes;
* Laplacian `Σ_j ∂²ũ_i/∂x̃_j²` and the divergence gradient: 9 passes from the Jacobian;
* `∂ũ/∂τ`: 3 passes, only in transient stages;
* pressure gradient and `∂ν̃_eff/∂x̃`: 1 pass each.

Boundary batches request only the derivatives they need (`windows`, `sealed`, `ic`, slab planes:
velocity only; `doors`: Jacobian) so most points pay no second-order passes.

---

## 3. Governing equations as implemented

Continuity and momentum residuals in dimensionless coordinates, in the form coded in
`momentum_residual()` and `continuity()`:

```
Continuity:
    ∇̃ · ũ = ∂ũ_j/∂x̃_j = 0

Momentum (i = x, y, z):
    (1/Δτ) ∂ũ_i/∂τ
      + ũ_j ∂ũ_i/∂x̃_j + ½ ũ_i ∂ũ_j/∂x̃_j
      + ∂p̃/∂x̃_i
      − 2 (∂ν̃_eff/∂x̃_j) S̃_ij
      − ν̃_eff ( ∂²ũ_i/∂x̃_j² + ∂/∂x̃_i (∂ũ_j/∂x̃_j) )
    = 0

    S̃_ij = ½ ( ∂ũ_i/∂x̃_j + ∂ũ_j/∂x̃_i )
```

Notes on each term:

* The transient term is present in windows 1–3 and omitted in the steady stage; `Δτ` is the window's
  own convective length (24.26, 97.03, 363.86), never one global value.
* **Skew-symmetric advection**: `(u·∇)u + ½ u (∇·u)` is written instead of plain `(u·∇)u`. The two
  are identical wherever `∇·u = 0` (any converged field), but the skew form obeys
  `∫ u·(u·∇)u dV = ∮ ½|u|² (u·n) dA` even mid-training when `∇·u ≠ 0`, so it cannot inject or
  destroy interior kinetic energy while the field converges.
* The viscous term is the full variable-viscosity form `−∇·(2ν_eff S)`, including both the
  product-rule term `−2(∇ν_eff)·S` and the `ν_eff ∇(∇·u)` part that inside a stress divergence
  survives off the divergence-free manifold. Dropping either is a measured error, not a
  simplification.
* The equation is incompressible RANS: the Reynolds stress is closed by the algebraic `ν_t` above,
  and `p` acts as the pressure gauge/pressure field itself, not a separate correction.

### Boundary and initial conditions

**Inlets (six active windows).** Dirichlet velocity normal to the aperture:

```
ũ_win = (u_max / U_ref) · μ_k · frame(x) · ramp(τ) · n_in

frame(x) = tanh( d_edge / δ_frame ),   δ_frame = 0.05 m
ramp(τ)  = tanh(5τ) in window 1, 1 in windows 2–3 and steady
```

`d_edge` is the in-plane distance to the aperture's nearest edge, so the aperture mean speed is
0.857 of the nominal `μ_k u_max`; `n_in` is the unit vector into the room. The tangential velocity
target is zero. The start-up ramp belongs to window 1 alone (τ resets at each window; carrying it
into windows 2–3 would slam the inlets shut at the joins).

**Doors (two outlets).** No velocity target. Instead two independent rows per point:

```
p̃ = 0                             pressure gauge on the outlet plane
∂ũ_i/∂n_out = 0                   homogeneous normal-gradient condition (scaled 0.05 in the residual)
```

The scale `DOOR_GRAD_SCALE = 0.05` is a stated non-dimensional balance so the gradient row is not
five to eight orders weaker than the pressure row; it is not a transport coefficient. There is no
backflow penalty: net throughflow is enforced by the flux terms below. The door residual is squared
and summed over its four columns.

**Walls / sealed panes.** Zero velocity by construction via `ℓ(x)`, with exact pane distance
sealing the two closed windows; additionally a `sealed` loss term explicitly holds velocity to zero
on those panes (it reads 0 because the mask already gives 0 there, so it is a belt-and-braces term).

**Initial conditions.** For transient windows 2 and 3, the field at `τ = 0` of the window must equal
the field at `τ = 1` of the **frozen** previous window. The frozen copy is a `deepcopy` of the model
at the stage boundary, stored in the checkpoint as `previous_state`. Window 1 starts from a zero
field. Using the live model as its own target would chase a moving target and erase the join.

---

## 4. Loss function

Each residual is reduced to a scalar and combined as `L = Σ_k w_k L_k`:

| Key | What it penalises | Reduction |
| --- | --- | --- |
| `momentum_x`, `momentum_y`, `momentum_z` | momentum residual components | mean square per component |
| `continuity` | `∇̃·ũ` | mean square |
| `windows` | `ũ − target` on the inlet patches | mean of `Σ_components R²`, scaled by `(U_ref/u_max)² = 6.260` |
| `doors` | `[p̃, 0.05 ∂ũ/∂n]` | mean of `Σ_{4 columns} R²` |
| `sealed` | velocity on the two closed panes | mean L1 over components |
| `flux` | measured inflow − measured door outflow | mean square of `(Q_in,meas − Q_out,meas)/q_ref` |
| `slab_flux` | net flux through six interior `y` planes less imposed inflow | mean square of `(Ã_s⟨−ṽ⟩ − q_in)/q_ref` |
| `door_flux` | door net outflow less imposed window inflow | mean square of `(Q_door,net − q_in)/q_ref` |
| `ic` | field at `τ = 0` less frozen previous-window field | mean L1 over components |
| | | (`ic` only in the three transient stages: 11 keys transient, 10 steady) |

Why these forms:

* **Squared errors for PDE residuals and flux statements; L1 for boundary/IC values.** A boundary
  that is 0.1 m/s wrong everywhere must not cost less than one that is 1 m/s wrong in one place.
* **`windows` normalised to O(1).** `(U_ref/u_max)²` turns the squared error at one full window
  speed (`ũ = 0.4`) into roughly 1, matching continuity and the squared fluxes; an L1 version had a
  gradient of magnitude 1 regardless of how far off the inlet was, so it stalled while every
  squared term fell 14–21×.
* **Mass conservation is stated three ways.** `q_ref` is the dimensionless plug inflow of all six
  windows fully open, `(u_max/U_ref) Σ Ã_k` with `Ã_k = A_inlet,k / L_ref²` (≈ 0.0705). `q_in` is
  the actual imposed inflow for that μ vector **after** the frame taper and (in window 1) the
  ramp:
  `q_in = (u_max/U_ref) · ramp · Σ_k μ_k c_k Ã_k`, with `c_k` the mean frame value on that inlet's
  rows. The same `q_in`/`q_ref` is passed to `slab_flux` and `door_flux` so the two can never ask
  the room for different amounts of air.
  * `flux` balances the two measured sides; on its own it can be satisfied by windows and doors
    both under-delivering, and it is 201× weaker in gradient than the normalised terms.
  * `door_flux` compares the doors with what the windows were **told** to supply, so it cannot be
    evaded that way.
  * `slab_flux` enforces the throughflow locally on six `y` planes (7.5, 5.5, 3.5, 1.5, 0.45 m and a
    door-throat plane at `DOOR_PLANE_Y + 0.15 m = 0.2446 m`). Each plane uses its own fluid section
    area `Ã_s` from the domain node count on the snapped grid plane, sampled with replacement if
    the section is small. The mean `⟨−ṽ⟩` includes recirculation, so a counter-flowing cell cancels
    while net air cannot be swallowed.

### Adaptive loss weighting (ReLoBraLo)

Weights follow each term's relative progress (Bischof & Kraus), so solved terms are pushed less and
flat terms are pushed more:

```
r_prev,i  = L_i / (T · L_prev,i + ε)
r_init,i  = L_i / (T · L_init,i + ε)
λ_prev    = K · softmax(r_prev),    λ_init = K · softmax(r_init)
ρ = 1 with probability β, else 0         (random lookback)
w_i ← α (ρ w_i + (1 − ρ) λ_init,i) + (1 − α) λ_prev,i
```

with `α = 0.95`, `β = 0.99`, `T = 1.0`, `K` = number of active keys, `ε = 1e-12`. The ratios are
scale-invariant; without floors the weights sum to `K`.

**Floors** override the balancer where a flat term is being ignored rather than solved:

| Term | Floor |
| --- | --- |
| `continuity` | 5.0 |
| `windows` | 8.0 (above `door_flux`: inlets must deliver before doors pass air) |
| `momentum_x/y/z` | 2.0 each |
| `flux` | 3.0 |
| `slab_flux` | 3.0 |
| `door_flux` | 1.0 |

Floors break the `sum(w) = K` property deliberately; the initial-step weights also receive the
floors, because the balancer's first call returns before its clamp.

---

## 5. Sampling

One training step draws a fresh batch; only the RAR anchor points persist across steps.

### Interior points

`points_interior = 10 250` in the fine stages, 60 % of that (`6 150`) in the two coarse stages.
The interior cloud is **stratified** in four fixed shares (the counts shown are the fine-stage
counts; coarse scales by 0.6):

| Stratum | Share | Count | Geometry |
| --- | --- | --- | --- |
| bulk | 3250 / 10250 | 31.7 % | uniform over fluid voxel centres |
| jet | 3500 / 10250 | 34.1 % | inside 16° half-angle cones from each inlet to the far fluid wall |
| door | 2500 / 10250 | 24.4 % | ball of radius 3 m around each door centre, stepped 0.3 m into the room |
| edge | 1000 / 10250 | 9.8 % | in-plane within 0.15 m of an opening perimeter, 0.10–0.40 m off its plane |

Every stratum is over-sampled 3× and filtered to fluid; if it cannot deliver its quota, the shortfall
is topped up from the uniform pool and logged. The edge stratum's in-plane offset is essential: a
point only offset normal to the plane lands in the window frame or the wall rind and is rejected.

### Time sampling

The interior `τ` draw is local to the window and warped by the window's turnover count:

```
τ = U^p,   U ~ Uniform(0,1),   p = (1, 2, 3) for windows (1, 2, 3)
```

so the medians are 0.5, 0.25, 0.125: window 1 (0.8 turnovers) is uniform; window 3 (12 turnovers)
spends half its points in the first eighth of its span. The steady stage is evaluated at `τ = 1`.

### Parameter sampling (six windows)

`μ ∈ [0,1]^6` per parameter vector; `batch_mu = 8` vectors per step:

* 70 % scrambled Sobol points over the six-dimensional box (coverage);
* 20 % sparse rows — half of them open exactly one window, the rest two or three, values in
  `[0.2, 1.0]`;
* one all-closed anchor `μ = 0` (so the quiescent state is trained, not just measured);
* one high-speed corner row `U(0.80, 1.00)^6`;
* for `batch_mu = 8` the rounding gives 4 Sobol + 2 sparse + 1 anchor + 1 corner; rows are shuffled
  so truncation cannot drop an anchor.

This design matters in six dimensions: a uniform draw lands below 0.05 on every window with
probability ~1.6e-8, so without the strata neither the shut-room state nor the single-window modes
would ever be seen. **All four stages sample `μ`**, not just the steady one.

### Boundary and IC batches (per step, not per μ)

| Batch | Fine (1.0×) | Coarse (0.6×) | Layout |
| --- | --- | --- | --- |
| interior | 10 250 | 6 150 | `_tile_mu(μ, n)` |
| inlets | 6 400 over 6 windows × 8 μ (≈ 133 points per window per μ) | 3 840 | μ-major, patch, point |
| doors | 3 200 over 2 doors × 8 μ (200 per door per μ) | 1 920 | μ-major, patch, point |
| slabs | 6 planes × 8 μ × 256 (= 12 288) always full resolution | same | μ × plane × point |
| sealed | 200 per closed pane (fixed) | 200 | same τ warp and μ rows as the step |
| IC | 3 200 (transient only; 1 920 coarse) | 1 920 | τ = 0; target frozen previous model at τ = 1 |

The slab budget is **per (plane, μ), never scaled by the coarse factor**: the squared loss of a
Monte Carlo plane mean carries a `Var/M` floor that flattens jet contrast; the slab pass is
forward-only, so full resolution costs tens of milliseconds.

---

## 6. Training schedule and optimisation

Four stages, 32 000 steps total. `max_iters > 0` overrides every stage length (smoke runs).

| Stage | Window | Steps | Interior | lr | `μ` | `Δτ` / transient | Keys |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `[0, 15]` s | 12 000 | 6 150 (coarse) | 1.0e-3 | sampled | 24.257, ramp `tanh(5τ)`, IC=0 | 11 |
| 2 | `[15, 75]` s | 6 000 | 6 150 (coarse) | 5.0e-4 | sampled | 97.029, IC frozen prev | 11 |
| 3 | `[75, 300]` s | 6 000 | 10 250 (fine) | 5.0e-4 | sampled | 363.860, IC frozen prev | 11 |
| 4 | steady `t=300` s | 8 000 | 10 250 (fine) | 5.0e-4 | sampled | none | 10 (no `ic`) |

Weight progression: 75 % of the schedule is transient (24 000 steps); the steady stage starts from
the transient field structure and only adapts to the parameter box.

* **Optimiser:** one `Adam` for the whole run (`betas=(0.9, 0.999)`, `foreach=True`) with
  `lr` changed at each stage boundary; Adam moments persist across stages so a boundary does not
  restart from zero. A warm-started run is a **new** run: it gets a fresh optimizer, scheduler,
  balancer and history (but keeps the network weights).
* **Scheduler:** `CosineAnnealingLR(T_max=stage.iterations, eta_min=0.05 * stage.lr)` restarted per
  stage. (`lr_decay` in `run_config.json` is a dead field; the cosine schedule is what runs.)
* **Gradient clipping:** global norm 10. `foreach` is used on Adam but not on `clip_grad_norm_` (MPS
  rejects the foreach form).
* **One graph, one host transfer.** `interior_chunks = 1` trains the interior batch in a single
  graph; `accumulate_step()` exists as the chunked, memory-bounded equivalent (each chunk's loss is
  weighted by its share so the summed gradient is the full-batch gradient). Terms are assembled on
  device and transferred once per step.
* **RAR (residual-adaptive refinement), stages 3 and 4.** Every `rar_every = 1 000` local steps, a
  pool of 16 000 interior points is scored by `mean(|R_cont| + Σ_i|R_mom,i|)` at `μ = 0.3` and `0.9`
  and `τ = 1`, and the top residuals replace `rar_fraction = 0.15` of a persistent anchor set
  (≈ 1 538 points). The anchors carry through steps and stages and turn over about twice per run.
* **Warm start vs resume.** `--warm-start PATH` copies only the weights and wall mask after checking
  architecture, scales, room centre, window edges, `d_tau` and mask agreement; it starts stage 1 at
  iteration 0 with fresh optimizer/scheduler/balancer/history. `--resume PATH` continues a run
  exactly: optimizer moments, balancer weights, the frozen previous-window state for the IC, stage
  step and scheduler position are restored.
* **Float32 everywhere** for runs (float64 is kept for the equation gates and residual unit tests).
  Checkpoints store weights, mask buffers (including sealed panes), config, scales, stage/iteration
  position, frozen previous state, optimizer and balancer weights.

### Run artefacts

On disk per run: `run_config.json`, `geometry_manifest.json`, distance-grid cache
`distance_grids_v3_192x128x64.npz`, `conditions_initial.png`, `domain_and_samples.png`,
`launch.log` (a line every 10 steps with all terms and `lr`), `loss_history.csv` (every 500 steps),
`loss.png` (rewritten every 500 steps), `progress/iter_XXXXXX.png` every 5 000 steps (fixed plot at
`μ = 0.5`, `τ = 1`), `audit_<iteration>.json` and `audit.json` every 10 000 steps,
`inference/iter_XXXXXX_tXXX_mu0.50.vtu` every 10 000 steps, `model_latest.pth` every 20 000 steps,
`model_stage1..4.pth` at stage ends, `model_final.pth` at completion.

---

## 7. Consistency audit (A1–A10)

The audit is the only gate on the trained field (no external data). It evaluates the network on
three thousand samples per patch / interior cloud at fixed `τ = 1`, using the trainer's own
evaluator; every number is written to `audit.json` and archived as `audit_<iteration>.json`.

| Gate | Definition | Target / meaning |
| --- | --- | --- |
| `A1_flux_ratio` | measured door outflow / measured window inflow, `μ = 0.5` | 1.0; `A1_door0/1_ratio` show per-door shares |
| `A2_sealed_*` | mean mask on sealed panes; mean and max speed there (m/s) | mask 0, speed 0 |
| `A3_quiescent_max_speed` | max speed over interior points at `μ = 0` (m/s) | 0; exact by the quiescent gate |
| `A4_divergence_ratio` | `mean|∇̃·ũ| / mean|ũ|` at `μ = 0.7` (network Jacobian) | 0; dimensionless, no `L_ref` factor |
| `A5_wall_slope` | log–log slope of speed vs `d_wall` over `0.05 < d < 0.12 m`, `μ = 0.7` | → 1.0 as no-slip develops |
| `A6_sensitivity_mean/min` | RMS field change when one inlet goes `μ_k: 0.2 → 1.0` divided by RMS of the high field, mean/min over six inlets | 1.0; compressed response < 1 |
| `A7_jet_ratio_mean/min` | measured mean normal speed at each inlet / imposed `0.5 (u_max/U_ref) c_k` | 1.0; inlet fidelity |
| `A8_door0/1_share`, `spread` | door shares of `Q_out` averaged over 20 random `μ`, plus std of door0 share | 0.5/0.5, spread → 0; a reversed door shows here and in per-door A1 |
| `A9_door_throughflow_ratio` | measured door outflow / imposed window inflow (the BC quantity) | 1.0; cannot be met by both ends under-delivering |
| `A10_monotone`, `worst_slope` | median door discharge across a 5-point `μ` ladder 0→1 per parameter, others 0.7; pass if span ≥ 30 % of mean and every slope > 0 | 1.0 pass / 0.0 fail; `worst_slope = 0` with `monotone = 0` means "Q barely moves", not a fitted flat slope |

All audit values are for one fixed parameter point (`μ = 0.5` for A1/A2/A7/A9, `0.7` for A4/A5,
`0` for A3); the parameter sweep is covered by `scripts/eval_field_sweep.py`, which evaluates the
checkpoint across inlet speeds and window-closing patterns and reports mass balance, leak,
no-slip band and divergence case by case.

### Latest checkpoint (for reference)

`outputs/2026-12-14/rans_ns_finetune/model_final.pth` (iteration 32 000; warm-started from the
previous run's `model_final.pth`, 10 250 interior points) has final audit
`A1 = 0.9815` (per-door 0.5195/0.4620), `A4 = 0.3728`, `A5 = 0.2928`,
`A6 = 0.4684 / 0.4505`, `A7 = 0.9796 / 0.9757`, `A9 = 0.9592`, `A8 = 0.5303/0.4697` (spread
0.0116), `A3 = 0.0`, `A2 = 0.0/0.0`, `A10 = 0.0` (flat-discharge branch). These are consistency
measurements, not agreement with a measurement or CFD.

---

## 8. Snapshot / field export

`export_snapshot()` evaluates a checkpoint on a strided 96 × 64 × 32 subset of the fluid nodes at
`μ` and a given time (`τ = 1` for the steady state) and writes a ParaView `.vtu` (unstructured grid
with one vertex per point) with:

| Array | Units / definition |
| --- | --- |
| `velocity_u`, `velocity_v`, `velocity_w` | m/s, `ũ · U_ref` (mask and gates applied) |
| `velocity_magnitude` | m/s, Euclidian norm of the three components |
| `pressure` | dimensionless `p̃` |
| `pressure_pa` | Pa, `p̃ · ρ · U_ref²` with `ρ = 1.204 kg/m³` |
| `eddy_viscosity` | m²/s, `ν̃_t · U_ref · L_ref` |
| `time_s` | physical time the snapshot represents |

The run's `inference/flow.pvd` collects the snapshots as a ParaView time series. The fixed
`progress/iter_*.png` figures draw the mid-height plane at `μ = 0.5` and `τ = 1` on a fixed
`0 … 1.2 u_max` colour scale.

---

## 9. Techniques at a glance

* Physics-informed residual collocation for unsteady incompressible RANS in a single room geometry.
* Non-dimensionalisation by `L_ref`, `U_ref`, and per-window convective time `Δτ`.
* Fourier feature lift on space only; parameters and time enter linearly; plain MLP with
  `AdaptiveGELU`, split velocity/pressure heads (`n_f = 64`, width 256, 6 layers).
* Hard wall/no-slip factor `tanh(d_wall/δ_wall)` from a differentiable grid-sampled distance field;
  exact sealed-pane distance cap and an explicit sealed-velocity term.
* Exact quiescent gate `tanh(Σμ/0.02)` so the all-closed room is identically still.
* Algebraic Chen–Xu mixing-length eddy viscosity with `tanh` saturation and vanishing wall limit.
* Skew-symmetric advection and the full variable-viscosity stress divergence.
* Split door conditions (`p = 0` gauge and scaled normal-gradient row), with no velocity target.
* Three mass-conservation residuals: measured balance (`flux`), door throughflow against imposed
  inflow (`door_flux`), and six interior slab-plane fluxes including a door-throat plane.
* Boundary frame taper `tanh(d_edge/δ_frame)` and window-1 start-up ramp `tanh(5τ)`.
* ReLoBraLo adaptive loss balancing with per-term scale-invariance and conservative weight floors.
* Stratified interior sampling (bulk / jet cones / door balls / aperture edge bands), warped time
  sampling per window, and 70/20/10+warm-corner Sobol/sparse/anchor parameter sampling.
* Frozen-model initial-condition handoff between transient windows.
* Residual-adaptive refinement (RAR) with persistent scored anchor points in stages 3–4.
* Staged curriculum: three geometric transient windows followed by a parametric steady sweep; one
  Adam across stages, cosine LR per stage, gradient clipping.
* Warm start (weights only) and exact resume (optimizer, balancer, frozen IC, scheduler position).
* Built-in consistency audit A1–A10 and a separate condition sweep over inlet speed and closed
  windows.

### Known limits of the model (from its own audit)

* `A5 ≈ 0.29` (wall-layer slope far from 1.0): no-slip is under-resolved/soft at this grid.
* `A6 ≈ 0.47`: the response to opening one inlet is compressed to about half of the imposed scale;
  the parameter response is still the weakest structural property.
* `A4 ≈ 0.37`: the field is not divergence-free; the continuity residual is an L2 mean-square and
  the wall mask contributes a divergence layer.
* Peak speeds exceed the largest imposed inlet speed (up to ~13.8 m/s at `v = 5 m/s`, 2.7× the
  nominal ceiling), and near-door flux excess persists in the last metre (`eval_field_sweep.py`).
* Everything is data-free and single-room; nothing here validates against measurement or CFD.
