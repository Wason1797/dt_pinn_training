# Training Improvement Plan: `training/rans_train_4.py`

Prepared 2026-12-12 based on the 20,000-step audit (`rans_audit_assessment_20000.mmd`) and line-by-line review of `rans_train_4.py`.

---

## 1. Executive Summary & Root-Cause Diagnosis

While `rans_train_4.py` passes all differential-operator checks and satisfies directly supervised boundary conditions (`A7 = 1.007` on active windows, `A2 = 0.006 m/s` max on closed end panes), the 20,000-step audit reveals that **emergent interior conservation laws fail**:

| Audit Metric | 20k Measured | Target | Root Cause in `rans_train_4.py` |
| :--- | :--- | :--- | :--- |
| **`A1_flux_ratio`** ($Q_{\text{out}} / Q_{\text{in}}$) | `0.0663` (FAIL) | `1.00 ± 0.02` | Window jets decay within ~2 m; interior divergence absorbs the $22.6\text{ m}^3/\text{s}$ inflow before it reaches the $-y$ doors. |
| **`A3_quiescent_max_speed`** ($\boldsymbol{\mu} = \mathbf{0}$) | `1.055 m/s` (FAIL) | `< 0.01 m/s` | `evaluate()` masks spatially by $\ell(\mathbf{x})$ only; no architectural zero-gate exists at $\boldsymbol{\mu} = \mathbf{0}$, and 85% of steps up to 20k trained at $\boldsymbol{\mu} = 0.5\,\mathbf{1}$. |
| **`A4_divergence_ratio`** | `13.63` (FAIL) | `< 0.05` | `L_cont` is normalized by $U_{\text{ref}} = 12.51\text{ m/s}$ ($35\times$ larger than room bulk speed $\sim 0.35\text{ m/s}$) and uses $L_2^2$ while boundaries use $L_1$, causing `LossBalancer` to under-weight continuity. |
| **`A5_wall_slope`** | `0.743` (WARN) | `~ 1.0` | `delta_frame = 0.05 m` vs. `delta_wall = 0.12 m` forces raw network velocities to spike $2.4\times$ around window borders. |
| **`A6_sensitivity_mean / min`** | `0.686 / 0.650` (WARN) | `> 0.85` | Stages 1–3 spend 57% of total steps on fixed $\boldsymbol{\mu} = 0.5\,\mathbf{1}$; `sample_parameters` lacks single-window basis vectors; RAR is un-wired. |

The six recommendations below fix all five failure modes without altering the verified PDE formulation or exceeding the ~14 GB MPS memory footprint.

---

## 2. Six Concrete Recommendations

### Recommendation 1: Add a Smooth Quiescent Gate on Inlet Parameters (`A3` $\to 0.000\text{ m/s}$)

* **Target:** `evaluate()` (and `RunConfig`).
* **Mathematical Formulation:**
  Multiply the spatially damped velocity $\ell(\tilde{\mathbf{x}})\,\hat{\mathbf{u}}_{\text{raw}}(\boldsymbol{\xi})$ by a smooth $C^\infty$ inlet-activity envelope $\psi(\boldsymbol{\mu})$:
  $$\psi(\boldsymbol{\mu}) = \tanh\!\left(\frac{\sum_{k=1}^6 \mu_k}{\delta_{\mu}}\right), \quad \delta_{\mu} = 0.05$$
  $$\tilde{\mathbf{u}}_\theta(\boldsymbol{\xi}) = \psi(\boldsymbol{\mu}) \, \ell(\tilde{\mathbf{x}}) \, \hat{\mathbf{u}}_{\text{raw}}(\boldsymbol{\xi})$$
* **Why It Works:**
  * At $\boldsymbol{\mu} = \mathbf{0}$, $\psi(\mathbf{0}) = 0 \implies \tilde{\mathbf{u}}_\theta \equiv \mathbf{0}$ identically everywhere (`A3 = 0.000 m/s` by construction).
  * Whenever even a single window opens to $\mu_k \ge 0.25$ ($1.25\text{ m/s}$), $\psi(\boldsymbol{\mu}) \ge \tanh(5) = 0.99991$, leaving open-window physics untouched.
  * Because $\psi(\boldsymbol{\mu})$ does not depend on $(\tilde{x}, \tilde{y}, \tilde{z}, \tau)$, it adds **zero** `autograd.grad` passes.
* **Code Recipe (`evaluate` in `rans_train_4.py`):**
  ```python
  mu_sum = linked[:, 4:10].sum(dim=1, keepdim=True)
  quiescent_gate = torch.tanh(mu_sum / 0.05)
  uvw = quiescent_gate * ell * raw[:, 0:3]
  ```

---

### Recommendation 2: Enforce Multi-Plane Cross-Section Volumetric Flux Conservation (`A1` $\to 1.00$ Without Constraining `A8`)

* **Target:** New `slab_flux_residual()`, `sample_slab_planes()`, `Batch`, `boundary_residuals()`, and `LOSS_KEYS`.
* **Why Not Prescribe Door Velocities (`P1`):** Prescribing fixed velocities or a 50/50 split on `door_0` and `door_1` over-constrains the outflow boundary and destroys asymmetric door sharing (`A8`) when only one side of the room is ventilated.
* **Mathematical Formulation:**
  Sample $M_s = 256$ fluid points on $S = 4$ interior $y$-cross-sections spanning the room ($y_s \in \{7.5, 5.5, 3.5, 1.5\}\text{ m}$), where each plane's fluid cross-sectional area $A_{\text{sec},s}$ is precomputed directly from `fluid_voxels`:
  $$A_{\text{sec},s} = N_{\text{fluid}}(y_s) \cdot \Delta x \cdot \Delta z, \quad \tilde{A}_{\text{sec},s} = \frac{A_{\text{sec},s}}{L_{\text{ref}}^2}$$
  For every parameter vector $\boldsymbol{\mu}_b$ in the step, the net volumetric flow crossing each plane $y = y_s$ in the $-y$ direction (from the $+y$ windows toward the $-y$ doors) must equal the exact imposed window inflow:
  $$\tilde{Q}_{\text{in}}^{(b)} = \sum_{k=1}^6 \tilde{A}_{\text{win},k} \, c_k \, \left(\frac{U_{\max}}{U_{\text{ref}}}\right) \mu_{b,k} \, g_1(\tau_b), \quad \tilde{Q}_{\text{ref}} = \left(\sum_{k=1}^6 \tilde{A}_{\text{win},k}\right)\frac{U_{\max}}{U_{\text{ref}}}$$
  $$R_{\text{slab}}^{(b,s)} = \frac{\tilde{A}_{\text{sec},s} \, \overline{(-\tilde{v})}_{b,s} - \tilde{Q}_{\text{in}}^{(b)}}{\tilde{Q}_{\text{ref}}}, \qquad \mathcal{L}_{\text{slab\_flux}} = \frac{1}{B \cdot S}\sum_{b=1}^B \sum_{s=1}^S \left(R_{\text{slab}}^{(b,s)}\right)^2$$
  Normalize boundary `flux_residual` by the same $\tilde{Q}_{\text{ref}}$ so both flux losses sit on an $\mathcal{O}(1)$ dimensionless scale.
* **Computational Cost:** Evaluate slab points with `need_jacobian=False, need_laplacian=False` (pure forward pass, $8 \times 4 \times 256 = 8,192$ points, negligible MPS overhead).

---

### Recommendation 3: Bulk-Velocity Continuity Scaling & Hard Weight Floors (`A4` $< 0.05$)

* **Target:** `scalar_losses()` and `LossBalancer.update()`.
* **Mathematical Formulation:**
  1. **Bulk-Velocity Continuity Rescaling:** Because room bulk speed ($\sim 0.35\text{ m/s}$) is $\sim 35\times$ smaller than $U_{\text{ref}} = 12.51\text{ m/s}$, rescale `continuity` in `scalar_losses()` so its dimensionless residual reflects bulk velocity gradients rather than peak doorway exit velocity:
     $$\mathcal{L}_{\text{cont}} = \left(\frac{U_{\text{ref}}}{U_{\text{bulk}}}\right)^2 \cdot \frac{1}{N_{\Omega}} \sum_{n=1}^{N_{\Omega}} \big|R_{\text{cont}}(\boldsymbol{\xi}_n)\big|^2, \quad U_{\text{bulk}} = 0.5\text{ m/s}$$
     *(This amplifies `L_cont` by $(12.51 / 0.5)^2 \approx 626\times$, putting continuity on equal footing with momentum and boundary losses.)*
  2. **Minimum Weight Floors in `LossBalancer`:** Counteract the $L_2^2$ vs. $L_1$ decay-rate mismatch by clamping conservation weights from below at the end of `LossBalancer.update()`:
     ```python
     floors: Dict[str, float] = {"continuity": 5.0, "flux": 3.0, "slab_flux": 3.0}
     for key, floor in floors.items():
         if key in self.weights:
             self.weights[key] = max(self.weights[key], floor)
     ```

---

### Recommendation 4: Transient Viscosity Continuation & Frame Taper Alignment (`A5` $\to 1.0$)

* **Target:** `Stage`, `_effective_viscosity()`, and `RunConfig`.
* **Mathematical Formulation:**
  1. **Viscosity Continuation During Spin-Up:** Starting Window 1 from rest ($\tilde{\mathbf{u}} = \mathbf{0} \implies \tilde{\nu}_t \approx 0$) at $Re_0^{-1} = 1.56 \times 10^{-7}$ leaves the initial flow hyper-stiff and traps jets near the $+y$ wall. Add a per-stage viscosity floor $\tilde{\nu}_{\text{floor}}$ to `Stage` (`2.0e-3` in Window 1, `5.0e-4` in Window 2, `1.0e-4` in Window 3, and `0.0` in Stage 4 steady):
     $$\tilde{\nu}_{\text{eff}}(\boldsymbol{\xi}) = \max\!\left(\frac{1}{Re_0},\; \tilde{\nu}_{\text{floor}}\right) + \tilde{\nu}_t(\boldsymbol{\xi})$$
     Stage 4 runs with `nu_floor = 0.0`, preserving exact Chen & Xu RANS physics at convergence.
  2. **Align `delta_frame` with `delta_wall`:** Change `delta_frame: float = 0.12` in `RunConfig` (matching `delta_wall = 0.12`) so the imposed inlet velocity profile tapers at the exact same rate as `FluidMask` near the window frame, eliminating the $2.4\times$ raw network velocity overshoot and improving `A5_wall_slope`.

---

### Recommendation 5: Single-Window Basis Vectors, Stage Rebalancing & Memory-Neutral Interior Density (`A6` $> 0.85$)

* **Target:** `sample_parameters()`, `plan_stages()`, `RunConfig`, and `main()`.
* **Concrete Changes:**
  1. **Single-Window Basis Vectors in `sample_parameters`:** Inside the sparse stratum (`n_sparse >= 2` when `batch_mu = 8`), make the first sparse row activate **exactly one** randomly chosen window $k \in \{0..5\}$ ($\mu_k \sim \mathcal{U}[0.3, 1.0]$, $\mu_{j \neq k} = 0$) and the remaining sparse rows activate $2\text{–}3$ windows. This directly trains the single-window jet responses measured by `A6`.
  2. **Rebalance the 30,000-Step Budget Toward Stage 4:** Shift stage lengths in `RunConfig` from `8k / 4k / 5k / 13k` (`43%` parametric) to **`5k / 3k / 4k / 18k`** (`60%` parametric), giving the 6D $\boldsymbol{\mu}$ sweep $5,000$ more iterations while keeping total wall-clock time unchanged (~34 h on MPS).
  3. **Stage 4 Learning-Rate Warmup:** Add a 500-step linear LR warmup (`0.2 * stage.lr -> stage.lr`) at the start of Stage 4 so switching from fixed $\boldsymbol{\mu} = 0.5\,\mathbf{1}$ to 6D $\boldsymbol{\mu} \in [0,1]^6$ does not shock early momentum weights.
  4. **Memory-Neutral Interior Point Increase:** Increase `points_interior` from `4800` (`interior_chunks = 4`) to **`7200`** (`interior_chunks = 6`). Each chunk remains `1,200` points (preserving the ~14 GB MPS peak VRAM ceiling) while giving 50% denser interior PDE coverage per step.

---

### Recommendation 6: Wire Persistent-Pool RAR in Stage 4 & Archive Historical Audits

* **Target:** `main()` and `_write_audit()`.
* **Concrete Changes:**
  1. **Persistent-Pool RAR:** In Stage 4 (`stage.parameterised == True`), maintain a persistent spatial interior cloud `persistent_pool` of `24,000` points (drawn from `sample_interior`), sample each step's `7,200` interior points from `persistent_pool`, and every `2,500` steps call `refine_by_residual()` to replace `25%` of `persistent_pool` with top-residual points from `rar_pool = 100_000` candidates scored on `|R_cont| + |R_mom|` averaged over `4` random $\boldsymbol{\mu}$ vectors.
  2. **Preserve Audit History:** Update `_write_audit()` to save both `run_dir / "audit.json"` (latest) and `run_dir / f"audit_{iteration:06d}.json"` (historical archive) so intermediate runs can be compared directly.

---

## 3. Summary of Modified `RunConfig` Defaults

| Parameter | Current (`rans_train_4.py`) | Recommended | Purpose |
| :--- | :--- | :--- | :--- |
| `delta_frame` | `0.05` | `0.12` | Matches `delta_wall = 0.12`, eliminating border velocity overshoot (`A5`) |
| `points_interior` | `4800` | `7200` | +50% interior PDE density (`A4`) |
| `interior_chunks` | `4` | `6` | Keeps chunk size at `1,200` pts (~14 GB MPS peak VRAM) |
| `stage1_w1 / w2` | `8_000 / 4_000` | `5_000 / 3_000` | Faster coarse spin-up with viscosity continuation |
| `stage2_w3` | `5_000` | `4_000` | Fine transient transition |
| `stage3` | `13_000` | `18_000` | +5,000 steps for 6D parametric generalization (`A6`, `A8`) |
| `rar_every` | `20_000` (unused) | `2_500` | Active Stage 4 residual refinement on persistent interior pool |

---

## 4. Verification Tests to Add Before Launching

Before starting the 30,000-step run, add these three unit tests to `tests/test_rans_physics.py`:

1. **`test_quiescent_gate_enforces_exact_zero_at_mu_zero`:** Verify that for a randomly initialized `ModifiedFourierNet` with non-zero biases and weights, `evaluate(..., mu=0)` yields `uvw.abs().max() == 0.0` identically, while `mu = [0.5, 0, 0, 0, 0, 0]` preserves `> 0.9999` of the spatial mask.
2. **`test_slab_flux_residual_vanishes_for_uniform_plug_flow`:** Construct a synthetic constant velocity field $\tilde{\mathbf{u}} = [0, -\tilde{v}_0, 0]$ where $\tilde{A}_{\text{sec},s}\,\tilde{v}_0 = \tilde{Q}_{\text{in}}$, and assert `slab_flux_residual` is `< 1e-12` across all 4 $y$-slabs.
3. **`test_loss_balancer_respects_conservation_floors`:** Feed rapidly decaying `continuity` and `flux` losses alongside stagnating boundary losses into `LossBalancer` for 50 steps and assert `weights["continuity"] >= 5.0` and `weights["flux"] >= 3.0`.