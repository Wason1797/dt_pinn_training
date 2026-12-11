# Training Time-Dependent Physics-Informed Neural Networks (PINNs)

Training a time-dependent Physics-Informed Neural Network (PINN) involves learning a continuous function \(u(\mathbf{x}, t)\) that satisfies a time-dependent partial differential equation (PDE), initial conditions, and boundary conditions without requiring a spatial mesh.

---

## Core Training Recommendations

### 1. Set Up Inputs and Architecture
* **Inputs:** Feed spatial coordinates \(\mathbf{x}\) and time \(t\) directly into the neural network.
* **Outputs:** Predict the physical state variables (e.g., temperature, velocity components, pressure).
* **Architecture Choice:** A standard multilayer perceptron (MLP) with smooth activation functions (such as `tanh` or `gelu`) works well for basic problems. For complex dynamics, architectures like Time-Induced Neural Networks (TINNs) parameterize network weights as a function of time so spatial features can evolve without forcing a single static set of weights to represent all dynamics simultaneously.

### 2. Compute Derivatives via Automatic Differentiation
* Use automatic differentiation (`autograd`) to compute temporal derivatives (\(\frac{\partial u}{\partial t}\)) and spatial derivatives (\(\frac{\partial u}{\partial \mathbf{x}}\), \(\frac{\partial^2 u}{\partial \mathbf{x}^2}\)) directly from the network outputs with respect to the input coordinates.
* Substitute those derivatives into the governing PDE (e.g., \(\frac{\partial u}{\partial t} - \alpha \frac{\partial^2 u}{\partial x^2} = 0\) or the time-dependent incompressible Navier-Stokes equations) to form the PDE residual.

### 3. Build a Composite Loss Function
Minimize a weighted sum of loss terms evaluated on sampled points across the space-time domain:
* **PDE Residual Loss (\(\mathcal{L}_{\text{PDE}}\)):** Mean squared error of the differential equation residual evaluated at interior space-time collocation points.
* **Initial Condition Loss (\(\mathcal{L}_{\text{IC}}\)):** Discrepancy between the network prediction at \(t = 0\) (and initial time derivatives if required, such as initial velocity) and the known initial state across spatial points.
* **Boundary Condition Loss (\(\mathcal{L}_{\text{BC}}\)):** Discrepancy along spatial boundaries across time intervals (plus an optional measurement/data loss \(\mathcal{L}_{\text{data}}\) when performing data assimilation or inverse problems).

### 4. Train with Time-Aware Strategies
Standard all-at-once space-time training often fails on long time horizons, sharp moving fronts, or nonlinear/chaotic systems. Use the following techniques to improve convergence:
* **Time Marching / Sequential Windows:** Divide the total simulation horizon into consecutive time intervals. Train a sub-network on one window and use its converged prediction at \(t_{\text{end}}\) to initialize and constrain the next window.
* **Causal Loss Weighting:** Weight PDE residuals dynamically across time bins so that later time steps are penalized only after earlier time steps and initial conditions have converged.
* **Time Decomposition / Parareal Methods:** Split long time domains into smaller chunks that can be solved and refined iteratively in parallel.
* **Two-Stage Optimizer Progression:** Begin training with **Adam** for broad exploration of the loss landscape, then switch to **L-BFGS** (or another quasi-Newton/second-order optimizer) for fine-grained residual convergence.

---

## PyTorch + NVIDIA PhysicsNeMo Pseudocode

Below is a consolidated pseudocode workflow combining **PyTorch** and **NVIDIA PhysicsNeMo** (`physicsnemo.sym`), demonstrating symbolic PDE definition, sequential time-marching windows, causal loss weighting, and Adam-to-L-BFGS optimization.

```python
import torch
from sympy import Symbol, Function, Number
from physicsnemo.sym.eq.pde import PDE
from physicsnemo.sym.eq.phy_informer import PhysicsInformer

# =====================================================================
# 1. DEFINE SYMBOLIC PDE (PhysicsNeMo Sym)
# =====================================================================
class TransientHeat1D(PDE):
    def __init__(self, alpha=0.01):
        x, t = Symbol("x"), Symbol("t")
        u = Function("u")(x, t)
        self.equations = {"heat_eq": u.diff(t) - Number(alpha) * u.diff(x, 2)}

pde = TransientHeat1D(alpha=0.01)

# =====================================================================
# 2. DEFINE NETWORK & PHYSICS INFORMER (PyTorch + PhysicsNeMo)
# =====================================================================
# Standard PyTorch MLP taking [x, t] -> [u]
model = build_pytorch_mlp(in_features=2, out_features=1, activation="tanh").cuda()

# PhysicsInformer automatically computes symbolic derivatives via autograd
informer = PhysicsInformer(
    required_outputs=["heat_eq"],
    equations=pde,
    grad_method="autodiff",
    device="cuda",
)

# =====================================================================
# 3. STRATEGY A: TIME MARCHING (Sequential Time Windows)
# =====================================================================
time_windows = [(0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.0)]
current_ic_fn = initial_condition_t0  # Known analytical or sensor IC at t = 0

for window_idx, (t_start, t_end) in enumerate(time_windows):
    # Clone/re-init model weights for the new window (transfer learning)
    window_model = copy_or_init_model(model)

    # Sample domain points for this window:
    # - Interior space-time points (sorted by time for Strategy B)
    # - Initial condition points at t = t_start
    # - Boundary condition points along x_min, x_max for t in [t_start, t_end]
    x_int, t_int = sample_interior_sorted_by_time(t_start, t_end, n_time_bins=20)
    x_ic, t_ic = sample_initial(t_start)
    x_bc, t_bc = sample_boundary(t_start, t_end)

    # =================================================================
    # 4. LOSS FUNCTION WITH STRATEGY B: CAUSAL WEIGHTING
    # =================================================================
    def compute_total_loss():
        # --- Initial Condition Loss ---
        u_ic_pred = window_model(torch.cat([x_ic, t_ic], dim=-1))
        u_ic_target = current_ic_fn(x_ic)
        loss_ic = torch.mean((u_ic_pred - u_ic_target) ** 2)

        # --- Boundary Condition Loss ---
        u_bc_pred = window_model(torch.cat([x_bc, t_bc], dim=-1))
        loss_bc = torch.mean((u_bc_pred - bc_target(x_bc, t_bc)) ** 2)

        # --- PDE Residual via PhysicsInformer ---
        # Inputs must have requires_grad=True for autograd
        coords = {"x": x_int.requires_grad_(True), "t": t_int.requires_grad_(True)}
        u_int = window_model(torch.cat([coords["x"], coords["t"]], dim=-1))
        residuals = informer.forward({"u": u_int, **coords})
        
        # Reshape residual into [n_time_bins, n_spatial_pts]
        res_sq = (residuals["heat_eq"] ** 2).view(20, -1)
        loss_per_time_bin = torch.mean(res_sq, dim=1)  # Shape: [20]

        # Causal weights: penalize later times only AFTER earlier times converge
        # w_i = exp(-epsilon * sum_{k < i} L_k)
        epsilon = 10.0
        cumulative_loss = torch.cumsum(loss_per_time_bin.detach(), dim=0) - loss_per_time_bin.detach()
        causal_weights = torch.exp(-epsilon * cumulative_loss)
        loss_pde = torch.mean(causal_weights * loss_per_time_bin)

        return 10.0 * loss_ic + 10.0 * loss_bc + 1.0 * loss_pde

    # =================================================================
    # 5. STRATEGY C: TWO-STAGE OPTIMIZER (Adam -> L-BFGS)
    # =================================================================
    # Stage 1: Broad exploration with Adam
    adam = torch.optim.Adam(window_model.parameters(), lr=1e-3)
    for step in range(5000):
        adam.zero_grad()
        loss = compute_total_loss()
        loss.backward()
        adam.step()

    # Stage 2: Tight residual convergence with L-BFGS
    lbfgs = torch.optim.LBFGS(window_model.parameters(), max_iter=1000, line_search_fn="strong_wolfe")
    def closure():
        lbfgs.zero_grad()
        loss = compute_total_loss()
        loss.backward()
        return loss
    lbfgs.step(closure)

    # Freeze trained window_model to serve as the IC generator for the next window
    window_model.eval()
    current_ic_fn = lambda x, m=window_model, t=t_end: m(
        torch.cat([x, torch.full_like(x, t)], dim=-1)
    ).detach()
```

---

## Component Summary

* **`PhysicsInformer`:** Bridges symbolic `SymPy` equations with PyTorch tensors so high-order partial derivatives are computed automatically without manually chaining `torch.autograd.grad` calls.
* **Sequential Time Marching (`time_windows`):** Breaks a long simulation horizon into smaller sub-intervals, passing the converged prediction at $t_{\text{end}}$ as the frozen initial condition for the next window.
* **Causal Weighting (`causal_weights`):** Prevents the optimizer from driving down PDE residuals at late times before early dynamics and initial conditions are accurately resolved.
* **Two-Stage Optimization (`Adam` $\rightarrow$ `L-BFGS`):** Uses Adam to escape poor initializations, then switches to quasi-Newton L-BFGS to achieve tighter PDE residual convergence.

