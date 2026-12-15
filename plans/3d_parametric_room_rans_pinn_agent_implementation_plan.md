# Agent Implementation Specification: 3D Parametric Room RANS-PINN

## 1. System Overview & Objective

The objective is to build, verify, and train a data-free **3D Physics-Informed Neural Network (PINN)** to simulate incompressible, isothermal turbulent indoor airflow inside a meter-scale room defined by four binary STL files.

Although `Windows.stl` contains **8 physical window geometries**, the **first-most and last-most windows are permanently closed** (treated as solid no-slip walls), leaving **6 active interior windows** as independent velocity inlets. Thus, the trained model acts as a real-time surrogate solver conditioned on **6 independent window inlet velocity parameters**:

$$
\mathbf{U}_{\text{in}} = [U_{\text{in},1}, U_{\text{in},2}, U_{\text{in},3}, U_{\text{in},4}, U_{\text{in},5}, U_{\text{in},6}]^\top \in [0, 5.0]^6 \text{ m/s}
$$

while exhausting air naturally through **2 open doorway outlets**.

To prevent unphysical eddy-viscosity inflation in a data-free regime and avoid 3D GPU memory exhaustion, the implementation combines:

1. **Closed Algebraic Indoor Turbulence:** Chen & Xu (1998) zero-equation RANS eddy-viscosity model.

2. **Botarelli et al. (2025) Architecture & Training Strategies:** 6-layer $\times$ 256-neuron Modified Fourier Network (MFN), Adaptive GELU activations, $L_1$ boundary penalties, ReLoBraLo dynamic loss balancing, multi-resolution time-window spin-up, and fine-tuned parameterized learning.

## 2. Geometry Ingestion & Preprocessing Specification

### 2.1 Input CAD Assets (Units: Meters)

* `RoomVolume.stl`: Closed, watertight 3D fluid domain $\Omega$ ($\approx 15.5\text{ m}$ max horizontal span, $H_{\text{room}} \approx 3.125\text{ m}$ ceiling height).

* `RoomVolume_Walls.stl`: Primary solid no-slip boundaries (floor, ceiling, interior/exterior solid walls).

* `Windows.stl`: **8 disconnected thin 3D solid prisms** representing window openings along the room perimeter.

* `Doors.stl`: **2 disconnected thin 3D solid prisms** representing doorway openings.

### 2.2 Window Partitioning (8 Total $\rightarrow$ 2 Closed End-Windows + 6 Active Inlets)

1. **Connected-Component Splitting & Deterministic Ordering:**
   * Split `Windows.stl` into 8 disconnected sub-meshes (`assert len(raw_windows) == 8`).
   * Compute the centroid $\mathbf{c}_m = (x_{c,m}, y_{c,m}, z_{c,m})$ of each sub-mesh $m \in \{0,\dots,7\}$.
   * Determine the primary horizontal span axis of the window array (via Principal Component Analysis / largest coordinate variance across the 8 centroids, or lexicographical sorting along the dominant room axis $(x_c, y_c, z_c)$) and sort the 8 sub-meshes monotonically from one end of the room to the other:
     $$
     \mathcal{W}_{\text{sorted}} = [W_0^{\text{raw}},\; W_1^{\text{raw}},\; W_2^{\text{raw}},\; W_3^{\text{raw}},\; W_4^{\text{raw}},\; W_5^{\text{raw}},\; W_6^{\text{raw}},\; W_7^{\text{raw}}]
     $$
   * **Permanently Closed End-Windows:** Designate the first-most window $W_0^{\text{raw}}$ and last-most window $W_7^{\text{raw}}$ as permanently closed solid surfaces:
     $$
     \mathcal{W}_{\text{closed}} = \{W_0^{\text{raw}}, \; W_7^{\text{raw}}\}
     $$
   * **6 Active Parameterized Inlets:** Map the middle 6 windows $W_1^{\text{raw}}, \dots, W_6^{\text{raw}}$ one-to-one to parameter index $k \in \{1, \dots, 6\}$:
     $$
     W_k^{\text{active}} = W_k^{\text{raw}} \quad \text{for } k \in \{1, 2, 3, 4, 5, 6\}
     $$
   * Split `Doors.stl` into 2 sub-meshes $\{D_j\}_{j=1}^2$ (`assert len(raw_doors) == 2`) sorted deterministically by centroid.

2. **Fluid-Interface Filtering & Unified Solid Wall Assembly:**
   * Both `Windows.stl` and `Doors.stl` contain exterior faces and prism-thickness rim triangles. For every sub-mesh, retain only triangles whose centroids lie within distance $\epsilon_{\text{face}} = 0.01\text{ m}$ of `RoomVolume.stl` and whose surface area exceeds rim-sliver thresholds.
   * This yields:
     * **6 Active Window Inlet Patches:** $\{\Gamma_{\text{win},k}\}_{k=1}^6$ (from $W_1^{\text{raw}} \dots W_6^{\text{raw}}$).
     * **2 Closed End-Window Wall Patches:** $\Gamma_{\text{win,closed}} = \Gamma_{\text{win},0}^{\text{closed}} \cup \Gamma_{\text{win},7}^{\text{closed}}$ (from $W_0^{\text{raw}}$ and $W_7^{\text{raw}}$).
     * **2 Active Doorway Outlet Patches:** $\{\Gamma_{\text{door},j}\}_{j=1}^2$.
   * **Unified Solid No-Slip Boundary ($\Gamma_{\text{solid}}$):** Concatenate `RoomVolume_Walls.stl` with the fluid-facing patches of the two closed end-windows so there are no gaps or leaks in the room's no-slip envelope:
     $$
     \Gamma_{\text{solid}} = \Gamma_{\text{RoomVolume\_Walls}} \cup \Gamma_{\text{win},0}^{\text{closed}} \cup \Gamma_{\text{win},7}^{\text{closed}}
     $$

3. **Strict Normal Orientation on Active Openings:**

   * For each active window triangle on $\Gamma_{\text{win},k}$ ($k \in \{1,\dots,6\}$), test point $\mathbf{x}_{\text{test}} = \mathbf{x}_{\text{centroid}} + 0.01\hat{\mathbf{n}}$. Enforce $\mathbf{x}_{\text{test}} \in \Omega$ so $\hat{\mathbf{n}}_{\text{in},k}$ points strictly **into** the room.

   * For each door triangle on $\Gamma_{\text{door},j}$ ($j \in \{1, 2\}$), enforce $\mathbf{x}_{\text{test}} \notin \Omega$ so $\hat{\mathbf{n}}_{\text{out},j}$ points strictly **out of** the room.

4. **Window Frame Taper Weight** $w_{\text{frame},k}(\mathbf{x})$**:** Extract the boundary perimeter polyline $\partial\Gamma_{\text{win},k}$ of each of the 6 active window patches. For any point $\mathbf{x} \in \Gamma_{\text{win},k}$, define distance $d_{\text{edge},k}(\mathbf{x}) = \min_{\mathbf{y} \in \partial\Gamma_{\text{win},k}} \Vert{}\mathbf{x} - \mathbf{y}\Vert{}_2$ and smooth taper:

   $$
   w_{\text{frame},k}(\mathbf{x}) = \tanh\!\left(\frac{d_{\text{edge},k}(\mathbf{x})}{\delta_{\text{frame}}}\right), \quad \delta_{\text{frame}} = 0.05\text{ m}
   $$

   Retain $w_{\text{frame},k}$ so $\mathbf{u}$ transitions $C^\infty$-smoothly to $\mathbf{0}$ where $\Gamma_{\text{win},k}$ meets $\Gamma_{\text{solid}}$.

### 2.3 Precomputed 3D Wall-Distance Field & Hard Damping Mask

Never run ray/triangle proximity queries inside the autograd training loop.

1. Define a uniform 3D Cartesian grid of resolution $160 \times 160 \times 64$ padded by $5\%$ around the bounding box of `RoomVolume.stl`.

2. Compute exact unsigned distance $d_{\text{wall}}(\mathbf{x}) = \min_{\mathbf{y} \in \Gamma_{\text{solid}}} \Vert{}\mathbf{x} - \mathbf{y}\Vert{}_2$ **against the unified solid mesh $\Gamma_{\text{solid}}$** (which **includes** `RoomVolume_Walls.stl` plus closed windows $W_0^{\text{raw}}$ and $W_7^{\text{raw}}$, and **excludes** the 6 active windows $\Gamma_{\text{win},1..6}$ and 2 doors $\Gamma_{\text{door},1..2}$).

3. During training, query $d_{\text{wall}}(\tilde{\mathbf{x}})$ via differentiable trilinear interpolation (`grid_sample` with `align_corners=True`) so spatial derivatives $\tilde{\nabla}\ell(\tilde{\mathbf{x}})$ propagate cleanly through automatic differentiation. *(Note: Pre-smooth the distance grid with a light 3D Gaussian kernel* $\sigma_{\text{grid}} = 1\text{ voxel}$ * while clamping $d_{\text{wall}} = 0$ on $\Gamma_{\text{solid}}$ so second derivatives* $\tilde{\nabla}^2 \ell(\tilde{\mathbf{x}})$ *do not exhibit piecewise-linear voxel kinks!)*

4. Define the dimensionless hard no-slip wall mask:

   $$
   \ell(\tilde{\mathbf{x}}) = \tanh\!\left(\frac{d_{\text{wall}}(\tilde{\mathbf{x}})}{\delta_{\text{wall}}}\right), \quad \delta_{\text{wall}} = 0.12\text{ m}
   $$

   Because $W_0^{\text{raw}}$ and $W_7^{\text{raw}}$ belong to $\Gamma_{\text{solid}}$, $d_{\text{wall}}(\tilde{\mathbf{x}}) = 0 \implies \ell(\tilde{\mathbf{x}}) = 0 \implies \tilde{\mathbf{u}}_\theta \equiv \mathbf{0}$ is enforced **identically as a hard constraint** on both closed end-windows without needing extra soft loss terms.

## 3. Non-Dimensionalization & Governing Equations

### 3.1 Reference Scales & Dimensionless Variables

Let $[\mathbf{x}_{\min}, \mathbf{x}_{\max}]$ be the bounding box of $\Omega$, with center $\mathbf{x}_c = \frac{1}{2}(\mathbf{x}_{\min} + \mathbf{x}_{\max})$ and reference half-span:

$$
L_{\text{ref}} = \frac{1}{2} \max(x_{\max}-x_{\min},\; y_{\max}-y_{\min},\; z_{\max}-z_{\min}) \approx 7.75\text{ m}
$$

Let $A_{\text{win},k} = \int_{\Gamma_{\text{win},k}} dA$ for the **6 active windows** ($k \in \{1,\dots,6\}$) and $A_{\text{out}} = A_{\text{door},1} + A_{\text{door},2}$. *(Exclude the two closed end-windows from the inflow area sum!)* When all 6 active windows blow at $U_{\max} = 5.0\text{ m/s}$, mass conservation forces mean doorway exit speeds to scale with the active window-to-door area ratio:

$$
U_{\text{ref}} = U_{\max} \cdot \max\!\left(1.0,\; \frac{\sum_{k=1}^6 A_{\text{win},k}}{A_{\text{door},1} + A_{\text{door},2}}\right)
$$

Using air at $20^\circ\text{C}$ ($\rho = 1.204\text{ kg/m}^3$, $\nu = 1.51 \times 10^{-5}\text{ m}^2/\text{s}$), define all dimensionless quantities (denoted with tildes):

$$
\tilde{\mathbf{x}} = \frac{\mathbf{x} - \mathbf{x}_c}{L_{\text{ref}}} \in [-1, 1]^3, \qquad \tilde{t} = \frac{t \, U_{\text{ref}}}{L_{\text{ref}}}, \qquad \tilde{\mathbf{u}} = \frac{\mathbf{u}}{U_{\text{ref}}}, \qquad \tilde{p} = \frac{p - p_{\text{atm}}}{\rho U_{\text{ref}}^2}
$$

$$
\tilde{\mu}_k = \frac{U_{\text{in},k}}{U_{\max}} \in [0, 1] \quad (k = 1,\dots,6), \qquad Re_0 = \frac{U_{\text{ref}} L_{\text{ref}}}{\nu}
$$

Within any sequential transient time window $m \in \{1, 2, 3\}$ covering $\tilde{t} \in [\tilde{t}_{m-1}, \tilde{t}_m]$ of duration $\Delta\tilde{t}_m = \tilde{t}_m - \tilde{t}_{m-1}$, map local normalized window time to $\tau \in [0, 1]$:

$$
\tau = \frac{\tilde{t} - \tilde{t}_{m-1}}{\Delta\tilde{t}_m} \in [0, 1] \implies \frac{\partial}{\partial \tilde{t}} = \frac{1}{\Delta\tilde{t}_m}\frac{\partial}{\partial \tau}
$$

### 3.2 Closed Algebraic Indoor RANS Formulation

Define the 10-dimensional network input vector (3 spatial + 1 local time + 6 active middle-window speed parameters):

$$
\boldsymbol{\xi} = \big[\tilde{x},\; \tilde{y},\; \tilde{z},\; \tau,\; \tilde{\mu}_1,\; \tilde{\mu}_2,\; \tilde{\mu}_3,\; \tilde{\mu}_4,\; \tilde{\mu}_5,\; \tilde{\mu}_6\big]^\top \in [-1,1]^3 \times [0,1]^7
$$

The network outputs raw fields $\hat{\mathbf{u}}_\theta(\boldsymbol{\xi}) \in \mathbb{R}^3$ and $\tilde{p}_\theta(\boldsymbol{\xi}) \in \mathbb{R}$. Apply the hard no-slip wall mask (which zeroes velocity on `RoomVolume_Walls.stl` and closed windows $W_0^{\text{raw}}, W_7^{\text{raw}}$):

$$
\tilde{\mathbf{u}}_\theta(\boldsymbol{\xi}) = \ell(\tilde{\mathbf{x}})\,\hat{\mathbf{u}}_\theta(\boldsymbol{\xi}) = [\tilde{u}_1, \tilde{u}_2, \tilde{u}_3]^\top
$$

Define the dimensionless **Chen & Xu (1998)** zero-equation indoor eddy viscosity $\tilde{\nu}_t$ and effective viscosity $\tilde{\nu}_{\text{eff}}$:

$$
l_m(\tilde{\mathbf{x}}) = \frac{H_{\text{room}}}{10} \cdot \tanh\!\left(\frac{\kappa \, d_{\text{wall}}(\tilde{\mathbf{x}})}{H_{\text{room}} / 10}\right), \quad \kappa = 0.41
$$

*(Note: Replacing* $\min(\kappa d_{\text{wall}}, 0.1 H_{\text{room}})$ *with this smooth* $C^\infty$ *hyperbolic-tangent saturation eliminates gradient discontinuities in* $\tilde{\nabla}\tilde{\nu}_{\text{eff}}$ *at* $d_{\text{wall}} = 0.1 H_{\text{room}} / \kappa$*, and ensures $\tilde{\nu}_t = 0$ on both closed end-windows as well as solid walls.)*

$$
\tilde{\nu}_t(\boldsymbol{\xi}) = 0.03874 \, \sqrt{\tilde{u}_1^2 + \tilde{u}_2^2 + \tilde{u}_3^2 + \varepsilon_u^2} \, \left(\frac{l_m(\tilde{\mathbf{x}})}{L_{\text{ref}}}\right), \quad \varepsilon_u = 10^{-3}
$$

$$
\tilde{\nu}_{\text{eff}}(\boldsymbol{\xi}) = \frac{1}{Re_0} + \tilde{\nu}_t(\boldsymbol{\xi}) + \tilde{\nu}_{\text{art}}
$$

where $\tilde{\nu}_{\text{art}} \ge 0$ is an optional curriculum continuation floor that equals $0$ in final physics evaluation.

Define the dimensionless symmetric strain-rate tensor $\tilde{S}_{ij}$ ($i, j \in \{1, 2, 3\}$):

$$
\tilde{S}_{ij} = \frac{1}{2}\left(\frac{\partial \tilde{u}_i}{\partial \tilde{x}_j} + \frac{\partial \tilde{u}_j}{\partial \tilde{x}_i}\right)
$$

## 4. Exact Mathematical Residuals & Loss Function

Using Einstein summation over repeated spatial indices $j \in \{1, 2, 3\}$, the agent must implement the following exact residuals:

### 4.1 Interior PDE Residuals ($\tilde{\mathbf{x}} \in \Omega$)

1. **Continuity (Incompressibility) Residual (**$R_{\text{cont}} \in \mathbb{R}$**):**

   $$
   R_{\text{cont}}(\boldsymbol{\xi}) = \frac{\partial \tilde{u}_1}{\partial \tilde{x}_1} + \frac{\partial \tilde{u}_2}{\partial \tilde{x}_2} + \frac{\partial \tilde{u}_3}{\partial \tilde{x}_3}
   $$

2. **3D RANS Momentum Residual Vector (**$\mathbf{R}_{\text{mom}} = [R_{\text{mom},1}, R_{\text{mom},2}, R_{\text{mom},3}]^\top \in \mathbb{R}^3$**):**
   Expanding $\tilde{\nabla}\cdot(2\tilde{\nu}_{\text{eff}}\tilde{\mathbf{S}})$ via the product rule avoids nested vector-valued reverse-mode graph bloat when combined with analytic/JVP Laplacians:

   $$
   R_{\text{mom},i}(\boldsymbol{\xi}) = \alpha_{\text{trans}} \frac{1}{\Delta\tilde{t}_m}\frac{\partial \tilde{u}_i}{\partial \tau} + \tilde{u}_j \frac{\partial \tilde{u}_i}{\partial \tilde{x}_j} + \frac{\partial \tilde{p}}{\partial \tilde{x}_i} - 2 \frac{\partial \tilde{\nu}_{\text{eff}}}{\partial \tilde{x}_j} \tilde{S}_{ij} - \tilde{\nu}_{\text{eff}} \left(\frac{\partial^2 \tilde{u}_i}{\partial \tilde{x}_j \partial \tilde{x}_j} + \frac{\partial R_{\text{cont}}}{\partial \tilde{x}_i}\right)
   $$

   * During **transient spin-up windows** (Stages 1–2): $\alpha_{\text{trans}} = 1$.

   * During **steady-state parameterized sweep** (Stage 3): $\alpha_{\text{trans}} = 0$ and $\tau \equiv 1$.
     *(Crucial Implementation Detail: Retain* $\frac{\partial R_{\text{cont}}}{\partial \tilde{x}_i}$ *explicitly inside the viscous divergence! Dropping it assumes* $R_{\text{cont}} \equiv 0$ *identically, which is false prior to convergence and corrupts variable-viscosity stress balance.)*

### 4.2 Boundary, Initial, and Global Conservation Residuals

3. **6 Active Middle-Window Dirichlet Inlet Residuals (**$\mathbf{R}_{\text{win},k} \in \mathbb{R}^3$ **on** $\Gamma_{\text{win},k}$**,** $k \in \{1,\dots,6\}$**):**

   $$
   \tilde{\mathbf{u}}_{\text{target},k}(\mathbf{x}, \tilde{\mu}_k) = \left(\frac{U_{\max}}{U_{\text{ref}}}\right) \tilde{\mu}_k \, w_{\text{frame},k}(\mathbf{x}) \, \hat{\mathbf{n}}_{\text{in},k}(\mathbf{x})
   $$

   $$
   \mathbf{R}_{\text{win},k}(\boldsymbol{\xi}) = \tilde{\mathbf{u}}_\theta(\boldsymbol{\xi}) - \tilde{\mathbf{u}}_{\text{target},k}(\mathbf{x}, \tilde{\mu}_k)
   $$

   *(Note: Closed end-windows $W_0^{\text{raw}}$ and $W_7^{\text{raw}}$ are NOT included here; they satisfy $\tilde{\mathbf{u}}_\theta = \mathbf{0}$ identically via $\ell(\tilde{\mathbf{x}}) = 0$ on $\Gamma_{\text{solid}}$.)*

4. **2-Door Backflow-Stabilized Traction Outlet Residuals (**$\mathbf{R}_{\text{door},j} \in \mathbb{R}^3$ **on** $\Gamma_{\text{door},j}$**,** $j \in \{1, 2\}$**):**
   Following Dong et al. (2014) open-boundary stabilization so cross-room vortices grazing a doorway cannot trigger kinetic-energy blow-up during reverse inflow ($\tilde{\mathbf{u}}\cdot\hat{\mathbf{n}}_{\text{out},j} < 0$):

   $$
   \Theta_0(s) = \frac{1}{2}\left(1 - \tanh\!\left(\frac{s}{\delta_{\text{bf}}}\right)\right), \quad \delta_{\text{bf}} = 0.02 \quad (\text{smooth indicator of } s < 0)
   $$

   $$
   R_{\text{door},j,i}(\boldsymbol{\xi}) = -\tilde{p}\,\hat{n}_{\text{out},j,i} + 2\tilde{\nu}_{\text{eff}}\,\tilde{S}_{ik}\,\hat{n}_{\text{out},j,k} - \frac{1}{2}\Theta_0\!\big(\tilde{\mathbf{u}}\cdot\hat{\mathbf{n}}_{\text{out},j}\big)\|\tilde{\mathbf{u}}\|_2^2\,\hat{n}_{\text{out},j,i}
   $$

   *(Notice that setting traction against* $\tilde{p}_{\text{ext}} = 0$ *uniquely fixes the global pressure gauge without over-constraining the unknown mass-flow split between Door 1 and Door 2.)*

5. **Window-to-Window Initial Condition Residual (**$\mathbf{R}_{\text{IC}} \in \mathbb{R}^3$ **at** $\tau = 0$ **in Stages 1–2):**

   * Window 1 ($m=1$): Quiescent room $\tilde{\mathbf{u}}_{\text{prev}}(\tilde{\mathbf{x}}) = \mathbf{0}$ paired with temporal inlet ramp $g(\tau) = \tanh(5\tau)$ multiplying $\tilde{\mathbf{u}}_{\text{target},k}$ in Window 1 so $\tau=0$ has zero BC-IC compatibility shock.

   * Windows $m \in \{2, 3\}$: $\tilde{\mathbf{u}}_{\text{prev}}(\tilde{\mathbf{x}}) = \text{stop\_grad}\big(\tilde{\mathbf{u}}_{\theta^{(m-1)}}(\tilde{x}, \tilde{y}, \tilde{z}, \tau=1, \tilde{\boldsymbol{\mu}})\big)$.

     $$
     \mathbf{R}_{\text{IC}}(\tilde{\mathbf{x}}, \tilde{\boldsymbol{\mu}}) = \tilde{\mathbf{u}}_\theta(\tilde{x}, \tilde{y}, \tilde{z}, \tau=0, \tilde{\boldsymbol{\mu}}) - \tilde{\mathbf{u}}_{\text{prev}}(\tilde{\mathbf{x}}, \tilde{\boldsymbol{\mu}})
     $$

6. **Global Volumetric Mass-Flux Balance Residual (**$R_{\text{flux}} \in \mathbb{R}$ **per parameter vector** $\tilde{\boldsymbol{\mu}}$**):**
   Define dimensionless patch areas $\tilde{A}_{\text{win},k} = A_{\text{win},k} / L_{\text{ref}}^2$ ($k \in \{1,\dots,6\}$ active middle windows only) and $\tilde{A}_{\text{door},j} = A_{\text{door},j} / L_{\text{ref}}^2$ ($j \in \{1, 2\}$). Approximating surface integrals via Monte Carlo batch means over $N_{\text{win},k}$ and $N_{\text{door},j}$ points sharing the same $\tilde{\boldsymbol{\mu}}$:

   $$
   R_{\text{flux}}(\tilde{\boldsymbol{\mu}}) = \sum_{k=1}^6 \frac{\tilde{A}_{\text{win},k}}{N_{\text{win},k}} \sum_{p=1}^{N_{\text{win},k}} \big(\tilde{\mathbf{u}}_\theta(\boldsymbol{\xi}_{k,p}) \cdot \hat{\mathbf{n}}_{\text{in},k,p}\big) - \sum_{j=1}^2 \frac{\tilde{A}_{\text{door},j}}{N_{\text{door},j}} \sum_{q=1}^{N_{\text{door},j}} \big(\tilde{\mathbf{u}}_\theta(\boldsymbol{\xi}_{j,q}) \cdot \hat{\mathbf{n}}_{\text{out},j,q}\big)
   $$

### 4.3 Scalar Sub-Losses & ReLoBraLo Aggregation

Following Botarelli et al. (2025), use $L_1$ norms on boundary/initial conditions (preventing sharp window-corner outliers from destabilizing gradients) and $L_2$ mean-square norms on interior differential/integral conservation laws:

* $\mathcal{L}_{\text{mom},i} = \frac{1}{N_{\Omega}} \sum_{n=1}^{N_{\Omega}} \big\vert{}R_{\text{mom},i}(\boldsymbol{\xi}_n)\big\vert{}^2 \quad (i = 1, 2, 3)$

* $\mathcal{L}_{\text{cont}} = \frac{1}{N_{\Omega}} \sum_{n=1}^{N_{\Omega}} \big\vert{}R_{\text{cont}}(\boldsymbol{\xi}_n)\big\vert{}^2$

* $\mathcal{L}_{\text{win}} = \frac{1}{6} \sum_{k=1}^6 \frac{1}{N_{\text{win},k}} \sum_{p=1}^{N_{\text{win},k}} \big\Vert{}\mathbf{R}_{\text{win},k}(\boldsymbol{\xi}_{k,p})\big\Vert{}_1$

* $\mathcal{L}_{\text{door}} = \frac{1}{2} \sum_{j=1}^2 \frac{1}{N_{\text{door},j}} \sum_{q=1}^{N_{\text{door},j}} \big\Vert{}\mathbf{R}_{\text{door},j}(\boldsymbol{\xi}_{j,q})\big\Vert{}_1$

* $\mathcal{L}_{\text{flux}} = \frac{1}{B_{\mu}} \sum_{b=1}^{B_{\mu}} \big\vert{}R_{\text{flux}}(\tilde{\boldsymbol{\mu}}^{(b)})\big\vert{}^2$ *(averaged over* $B_{\mu}$ *distinct parameter vectors in the step)*

* $\mathcal{L}_{\text{IC}} = \frac{1}{N_{\text{IC}}} \sum_{r=1}^{N_{\text{IC}}} \big\Vert{}\mathbf{R}_{\text{IC}}(\tilde{\mathbf{x}}_r, \tilde{\boldsymbol{\mu}}_r)\big\Vert{}_1$ *(active in Stages 1–2 only)*

Aggregate total loss $\mathcal{L}_{\text{total}} = \sum_{s=1}^K w_s^{(t)} \mathcal{L}_s^{(t)}$ ($K=8$ in Stages 1–2; $K=7$ in Stage 3) where weights $\mathbf{w}^{(t)}$ update every step via **ReLoBraLo** ($\alpha = 0.95$, $\mathbb{E}[\rho] = \beta = 0.99$, temperature $\mathcal{T} = 1.0$).

## 5. Network Architecture Specification (Botarelli et al., 2025)

Implement the **Modified Fourier Network (MFN)** from Appendix A (`Eqs. A2–A3`) of Botarelli et al. (2025):

1. **Input Dimension:** $n_0 = 10$ for $\boldsymbol{\xi} = [\tilde{x}, \tilde{y}, \tilde{z}, \tau, \tilde{\mu}_1, \dots, \tilde{\mu}_6]^\top$. *(Because $W_0^{\text{raw}}$ and $W_7^{\text{raw}}$ are always closed, they do not consume input dimensions.)*

2. **Trainable Fourier Encoding Layer:** Trainable frequency matrix $\mathbf{F} \in \mathbb{R}^{10 \times n_f}$ with $n_f = 64$ (producing $2n_f = 128$ features):

   * Initialize spatial rows $\mathbf{F}_{0:3, :} \sim \mathcal{U}[-3.0, 3.0]$.

   * Initialize temporal and 6-window parameter rows $\mathbf{F}_{3:10, :} \sim \mathcal{U}[-0.5, 0.5]$ so output dependency on $\tilde{\mu}_k$ begins smooth and monotonic.

   * Encoding output: $\boldsymbol{\phi}_E(\boldsymbol{\xi}) = [\sin(2\pi \mathbf{F}^\top \boldsymbol{\xi});\; \cos(2\pi \mathbf{F}^\top \boldsymbol{\xi})]^\top \in \mathbb{R}^{128}$.

3. **Dual Gate Projections:** Two linear projections $T_1, T_2: \mathbb{R}^{128} \to \mathbb{R}^{256}$ activated by independent **Adaptive GELU** modules $\sigma_a(z) = \text{GELU}(a \cdot z)$ (each layer owns a trainable scalar $a$ initialized to $1.0$):

   $$
   \mathbf{g}_1 = \sigma_{a_{T1}}(\mathbf{W}_{T1}\boldsymbol{\phi}_E + \mathbf{b}_{T1}), \qquad \mathbf{g}_2 = \sigma_{a_{T2}}(\mathbf{W}_{T2}\boldsymbol{\phi}_E + \mathbf{b}_{T2})
   $$

4. **6 Hidden Layers** $\times$ **256 Neurons:**

   * Layer $0$: $\mathbf{s}^{(0)} = \sigma_{a_0}(\mathbf{W}^{(0)}\boldsymbol{\phi}_E + \mathbf{b}^{(0)})$, $\quad \mathbf{h}^{(1)} = (1 - \mathbf{s}^{(0)}) \odot \mathbf{g}_1 + \mathbf{s}^{(0)} \odot \mathbf{g}_2$.

   * Layers $k = 1,\dots,5$: $\mathbf{s}^{(k)} = \sigma_{a_k}(\mathbf{W}^{(k)}\mathbf{h}^{(k)} + \mathbf{b}^{(k)})$, $\quad \mathbf{h}^{(k+1)} = (1 - \mathbf{s}^{(k)}) \odot \mathbf{g}_1 + \mathbf{s}^{(k)} \odot \mathbf{g}_2$.

5. **Split Output Heads:**

   * Velocity head: Linear $\mathbb{R}^{256} \to \mathbb{R}^3$ multiplied by wall mask $\ell(\tilde{\mathbf{x}})$.

   * Pressure head: 2-layer MLP branch ($\mathbb{R}^{256} \to \mathbb{R}^{64} \to \mathbb{R}^1$) using **SiLU** activation (matching Table 3 of Botarelli et al., where SiLU achieved the lowest pressure MAE while Adaptive GELU achieved the lowest velocity MAE).

## 6. 4-Stage Training Protocol (10D Space-Time-Parameter Curriculum)

### Sampling Stratification & Parameter Structured Batching

* **Spatial Cloud Stratification:** Maintain a candidate pool of $5 \times 10^5$ interior points inside `RoomVolume.stl`: $45\%$ uniform bulk Sobol points, $30\%$ inside the **6 active inward window-jet cones** ($5\text{ m}$ reach from $\Gamma_{\text{win},1..6}$; do not place jet cones on closed end-windows $W_0^{\text{raw}}, W_7^{\text{raw}}$), $15\%$ inside 2 doorway convergence zones ($3\text{ m}$ radius), and $10\%$ within $15\text{ cm}$ of sharp active window frames and door jamb corners.

* **Structured Parameter Mini-Batching (Critical for** $R_{\text{flux}}$**):** At each training step, sample $B_\mu = 8$ parameter vectors $\{\tilde{\boldsymbol{\mu}}^{(b)}\}_{b=1}^8 \subset [0, 1]^6$ and broadcast each $\tilde{\boldsymbol{\mu}}^{(b)}$ across $N_{\text{spatial}} / B_\mu$ spatial/boundary points. This guarantees every parameter vector $\tilde{\boldsymbol{\mu}}^{(b)}$ is evaluated on all 6 active windows and both doors simultaneously so $R_{\text{flux}}(\tilde{\boldsymbol{\mu}}^{(b)})$ is unbiased.

* **6D Parameter Space Coverage:** Draw $70\%$ of $\tilde{\boldsymbol{\mu}}^{(b)}$ vectors via 6D Sobol / Latin Hypercube sampling in $[0, 1]^6$, $20\%$ from sparse/asymmetric corner regimes (e.g., 1, 2, or 3 active windows open and remaining $\tilde{\mu}_k = 0$), and $10\%$ including the all-closed quiescent anchor $\tilde{\boldsymbol{\mu}} = \mathbf{0}$ (where exact solution $\tilde{\mathbf{u}} = \mathbf{0}, \tilde{p} = 0$ prevents zero-input drift).

### Sequential Multi-Resolution & Fine-Tuning Schedule

* **Stage 1 — Coarse Transient Spin-Up (**$W_1 \to W_2$ **at Baseline Symmetric Flow):**

  * Fix $\tilde{\boldsymbol{\mu}} = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]^\top$ ($2.5\text{ m/s}$ on the 6 active middle windows; $0\text{ m/s}$ hard-masked on end-windows $W_0, W_7$), $\Delta\tilde{t} = 1.0$, $\alpha_{\text{trans}} = 1$, $\tilde{\nu}_{\text{art}} = 0$.

  * **Low Point Budget (**$8,000$ **pts/step):** $4,400$ interior, $1,200$ IC ($\tau=0$), $1,600$ across the 6 active windows, $800$ across the 2 doors.

  * Train Window 1 for $80,000$ steps using Adam ($lr_0 = 10^{-3}$, decay $\gamma = 0.999947$) with smooth temporal inlet ramp $g(\tau) = \tanh(5\tau)$.

  * Initialize Window 2 from Window 1 weights (**Case A inter-window fine-tuning**), set $g(\tau) \equiv 1$, and fine-tune for $40,000$ steps ($lr_0 = 5 \times 10^{-4}$).

* **Stage 2 — High-Resolution Quasi-Steady Window (**$W_3$**):**

  * Initialize Window 3 from Window 2 weights (**Case B multi-resolution**), fix $\tilde{\boldsymbol{\mu}} = 0.5\cdot\mathbf{1}$, $\Delta\tilde{t} = 1.5$.

  * **High Point Budget (**$32,000$ **pts/step):** $19,200$ interior, $3,200$ IC, $6,400$ across the 6 active windows, $3,200$ across the 2 doors.

  * Fine-tune for $50,000$ steps ($lr_0 = 5 \times 10^{-4}$, $\gamma = 0.999947$) until steady-state drift $\Vert{}\tilde{\mathbf{u}}(\tau=1) - \tilde{\mathbf{u}}(\tau=0.8)\Vert{} / \Vert{}\tilde{\mathbf{u}}(\tau=1)\Vert{} < 0.02$.

* **Stage 3 — 6D Parameterized Steady-State Generalization (**Case C + Fine-Tuning**):**

  * Initialize from converged Stage 2 weights, lock $\tau \equiv 1.0$, set $\alpha_{\text{trans}} = 0$, drop $\mathcal{L}_{\text{IC}}$, and unlock full 6D parameter sampling $\tilde{\boldsymbol{\mu}}^{(b)} \in [0, 1]^6$ ($B_\mu = 8$ vectors $\times 4,000$ spatial/BC pts $= 32,000$ pts/step).

  * Train for $120,000$ steps ($lr_0 = 5 \times 10^{-4}$, cosine or exponential decay to $10^{-5}$). Every $20,000$ steps, run **Residual-Based Adaptive Refinement (RAR)** across $10^5$ random $( \tilde{\mathbf{x}}, \tilde{\boldsymbol{\mu}} )$ pairs and replace $15\%$ of bulk points with top-residual samples.

* **Stage 4 — Out-of-Sample CFD Benchmark:**

  * Compare steady PINN predictions against 3 OpenFOAM `simpleFoam` RANS reference runs (where $W_0^{\text{raw}}$ and $W_7^{\text{raw}}$ are patched as `wall` no-slip boundaries in OpenFOAM): (i) uniform active windows $U_{\text{in},1..6} = 3.0\text{ m/s}$, (ii) single active window jet $\mathbf{U}_{\text{in}} = [5, 0, 0, 0, 0, 0]^\top\text{ m/s}$ (corresponding to physical window $W_1^{\text{raw}}$), and (iii) cross-ventilation asymmetric set $\mathbf{U}_{\text{in}} = [5, 0, 4, 0, 2, 0]^\top\text{ m/s}$.

## 7. Mathematical Soundness & Residual Verification Test Suite

**Mandatory Gate:** The agent MUST implement and pass all 8 automated mathematical verification tests below (in `float64` precision) *before* launching any neural network training. Any failure indicates a sign error, window indexing mismatch, missing chain-rule term, or normal orientation bug.

### Test 0: 8-Window Decomposition & Closed End-Window Hard-Mask Audit

* **Setup:** Run the STL splitter and sorting pipeline on `Windows.stl`, `Doors.stl`, `RoomVolume_Walls.stl`, and `RoomVolume.stl`. Sample $1,000$ surface points on closed first-most window $\Gamma_{\text{win},0}^{\text{closed}}$, $1,000$ points on closed last-most window $\Gamma_{\text{win},7}^{\text{closed}}$, and $1,000$ interior center points across the 6 active middle windows $\{\Gamma_{\text{win},k}\}_{k=1}^6$. Pass through a randomly initialized `RoomMFNPINN` with non-zero $\tilde{\boldsymbol{\mu}} = \mathbf{1}$.

* **Assertion:**
  1. Exact component counts: `len(all_windows) == 8`, `len(closed_windows) == 2`, `len(active_windows) == 6`, and `len(active_doors) == 2`.
  2. Monotonic ordering: Projected along the dominant window-array axis $\hat{\mathbf{e}}_{\text{axis}}$, centroids strictly satisfy $\mathbf{c}_0 \cdot \hat{\mathbf{e}}_{\text{axis}} < \mathbf{c}_k \cdot \hat{\mathbf{e}}_{\text{axis}} < \mathbf{c}_7 \cdot \hat{\mathbf{e}}_{\text{axis}}$ for all $k \in \{1,\dots,6\}$.
  3. Zero leakage on closed end-windows: On $\Gamma_{\text{win},0}^{\text{closed}} \cup \Gamma_{\text{win},7}^{\text{closed}}$, interpolated wall distance satisfies $d_{\text{wall}}(\tilde{\mathbf{x}}) < 10^{-3}\text{ m}$ and velocity satisfies $\|\tilde{\mathbf{u}}_\theta\|_\infty < 10^{-3}$ even for random network weights.
  4. Unmasked active interiors: At the centroids of all 6 active middle windows $\Gamma_{\text{win},1..6}$, $d_{\text{wall}}(\tilde{\mathbf{x}}) > 0.25\text{ m}$ ($\ell(\tilde{\mathbf{x}}) > 0.96$), confirming active inlets were NOT accidentally merged into $\Gamma_{\text{solid}}$.

### Test 1: Quiescent Zero-Input Exact Equilibrium

* **Setup:** Construct synthetic field $\tilde{\mathbf{u}}(\boldsymbol{\xi}) \equiv \mathbf{0}$, $\tilde{p}(\boldsymbol{\xi}) \equiv 0$, and parameter vector $\tilde{\boldsymbol{\mu}} = \mathbf{0}$.

* **Assertion:** Verify across random interior, active-window, closed-window, and door points that:

  $$
  |R_{\text{cont}}| = 0, \quad \|\mathbf{R}_{\text{mom}}\|_\infty = 0, \quad \|\mathbf{R}_{\text{win},k}\|_\infty = 0, \quad \|\mathbf{R}_{\text{door},j}\|_\infty = 0, \quad |R_{\text{flux}}| = 0
  $$

  to machine precision ($< 10^{-15}$), and confirm $\tilde{\nu}_t$ gradients w.r.t. $\tilde{\mathbf{u}}$ are finite (no `NaN` from $\sqrt{\|\tilde{\mathbf{u}}\|^2 + \varepsilon_u^2}$ at $\tilde{\mathbf{u}} = \mathbf{0}$, guaranteed by $\varepsilon_u = 10^{-3} > 0$).

### Test 2: Pressure-Gauge Invariance vs. Outlet Anchor Check

* **Setup:** Take any smooth non-zero test field $(\tilde{\mathbf{u}}, \tilde{p})$ and shift pressure by constant $C = 3.7$: $\tilde{p}' = \tilde{p} + C$.

* **Assertion:**

  1. Interior momentum residual must be strictly invariant: $\|\mathbf{R}_{\text{mom}}(\tilde{\mathbf{u}}, \tilde{p}') - \mathbf{R}_{\text{mom}}(\tilde{\mathbf{u}}, \tilde{p})\|_\infty < 10^{-13}$.

  2. Door outlet traction residual must shift by $-C\hat{\mathbf{n}}_{\text{out},j}$: $\|\mathbf{R}_{\text{door},j}(\tilde{\mathbf{u}}, \tilde{p}') - \mathbf{R}_{\text{door},j}(\tilde{\mathbf{u}}, \tilde{p}) + C\hat{\mathbf{n}}_{\text{out},j}\|_\infty < 10^{-13}$. *(Proves interior PDEs are gauge-free while door outlets uniquely lock the pressure constant.)*

### Test 3: Method of Manufactured Solutions (MMS) with Spatially Varying Viscosity

* **Setup:** Bypass the neural network and feed an analytical 3D divergence-free velocity field, non-trivial pressure, and spatially varying synthetic wall distance $d_{\text{wall}}(\tilde{\mathbf{x}}) = 1.5 + 0.4\sin(\tilde{x})\cos(\tilde{y})\sin(\tilde{z})$ into the autograd residual engine:

  $$
  \tilde{u}_1 = \sin(\pi \tilde{x})\cos(\pi \tilde{y})\cos(\pi \tilde{z}) e^{-0.2\tau}
  $$

  $$
  \tilde{u}_2 = \cos(\pi \tilde{x})\sin(\pi \tilde{y})\cos(\pi \tilde{z}) e^{-0.2\tau}
  $$

  $$
  \tilde{u}_3 = -2\cos(\pi \tilde{x})\cos(\pi \tilde{y})\sin(\pi \tilde{z}) e^{-0.2\tau}
  $$

  $$
  \tilde{p} = \cos(2\pi \tilde{x})\sin(2\pi \tilde{y})\cos(\pi \tilde{z})
  $$

  Independently compute the exact symbolic source vector $\mathbf{f}_{\text{MMS}}(\tilde{\mathbf{x}}, \tau)$ of the variable-viscosity PDE using symbolic differentiation (`SymPy`).

* **Assertion:**

  1. $|R_{\text{cont}}(\tilde{\mathbf{x}}, \tau)| < 10^{-12}$ everywhere.

  2. $\|\mathbf{R}_{\text{mom}}^{\text{autograd}}(\tilde{\mathbf{x}}, \tau) - \mathbf{f}_{\text{MMS}}^{\text{SymPy}}(\tilde{\mathbf{x}}, \tau)\|_\infty < 10^{-10}$.
     *(This catches the most common RANS-PINN bug: omitting* $-2(\tilde{\nabla}\tilde{\nu}_{\text{eff}})\cdot\tilde{\mathbf{S}}$ *or transposing* $\nabla\mathbf{u}$ *vs.* $\nabla\mathbf{u}^\top$*.)*

### Test 4: Non-Zero Divergence Stress-Tensor Consistency Check

* **Setup:** Feed a deliberately **compressible** (non-divergence-free) test field $\tilde{\mathbf{u}} = [\tilde{x}^2, \tilde{y}^2, \tilde{z}^2]^\top$, $\tilde{p} = 0$, $d_{\text{wall}} = 1.0 + 0.5\tilde{x}$ into $\mathbf{R}_{\text{mom}}$.

* **Assertion:** Compare $\mathbf{R}_{\text{mom}}$ against symbolic $\tilde{\mathbf{u}}\cdot\tilde{\nabla}\tilde{\mathbf{u}} - \tilde{\nabla}\cdot[\tilde{\nu}_{\text{eff}}(\tilde{\nabla}\tilde{\mathbf{u}} + \tilde{\nabla}\tilde{\mathbf{u}}^\top)]$. Error must be $< 10^{-11}$. *(Verifies that* $\frac{\partial R_{\text{cont}}}{\partial \tilde{x}_i}$ *was properly retained inside the viscous term.)*

### Test 5: Autograd vs. High-Order Finite-Difference Jacobian & Laplacian Audit

* **Setup:** Instantiate a randomly initialized `RoomMFNPINN` in `float64` with trilinearly interpolated $d_{\text{wall}}(\tilde{\mathbf{x}})$ on 32 interior points away from grid boundaries. Compare autograd spatial derivatives $\frac{\partial \tilde{u}_i}{\partial \tilde{x}_j}$ and $\nabla^2 \tilde{u}_i$ against 4th-order central finite differences (step $h = 10^{-4}$).

* **Assertion:** Relative error $< 10^{-6}$ for first derivatives and $< 10^{-5}$ for second derivatives **including through the wall mask** $\ell(\tilde{\mathbf{x}})$. *(Verifies that gradients through `grid_sample` are active and smooth rather than detached or piecewise-constant.)*

### Test 6: Divergence Theorem & Global Mass-Flux Sign Consistency (with Closed End-Windows)

* **Setup:** Define the constant vector field $\tilde{\mathbf{u}}(\tilde{\mathbf{x}}) = [1.3, -0.7, 0.4]^\top$ across the entire closed `RoomVolume.stl` boundary ($\Gamma_{\text{solid}} \cup \bigcup_{k=1}^6 \Gamma_{\text{win},k} \cup \bigcup_{j=1}^2 \Gamma_{\text{door},j}$, where $\Gamma_{\text{solid}}$ includes closed end-windows $W_0^{\text{raw}}, W_7^{\text{raw}}$).

* **Assertion:**

  1. Using outward normals on `RoomVolume.stl`, Monte Carlo surface integration $\oint_{\partial\Omega} \tilde{\mathbf{u}}\cdot\hat{\mathbf{n}}_{\text{out}}\,dA$ must converge to $0$ at rate $\mathcal{O}(N^{-1/2})$ ($< 10^{-2}$ at $N=10^5$), confirming $\Gamma_{\text{solid}} \cup \Gamma_{\text{win},1..6} \cup \Gamma_{\text{door},1..2}$ forms a complete, non-overlapping partition of $\partial\Omega$.

  2. Set $\tilde{\mathbf{u}} = \mathbf{0}$ on $\Gamma_{\text{solid}}$ (including $W_0^{\text{raw}}, W_7^{\text{raw}}$), $\tilde{\mathbf{u}} = c_{\text{in}}\hat{\mathbf{n}}_{\text{in},k}$ on each of the 6 active middle windows, and $\tilde{\mathbf{u}} = c_{\text{out}}\hat{\mathbf{n}}_{\text{out},j}$ on each door where $c_{\text{out}} = c_{\text{in}} \frac{\sum_{k=1}^6 A_{\text{win},k}}{A_{\text{door},1} + A_{\text{door},2}}$. Confirm $|R_{\text{flux}}| < 10^{-3}$ and confirm that flipping any single active-window or door normal causes $|R_{\text{flux}}|$ to jump $> 0.1$.

### Test 7: Backflow Stabilization Energy-Dissipation Sign Test

* **Setup:** Evaluate $\mathbf{R}_{\text{door},j}$ on a doorway point with $\tilde{p} = 0$, $\tilde{\mathbf{S}} = \mathbf{0}$ under two velocity states:

  * State A (Outflow): $\tilde{\mathbf{u}} = +0.8\,\hat{\mathbf{n}}_{\text{out},j}$ ($\tilde{\mathbf{u}}\cdot\hat{\mathbf{n}}_{\text{out},j} = +0.8 > 0$).

  * State B (Backflow): $\tilde{\mathbf{u}} = -0.8\,\hat{\mathbf{n}}_{\text{out},j}$ ($\tilde{\mathbf{u}}\cdot\hat{\mathbf{n}}_{\text{out},j} = -0.8 < 0$).

* **Assertion:**

  * In State A, $\Theta_0(+0.8) \approx 0 \implies \Vert{}\mathbf{R}_{\text{door},j}\Vert{}_\infty < 10^{-10}$ (pure stress-free outflow).

  * In State B, $\Theta_0(-0.8) \approx 1 \implies \mathbf{R}_{\text{door},j} \cdot \hat{\mathbf{n}}_{\text{out},j} = -\frac{1}{2}(0.8)^2 = -0.32 < 0$, meaning zeroing $\mathbf{R}_{\text{door},j}$ forces $\tilde{p} = -\frac{1}{2}\Vert{}\tilde{\mathbf{u}}\Vert{}_2^2 < 0$ at backflow regions, opposing unphysical inward acceleration rather than amplifying it.

## 8. Agent Execution Checklist & Acceptance Criteria

1. **Milestone 1 (Geometry & 8-to-6 Window Partitioning):** Output a diagnostic 3D plot and JSON manifest listing all 8 sorted window centroids $[W_0^{\text{raw}}, \dots, W_7^{\text{raw}}]$, explicitly marking $W_0^{\text{raw}}$ and $W_7^{\text{raw}}$ as `CLOSED_WALL` (merged into $\Gamma_{\text{solid}}$) and $W_1^{\text{raw}} \dots W_6^{\text{raw}}$ as `ACTIVE_INLET_1..6`, along with the 2 door patches, surface areas $A_{\text{win},1..6}, A_{\text{door},1..2}$, computed $L_{\text{ref}}, U_{\text{ref}}, Re_0$, and smoothed $160 \times 160 \times 64$ $d_{\text{wall}}$ tensor.

2. **Milestone 2 (Verification Suite):** Run `pytest tests/test_pinn_mathematics.py` in `float64`; all 8 tests (`Test 0` through `Test 7`) must pass with zero warnings before GPU training starts.

3. **Milestone 3 (Stages 1–2 Spin-Up):** Log per-window ReLoBraLo weights, PDE/BC sub-losses, and doorway flux ratio $Q_{\text{out}} / Q_{\text{in}}$ at $\tilde{\boldsymbol{\mu}} = 0.5\cdot\mathbf{1}$ (target $|1 - Q_{\text{out}}/Q_{\text{in}}| < 0.02$).

4. **Milestone 4 (Stage 3 Parametric Generalization):** Save converged 10D `RoomMFNPINN` checkpoint and report mass-balance error $< 2\%$ across 20 random 6-window velocity combinations $\mathbf{U}_{\text{in}} \in [0, 5]^6\text{ m/s}$, zero-leakage verification on closed end-windows $W_0, W_7$, and quiescent stability $\|\tilde{\mathbf{u}}(\mathbf{U}_{\text{in}}=\mathbf{0})\|_\infty < 0.01\text{ m/s}$.