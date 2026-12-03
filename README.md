# 3D Room Navier-Stokes + Pollutant PINN Framework

Physics-Informed Neural Network (PINN) framework for simulating 3D room airflow and pollutant dispersion inside complex geometries using NVIDIA PhysicsNeMo, PyTorch, and ParaView.

**The training process is documented in [docs/training.html](docs/training.html)** — the governing
equations, every loss term, the checkpoint contract and a reference for every function with its inputs and
outputs. It is one self-contained file: open it in a browser, no server or build step.

**The occupancy model has its own document: [docs/openings-occupancy.html](docs/openings-occupancy.html)** —
the people as an input, the three source rates, the window-state sampling and the fine-tune reweighting.

---

## 📁 Repository Structure

```text
pinn_training/
├── geometries/                     # 3D STL boundary & domain files
│   ├── Doors.stl                   # Pressure outlet openings (Y ≈ 0 m)
│   ├── Windows.stl                 # Inflow inlet openings (Y ≈ 9 m)
│   ├── RoomVolume.stl              # Watertight domain mesh for collocation
│   └── RoomVolume_Walls.stl        # No-slip boundary walls
├── training/                       # Neural network training pipelines
│   ├── train_steady.py             # 3D Steady Navier-Stokes + pollutant (30k iters)
│   ├── train_time_dependent.py     # 4D (x,y,z,t) Unsteady PINN (T_max=120s, 30k iters)
│   ├── finetune_initial_velocity.py# Fine-tune checkpoint for custom IC (u0, v0, w0)
│   ├── train_parametric.py         # 5D (x,y,z,t,V_inlet) Parametric PINN (120s, 30k iters)
│   ├── train_parametric_occupancy.py # 6D (x,y,z,t,V_inlet,N_people) Parametric PINN
│   ├── train_parametric_multi_window.py # 13D (x,y,z,t,V_1..V_8,N_people) Multi-Window PINN
│   ├── train_parametric_multi_window_tanh.py # 13D Multi-Window, tunable arch (Tanh, flat LR, weighted loss)
│   ├── train_parametric_openings.py # 39D Openings (6 windows, 2 doors, 9 probes) Boussinesq flow; CO2, T and humidity-ratio fields
│   ├── train_parametric_openings_finetune.py # Same model, booked as base + fine-tune stages (walls, or one layer)
│   ├── openings_physics.py         # Openings residuals: Boussinesq momentum, CO2 dispersion, energy; feature scaling
│   ├── openings_inputs.py          # Openings input/output layout names (written into every checkpoint)
│   ├── verify_openings_setup.py    # Guard: geometry, probes, units, layout, residuals, feature scaling
│   ├── checkpoint_utils.py         # Checkpoint save/load, resume & warm-start helpers
│   ├── geometry_utils.py           # STL domain extraction, window decomposition, obstacle masking
│   └── verify_geometry_match.py    # Regression check: geometry_utils vs legacy baseline
├── inference/                      # Forward evaluation & visualization exporters
│   ├── inference_steady.py         # Steady-state field, streamline & sweep exporter
│   ├── inference_time_dependent.py # Physical time-lapse & unsteady pathline exporter (120s)
│   ├── inference_parametric.py     # Real-time query for arbitrary V_inlet (0.2 - 2.5 m/s)
│   ├── inference_parametric_occupancy.py # Real-time query for arbitrary V_inlet & N_people
│   ├── inference_parametric_multi_window.py # Real-time query for independent window velocities (V1..V8)
│   ├── inference_parametric_multi_window_tanh.py # Tunable-arch query (rebuilds the trained activation)
│   └── inference_openings.py       # Openings query: 9 probes + 6 window fluxes + 2 door fluxes
├── rendering/                      # Headless visualization & video rendering
│   └── paraview_animate.py         # ParaView / pvpython batch animation renderer
├── scripts/                        # Read-only review tools (section 1.10)
│   ├── loss_trend.py               # Bucket loss_history.csv (one or more runs) and compare windows
│   ├── eval_checkpoint.py          # Field check: channel ranges, input response, per-face speed
│   └── verify_freeze.py            # Fine-tune audit: only the trained layers may differ from the source
├── outputs/                        # Checkpoints (.pth), snapshots (.vtu), and collections (.pvd)
├── docs/
│   ├── training.html               # Self-contained document: equations, losses, function reference
│   └── openings-occupancy.html     # The 40-input model: the people, the sources, the sampling
├── config.yaml                     # Model architecture and scheduler config
├── config_multi_window_tanh.yaml   # Live config for the tunable-architecture trainer
├── config_openings.yaml            # Live config for the openings trainer (probes, ranges, gate)
├── config_openings_finetune.yaml   # Stage schedule for the staged openings trainer (base_fraction, modes, lr)
├── config_openings_occupancy.yaml  # The 40-input model: people range, source width, window sampling
└── README.md
```

---

## 🚀 Installation

### 1. Install `uv`


```bash
brew install uv
```


### 2. Create the virtual environment and install

```bash
# From the repo root (pinn_training/)
uv sync
```

### 3. Run scripts

Use `.venv/bin/python` to invoke any script directly (no need to activate the environment):

```bash
.venv/bin/python training/train_steady.py
```

---

## 🔬 Physics & Governing Equations

The framework solves the **3D Incompressible Navier-Stokes Equations** coupled with a **Pollutant Advection-Diffusion-Reaction Equation**:

### 1. Mathematical Equations

$$\begin{aligned}
\text{1. Continuity (Mass Conservation):} \quad & \nabla \cdot \mathbf{u} = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} + \frac{\partial w}{\partial z} = 0 \\
\text{2. Momentum (Navier-Stokes):} \quad & \frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u} \cdot \nabla)\mathbf{u} = -\frac{1}{\rho}\nabla p + \nu \nabla^2 \mathbf{u} \\
\text{3. Pollutant Transport:} \quad & \frac{\partial c}{\partial t} + \mathbf{u} \cdot \nabla c = D \nabla^2 c + S(\mathbf{x}, t)
\end{aligned}$$

### 2. Parameter Definitions & Values

| Parameter | Symbol | Default Value | Physical Meaning |
| :--- | :---: | :---: | :--- |
| **Velocity Vector** | $\mathbf{u} = (u, v, w)$ | Variable | Air velocity field components in X, Y, Z directions $[\text{m/s}]$ |
| **Static Pressure** | $p$ | Variable | Relative fluid pressure field $[\text{Pa}]$ or $[\text{N/m}^2]$ |
| **Pollutant Concentration** | $c$ | Variable | Normalized scalar concentration field $[\text{dimensionless}]$ |
| **Fluid Density** | $\rho$ (`rho`) | $1.0\,\text{kg/m}^3$ | Ambient air density |
| **Kinematic Viscosity** | $\nu$ (`nu`) | $0.01\,\text{m}^2/\text{s}$ | Fluid kinematic viscosity (governs viscous momentum dissipation) |
| **Pollutant Mass Diffusivity** | $D$ | $0.005\,\text{m}^2/\text{s}$ | Molecular and turbulent diffusion coefficient of the pollutant |
| **Schmidt Number** | $\text{Sc} = \nu / D$ | $2.0$ | Ratio of momentum diffusivity to mass diffusivity |
| **Emission Source Function** | $S(\mathbf{x}, t)$ | Continuous | Gaussian emitter modeling **30 human occupants**: $S(\mathbf{x}) = S_0 \exp\left(-\frac{\|\mathbf{x} - \mathbf{x}_0\|^2}{\sigma^2}\right)$ |
| **Total $\text{CO}_2$ Emission Rate** | $\dot{Q}_{\text{total}}$ | $0.30\,\text{g/s}$ ($540\,\text{L/h}$) | 30 people emitting $\sim 0.010\,\text{g/s}$ ($18\,\text{L/h}$) each during light activity |
| **Peak Source Intensity** | $S_0$ (`source_intensity`) | $0.00345\,\text{g}/(\text{m}^3\cdot\text{s})$ | Integrated source amplitude: $\iiint S(\mathbf{x}) dV = S_0 \pi^{3/2} \sigma^3 = 0.30\,\text{g/s}$ |
| **Occupancy Area Spread** | $\sigma$ (`sigma`) | $2.5\,\text{m}$ | Characteristic Gaussian spread across classroom/office seating zone |
| **Breathing Zone Origin** | $\mathbf{x}_0$ (`center`) | $(7.79, 4.57, 1.10)\,\text{m}$ | Center of seating area at seated human breathing plane ($Z = 1.10\,\text{m}$) |
| **Inflow Ramp Time Constant** | $\tau$ (`tau_ramp`) | $2.0\,\text{s}$ | Smooth hyperbolic tangent inlet velocity ramp-up scale: $\tanh(3t/\tau)$ |

### 3. Boundary & Initial Conditions

- **Flow Direction:** Air enters through the **Windows** ($Y \approx 8.92\,\text{m}$) into the room with negative Y-velocity ($v < 0$) and exits naturally through the **Doors** ($Y \approx 0.05\,\text{m}$).
- **Windows ($Y \approx 9\,\text{m}$):** Inflow $v(t) = -V_{\text{inlet}} \cdot \tanh(3t/\tau)$ ($u=0, w=0$) with clean incoming air ($c=0$).
- **Doors ($Y \approx 0\,\text{m}$):** Zero relative pressure outlet ($p = 0\,\text{Pa}$).
- **Walls & Column Cylinders:** No-slip boundary ($u = v = w = 0\,\text{m/s}$).
- **Initial Condition ($t = 0$):** Fluid initially at rest ($\mathbf{u} = \mathbf{0}, p = 0, c = 0$) or customized via fine-tuning.

### 4. The Openings Model (1.8): Buoyancy, CO2 Dispersion, Heat and Moisture

Families **1.1 – 1.7** solve the transport equation above with a **hardcoded Gaussian source** for a fixed
occupant count: `c` is dimensionless and `S(x)` is a shape the modeller chooses. The **openings model (1.8)**
drops that: there is no occupancy and no source. It predicts the flow, the CO2 field, the temperature field
and the moisture field from what the nine probes measure, and the flow is coupled to the temperature through
buoyancy. The flow and scalar equations follow the notebook's `IndoorThermalMultiphysics3D`:

$$\begin{aligned}
\text{1. Continuity:} \quad & u_x + v_y + w_z = 0 \\[4pt]
\text{2. Momentum (Boussinesq):} \quad &
  \begin{aligned}
  u_t + u\,u_x + v\,u_y + w\,u_z + p_x/\rho - \nu\nabla^2 u &= 0 \\
  v_t + u\,v_x + v\,v_y + w\,v_z + p_y/\rho - \nu\nabla^2 v &= 0 \\
  w_t + u\,w_x + v\,w_y + w\,w_z + p_z/\rho - \nu\nabla^2 w - \beta\,(T - T_{\text{amb}}) &= 0
  \end{aligned} \\[4pt]
\text{3. CO2 dispersion:} \quad & c_t + u\,c_x + v\,c_y + w\,c_z - D\nabla^2 c = 0 \\[4pt]
\text{4. Energy:} \quad & T_t + u\,T_x + v\,T_y + w\,T_z - \alpha\nabla^2 T = 0 \\[4pt]
\text{5. Moisture (humidity ratio } W\text{, kg/kg):} \quad &
  W_t + u\,W_x + v\,W_y + w\,W_z - D_h\nabla^2 W
    = \frac{\dot m_{\text{gen}}}{\rho V} + \frac{Q}{V}\left(W_{\text{out}} - W\right) - \frac{\dot m_{\text{cond}}}{\rho V}
\end{aligned}$$

- **The scalars are reported in the units the sensors use**: `c` in **ppm** (SCD41, and the database),
  `T` in **°C**. The outputs are `u, v, w, p, co2_ppm, temperature_c, humidity_ratio`.
- **Humidity is carried as the humidity ratio `W`** (kg water per kg dry air), not as percent RH, because
  only `W` conserves mass linearly. The probes report RH, which the trainer converts at `t = 0` with the
  Magnus–Tetens saturation curve
  `P_ws(T) = 610.94 exp(17.625 T / (T + 243.04))` and
  `W = 0.62198 · RH·P_ws / (P − RH·P_ws)`; the serving side converts the predicted `W` back to RH with the
  predicted temperature. Room pressure is a constant (a ±100 Pa error moves RH by < 0.1 %), so the central
  station's pressure reading is optional rather than a 36th input.
- **Ventilation is measured, not assumed.** The air-change rate `Q/V` is computed per point from the window
  areas and the sampled window speeds (m³/s) over the room's volume, and `W_out` is the flow-weighted mean of
  those windows' own probes. No occupants means nothing generates moisture, so `ṁ_gen = ṁ_cond = 0` until a
  real source is measured.
- **Dispersion uses the advective form** `u·∇c`, not the conservative `∇·(uc)`: that is the notebook's form,
  and continuity is enforced as its own residual, so a compressible prediction is penalised there instead of
  being folded into the concentration equation.
- **Boussinesq** buoyancy acts on the vertical momentum only and is linearised about `t_ambient`:
  `β = g/\bar{T} = 9.81/294 ≈ 0.0334 m/s²/K`, so a 5 K anomaly lifts air at ~0.17 m/s².
- **One measurement, one column.** A window probe sits 70 cm inside the glass, so its CO2 reading is *both*
  the inlet condition and the initial value — it gets one column, not a `probe_…`/`inlet_…` pair. That is
  what brings the layout to 4 coordinates + 35 measured columns = 39 features:

| Input group | Columns | Range | Notes |
| :--- | :--- | :---: | :--- |
| Coordinates and time | `x`, `y`, `z`, `t` | room / 0–300 s | Scaled per feature |
| Window through-flow | `window_1..6_velocity` | 0 – 5 m/s | **0 means closed**; air flows from the window into the room (−Y) |
| Window probes | `window_1..6_co2`, `_temperature`, `_humidity` | 400–4000 ppm, 15.9–30.6 °C, 25–75 % | Inlet condition *and* initial value; one column each |
| Door through-flow | `door_1..2_velocity` | 0 – 5 m/s | Always outlets, along −Y |
| Door probes | `door_1..2_co2`, `_temperature`, `_humidity` | as above | Outlets carry no imposed concentration |
| Centre probe | `probe_0_co2`, `probe_0_temperature`, `probe_0_humidity` | as above | The one probe that belongs to no opening |
| Buoyancy coefficient | `β` | 0.0334 m/s²/K | `g/\bar{T}`, `\bar{T} = 294 K` |
| Buoyancy reference | `t_ambient` | 21.0 °C | What the linearisation is about, not a boundary condition |
| Thermal diffusivity | `α` | 0.005 m²/s | Effective, matching the effective `ν`/`D`; air's molecular value is 2.1e-5 |
| Moisture diffusivity | `D_h` | 0.005 m²/s | Effective, same reason |
| Moisture scales | `humidity_ref`, `humidity_output_scale` | 0.002 kg/kg, 0.01 | Loss balancing, and the output scaling below |
| Inlet gate | `gate_velocity` | 0.1 m/s | `gate = V/(V + gate_velocity)`: 0 closed, ~0.9 at 1 m/s |

**Both ends of the network are scaled.** Inputs map to roughly [-1, 1] (`input_scale` / `input_offset` in
every checkpoint) and the humidity channel is trained as `W / humidity_output_scale`, because 7 g/kg sits
three orders below what an untrained tanh MLP emits and its initial residual would otherwise be ~10⁴. Without
the input scaling the first run collapsed to a **constant** field (CO2 1843 ppm everywhere, `Phy = 0.00000`
for all 39 000 iterations) because every tanh layer saturated at initialisation; with it the mean hidden
activation is 0.16 and the physics term is alive from iteration 0.

| Opening | Condition | Normal velocity | CO2 |
| :--- | :--- | :--- | :--- |
| Windows | $v > 0$ (open) | $v = -v_{\text{meas}}\tanh(3t/\tau)$ | $c = c_{\text{meas}}$ (inlet) |
| Windows | $v = 0$ (closed) | $v = 0,\ u = w = 0$ | $\partial c/\partial y = 0$ (sealed) |
| Doors | always outlet | $v = -v_{\text{meas}}\tanh(3t/\tau)$ | none imposed; leaves with the flow, $p = 0$ |

The CO2 boundary term is weighted by `gate = v_meas / (v_meas + gate_velocity)`, so it is exactly 0 at zero
velocity and there is no state flag to learn or validate: a wall admits no air, a window cracked open still
does. The initial condition is $u = v = w = 0$, $c = \text{probe}_k$, $T = \text{probe}_k$ and
$W = W(\text{RH}_k, T_k)$ **at the nine probe positions** — direct anchoring, no reconstruction kernel. Probes
sit 33 cm below the ceiling and 70 cm inside each opening by default, or exactly where `probes.explicit` puts
them; the two outermost window bodies are ignored and nothing is merged or re-exported.

---

## 📖 Step-by-Step Workflow & Command Reference

---

### Step 1: Training the Models

#### 1.1 Steady-State PINN
*Solves the time-independent airflow and pollutant equilibrium field.*
```bash
.venv/bin/python training/train_steady.py
```
- **What it does:** Samples interior points from `RoomVolume.stl` and surface points on `Walls`, `Windows`, and `Doors`. Trains a 6-layer $\times$ 512 MLP $(x, y, z) \to (u, v, w, p, c)$ for 30,000 iterations.
- **Outputs:** Saves checkpoint to `outputs/YYYY-MM-DD/model_final.pth` and snapshots `room_inference_NNNNN.vtu`.

---

#### 1.2 Time-Dependent PINN ($T_{\max} = 120\,\text{s}$)
*Solves transient development from rest to fully-developed flow over physical time.*
```bash
.venv/bin/python training/train_time_dependent.py
```
- **What it does:** Samples spatiotemporal points $(x, y, z, t)$ where $t \in [0,\, 120\,\text{s}]$. Computes temporal acceleration $\frac{\partial \mathbf{u}}{\partial t}, \frac{\partial c}{\partial t}$ and enforces initial conditions at $t = 0$.
- **Outputs:** Saves checkpoint to `outputs/YYYY-MM-DD/time_dependent/model_final.pth` and multi-timestep validation snapshots `timelapse.pvd`.

---

#### 1.3 Fine-Tuning for Custom Initial Velocity
*Adapts a trained time-dependent model to a custom initial velocity in minutes.*
```bash
.venv/bin/python training/finetune_initial_velocity.py \
  --checkpoint outputs/2026-09-15/time_dependent/model_final.pth \
  --initial-velocity 0.0 -0.2 0.0 \
  --iterations 3000 \
  --lr 2e-4
```
- **What it does:** Resumes from the pre-trained weights, updates the initial condition loss $\mathcal{L}_{IC}$ to target $(u_0, v_0, w_0) = (0.0, -0.2, 0.0)\,\text{m/s}$ at $t = 0$, and optimizes for $N$ iterations.
- **Outputs:** Saves `finetuned_model_final.pth` and `finetuned_timelapse.pvd`.

---

#### 1.4 5D Parametric PINN ($V_{\text{inlet}} \in [0.2,\, 2.5]\,\text{m/s}$)
*Trains a single surrogate network capable of predicting any inlet velocity on the fly.*
```bash
.venv/bin/python training/train_parametric.py
```
- **What it does:** Trains a 5D MLP $(x, y, z, t, V_{\text{inlet}}) \to (u, v, w, p, c)$ sampling continuous velocities during optimization.
- **Outputs:** Saves `outputs/YYYY-MM-DD/parametric/model_final.pth`.

---

#### 1.5 6D Parametric PINN with Occupancy ($V_{\text{inlet}} \in [0.2,\, 2.5]\,\text{m/s},\; N_{\text{people}} \in [0,\, 50]$)
*Trains a 6D surrogate model predicting airflow and $\text{CO}_2$ concentration for any velocity and any occupant count.*
```bash
.venv/bin/python training/train_parametric_occupancy.py
```
- **What it does:** Trains a 6D MLP $(x, y, z, t, V_{\text{inlet}}, N_{\text{people}}) \to (u, v, w, p, c)$ where the $\text{CO}_2$ source rate scales directly with the number of people ($S_0 = N_{\text{people}} \times 1.15 \times 10^{-4}\,\text{g}/(\text{m}^3\cdot\text{s})$).
- **Outputs:** Saves `outputs/YYYY-MM-DD/parametric_occupancy/model_final.pth`.

---

#### 1.6 13D Multi-Window Parametric PINN ($V_1 \dots V_8 \in [0,\, 2.5]\,\text{m/s},\; N_{\text{people}} \in [0,\, 50]$)
*Trains a 13D surrogate model predicting airflow and $\text{CO}_2$ concentration for independent window velocities and occupant count.*
```bash
.venv/bin/python training/train_parametric_multi_window.py
```
- **What it does:** Trains a 13D MLP $(x, y, z, t, V_1, V_2, V_3, V_4, V_5, V_6, V_7, V_8, N_{\text{people}}) \to (u, v, w, p, c)$ where each $V_i$ represents the independent inlet velocity for window $i$, and the $\text{CO}_2$ source rate scales with occupancy ($S_0 = N_{\text{people}} \times 1.15 \times 10^{-4}\,\text{g}/(\text{m}^3\cdot\text{s})$).
- **Outputs:** Saves `outputs/YYYY-MM-DD/parametric_multi_window/model_final.pth`.

---

#### 1.7 Tunable-Architecture 13D Multi-Window PINN ($V_1 \dots V_8 \in [0,\, 2.5]\,\text{m/s},\; N_{\text{people}} \in [0,\, 50]$)
*Identical 13D physics, geometry and sampling to 1.6, but with a configurable network, a flat learning rate, and per-term loss weights — built for finding which architecture actually converges.*
```bash
# Train with the defaults in config_multi_window_tanh.yaml: 5 hidden layers x 128, Tanh
.venv/bin/python training/train_parametric_multi_window_tanh.py
```

- **What it does:** Trains the same 13D MLP $(x, y, z, t, V_1, \dots, V_8, N_{\text{people}}) \to (u, v, w, p, c)$ as 1.6. Only the network and the optimization recipe differ:

  | | 1.6 `train_parametric_multi_window.py` | 1.7 `train_parametric_multi_window_tanh.py` |
  | :--- | :--- | :--- |
  | Depth / width | 6 hidden $\times$ 512 (hardcoded) | configurable, default 5 hidden $\times$ 128 |
  | Activation | SiLU (PhysicsNeMo default) | configurable, default **Tanh** |
  | Learning rate | `LambdaLR` exponential decay | **flat, no scheduler** |
  | Loss | unweighted sum of all 5 terms | per-term weights, default `walls=windows=100` |
  | Logging | weighted total only | weighted total **and** raw unweighted per-term |

- **Configuration:** every knob lives in [config_multi_window_tanh.yaml](config_multi_window_tanh.yaml) and is overridable on the command line. Valid activations are any PhysicsNeMo `ACT2FN` key (`tanh`, `silu`, `gelu`, `sin`, `softplus`, `elu`, ...); do **not** use `stan`, which is registered but broken in physicsnemo 2.2.1.
- **Outputs:** Saves `outputs/YYYY-MM-DD/parametric_multi_window_<activation>_L<num_layers>_W<layer_size>/model_final.pth`. The run directory is auto-named from the architecture, so sweeps never overwrite each other. Each run also writes its own `launch.log` and a `loss_history.csv` for comparing runs.

Overriding the architecture and recipe:
```bash
# A wider, deeper network
.venv/bin/python training/train_parametric_multi_window_tanh.py \
  arch.num_layers=6 arch.layer_size=256

# Exact parity with the AIQ notebook architecture (4 hidden x 64, Tanh -> 13,701 params)
.venv/bin/python training/train_parametric_multi_window_tanh.py \
  arch.num_layers=4 arch.layer_size=64 arch.activation=tanh

# Reproduce 1.6's unweighted loss, to isolate the effect of the architecture alone
.venv/bin/python training/train_parametric_multi_window_tanh.py \
  loss_weights.phy=1.0 loss_weights.walls=1.0 loss_weights.windows=1.0 \
  loss_weights.doors=1.0 loss_weights.ic=1.0

# Halved collocation counts for faster iteration on a MacBook (MPS)
.venv/bin/python training/train_parametric_multi_window_tanh.py \
  points.interior=4000 points.walls=1000 points.windows_per_window=75 \
  points.doors=500 points.ic=1000
```

Sweeping to find what converges — `--multirun` is safe because run directories are auto-named:
```bash
# 1. Sweep depth x width (9 runs), short runs to compare early convergence slope
.venv/bin/python training/train_parametric_multi_window_tanh.py --multirun \
  arch.num_layers=4,5,6 arch.layer_size=64,128,256 \
  max_iters=3000 snapshot_every=1000

# 2. Sweep the activation function (4 runs)
.venv/bin/python training/train_parametric_multi_window_tanh.py --multirun \
  arch.activation=tanh,silu,gelu,sin \
  max_iters=3000 snapshot_every=1000

# 3. Compare the RAW (unweighted) losses across every run in the sweep
for d in outputs/$(date +%F)/parametric_multi_window_*_L*_W*/; do
  printf '%-52s %s\n' "$(basename "$d")" "$(tail -1 "$d/loss_history.csv")"
done
```
> Compare runs on the **raw** columns (`raw_phy`, `raw_walls`, `raw_windows`), not `weighted_total` — the raw values use formulas identical to 1.6, so they stay comparable both across weightings and against a 1.6 baseline run. Note that `--multirun` creates a `multirun/` directory at the repo root for Hydra's own job logs; you may want to add it to `.gitignore`.

Resuming works the same as every other trainer, and the architecture is validated on load — a depth, width or activation mismatch fails immediately with a clear message instead of a raw tensor-shape error:
```bash
.venv/bin/python training/train_parametric_multi_window_tanh.py \
  resume=outputs/2026-09-17/parametric_multi_window_tanh_L5_W128/model_checkpoint_10000.pth
```

#### 1.8 39D Openings PINN (6 windows, 2 doors, 5-minute horizon, buoyancy + CO2, temperature and moisture fields)

*The model behind the digital twin: it takes exactly what the sensor network reports — nine probes with CO2,
temperature and humidity, six window fluxes, two door fluxes — and predicts the room's flow, CO2 field,
temperature field and moisture field. Windows are never "open or closed" to this model, only `v = 0` or not.*

```bash
# Guard first: geometry, probe positions, units, layout and residual scaling
.venv/bin/python training/verify_openings_setup.py

# Then the run (6 hidden x 412 Tanh by default; see config_openings.yaml)
.venv/bin/python training/train_parametric_openings.py
```

- **What it does:** Trains a fully-connected MLP
  $(x, y, z, t,\ \text{windows } 1..6 \times (\text{velocity}, c, T, \text{RH}),\ \text{doors } 1..2 \times (\text{velocity}, c, T, \text{RH}),\ \text{probe}_0 \times (c, T, \text{RH})) \to (u, v, w, p, c\ [\text{ppm}], T\ [^\circ\text{C}], W\ [\text{kg/kg}])$ — 39 inputs, 7 outputs. The physics is section 4 above: advective dispersion for CO2, energy for the temperature, a humidity-ratio balance with the measured ventilation for moisture, and a Boussinesq buoyancy term coupling the flow to the predicted temperature. Inputs are scaled to roughly [-1, 1] and the humidity channel is trained scaled (`input_scale`/`input_offset`, `humidity_output_scale` in every checkpoint).
- **Why 300 s:** the room's stations report every 60–67 s, so a 5-minute horizon is about five samples ahead. `t_max` is a config value, not a constant.
- **Anchored initial condition:** `u = v = w = 0`, `c = probe_k`, `T = probe_k` and `W = W(RH_k, T_k)` at the nine probe positions, sampled `points.ic` times per iteration. No interpolation kernel is involved anywhere in training.
- **Closed windows:** a fraction `closed_probability` of windows is set to exactly `0 m/s`; the CO2 inlet term is gated by `gate = V/(V + gate_velocity)` so a closed window admits no air. Nothing else has to be sampled or validated.
- **Probe positions are configuration.** `probes.explicit` takes nine `[x, y, z]` triples (metres) verbatim and the checkpoint records them along with `probe_source: explicit | derived`, so an exact sensor measurement never requires a code change. Changing them does require a retrain — they are model inputs.
- **Outputs:** `outputs/YYYY-MM-DD/parametric_openings_<activation>_L<layers>_W<width>/` with `model_latest.pth`, `launch.log`, `loss_history.csv` and `snapshots_iter_*/` (5 time slices, `co2_ppm`, `temperature_c` and `humidity_ratio` point data).
- **Smoke run before committing to a night of training:**
```bash
.venv/bin/python training/train_parametric_openings.py max_iters=2 snapshot_every=2 \
  points.interior=500 points.walls=200 points.windows_per_window=60 \
  points.doors_per_door=60 points.ic=200
```

Checking the training ranges against the room's own history (the values in `config_openings.yaml` come from
this):
```bash
# min/max CO2 and opening speed actually observed, in physical units
psql -c "select min(scd41_co2)/1e6, max(scd41_co2)/1e6,
                min(pav1015v_velocity)/1e6, max(pav1015v_velocity)/1e6
           from sensor_data;"
```

#### 1.9 Staged training and fine-tuning (`train_parametric_openings_finetune.py`)

A copy of the openings trainer that books its iterations as two stages: stage 1 trains from scratch for
`schedule.base_fraction` of `max_iters`, stage 2 resumes that checkpoint and spends the remainder fine-tuning.
Naming a checkpoint in `schedule.from_checkpoint` skips stage 1 and runs `schedule.iters` more iterations from
wherever that file stopped — the same mechanism resumes an interrupted run and fine-tunes a finished one.
Model, equations, layouts, feature scaling and checkpoint format are identical to §1.8.

```bash
# From scratch: stage 1 trains 0 -> 30 000, stage 2 fine-tunes 30 000 -> 60 000
.venv/bin/python training/train_parametric_openings_finetune.py max_iters=60000

# Fine-tune a finished checkpoint: 24 000 -> 30 000
.venv/bin/python training/train_parametric_openings_finetune.py \
  schedule.from_checkpoint=outputs/2026-11-29/parametric_openings_tanh_L6_W512/model_checkpoint_24000.pth \
  schedule.iters=6000

# Resume an interrupted run: from its own last snapshot to the same finish line
.venv/bin/python training/train_parametric_openings_finetune.py \
  schedule.from_checkpoint=outputs/2026-11-30/openings_walls_rebalanced/model_checkpoint_28000.pth \
  schedule.iters=2000
```

**Mechanism.** A fine-tune resumes the training loop; nothing is re-initialised.

```python
load_checkpoint_local(...)                    # weights, model_config check, Adam m1/m2/step, iteration
for group in optimizer.param_groups:          # Adam's state dict carries the lr it was saved with
    group["lr"] = schedule.lr
```

The loop then runs `range(start_iter, target_iters)` with the base config's sampler, so every iteration still
draws fresh probe values and window states. The whole network stays trainable; a stage changes two settings
and nothing else:

| Setting | Stage 1 | Stage 2 | Reason |
| --- | --- | --- | --- |
| `optimizer.lr` | `1e-3` | `2e-4` (`schedule.lr`) | Adam resumes with a settled `m̂/√v̂`, so the update is proportional to `lr`; a fifth of the training rate moves the converged terms without leaving their basin |
| `loss_weights` | walls `1.0` | walls_normal `1.0`, windows `3.0` | the wall term is weighted on its normal half only, and the window condition — the term it competes with — is held at 3 so it is not starved (§1.11) |

**Limits.** Re-weighting redistributes error; it does not create a solution. The 2026-11-30 rebalance is the
measurement behind that sentence: over 2 200 iterations the normal wall residual fell 0.039 -> 0.024 and the
floor's near-wall speed went from 1.61x the interior to 1.21x, while the *tangential* half stayed at 0.12
whatever it was weighted — a half-metre cell cannot hold a centimetre boundary layer, and paying for it only
starves the terms that can improve. Judge a fine-tune by evaluating the field (compare channel ranges, the
per-face speeds and the response to opening states against the source checkpoint), not by the loss curve.

**Files.** Both stages write to one output directory: `loss_history.csv` is continuous (the `lr` column marks
the stage boundary), checkpoints keep climbing (`model_checkpoint_30000.pth`), and stage 2 logs to
`launch_finetune.log` — `PythonLogger.file_logging` deletes the file it is handed, so `launch.log` holds
stage 1 only. Point `from_checkpoint` at a numbered checkpoint, never at a live run's `model_latest.pth`,
which is rewritten every `snapshot_every` iterations.

#### 1.11 Wall conditions (`points.walls_*`, `loss_weights.walls_*`)

The single `mean(u² + v² + w²)` wall penalty was being paid on the wrong surfaces. In this export
`RoomVolume_Walls.stl` carries 0.7 m² of floor and ceiling (the room's real planes are 138.6 m² each and
live in `RoomVolume.stl`), closes the room from outside, and includes every obstacle face — so about 72 %
of the wall points landed on surfaces that bound nothing the model is evaluated on, and effectively none
on the floor. That is where the error was: at iteration 25 000 the floor's near-wall speed was 1.6× the
interior, while the component *crossing* it already matched the room.

Three knobs, all off by default (`walls_normal: null` with no `walls_tangential` reproduces the old single
penalty, `walls_refresh_every: 1` draws a fresh batch every step):

| Knob | Effect |
| --- | --- |
| `loss_weights.walls_normal`, `loss_weights.walls_tangential` | the wall term splits into no-penetration and no-slip; `normal² + \|tangential\|²` is exactly the old sum. Only the normal half is optimised: penetration of a solid face is a physical violation, while the tangential residual is boundary-layer truncation, so it is *reported* at weight 0 |
| `points.walls_refresh_every` | reuse the drawn wall batch for N iterations instead of a fresh uniform draw every step (the draw was the variance floor under the wall loss) |
| `points.walls_face_min_share` | floor on a face's share of a batch, so a small face is not starved by area alone |

The wall surface itself now comes from `geometry_utils.room_boundary_surface`: the interior air volume's
own surface (1856 cells, 513.8 m² in this room — floor and ceiling are 54 % of it) plus the solid
obstacles. Points that land inside an opening are rejected at sample time by `opening_footprints`
(`15.9 m²` of footprint here), because a window imposes a measured influx and not a no-slip condition —
rejecting *points* rather than dropping *cells* is what keeps the boundary's area independent of how
coarsely a wall is tessellated. No plane, bounding box or cell index is hardcoded, so a re-exported room is
followed automatically: `training/verify_wall_boundary.py` requires the six faces back, floors and ceilings
as the two largest shares, an exact per-face area under translation, and areas × factor² under a uniform
scale — measured 0.00 % deviation on both.

```bash
python training/verify_wall_boundary.py      # geometry guard: faces, areas, openings, re-scaled room
```

Measured on `model_checkpoint_25000.pth` with the new boundary, two 200-point draws:
`Walls 0.1469 (normal 0.0119, tangential 0.1350)` and `Walls 0.0979 (normal 0.0037, tangential 0.0942)`.
Penetration is already down to a few mm/s; the slip term is the whole problem, and the floor is now
sampled — floor and ceiling receive 54 % of a batch by area, against roughly none before.

A fine-tune with the new conditions, from the checkpoint the previous stage produced:

```bash
.venv/bin/python training/train_parametric_openings_finetune.py \
  schedule.from_checkpoint=outputs/2026-11-30/parametric_openings_tanh_L6_W512/model_checkpoint_26000.pth \
  schedule.iters=4000
```

Measured on `outputs/2026-11-30/openings_walls_rebalanced` (26 000 -> 30 000), raw per-iteration means over
200-iteration windows:

| window | walls | normal | tangential | windows | floor / interior |
| --- | --- | --- | --- | --- | --- |
| 26 000-26 199 | 0.1591 | 0.0386 | 0.1205 | 0.0709 | 1.61 (at 25 000) |
| 27 000-27 199 | 0.1271 | 0.0132 | 0.1139 | 0.0439 | — |
| 28 000-28 199 | 0.1424 | 0.0236 | 0.1188 | 0.0485 | 1.21 |

The normal half moved and the floor followed it; the tangential half did not budge at any weight, which is
what settled the split at weight 0 for slip.

`config_openings_finetune.yaml` carries `walls_normal: 1.0`, `walls_tangential: 0.0`, `windows: 3.0` and
`walls_refresh_every: 500`; the base config keeps every one of them off, so `train_parametric_openings.py`
trains as it did unless asked otherwise. The tripled window weight is not arbitrary: at walls 8 the wall term
went 0.10 -> 0.06 in 500 iterations while the window residual went 0.13 -> 0.40, so the wall was winning by
starving the term it competes with.

#### 1.10 Reviewing a run (`scripts/`)

Three read-only tools answer the three questions a run raises: *is it still learning?*, *is the field
real?*, and *did the fine-tune touch what it was allowed to touch?* None of them write into a run
directory, so they can be pointed at a live run.

| Script | Question | Command |
| --- | --- | --- |
| `loss_trend.py` | Is the loss still descending, and which term carries it? | `python scripts/loss_trend.py RUN... --since 24000 --compare 22000:24000` |
| `eval_checkpoint.py` | Does the field vary, respond to openings, and stay in range? | `python scripts/eval_checkpoint.py CHECKPOINT.pth [--resolution 16] [--occupants 30] [--json]` |
| `verify_freeze.py` | Did a fine-tune move only the layers it was allowed to? | `python scripts/verify_freeze.py SOURCE.pth FINE_TUNED.pth --allowed layers.3.` |

**Loss trend.** Buckets the raw (unweighted) terms of `loss_history.csv`, so the numbers stay comparable
across runs and across `loss_weights`, and prints the lr so a stage boundary is visible in the same table.
`--compare LO:HI` prints the reference window against the selected one.

```bash
python scripts/loss_trend.py \
  outputs/2026-11-29/parametric_openings_tanh_L6_W512 \
  outputs/2026-11-30/parametric_openings_tanh_L6_W512 \
  --window 1000 --since 24000 --compare 22000:24000
```

```text
                              sum      phy       ic    walls  windows    doors
   reference 22000-23999   0.4998   0.0474   0.0419   0.2642   0.1217   0.0238   <- plateau of the first run
     subject 24000-24590   0.4350   0.0429   0.0295   0.1849   0.1476   0.0296   <- walls fine-tune, lr 2e-4
                  change  -0.0648  -0.0046  -0.0124  -0.0793  +0.0258  +0.0058
```

A resume writes its own directory and therefore its own CSV starting at the checkpoint's iteration, while
the run it came from may have logged past that point. Pass the runs oldest-first: each later file takes
over from its first iteration, and the superseded rows are reported. Reading the table: a bucket mean that
stops moving is a plateau, not progress — the first run held 0.26 on `walls` from iteration 2 000 to
24 000. The first ~40 iterations of a fine-tune carry a transient (the re-weighted gradient arriving with
the restored Adam state), so compare settled buckets, not the boundary.

**Field check.** Evaluates two scenarios that must differ — every window shut versus three open — on a grid
inside the checkpoint's own `bounds`, and prints per-channel min/p50/max/sd, the mean absolute change
between the scenarios, and mean speed on each room face versus the interior.

```bash
python scripts/eval_checkpoint.py outputs/2026-11-29/parametric_openings_tanh_L6_W512/model_checkpoint_24000.pth
# For the 40-input family, name the people in the room (default 30). The count is the only column
# that no sensor supplies, so the tool refuses to guess it silently for a checkpoint that takes it.
python scripts/eval_checkpoint.py outputs/<date>/parametric_openings_occupancy_tanh_L6_W412/model_checkpoint_30000.pth --occupants 30
```

```text
  stuffy (windows shut)     co2_ppm 1712 .. 3107    temperature_c 19.3 .. 23.0
  flushed (3 windows open)  co2_ppm  504 .. 2573    temperature_c 16.2 .. 23.0
  input response            co2_ppm mean |delta| 842   temperature_c 0.65   v 0.135

  mean |v| by region (m/s)      shut     open
    x-min                       0.083    0.085      x-max 0.059  0.056
    y-min                       0.131    0.132      y-max 0.063  0.265   <- windows and doors
    z-min                       0.292    0.456      z-max 0.066  0.142   <- floor is faster than the room
    interior                    0.193    0.337
```

Reading it: a mean response of zero means the model ignores its inputs (the failure mode of the 2026-11-28
run); ranges outside `input_ranges` mean extrapolation; and a face that is *faster* than the interior is the
no-slip condition failing in physical units. At iteration 24 000 the floor face carried 0.29–0.46 m/s against
an interior of 0.19–0.34 — that is the same 0.264 the wall residual reports, which is why a walls fine-tune
is aimed at it. `--json` prints the same numbers for scripting.

**Fine-tune audit.** Compares a fine-tuned checkpoint with the one it was resumed from, tensor by tensor, and
prints `PASS`/`FAIL` lines per check.

```bash
python scripts/verify_freeze.py \
  outputs/2026-11-29/parametric_openings_tanh_L6_W512/model_checkpoint_24000.pth \
  outputs/YYYY-MM-DD/<stage-2 run>/model_final.pth --allowed layers.3.
```

```text
PASS both checkpoints hold the same tensors (14 vs 14)
PASS the fine-tune ran forward (iteration 24000 -> 24002)
PASS frozen tensors are bit-identical (12 tensors unchanged, largest frozen delta 0.0e+00)
PASS the named layers did move (2 tensors changed: layers.3.linear.weight 1.248e-03; ...)
```

A freeze that silently does nothing and a resume that quietly re-initialised a layer both look like a good
learning rate in the loss log; here they are a `FAIL` naming the tensor that moved. `--allowed` takes the
prefixes that were meant to train, so a full-network fine-tune (everything trainable) lists them all —

```bash
--allowed layers.0.,layers.1.,layers.2.,layers.3.,layers.4.,layers.5.,final_layer.
```

### Resuming Training & Loading Checkpoints

All training pipelines support continuing an existing run or warm-starting a new run from a checkpoint:

1. **Continue / Resume Training (`resume=...` or `--resume`):**
   Restores model parameters, optimizer momentum, scheduler step progression, and continues training from `iteration + 1` up to `max_iters`:
   ```bash
   # Continue time-dependent PINN from checkpoint up to 30k iterations
   .venv/bin/python training/train_time_dependent.py resume=outputs/2026-09-14/time_dependent/model_checkpoint_10000.pth

   # Continue steady-state training
   .venv/bin/python training/train_steady.py resume=outputs/2026-09-14/model_checkpoint_10000.pth

   # Resume fine-tuning run
   .venv/bin/python training/finetune_initial_velocity.py --resume outputs/2026-09-15/finetuned_u0_0.0_-0.2_0.0/finetuned_model_final.pth --iterations 5000
   ```

2. **Warm-Start / Pretrained Model Initialization (`checkpoint=...` or `--checkpoint`):**
   Initializes model weights from an existing checkpoint but starts a fresh run at iteration 0 with brand new optimizer and learning rate states:
   ```bash
   # Initialize steady PINN weights from pretrained model but start at iteration 0
   .venv/bin/python training/train_steady.py checkpoint=outputs/2026-09-14/model_latest.pth max_iters=10000

   # Warm-start parametric PINN
   .venv/bin/python training/train_parametric.py checkpoint=outputs/2026-09-14/parametric/model_latest.pth
   ```

---

### Step 2: Inference & Animation Generation

The inference scripts evaluate the neural network over 3D spatial grids and particle systems, generating `.vtu` and `.pvd` collections.

---

#### 2.1 Generating Time-Dependent Visualizations ([inference/inference_time_dependent.py](inference/inference_time_dependent.py))

```bash
# 1. Spatiotemporal point probe at (x=7.0, y=4.5, z=1.5) at t=30s
.venv/bin/python inference/inference_time_dependent.py \
  --checkpoint outputs/2026-09-15/time_dependent/model_final.pth \
  --probe 7.0 4.5 1.5 30.0

# 2. Export 3D Physical Time-Lapse Grid (60 frames over 0 to 120s)
.venv/bin/python inference/inference_time_dependent.py \
  --checkpoint outputs/2026-09-15/time_dependent/model_final.pth \
  --animate timelapse \
  --frames 60 \
  --resolution 40 \
  --output-dir outputs/2026-09-15/time_dependent/animations

# 3. Export Unsteady Particle Pathlines (250 particles advected through time)
.venv/bin/python inference/inference_time_dependent.py \
  --checkpoint outputs/2026-09-15/time_dependent/model_final.pth \
  --animate particles \
  --frames 120 \
  --output-dir outputs/2026-09-15/time_dependent/animations

# 4. Export Both Time-Lapse and Particles at once
.venv/bin/python inference/inference_time_dependent.py \
  --checkpoint outputs/2026-09-15/time_dependent/model_final.pth \
  --animate all \
  --frames 60 \
  --resolution 40 \
  --output-dir outputs/2026-09-15/time_dependent/animations
```

- **What `timelapse` does:** Evaluates a $40\times 40\times 40$ grid (64,000 points) at discrete time steps $t_0, t_1, \dots, t_{59}$. Writes `timelapse/timelapse.pvd` mapping simulation seconds directly to ParaView's time slider.
- **What `particles` does:** Seeds 250 particles near the windows and numerically integrates forward in time: $\mathbf{x}(t + \Delta t) = \mathbf{x}(t) + \Delta t \cdot \mathbf{u}(\mathbf{x}(t), t)$. Writes `particles/particles.pvd`.

---

#### 2.2 Generating 5D Parametric Visualizations ([inference/inference_parametric.py](inference/inference_parametric.py))

```bash
# 1. Probe for V_inlet = 1.5 m/s at t = 20s
.venv/bin/python inference/inference_parametric.py \
  --checkpoint outputs/2026-09-15/parametric/model_final.pth \
  --probe 7.0 4.5 1.5 20.0 1.5

# 2. Export physical time-lapse and pathlines for V_inlet = 1.8 m/s
.venv/bin/python inference/inference_parametric.py \
  --checkpoint outputs/2026-09-15/parametric/model_final.pth \
  --velocity 1.8 \
  --animate all \
  --frames 60 \
  --resolution 40 \
  --output-dir outputs/2026-09-15/parametric/animations/v_1.80
```

> [!NOTE]
> **What does `v_1.80` mean in the output?**
> - `v_1.80` indicates that the simulation was evaluated with an **Inlet Velocity of $1.8\,\text{m/s}$** ($V_{\text{inlet}} = 1.8$).
> - Because the 5D Parametric model $(x, y, z, t, V_{\text{inlet}})$ was trained over a continuous range of window velocities ($V_{\text{inlet}} \in [0.2,\, 2.5]\,\text{m/s}$), you can query any desired inflow speed on the fly:
>   - `--velocity 0.5` $\longrightarrow$ outputs to `v_0.50/` (gentle breeze scenario)
>   - `--velocity 1.8` $\longrightarrow$ outputs to `v_1.80/` (moderate ventilation)
>   - `--velocity 2.5` $\longrightarrow$ outputs to `v_2.50/` (strong ventilation)
> - This allows you to compare multiple ventilation conditions side-by-side in ParaView using the exact same trained neural network without retraining.

---

#### 2.3 Generating 6D Parametric Occupancy Visualizations ([inference/inference_parametric_occupancy.py](inference/inference_parametric_occupancy.py))

```bash
# 1. Probe point (x=7.0, y=4.5, z=1.1) at t=30s for V_inlet = 1.5 m/s and N_people = 30
.venv/bin/python inference/inference_parametric_occupancy.py \
  --checkpoint outputs/2026-09-15/parametric_occupancy/model_final.pth \
  --probe 7.0 4.5 1.1 30.0 1.5 30.0

# 2. Export physical time-lapse for V_inlet = 1.2 m/s with N_people = 25 occupants
.venv/bin/python inference/inference_parametric_occupancy.py \
  --checkpoint outputs/2026-09-15/parametric_occupancy/model_final.pth \
  --velocity 1.2 \
  --occupancy 25.0 \
  --animate timelapse \
  --frames 60 \
  --resolution 40 \
  --output-dir outputs/2026-09-15/parametric_occupancy/animations

# 3. Export Occupancy Comparison Sweep comparing N_people = [0, 10, 20, 30, 40, 50]
.venv/bin/python inference/inference_parametric_occupancy.py \
  --checkpoint outputs/2026-09-15/parametric_occupancy/model_final.pth \
  --velocity 1.5 \
  --animate occupancy_sweep \
  --resolution 40 \
  --output-dir outputs/2026-09-15/parametric_occupancy/animations
```

---

#### 2.4 Generating Multi-Window Visualizations ([inference/inference_parametric_multi_window.py](inference/inference_parametric_multi_window.py))

Evaluate arbitrary combinations of independent window velocities across all 8 window panels:

```bash
# 1. Open specific windows (e.g., Windows 1, 4, and 8 at 1.5 m/s; others closed) with 2D slice
.venv/bin/python inference/inference_parametric_multi_window.py \
  --checkpoint outputs/2026-09-16/parametric_multi_window/model_final.pth \
  --open-windows 1 4 8 \
  --open-velocity 1.5 \
  --occupancy 25.0 \
  --time 60.0 \
  --save-slice

# 2. Specify independent velocities for all 8 windows explicitly:
.venv/bin/python inference/inference_parametric_multi_window.py \
  --checkpoint outputs/2026-09-16/parametric_multi_window/model_final.pth \
  --velocities 1.5 0.0 0.0 1.2 0.0 0.0 0.0 1.5 \
  --occupancy 30.0 \
  --time 30.0

# 3. Export full animation time-lapse sequence (PVD + VTU):
.venv/bin/python inference/inference_parametric_multi_window.py \
  --checkpoint outputs/2026-09-16/parametric_multi_window/model_final.pth \
  --open-windows 1 4 8 \
  --open-velocity 1.5 \
  --occupancy 30.0 \
  --timelapse \
  --n-frames 60
```

---

#### 2.5 Generating Tunable-Architecture Multi-Window Visualizations ([inference/inference_parametric_multi_window_tanh.py](inference/inference_parametric_multi_window_tanh.py))

Companion to the 1.7 trainer. The CLI is identical to 2.4; two things behave differently, and both matter:

- It **rebuilds the network with the activation recorded in the checkpoint.** Tanh, SiLU and GELU are parameterless, so a Tanh-trained checkpoint loads into a SiLU-built network with the same weights and *no error at all*, silently producing wrong fields. This script reads `model_config["activation"]` and rebuilds correctly.
- The **window count is read from the checkpoint** instead of being hardcoded to 8, so it works for any `Windows.stl` decomposition.

It stays backwards compatible: pointed at a pre-1.7 checkpoint it prints a note and falls back to PhysicsNeMo's `silu` default, which is the correct activation for those runs.

```bash
# 0. Point this at whichever run you want to evaluate
RUN=outputs/2026-09-17/parametric_multi_window_tanh_L5_W128

# 1. Open Windows 1, 4 and 8 at 1.5 m/s (others closed) and export a 2D slice PNG
.venv/bin/python inference/inference_parametric_multi_window_tanh.py \
  --checkpoint $RUN/model_final.pth \
  --open-windows 1 4 8 \
  --open-velocity 1.5 \
  --occupancy 25.0 \
  --time 60.0 \
  --save-slice

# 2. Specify independent velocities for all 8 windows explicitly
.venv/bin/python inference/inference_parametric_multi_window_tanh.py \
  --checkpoint $RUN/model_final.pth \
  --velocities 1.5 0.0 0.0 1.2 0.0 0.0 0.0 1.5 \
  --occupancy 30.0 \
  --time 30.0

# 3. Export the full animation time-lapse sequence (PVD + VTU) for ParaView
.venv/bin/python inference/inference_parametric_multi_window_tanh.py \
  --checkpoint $RUN/model_final.pth \
  --open-windows 1 4 8 \
  --open-velocity 1.5 \
  --occupancy 30.0 \
  --timelapse \
  --n-frames 60
```

On load it prints the architecture it reconstructed, so an unexpected checkpoint is obvious straight away rather than after a confusing field:
```text
Rebuilding FullyConnected(13 -> 5 x 128 [tanh] -> 5), skip_connections=False, weight_norm=False
Multi-window checkpoint with 8 windows (in_features=13).
```

Unlike 2.4, outputs default to an `inference/` directory **next to the checkpoint**, so results stay with the run that produced them (override with `--output-dir`). The ParaView-loadable artifacts are:

| Artifact | Path | Open in ParaView as |
| :--- | :--- | :--- |
| Inference time-lapse | `$RUN/inference/timelapse/timelapse_multi_window.pvd` | animated collection ($t = 0 \to 120\,\text{s}$) |
| Inference snapshot | `$RUN/inference/snapshot_t_60.0s.vtu` | single unstructured grid |
| Inference 2D slice | `$RUN/inference/slice_t_60.0s.png` | image, no ParaView needed |
| In-training validation snapshot | `$RUN/snapshots_iter_10000/multi_window_timelapse.pvd` | animated collection, 5 time slices |

All carry the same point-data arrays as every other exporter in this repo — `velocity_u`, `velocity_v`, `velocity_w`, `velocity_mag`, `pressure`, `pollutant_c` — so they render with the existing ParaView tooling in Step 3 unchanged:

```bash
# Render the inference time-lapse straight to an AVI, colored by pollutant concentration
/Applications/ParaView-6.1.1.app/Contents/bin/pvpython rendering/paraview_animate.py \
  --type timelapse \
  --input $RUN/inference/timelapse/timelapse_multi_window.pvd \
  --field pollutant_c \
  --format avi \
  --resolution 1920x1080

# Render the in-training validation snapshot as PNG frames, top-down camera
/Applications/ParaView-6.1.1.app/Contents/bin/pvpython rendering/paraview_animate.py \
  --type timelapse \
  --input $RUN/snapshots_iter_10000/multi_window_timelapse.pvd \
  --field velocity_mag \
  --camera top \
  --format png
```

---

#### 2.6 Generating Steady-State Visualizations ([inference/inference_steady.py](inference/inference_steady.py))

```bash
# Export 3D volume, steady streamlines, and spatial slice sweep
.venv/bin/python inference/inference_steady.py \
  --checkpoint outputs/2026-09-15/model_final.pth \
  --animate all \
  --anim-frames 120 \
  --resolution 50 \
  --anim-output-dir outputs/2026-09-15/steady_animations
```

---

#### 2.7 Generating Openings Visualizations ([inference/inference_openings.py](inference/inference_openings.py))

```bash
# Closed windows are velocity 0; probes are centre, 6 windows, 2 doors
.venv/bin/python inference/inference_openings.py \
  --checkpoint outputs/$(date +%F)/parametric_openings_tanh_L6_W512/model_latest.pth \
  --probe-co2 700 700 700 750 800 750 700 700 700 \
  --window-velocities 1.2 1.2 0 0 1.2 0 --window-co2 420 \
  --door-velocities 0.5 0.5 \
  --time 300 --resolution 24 --slice

# Full time series over the 5-minute horizon, for ParaView
.venv/bin/python inference/inference_openings.py \
  --checkpoint outputs/$(date +%F)/parametric_openings_tanh_L6_W512/model_latest.pth \
  --window-velocities 1.2 1.2 0 0 1.2 0 --timelapse --n-frames 60
```

Expect `Openings checkpoint: 6 windows, 2 doors (36 features, 7 outputs)`, then a `snapshot_t_<t>s.vtu` with
`co2_ppm`, `occupancy`, `velocity_mag` and `pressure` point data. Any wrong list length fails by name —
`ValueError: expected 6 window velocities, got 2` — and `--time` outside `[0, t_max]` is refused too, since the
network was never trained beyond its horizon.

---

### Step 3: Viewing & Rendering in ParaView

---

#### 3.1 Interactive Playback in ParaView GUI (Recommended)

1. Open **/Applications/ParaView-6.1.1.app**
2. Click **File → Open** $\to$ navigate to the generated `.pvd` file:
   - For Time-Lapse Grid: `outputs/2026-09-15/time_dependent/animations/timelapse/timelapse.pvd`
   - For Particle Pathlines: `outputs/2026-09-15/time_dependent/animations/particles/particles.pvd`
   - For Parametric: `outputs/2026-09-15/parametric/animations/v_1.80/timelapse_v_1.80/timelapse_v_1.80.pvd`
   - For Multi-Window inference: `outputs/2026-09-16/parametric_multi_window/inference/timelapse/timelapse_multi_window.pvd`
   - For Tunable-Architecture inference: `outputs/2026-09-17/parametric_multi_window_tanh_L5_W128/inference/timelapse/timelapse_multi_window.pvd`
   - For in-training validation snapshots: `outputs/2026-09-17/parametric_multi_window_tanh_L5_W128/snapshots_iter_10000/multi_window_timelapse.pvd`
   - For Openings inference: `outputs/<date>/parametric_openings_tanh_L6_W512/inference/timelapse/openings_timelapse.pvd`
3. In the **Properties** panel on the left, click **Apply**.
4. In the top toolbar, change **Solid Color** $\to$ **`velocity_mag`** or **`pollutant_c`**.
5. Press the **▶ Play** button in the animation toolbar at the top. ParaView will scrub through physical simulation seconds ($t = 0 \to 120\,\text{s}$).

---

#### 3.2 Headless Batch Rendering with `pvpython` ([rendering/paraview_animate.py](rendering/paraview_animate.py))

You can render full HD PNG image sequences or AVI videos directly from the command line:

```bash
# 1. Render all animations in a directory to PNG frame sequences
/Applications/ParaView-6.1.1.app/Contents/bin/pvpython rendering/paraview_animate.py \
  --type all \
  --input-dir outputs/2026-09-15/time_dependent/animations \
  --resolution 1920x1080

# 2. Render specific time-lapse PVD directly to AVI video
/Applications/ParaView-6.1.1.app/Contents/bin/pvpython rendering/paraview_animate.py \
  --type timelapse \
  --input outputs/2026-09-15/time_dependent/animations/timelapse/timelapse.pvd \
  --field velocity_mag \
  --format avi \
  --output-dir animation_renders

# 3. Render particle pathlines colored by pollutant concentration
/Applications/ParaView-6.1.1.app/Contents/bin/pvpython rendering/paraview_animate.py \
  --type particles \
  --input outputs/2026-09-15/time_dependent/animations/particles/particles.pvd \
  --field pollutant_c \
  --format png \
  --resolution 1920x1080

# 4. Change camera preset (isometric, front, top, side)
/Applications/ParaView-6.1.1.app/Contents/bin/pvpython rendering/paraview_animate.py \
  --type timelapse \
  --input outputs/2026-09-15/time_dependent/animations/timelapse/timelapse.pvd \
  --camera top \
  --format png
```

---

## 🛠️ Summary Table of Commands

| Task | Script | Primary Command |
| :--- | :--- | :--- |
| **Train Steady** | `training/train_steady.py` | `.venv/bin/python training/train_steady.py` |
| **Train Unsteady** | `training/train_time_dependent.py` | `.venv/bin/python training/train_time_dependent.py` |
| **Fine-Tune IC** | `training/finetune_initial_velocity.py` | `.venv/bin/python training/finetune_initial_velocity.py --checkpoint <ckpt> --initial-velocity 0 -0.2 0` |
| **Train Parametric** | `training/train_parametric.py` | `.venv/bin/python training/train_parametric.py` |
| **Train Occupancy** | `training/train_parametric_occupancy.py` | `.venv/bin/python training/train_parametric_occupancy.py` |
| **Train Multi-Window** | `training/train_parametric_multi_window.py` | `.venv/bin/python training/train_parametric_multi_window.py` |
| **Train Multi-Window (tunable arch)** | `training/train_parametric_multi_window_tanh.py` | `.venv/bin/python training/train_parametric_multi_window_tanh.py arch.num_layers=5 arch.layer_size=128 arch.activation=tanh` |
| **Unsteady Inference**| `inference/inference_time_dependent.py`| `.venv/bin/python inference/inference_time_dependent.py --checkpoint <ckpt> --animate all` |
| **Parametric Query** | `inference/inference_parametric.py` | `.venv/bin/python inference/inference_parametric.py --checkpoint <ckpt> --velocity 1.8 --animate all` |
| **Occupancy Query** | `inference/inference_parametric_occupancy.py` | `.venv/bin/python inference/inference_parametric_occupancy.py --checkpoint <ckpt> --velocity 1.5 --occupancy 30` |
| **Multi-Window Query**| `inference/inference_parametric_multi_window.py` | `.venv/bin/python inference/inference_parametric_multi_window.py --checkpoint <ckpt> --open-windows 1 4 8 --open-velocity 1.5` |
| **Multi-Window Query (tunable arch)**| `inference/inference_parametric_multi_window_tanh.py` | `.venv/bin/python inference/inference_parametric_multi_window_tanh.py --checkpoint <ckpt> --open-windows 1 4 8 --open-velocity 1.5 --timelapse` |
| **Render Video/PNG** | `rendering/paraview_animate.py` | `/Applications/ParaView-6.1.1.app/Contents/bin/pvpython rendering/paraview_animate.py --input <pvd>` |
