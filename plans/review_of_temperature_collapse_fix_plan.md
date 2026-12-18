# Review & Independent Assessment: Thermal RANS PINN Temperature Collapse Plan

**Reviewed plan:** `2026-12-15_183427-fix-temperature-collapse-warm-start.md`

**Target code:** `training/train_rans_temperature.py`

## Executive Summary

The plan correctly identifies the immediate symptom—the warm-started trunk's collapsed terminal representation—and proposes a sound structural fix (`hidden[0]` + raw parameter inputs + `theta_room` baseline + 200-step collapse gate). However, it misses a **critical interaction between exact zero-initialization and ReLoBraLo (`LossBalancer`)** that will break loss balancing on step 1, copies **polluted** $\theta$**-input columns** from the failed v4 checkpoint, and logs a **trivially satisfied `A14_thermal_response`** metric.

## 1. Independent Assessment: Why Temperature Collapsed

A small hidden-layer standard deviation (`0.010` at `hidden[-1]`) is not by itself enough to freeze a head for 20,000 steps under Adam, because Adam normalizes gradients by $\sqrt{v_t}$ and takes $O(\text{lr})$ steps even on $10^{-5}$ gradients. Four coupled mechanisms locked $\theta$ at $0.5001 \pm 0.00016$:

1. **Bayes-optimal constant-0.5 sink at warm start:** In `load_v3_into_v4_thermal`, `first.weight[:, 135:137]` starts at zero, so `hidden[-1]` initially carries zero information about $\theta_{\text{in}}$ or $\theta_{\text{room}}$. Conditioned on an uninformative representation, the unique minimizer of `L_walls_t` (MSE), `L_windows_t` (MSE), and `L_ic_t` (L1) for uniform $[0, 1]$ targets is $\theta \equiv 0.5$—exactly where `1.10 * sigmoid(0) - 0.05` starts. Early Adam steps therefore shrink `temperature` weights toward zero to remove the `0.0006` spatial variance rather than amplifying it.

2. **Saddle point,** $130\times$ **trunk attenuation, and airflow gradient conflict:** Unlike `velocity` and `pressure` (whose weights scaled up during the 32k airflow run to amplify `hidden[-1]`'s `0.010` std), the freshly initialized `temperature` head sees input variance $\sim 3.6\times$ smaller than its own initial bias std ($\sim 0.036$). Backpropagating thermal error to `first.weight[:, 135:137]` suffers $\sim 130\times$ attenuation through five trunk layers plus shrinkage of `temperature` weights. Meanwhile, the 10 airflow losses (floor sum `26.0` vs. thermal floor sum `7.0`) dominate trunk updates and penalize `hidden[-1]` for depending on isothermal $\theta_{\text{room}}$. Notably, `first.weight[:, 135:137]` grew to norm `0.41` during the failed v4 run—proving those columns were not frozen at zero, but were overwhelmed by trunk attenuation and spurious buoyancy gradients ($Ri_0 (0.5 - \theta_{\text{room}})$).

3. **Trivial zero-residual basin in the thermal PDE & stage handoffs:** At $\theta \equiv 0.5$, $\nabla\theta = 0$, $\nabla^2\theta = 0$, and $\partial\theta/\partial\tau = 0$. The door thermal Neumann condition is identically zero and `L_energy` is tiny (only $0.5(\theta - \theta_{\text{room}})\nabla\cdot\mathbf{u}$). Once Stage 1 collapses to `0.5`, `finish_stage` freezes `previous_model` at `0.5`, so `L_ic_t` actively pins Stages 2 and 3 to `0.5`.

4. **ReLoBraLo resistance to escaping a flat `L_energy`:** Because `L_energy` starts near zero when $\theta$ is nearly constant, any spatial variation that begins forming spikes $L_{\text{energy}} / L_{\text{init, energy}}$, causing `LossBalancer` to shift weight onto `energy` and smooth $\theta$ back to flat.

## 2. Critical & High-Severity Issues in the Plan

### 2.1 Critical: Exact Zero-Init Breaks `LossBalancer` (ReLoBraLo)

In Task 1.2, zeroing `self.temperature[-1].weight` and `bias` makes $\theta = \theta_{\text{room}}$ exact to float32 precision ($\sim 10^{-7}$) at step 0. Inside `LossBalancer.update`:

* **Step 0 (`self.initial` capture):**

  * `L_walls_t` $\approx 10^{-14}$ ($< \epsilon = 10^{-12}$).

  * `L_energy`: because `temperature[-1].weight == 0`, autograd yields exact $\nabla\theta = 0$, $\nabla^2\theta = 0$, $\partial\theta/\partial\tau = 0$, leaving only $(0.5 \cdot 10^{-7} \cdot \nabla\cdot\mathbf{u})^2 \approx 10^{-16}$.

  * `L_ic_t` (Stage 1, `previous_theta = theta_room`) $\approx 10^{-7}$.

  * `L_windows_t` $\approx 0.08$, while airflow terms are $10^{-3}\text{–}10^{-1}$.

* **Step 1 onward:** As soon as `L_windows_t` moves `temperature[-1]` by $\sim 5 \times 10^{-4}$, `L_energy` and `L_walls_t` jump from $\sim 10^{-15}$ to $\sim 10^{-6}\text{–}10^{-4}$.

* **Softmax saturation:** `ratios_previous` and `ratios_initial` divide by `self.temperature * 0.0 + 1e-12`, producing ratios of $10^6\text{–}10^8$ against $\sim 1.0$ for every other term. `_softmax_times_k` assigns **100% of the weight budget (**$K = 15$**)** to whichever thermal term spiked largest and $0.0$ to all other terms.

* **Stage-long corruption:** `self.initial` is never reset within a stage. Every random lookback ($\rho = 0$, $\sim 1\%$ of steps) slams `lam_initial` to `15.0` on one thermal term and `0.0` on everything else, starving unfloored terms (`doors`, `sealed`, `ic`) while heavily penalizing `energy`/`walls_t` and pushing $\theta$ back toward $\theta_{\text{room}}$.

**Recommended Fix (`training/train_rans_temperature.py`):**

Add a denominator floor (`ref_floor`) and a ratio cap (`ratio_cap`) in `LossBalancer` so terms that start at exact zero cannot saturate the softmax:

```python
class LossBalancer(Generic[BalancerKey]):
    def __init__(
        self,
        keys: Sequence[BalancerKey],
        alpha: float = 0.95,
        beta: float = 0.99,
        temperature: float = 1.0,
        eps: float = 1e-12,
        ref_floor: float = 1e-4,
        ratio_cap: float = 10.0,
        enabled: bool = True,
        generator: torch.Generator | None = None,
        floors: Mapping[BalancerKey, float] | None = None,
    ) -> None:
        self.keys = list(keys)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.temperature = float(temperature)
        self.eps = float(eps)
        self.ref_floor = float(ref_floor)
        self.ratio_cap = float(ratio_cap)
        self.enabled = bool(enabled)
        self.generator = generator
        self.floors: Dict[BalancerKey, float] = dict(floors or {})
        self.weights: Dict[BalancerKey, float] = {
            key: max(1.0, float(self.floors.get(key, 0.0))) for key in self.keys
        }
        self.initial: Dict[BalancerKey, float] | None = None
        self.previous: Dict[BalancerKey, float] = {}

    def _ratio(self, current: float, reference: float) -> float:
        denom = self.temperature * max(reference, self.ref_floor) + self.eps
        return min(current / denom, self.ratio_cap)
```

Then in `LossBalancer.update`:

```python
        ratios_previous = {
            key: self._ratio(value, self.previous.get(key, value))
            for key, value in values.items()
        }
        ratios_initial = {
            key: self._ratio(value, self.initial.get(key, value))
            for key, value in values.items()
        }
```

**Recommended Unit Test (`tests/test_rans_temperature_training.py`):**

```python
def test_loss_balancer_does_not_saturate_when_terms_start_at_zero():
    keys = ["momentum_x", "energy", "windows_t", "walls_t", "doors"]
    balancer = LossBalancer(keys, generator=torch.Generator().manual_seed(0))
    # Step 0: exact baseline init -> walls_t and energy ~ 0
    balancer.update(
        {
            "momentum_x": torch.tensor(1e-2),
            "energy": torch.tensor(1e-16),
            "windows_t": torch.tensor(8e-2),
            "walls_t": torch.tensor(1e-14),
            "doors": torch.tensor(1e-2),
        }
    )
    # Step 1: temperature head moves slightly -> walls_t and energy become O(1e-4)
    weights = balancer.update(
        {
            "momentum_x": torch.tensor(1e-2),
            "energy": torch.tensor(5e-4),
            "windows_t": torch.tensor(7.5e-2),
            "walls_t": torch.tensor(2e-4),
            "doors": torch.tensor(1e-2),
        }
    )
    assert max(weights.values()) < 3.0
    assert min(weights.values()) > 0.2
```

### 2.2 High: Warm-Starting from v4 Copies Polluted $\theta$ Columns

Tasks 4 and 5 warm-start from the failed v4 checkpoint (`outputs/2026-12-15/rans_temperature/model_final.pth`) and copy all 137 columns of `first.weight`, including columns `135:137` (measured norm `0.41`).

* In that failed v4 run, $\theta$ was stuck at `0.5`, so `momentum_z` applied a **spurious buoyancy force** $Ri_0 (0.5 - \theta_{\text{room}})$ everywhere—even in isothermal rooms. Columns `135:137` learned to respond to that bogus force.

* Copying them into v5 injects pre-existing `A12_isothermal_drift` into the velocity field at step 0.

**Recommended Fix (`training/train_rans_temperature.py`):**

Either warm-start from the clean v3 parent (`outputs/2026-12-14/rans_ns_finetune/model_final.pth`), **or** always zero the last two $\theta$ columns of `first.weight` in `load_airflow_into_thermal` (and tighten the width check at the same time):

```python
def load_airflow_into_thermal(
    model: FourierMLP, old_state: Mapping[str, torch.Tensor]
) -> None:
    """Copy every shape-matching airflow tensor; leave the temperature branch at its fresh init.

    Accepts a v3 (10-column, 2*n_f+7 lift) or v4_thermal (12-column, 2*n_f+9 lift) state dict.
    Only the airflow columns (up to ``2*n_f + 7``) of ``first.weight`` are copied; the two theta
    columns are always zeroed so polluted weights from a collapsed thermal run are never carried
    over.
    """
    own = model.state_dict()
    old_first = old_state["first.weight"]
    new_width = int(own["first.weight"].shape[1])
    airflow_width = new_width - 2  # 2 * n_f + 7 (space Fourier + tau + 6 mu)
    old_width = int(old_first.shape[1])
    if old_first.shape[0] != own["first.weight"].shape[0] or old_width not in (
        airflow_width,
        new_width,
    ):
        raise ValueError(
            f"warm-start first.weight has shape {tuple(old_first.shape)}, "
            f"expected ({own['first.weight'].shape[0]}, {airflow_width} or {new_width})"
        )
    own["first.weight"].zero_()
    own["first.weight"][:, :airflow_width].copy_(
        old_first[:, :airflow_width].to(dtype=own["first.weight"].dtype)
    )
    copied = 0
    for key, tensor in old_state.items():
        if key == "first.weight" or key.startswith("temperature."):
            continue
        if key in own and tuple(own[key].shape) == tuple(tensor.shape):
            own[key].copy_(tensor.to(dtype=own[key].dtype))
            copied += 1
    if copied == 0:
        raise ValueError("warm-start checkpoint has no shared weight tensors to copy")
    model.load_state_dict(own)
```

*(Note: Update the v4 warm-start test in Task 2.1 to assert `torch.allclose(state["first.weight"][:, :-2], old_state["first.weight"][:, :-2])` and `torch.all(state["first.weight"][:, -2:] == 0.0)`.)*

## 3. Medium-Severity Issues

### 3.1 `A14_thermal_response` Is Trivially `0.6` at Step 0 on v5

In Task 3.2(b), `A14_thermal_response` is defined as $\text{RMS}(\theta_{\text{hot}} - \theta_{\text{cold}})$ on isothermal rooms $(0.8, 0.8)$ vs. $(0.2, 0.2)$. With the $\theta_{\text{room}}$-baseline architecture, this reads `0.6000` even with completely dead weights.

**Recommended Fix (`training/train_rans_temperature.py` in `audit_field`):**

Compute `A14_thermal_response` from the non-isothermal `(0.0, 0.5)` case already evaluated inside the A11 loop:

```python
    a11_violations = []
    noniso_theta_dev = float("nan")
    for theta_in, theta_room in (
        (0.0, 0.5),
        (0.2, 0.8),
        (0.5, 0.5),
        (0.8, 0.2),
        (1.0, 0.5),
    ):
        thermal_field = field_at(
            interior_points,
            np.repeat(half, len(interior_points), axis=0),
            1.0,
            theta_in=theta_in,
            theta_room=theta_room,
        )
        theta_values = thermal_field.theta.detach().cpu().numpy().ravel()
        if theta_in == 0.0 and theta_room == 0.5:
            noniso_theta_dev = float(np.sqrt(((theta_values - theta_room) ** 2).mean()))
        low, high = min(theta_in, theta_room), max(theta_in, theta_room)
        violation = np.maximum(0.0, np.maximum(low - theta_values, theta_values - high))
        a11_violations.append(float(violation.max()) * scales.t_span)
    numbers["A11_thermal_bounds_violation"] = float(max(a11_violations))
    numbers["A14_thermal_response"] = noniso_theta_dev
```

This reports `0.0000` on a collapsed or room-echo head and grows as the cold jet penetrates the room.

### 3.2 Contradiction on v5 $\to$ v5 Warm Start

Task 2.2(b) calls `model.load_state_dict(payload["model"])` when `saved_arch == MODEL_ARCH`, which *does* copy the temperature head, whereas the Risks section states *"Warm-starting never copies the temperature head."* Update the Risks note to reflect that v5 $\to$ v5 warm-starts preserve the trained thermal head (which is desirable for fine-tuning), or add an explicit `--reset-thermal-head` flag if you ever want to discard it.

## 4. Minor Notes & Plan Typos

* **Logit-space boundary sensitivity:** With `theta_logit(theta_room) + head`, the sigmoid slope $\partial\theta/\partial\text{logit} = 1.10\,p(1-p)$ is $\sim 6\times$ smaller at $\theta_{\text{room}} \in \{0, 1\}$ (`0.048`) than at `0.5` (`0.275`), and reaching $\theta_{\text{in}} = 1.0$ from $\theta_{\text{room}} = 0.0$ requires $\Delta\text{logit} = +6.09$. Learning near the temperature extremes will be slower than near `0.5`.

* **Task 4 expectation for `A12`:** The note *"A12_isothermal_theta_dev small (tens of °C at 800 steps is possible...)"* is backwards—`A12_isothermal_theta_dev` starts at `0.0000` ($0\,^\circ\text{C}$) at step 0 in v5. Drifting to tens of $^\circ\text{C}$ ($0.3\text{–}1.0$ in $\theta$) by 800 steps would indicate instability (e.g., ReLoBraLo blow-up), not normal early training.

* **Count typos:** The `433_989` parameter assertion in Task 1.1 is exact (`383,300` trunk/flow + `50,689` new thermal branch), so the net increase over v4 (`399,813`) is **+34,176** parameters (not +50,689). Task 1.1's red-run comment says *"3 failures"* and lists 4.

## 5. Optional Architectural Upgrade: Mixing-Fraction Parameterization

To eliminate both the logit-saturation asymmetry at $\theta_{\text{room}} \in \{0, 1\}$ and any possibility of isothermal drift (`A12`), consider parameterizing the temperature branch as a mixing fraction:

$$
\theta = \theta_{\text{room}} + (\theta_{\text{in}} - \theta_{\text{room}}) \cdot \phi\!\big(h_0, \tau, \mu, \theta_{\text{in}}, \theta_{\text{room}}\big)
$$

with $\phi = \sigma(\text{head})$ (strictly enforcing `A11 == 0`) or $\phi = 1.10\,\sigma(\text{head}) - 0.05$ (preserving non-zero gradients at $\phi \in \{0, 1\}$):

```python
        # In FourierMLP.__init__:
        self.temperature = nn.Sequential(
            nn.Linear(width + self.param_dims, TEMPERATURE_HEAD_WIDTH),
            nn.SiLU(),
            nn.Linear(TEMPERATURE_HEAD_WIDTH, TEMPERATURE_HEAD_WIDTH),
            nn.SiLU(),
            nn.Linear(TEMPERATURE_HEAD_WIDTH, 1),
        )
        # Small non-zero init near phi ~ 0.07: tiny buoyancy shock at step 0,
        # exact isothermal invariance, and non-zero initial L_walls_t / L_energy.
        nn.init.zeros_(self.temperature[-1].weight)
        nn.init.constant_(self.temperature[-1].bias, -2.5)
```

```python
    # In FourierMLP.forward:
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        encoded = self.encode(features)
        hidden_first = self.activations[0](self.first(encoded))
        hidden = hidden_first
        for index, linear in enumerate(self.hidden):
            hidden = self.activations[index + 1](linear(hidden))
        thermal_input = torch.cat(
            [hidden_first, features[:, self.spatial_dims :]], dim=-1
        )
        theta_in = features[:, -2:-1]
        theta_room = features[:, -1:]
        phi = torch.sigmoid(self.temperature(thermal_input))
        theta = theta_room + (theta_in - theta_room) * phi
        return torch.cat([self.velocity(hidden), self.pressure(hidden), theta], dim=-1)
```

Benefits:

* **Exact isothermal invariance:** When $\theta_{\text{in}} = \theta_{\text{room}}$, $\theta \equiv \theta_{\text{room}}$ identically (`A12_isothermal_theta_dev == 0` at every iteration).

* **Uniform boundary targets:** Open windows always target $\phi = 1$ and walls always target $\phi = 0$, regardless of $\theta_{\text{room}}$—no $6\times$ gradient attenuation at $\theta_{\text{room}} \in \{0, 1\}$.

* **No maximum-principle violation:** With `torch.sigmoid`, `A11_thermal_bounds_violation == 0.0` by construction.

## 6. Action Checklist Before Preflight

1. **Fix `LossBalancer`:** Add `ref_floor` and `ratio_cap` and add the zero-init saturation unit test.

2. **Clean warm-start weights:** Warm-start from v3 (`rans_ns_finetune/model_final.pth`) or zero `first.weight[:, -2:]` in `load_airflow_into_thermal` when loading v4.

3. **Fix `A14_thermal_response`:** Log non-isothermal `RMS(theta - theta_room)` at `(0.0, 0.5)` in `audit_field` instead of the trivially satisfied isothermal span.

4. **Tighten `load_airflow_into_thermal`:** Enforce `old_width in (airflow_width, new_width)` and align the Risks note on v5 $\to$ v5 warm-starts.