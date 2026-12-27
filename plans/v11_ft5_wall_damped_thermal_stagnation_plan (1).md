# v11 ft5 Thermal Stagnation Fix: Wall-Damped Background Mixing (`ENERGY_EPS_U`) & Local Transport Scaling (Consolidated)

Target files:
* `training/train_rans_temperature.py` (HEAD `2b22195`, after `ft5_calib`)
* `tests/test_equation_fixes.py`
* `tests/test_rans_v11_engine.py` (`_reference_interior_residuals`)
* `docs/build_model_docs.py` (+ rebuilt `docs/rans-thermal.html`)

Base checkpoint:
* Training machine (M5): `outputs/2026-12-25/rans_v11_ft4/model_final.pth`
* Local checkout sync: `outputs/2026-12-24/rans_v11_ft4/model_final.pth`

Validated airflow baseline (`rans_v11_ft5_calib`, `4,000` steps at HEAD `2b22195`):
* Audit `A4 = 0.4471` (`-18.2%` vs. `ft4`'s `0.5466`, strictly falling `0.4678 -> 0.4471`),
* Macro-scale finite-difference divergence `fd_probe = 0.4110` (**better** than `v7 ft5`'s `0.4362`),
* `shut_abs_ratio = 0.000%` across all three shut-window cases,
* 39-pane open delivery tightened to `0.9628–1.0396`,
* Single-window thermal BC RMS improved to `0.2329–0.2802 °C`.

All changes below preserve `MODEL_ARCH = "fourier_mlp_v11_steady_msrff"`, network shapes (`5 × 320`, `636,169` parameters), `Scales`, `FluidMask`, `nu_eff`, and all boundary losses, so `warm_start_from()` loads `rans_v11_ft4/model_final.pth` directly with **zero retraining from scratch**.

---

## 1. Diagnosis: Why Wall-Damped Mixing + Local Scaling Beats a Uniform `1e-3` Clamp

In `rans_v11_ft5_calib`, `FluidMask.shut_inlet_mask` (`INLET_THERMAL_DELTA_M = 0.05`) sealed shut window apertures cleanly (`22.00 °C` at `0–0.06 m`), yet `progress/iter_004000.png` (`window 2 only 0.80`) and `probe_ft5_lobes.py` still show `16.86–18.60 °C` ghost cold lobes sitting `0.6–2.0 m` inside the `22.00 °C` room in front of shut windows `1, 3, 4, 5, 6`.

* **Why `R_energy` is blind to stagnant lobes today:** With room reference scales $L_{\text{ref}} = 7.7355\text{ m}$, $U_{\text{ref}} = 12.510\text{ m/s}$, $Re_0 = 6.4085\times 10^6$, $H = 3.136\text{ m}$, $\operatorname{Pr}_{\text{lam}} = 0.71$, and $\operatorname{Pr}_t = 0.85$, dead zones behind shut windows ($|\mathbf{u}| \approx 0.01\text{–}0.02\text{ m/s}$) have Chen & Xu (`eps_u = 1e-3`) thermal diffusivity $\alpha_{\text{eff}} \approx 2.5\times 10^{-6}\text{–}3.7\times 10^{-6}$. A `5 °C` ghost lobe ($\Delta\theta = 5/30 = 0.167$, width $W \approx 1.0\text{ m}$) has dimensionless curvature $|\nabla_{\tilde{\mathbf{x}}}^2\theta| \approx 10\text{–}15$, giving $R_{\text{energy}}^2 \approx 10^{-9}$ — **five orders of magnitude smaller** than `L_energy = 2.71e-4` in `ft5_calib`.
* **Why a spatially uniform `torch.clamp(alpha_eff, min=1e-3)` is flawed:**
  1. In Chen & Xu, reaching $\alpha_t = 10^{-3}$ ($\alpha_{\text{phys}} = 0.0968\text{ m}^2/\text{s}$) requires $|\mathbf{u}| = 6.77\text{ m/s} > u_{\max} = 5.0\text{ m/s}$, overriding turbulence across `> 99%` of the room and over-diffusing `mu = 0.08` buoyant cold plumes (`12.1×` larger than `D_OCC_MAX = 0.008 m²/s` in `train_scalars_pinn.py`).
  2. It disables near-wall Prandtl damping ($l_m(d_{\text{wall}}) \to 0$) across `walls_t` and `shut_inlet_mask`'s `0.05 m` ramp ($|\nabla_{\tilde{\mathbf{x}}}^2\theta| \approx 3,000$), spiking near-wall $R_{\text{energy}}^2$ to `~9.4` (`~35,000×` `L_energy`).
  3. Un-detached `uvw` inside `energy_residual` leaks thermal gradients back into `uvw` and `div(u)`, risking regression of `A4 = 0.4471` / `fd_probe = 0.4110`.

---

## 2. Mathematical Formulation & Literature Basis

### 2.1 Wall-Damped Thermal Diffusivity (`ENERGY_EPS_U = 0.05`) + Exact Detached Spatial Gradient

Compute the thermal eddy diffusivity from **live** `interior.uvw` (so $\nabla_{\tilde{\mathbf{x}}}\alpha_{\text{eff,en}}$ captures both $l_m \nabla|\tilde{\mathbf{u}}|$ across jet shear layers and $|\tilde{\mathbf{u}}|\nabla l_m$ near walls), differentiate once with `create_graph=False, retain_graph=True`, and `.detach()` both `alpha_eff_en` and `alpha_grad_en`:

$$\nu_{t,\text{en}}(\mathbf{x}) = 0.03874\,\sqrt{|\tilde{\mathbf{u}}|^2 + \epsilon_{u,\text{en}}^2}\,\frac{l_m(d_{\text{wall}})}{L_{\text{ref}}}, \qquad \epsilon_{u,\text{en}} = \texttt{ENERGY\_EPS\_U} = 0.05$$

$$\alpha_{\text{tmp}}(\mathbf{x}) = \frac{\max(1/Re_0,\,\nu_{\text{floor}})}{\operatorname{Pr}_{\text{lam}}} + \frac{\nu_{t,\text{en}}(\mathbf{x})}{\operatorname{Pr}_t}$$

$$\alpha_{\text{eff,en}}(\mathbf{x}) = \operatorname{detach}\!\big(\alpha_{\text{tmp}}(\mathbf{x})\big), \qquad \nabla_{\tilde{\mathbf{x}}}\alpha_{\text{eff,en}} = \operatorname{detach}\!\big(\nabla_{\tilde{\mathbf{x}}}\alpha_{\text{tmp}}(\mathbf{x})\big)$$

* **Why live `uvw` + `create_graph=False` is both exact and insulated:** Detaching `uvw` *before* differentiating $\alpha_{\text{tmp}}$ would drop `~98%` of $\nabla\alpha_t$ in the room core where $l_m(d_{\text{wall}}) \approx H/10$ is constant. Computing `alpha_grad_en` from live `interior.uvw` with `create_graph=False` and detaching both tensors gives the exact spatial diffusivity gradient while attaching **zero** autograd path from `L_energy` into `model.velocity`, `model.hidden`, `model.pressure`, or `model.buoyancy_vel`, and retaining **zero** second-order `grid_sample` graph.

### 2.2 Detached Local Transport Normalization (`ENERGY_TRANSPORT_REF_U = 0.25`)

$$s_{\text{en}}(\mathbf{x}) = \begin{cases} \operatorname{clamp}\!\left(\dfrac{\sqrt{|\tilde{\mathbf{u}}_{\text{detached}}|^2 + \epsilon_{u,\text{en}}^2}}{u_{\text{ref,en}}},\ \max=1.0\right) & \text{if } \max_k \mu_k > 0 \\[8pt] 1.0 & \text{if } \max_k \mu_k = 0 \end{cases}, \qquad u_{\text{ref,en}} = 0.25$$

| Quantity | Current (`ft5_calib`) | Uniform `clamp(alpha, 1e-3)` | **This Plan (`ENERGY_EPS_U = 0.05` + `s_en`)** |
| --- | --- | --- | --- |
| Core stagnant $\tilde{\alpha}$ ($\alpha_{\text{phys}}$) | `2.5e-6` (`0.00024 m²/s`) | `1.0e-3` (`0.0968 m²/s`) | **`9.26e-5` (`0.00896 m²/s`, $\approx$ `D_OCC_MAX`)** |
| Wall $\tilde{\alpha}$ at `d = 0.05 m` / `0.00 m` | `3.4e-7` / `2.2e-7` | `1.0e-3` / `1.0e-3` (**blows up**) | **`6.25e-6` / `2.20e-7` (wall-damped)** |
| Velocity range where Chen & Xu is overridden | `< 0.013 m/s` | `< 6.77 m/s` (>99% of room) | **`< 0.63 m/s` (dead zones only)** |
| Stagnant `5 °C` lobe squared loss contribution | `~1e-9` (blind) | `2.25e-4` | **`4.8e-5 – 2.6e-4` (active, `25×` scale boost)** |
| `mu = 0.08` buoyant cold-jet Péclet ($Pe_L / Pe_W$) | `580 / 60` | `32 / 3.3` (**washed out**) | **`291 / 30` (sharp plume preserved)** |
| Backprop from `L_energy` into `uvw` / `div(u)` | Active | Active (**risk to `A4`**) | **Detached (`uvw` & `A4` insulated)** |

### 2.3 Literature References

1. **Chen & Xu (1998)**, *"A zero-equation turbulence model for indoor airflow simulation"* (*Energy and Buildings*, 28(2), 137–144; see also **Eivazi et al., 2022**, *Phys. Fluids* 34): Indoor zero-equation eddy diffusivity $\alpha_t \propto l_m(d_{\text{wall}})\,u_{\text{mix}}$ requires $l_m(d_{\text{wall}}) \to 0$ at solid walls to preserve thermal boundary layers.
2. **Wang, Teng & Perdikaris (2021)**, *"Understanding and mitigating gradient flow pathologies in physics-informed neural networks"* (*SIAM J. Sci. Comput.*, 43(5), A3055–A3081) & **Krishnapriyan et al. (2021)** (NeurIPS 34): Multi-scale PDE residuals starve low-velocity regions unless normalized by local detached operator scales (already implemented in `train_scalars_pinn.py::cdr_residual()`).
3. **Botarelli et al. (2025)** (*Eng. Appl. Artif. Intell.* 148) & **Tsgoev et al. (2026)** (*Results in Engineering* 30): One-way detached velocity-to-scalar coupling protects converged velocity divergence (`A4`, `fd_probe`) from thermal loss re-weighting.

---

## 3. Implementation Tasks (Test-First)

### Task 1.1 — Add Failing Unit Tests & Sync Engine Reference (RED)

1. Append to `tests/test_equation_fixes.py` (waking up `model.temperature[-1]` and `model.buoyancy_vel[-1]` from their zero initialization so `grad_theta`, `lap_theta`, and both velocity heads are actively exercised):

```python
def test_wall_damped_energy_mixing_boosts_stagnant_core_preserves_walls_and_insulates_velocity():
    """Stagnant core points get wall-damped background mixing (ENERGY_EPS_U = 0.05) and 5x
    transport scaling (25x squared), wall points drop back to molecular alpha_lam, jet shear
    keeps exact grad(alpha_eff_en), and L_energy does not backpropagate into velocity heads."""
    module = train_rans_temperature
    geometry, scales, grids, _ = _thermal_scene()
    mask = module.FluidMask(
        grids.mask,
        0.12,
        closed_windows=geometry.closed_windows,
        active_inlets=geometry.inlets,
    )
    assert module.ENERGY_EPS_U == 0.05
    assert module.ENERGY_TRANSPORT_REF_U == 0.25

    rng = np.random.default_rng(3)
    centre_pt = np.asarray(scales.centre, dtype=np.float64).reshape(1, 3)
    shut_pane_pt = module.sample_patch(geometry.inlets[0], 1, rng)
    pts = np.concatenate([centre_pt, shut_pane_pt], axis=0)
    params = np.tile([0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.2, 0.7], (2, 1))
    features = module.to_features(pts, params, scales)
    stage = module.Stage(
        label="test",
        iterations=1,
        lr=1e-4,
        parameterised=True,
        points=module.SampleConfig(2, 4, 4),
        rar=False,
    )

    # 1. Non-zero velocity & spatial theta gradients: exact grad(alpha_eff_en) + insulated velocity
    torch.manual_seed(0)
    model = module.FourierMLP(n_f=8, width=16, layers=2).to(torch.float64)
    with torch.no_grad():
        torch.nn.init.normal_(model.temperature[-1].weight, std=0.2)
        torch.nn.init.normal_(model.buoyancy_vel[-1].weight, std=0.1)

    res = module.interior_residuals(model, mask, features, scales, stage)
    field = module.evaluate(model, mask, features, scales)
    assert field.grad_theta is not None and float(field.grad_theta[0].abs().max()) > 1e-5
    assert field.lap_theta is not None and float(field.lap_theta[0].abs().max()) > 1e-5

    nu_t_en = module.eddy_viscosity(
        field.uvw,
        field.wall_distance,
        scales.h_room,
        scales.l_ref,
        eps_u=module.ENERGY_EPS_U,
    )
    alpha_lam = 1.0 / (scales.re_0 * scales.pr_laminar)
    alpha_tmp = alpha_lam + nu_t_en / scales.pr_turbulent
    alpha_grad = torch.autograd.grad(
        alpha_tmp.sum(), field.coords, create_graph=False, retain_graph=True
    )[0].detach()
    speed_en = torch.sqrt(
        (field.uvw.detach() ** 2).sum(dim=1, keepdim=True) + module.ENERGY_EPS_U**2
    )
    scale_en = torch.clamp(
        speed_en / module.ENERGY_TRANSPORT_REF_U, max=1.0
    ).detach()
    raw_en = module.energy_residual(
        field.uvw.detach(),
        field.theta,
        field.theta_room,
        field.coords,
        alpha_tmp.detach(),
        jac=field.jacobian.detach() if field.jacobian is not None else None,
        grad_theta=field.grad_theta,
        lap_theta=field.lap_theta,
        alpha_grad=alpha_grad,
    )
    assert torch.allclose(res["energy"], raw_en / scale_en, atol=1e-12)
    assert float(alpha_grad[0].abs().max()) > 1e-6  # non-zero shear gradient in room core

    model.zero_grad(set_to_none=True)
    res["energy"].pow(2).mean().backward()
    assert (
        model.velocity.weight.grad is None
        or float(model.velocity.weight.grad.abs().max()) == 0.0
    )
    assert (
        model.buoyancy_vel[-1].weight.grad is None
        or float(model.buoyancy_vel[-1].weight.grad.abs().max()) == 0.0
    )

    # 2. Pure stagnant check: core alpha_en ~ 9.26e-5, shut wall pane == alpha_lam, scale == 0.20
    with torch.no_grad():
        model.velocity.weight.zero_()
        model.velocity.bias.zero_()
        model.buoyancy_vel[-1].weight.zero_()
        model.buoyancy_vel[-1].bias.zero_()
    res_stag = module.interior_residuals(model, mask, features, scales, stage)
    field_stag = module.evaluate(model, mask, features, scales)
    nu_t_stag = module.eddy_viscosity(
        field_stag.uvw,
        field_stag.wall_distance,
        scales.h_room,
        scales.l_ref,
        eps_u=module.ENERGY_EPS_U,
    )
    alpha_stag = alpha_lam + nu_t_stag / scales.pr_turbulent
    assert float(alpha_stag[0]) > 7.5e-5
    assert abs(float(alpha_stag[1]) - alpha_lam) < 1e-12
    alpha_grad_stag = torch.autograd.grad(
        alpha_stag.sum(), field_stag.coords, create_graph=False, retain_graph=True
    )[0].detach()
    raw_stag = module.energy_residual(
        field_stag.uvw.detach(),
        field_stag.theta,
        field_stag.theta_room,
        field_stag.coords,
        alpha_stag.detach(),
        jac=field_stag.jacobian.detach() if field_stag.jacobian is not None else None,
        grad_theta=field_stag.grad_theta,
        lap_theta=field_stag.lap_theta,
        alpha_grad=alpha_grad_stag,
    )
    assert torch.allclose(res_stag["energy"], raw_stag / 0.20, atol=1e-12)
```

2. Update `_reference_interior_residuals()` in `tests/test_rans_v11_engine.py` so its `"energy"` entry uses `ENERGY_EPS_U`, `create_graph=False` detached `alpha_eff_en` / `alpha_grad_en`, detached `uvw` / `jac`, and `/ energy_scale` matching `interior_residuals()`.

Run RED proof:

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_equation_fixes.py -k wall_damped_energy_mixing
```

Expected: `AttributeError: module 'training.train_rans_temperature' has no attribute 'ENERGY_EPS_U'`.

---

### Task 1.2 — Implement in `training/train_rans_temperature.py` (GREEN)

1. Add the two constants next to `Q_RATIO_FLOOR_SLAB`:

```python
ENERGY_EPS_U = 0.05
"""Dimensionless background mixing-speed floor (0.05 * U_ref = 0.625 m/s) for the steady energy
diffusivity only. Gives core stagnant alpha_eff ~ 9.26e-5 (0.00896 m^2/s, matching indoor
background mixing D_OCC_MAX = 0.008 m^2/s) so dead zones behind shut windows relax to theta_room,
while keeping Chen & Xu's l_m(d_wall) -> 0 wall damping intact and active jets (Pe_L = 290-550)
sharp."""
ENERGY_TRANSPORT_REF_U = 0.25
"""Reference dimensionless transport speed (~3.1 m/s) normalizing R_energy: caps the stagnant-zone
residual boost at ENERGY_TRANSPORT_REF_U / ENERGY_EPS_U = 5x (25x squared) and 1.0x in fast jets."""
```

2. In `interior_residuals()`:
   * Replace `nu_eff, alpha_eff = _effective_viscosities(interior, scales, stage.nu_floor)` with `nu_eff = _effective_viscosity(interior, scales, stage.nu_floor)` so `ruff` `F841` never fires on an unused `alpha_eff` local variable.
   * Compute `alpha_tmp` from **live** `interior.uvw`, differentiate once with `create_graph=False, retain_graph=True`, detach both `alpha_eff_en` and `alpha_grad_en`, and normalize `"energy"` by `energy_scale` (leaving `nu_eff`, `nu_grad`, `"momentum"`, and `"continuity"` 100% untouched):

```python
    interior = evaluate(model, mask_module, features, scales)
    nu_eff = _effective_viscosity(interior, scales, stage.nu_floor)
    if nu_eff.requires_grad:
        nu_grad = torch.autograd.grad(
            nu_eff.sum(),
            interior.coords,
            create_graph=True,
            retain_graph=True,
        )[0]
    else:
        nu_grad = torch.zeros_like(interior.coords)
    mom = momentum_residual(
        interior.uvw,
        interior.pressure,
        interior.coords,
        nu_eff,
        jac=interior.jacobian,
        lap=interior.laplacian,
        div_grad=interior.div_grad,
        nu_grad=nu_grad,
        theta=interior.theta,
        theta_room=interior.theta_room,
        ri_0=scales.ri_0,
    )
    force_scale = momentum_force_scale(features, scales)

    # Wall-damped background thermal diffusivity for energy only: computed from live uvw so
    # alpha_grad_en captures jet shear gradients, then detached (create_graph=False) alongside
    # uvw/jacobian so L_energy cannot perturb velocity divergence or retain a second-order graph.
    uvw_detached = interior.uvw.detach()
    jac_detached = (
        interior.jacobian.detach() if interior.jacobian is not None else None
    )
    nu_t_en = eddy_viscosity(
        interior.uvw,
        interior.wall_distance,
        scales.h_room,
        scales.l_ref,
        eps_u=ENERGY_EPS_U,
    )
    laminar_en = torch.clamp(
        torch.as_tensor(
            1.0 / scales.re_0, dtype=nu_t_en.dtype, device=nu_t_en.device
        ),
        min=float(stage.nu_floor),
    )
    alpha_tmp = laminar_en / float(scales.pr_laminar) + nu_t_en / float(
        scales.pr_turbulent
    )
    if alpha_tmp.requires_grad:
        alpha_grad_en = torch.autograd.grad(
            alpha_tmp.sum(),
            interior.coords,
            create_graph=False,
            retain_graph=True,
        )[0].detach()
    else:
        alpha_grad_en = torch.zeros_like(interior.coords)
    alpha_eff_en = alpha_tmp.detach()
    speed_en = torch.sqrt(
        (uvw_detached**2).sum(dim=1, keepdim=True) + ENERGY_EPS_U**2
    )
    mu_active = features[:, 3:9].amax(dim=1, keepdim=True) > 0.0
    energy_scale = torch.where(
        mu_active,
        torch.clamp(speed_en / ENERGY_TRANSPORT_REF_U, max=1.0),
        torch.ones_like(speed_en),
    ).detach()
    return {
        "momentum": mom / force_scale,
        "continuity": continuity(interior) / interior_continuity_scale(features),
        "energy": energy_residual(
            uvw_detached,
            interior.theta,
            interior.theta_room,
            interior.coords,
            alpha_eff_en,
            jac=jac_detached,
            grad_theta=interior.grad_theta,
            lap_theta=interior.lap_theta,
            alpha_grad=alpha_grad_en,
        )
        / energy_scale,
    }
```

---

### Task 1.3 — Update Model Docs & Run Full Verification Gate

1. In `docs/build_model_docs.py` (`rans-thermal` `limits` tuple), document `ENERGY_EPS_U = 0.05` (wall-damped core background mixing $\approx 0.009\text{ m}^2/\text{s}$, $l_m(d_{\text{wall}}) \to 0$ at walls) and `ENERGY_TRANSPORT_REF_U = 0.25` (detached one-way transport normalization, up to `25×` squared weight in stagnant zones).
2. Rebuild `docs/rans-thermal.html` and run the full test & lint gate:

```bash
.venv/bin/python docs/build_model_docs.py
.venv/bin/python -m ruff format training/train_rans_temperature.py tests/test_equation_fixes.py tests/test_rans_v11_engine.py docs/build_model_docs.py
.venv/bin/python -m ruff check training/train_rans_temperature.py tests/test_equation_fixes.py tests/test_rans_v11_engine.py docs/build_model_docs.py --select E4,E7,E9,F
PYTHONPATH=. .venv/bin/python -m pytest -q
```

Expected: `355 passed`, `All checks passed!`.

---

## 4. Launch Command & Live Monitoring Gates

Because `ft5_calib` already passed the airflow screen (`A4 = 0.4471`, `fd_probe = 0.4110`, `0.000%` shut leak, `0.963–1.040` delivery) and `uvw` is detached inside `interior_residuals()["energy"]`, launch the full **16,000-step `rans_v11_ft5` run** directly from `rans_v11_ft4/model_final.pth` (`~6.7 h` on M5, one unbroken `1e-4 -> 1.5e-5` cosine, `0` RAR):

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft5 --device mps --no-terminal-images \
  --warm-start outputs/2026-12-25/rans_v11_ft4/model_final.pth \
  --fine-only
```

### Live Checkpoints (`4k / 8k / 12k / 16k`) & Final Acceptance Table

*(Schedule note: At step `4,000` of the `16,000`-step cosine, LR is still `8.75e-5`, whereas `ft5_calib` had already annealed to `1.50e-5` at step `4,000`. Expect `A4` to cross `ft5_calib`'s `0.4471` around step `6,000–8,000` and continue falling through `16,000`.)*

| Metric | `ft5_calib` (`4k`) | `4k` Live Check (`lr = 8.8e-5`) | `8k` Live Check (`lr = 5.8e-5`) | `16k` Final Target (`rans_v11_ft5`) |
| --- | ---: | --- | --- | --- |
| Audit `A4` ($\mu = 0.7$, AD) | `0.4471` | `<= 0.475` | `<= 0.440` | **`0.40 – 0.43`** |
| Macro-scale `fd_probe` ($\mu = 0.5$) | `0.4110` | — | — | **`<= 0.405`** (beats `v7`'s `0.4362`) |
| `single_window2_mu0.3` / `half_open` `A4` | `1.552` / `0.812` | — | — | **`<= 1.45`** / **`<= 0.78`** |
| `shut_abs_ratio` (all 3 shut cases) | `0.000%` | `0.000%` | `0.000%` | **`0.000%` (structural)** |
| 39-pane open delivery range | `0.963–1.040` | — | — | **`0.95 – 1.04`** |
| `A14_thermal_response` | `0.1577` | `>= 0.148` | `>= 0.150` | **`0.150 – 0.168`** (no plume wash-out) |
| `window 2 only 0.80` shut lobes (`0.6–2.0 m`) | `16.9–18.6 °C` | Receding on `iter_004000.png` | Mostly cleared on `iter_008000.png` | **`>= 20.5–22.0 °C`** (ghost plumes erased) |
| `low-speed buoyant 0.08` cold plumes | Sharp (`13–16 °C` core) | Sharp on `iter_004000.png` | Sharp on `iter_008000.png` | **Sharp plumes preserved** |

Once `rans_v11_ft5` completes at `16,000` steps, run `scripts/eval_rans_thermal.py` and `.hermes/scratch/probe_ft5_lobes.py`, and hand `rans_v11_ft5/model_final.pth` straight to `training/train_scalars_pinn.py`.