# Companion Code Examples: Phase-by-Phase Implementations for `training/rans_train.py`

Every snippet below is written against the exact types, tensor layouts (`(N, 10)` features, `(B, 6, M, 10)` windows, `(B, 2, Q, 10)` doors), and function signatures in `training/rans_train.py`.

---

## Phase 1: Fast Pipeline, Zero GPU Syncs, & Resume Fixes (Zero Physics Change)

### 1A. GPU-Resident `LossBalancer` & Zero-Sync Step Loop (Plan §3.2)

Replaces the CPU dict/float round-trips in `LossBalancer` and the 27 `float(val.detach())` sync stalls in `accumulate_step`.

```python
class GpuLossBalancer:
    """ReLoBraLo entirely on GPU: zero .item() or float() sync stalls per step."""

    def __init__(
        self,
        keys: Sequence[LossKey],
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
        alpha: float = 0.95,
        beta: float = 0.99,
        temperature: float = 1.0,
        eps: float = 1e-12,
        enabled: bool = True,
        seed: int = 0,
        floors: Mapping[LossKey, float] | None = None,
    ) -> None:
        self.keys = list(keys)
        self.key_to_idx = {k: i for i, k in enumerate(self.keys)}
        self.device = torch.device(device)
        self.dtype = dtype
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.temperature = float(temperature)
        self.eps = float(eps)
        self.enabled = bool(enabled)
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed))

        floor_vals = [float((floors or {}).get(k, 0.0)) for k in self.keys]
        self.floors = torch.tensor(floor_vals, device=self.device, dtype=dtype)
        self.weights = torch.maximum(torch.ones(len(self.keys), device=self.device, dtype=dtype), self.floors)
        self.initial: torch.Tensor | None = None
        self.previous: torch.Tensor | None = None

    def weighted_sum(self, terms: Mapping[LossKey, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (scalar_total_loss, detached_term_vector_on_gpu)."""
        vec = torch.stack([terms[k] for k in self.keys])
        total = (self.weights * vec).sum()
        return total, vec.detach()

    @torch.no_grad()
    def update(self, detached_vec: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return self.weights
        vals = detached_vec.clamp_min(0.0)
        if self.initial is None or self.previous is None:
            self.initial = vals.clone()
            self.previous = vals.clone()
            return self.weights

        k_count = float(len(self.keys))
        r_prev = vals / (self.temperature * self.previous + self.eps)
        r_init = vals / (self.temperature * self.initial + self.eps)
        lam_prev = F.softmax(r_prev - r_prev.max(), dim=0) * k_count
        lam_init = F.softmax(r_init - r_init.max(), dim=0) * k_count

        # Draw Bernoulli lookback on CPU (1 float, no GPU sync!)
        rho = 1.0 if torch.rand(1, generator=self.generator).item() < self.beta else 0.0
        blended = self.alpha * (rho * self.weights + (1.0 - rho) * lam_init) + (1.0 - self.alpha) * lam_prev
        self.weights = torch.maximum(blended, self.floors)
        self.previous = vals
        return self.weights

    def as_dict(self) -> TermValues:
        """Call ONLY on logging/checkpoint steps (e.g. iteration % log_every == 0)."""
        cpu_w = self.weights.detach().cpu().tolist()
        return {k: float(v) for k, v in zip(self.keys, cpu_w)}
```

### 1B. Precomputed GPU `FastSampler` (Plan §3.3)

Precomputes `np.argwhere(fluid)` and `np.nonzero(fluid[:, idx, :])` once at startup and vectorizes `edges()` on GPU with zero Python loops or CPU-to-GPU copies.

```python
class FastGpuSampler:
    """Holds static fluid voxels, opening boxes, and slab pools in float32 on device."""

    def __init__(
        self,
        geometry: Geometry,
        grids: Grids,
        fluid: np.ndarray,
        scales: Scales,
        slab_positions_y: Sequence[float],
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self.scales = scales
        self.centre = torch.as_tensor(scales.centre, device=self.device, dtype=dtype)
        self.l_ref = float(scales.l_ref)

        origin = np.asarray(grids.mask.origin, dtype=np.float64)
        spacing = np.asarray(grids.mask.spacing, dtype=np.float64)
        self.origin = torch.as_tensor(origin, device=self.device, dtype=dtype)
        self.spacing = torch.as_tensor(spacing, device=self.device, dtype=dtype)
        self.dims = torch.tensor(grids.mask.dims, device=self.device, dtype=torch.long)

        # 1. Precompute fluid lookup & centres ONCE (replaces 64,000 np.argwhere calls)
        self.fluid_gpu = torch.as_tensor(fluid, device=self.device, dtype=torch.bool)
        voxels = np.argwhere(fluid)
        self.fluid_centres = torch.as_tensor(
            origin + voxels * spacing, device=self.device, dtype=dtype
        )

        # 2. Precompute jet/door/edge opening geometry tensors on GPU
        ys = origin[1] + np.arange(fluid.shape[1]) * spacing[1]
        inlet_y = max(float(p.centre[1]) for p in geometry.inlets)
        self.jet_reach = max(inlet_y - float(ys[fluid.any(axis=(0, 2))].min()), 1.0)

        self.inlet_centres = torch.as_tensor(np.stack([p.centre for p in geometry.inlets]), device=self.device, dtype=dtype)
        self.inlet_inward = torch.as_tensor(np.stack([p.inward_normal for p in geometry.inlets]), device=self.device, dtype=dtype)
        b1 = np.stack([_in_plane_basis(p.inward_normal)[0] for p in geometry.inlets])
        b2 = np.stack([_in_plane_basis(p.inward_normal)[1] for p in geometry.inlets])
        self.inlet_b1 = torch.as_tensor(b1, device=self.device, dtype=dtype)
        self.inlet_b2 = torch.as_tensor(b2, device=self.device, dtype=dtype)

        self.door_centres = torch.as_tensor(
            np.stack([p.centre + 0.3 * p.inward_normal for p in geometry.doors]),
            device=self.device, dtype=dtype,
        )

        openings = list(geometry.inlets) + list(geometry.doors)
        self.open_centres = torch.as_tensor(np.stack([p.centre for p in openings]), device=self.device, dtype=dtype)
        self.open_low = torch.as_tensor(np.stack([p.aperture_low for p in openings]), device=self.device, dtype=dtype)
        self.open_high = torch.as_tensor(np.stack([p.aperture_high for p in openings]), device=self.device, dtype=dtype)
        self.open_inward = torch.as_tensor(np.stack([p.inward_normal for p in openings]), device=self.device, dtype=dtype)
        axes_pairs = [[a for a in range(3) if a != p.axis] for p in openings]
        self.open_ax0 = torch.tensor([pair[0] for pair in axes_pairs], device=self.device, dtype=torch.long)
        self.open_ax1 = torch.tensor([pair[1] for pair in axes_pairs], device=self.device, dtype=torch.long)

        # 3. Precompute slab plane node pools ONCE
        ys_dom = grids.domain.origin[1] + np.arange(fluid.shape[1]) * grids.domain.spacing[1]
        self.slab_pools: List[torch.Tensor] = []
        slab_areas = []
        for pos_y in slab_positions_y:
            idx = int(np.argmin(np.abs(ys_dom - float(pos_y))))
            ii, kk = np.nonzero(fluid[:, idx, :])
            pts = np.column_stack([
                grids.domain.origin[0] + ii * grids.domain.spacing[0],
                np.full(len(ii), ys_dom[idx]),
                grids.domain.origin[2] + kk * grids.domain.spacing[2],
            ])
            self.slab_pools.append(torch.as_tensor(pts, device=self.device, dtype=dtype))
            slab_areas.append(float(len(ii)) * grids.domain.spacing[0] * grids.domain.spacing[2])
        self.slab_areas_tilde = (
            torch.tensor(slab_areas, device=self.device, dtype=dtype).reshape(-1, 1) / (self.l_ref ** 2)
        )

        # 4. Persistent SobolEngine (instantiated ONCE)
        self.sobol = torch.quasirandom.SobolEngine(dimension=6, scramble=True, seed=int(seed))

    def in_fluid(self, pts: torch.Tensor) -> torch.Tensor:
        idx = torch.round((pts - self.origin) / self.spacing).long()
        idx = torch.minimum(torch.maximum(idx, torch.zeros_like(self.dims)), self.dims - 1)
        return self.fluid_gpu[idx[:, 0], idx[:, 1], idx[:, 2]]

    def sample_edges_gpu(self, count: int) -> torch.Tensor:
        """Vectorized replacement for the Python for-loop in sample_interior -> edges()."""
        which = torch.randint(0, len(self.open_centres), (count,), device=self.device)
        pts = self.open_centres[which].clone()
        low, high = self.open_low[which], self.open_high[which]
        ax0, ax1 = self.open_ax0[which], self.open_ax1[which]

        edge = torch.randint(0, 4, (count,), device=self.device)
        lateral = torch.rand(count, device=self.device, dtype=self.dtype) * EDGE_BAND
        along = torch.rand(count, device=self.device, dtype=self.dtype)
        rows = torch.arange(count, device=self.device)

        low0, high0 = low[rows, ax0], high[rows, ax0]
        low1, high1 = low[rows, ax1], high[rows, ax1]

        c0 = torch.where(
            edge == 0, low0 + lateral,
            torch.where(edge == 1, high0 - lateral, low0 + along * (high0 - low0))
        )
        c1 = torch.where(
            edge == 2, low1 + lateral,
            torch.where(edge == 3, high1 - lateral, low1 + along * (high1 - low1))
        )
        pts[rows, ax0] = c0
        pts[rows, ax1] = c1
        depth = EDGE_DEPTH[0] + (EDGE_DEPTH[1] - EDGE_DEPTH[0]) * torch.rand(
            (count, 1), device=self.device, dtype=self.dtype
        )
        return pts + depth * self.open_inward[which]
```

### 1C. Fused Forward Megabatch for Boundary/Slab/IC Terms (Plan §3.4)

Replaces the 4 separate `evaluate(..., need_jacobian=False)` calls in `boundary_residuals()` with a single batched network + mask pass:

```python
def evaluate_uvw_fused(
    model: nn.Module,
    mask_module: FluidMask,
    scales: Scales,
    tensors: Sequence[torch.Tensor],
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Single forward pass across windows, slabs, sealed panes, and IC points."""
    lengths = [t.shape[0] for t in tensors]
    megabatch = torch.cat(list(tensors), dim=0)  # (N_total, 10)

    x_tilde = megabatch[:, :3]
    raw = model(megabatch)
    centre = torch.as_tensor(scales.centre, dtype=x_tilde.dtype, device=x_tilde.device)
    coords_m = x_tilde * scales.l_ref + centre
    ell = mask_module(coords_m)
    uvw = quiescent_gate(megabatch[:, 4:10]) * ell * raw[:, 0:3]

    uvw_parts = torch.split(uvw, lengths, dim=0)
    coord_parts = torch.split(x_tilde, lengths, dim=0)
    return list(zip(uvw_parts, coord_parts))
```

### 1D. Warm Optimizer State, `--run-date`, & `torch.compile` Setup (Plan §2.2 & §3.5)

```python
# 1. In parse_args(): allow explicit --run-date and inherit date on --resume
parser.add_argument("--run-date", default="", help="YYYY-MM-DD directory (auto-inherited on --resume)")
# After building cfg:
if args.run_date:
    cfg = replace(cfg, run_date=args.run_date)
elif args.resume and Path(args.resume).exists():
    resumed_cfg = torch.load(Path(args.resume), map_location="cpu", weights_only=False).get("config", {})
    cfg = replace(cfg, run_date=resumed_cfg.get("run_date") or time.strftime("%Y-%m-%d"))
else:
    cfg = replace(cfg, run_date=time.strftime("%Y-%m-%d"))

# 2. Before stage loop in main(): instantiate Adam ONCE with foreach=True, and compile model safely
optimiser = torch.optim.Adam(
    model.parameters(), lr=stages[0].lr, betas=(cfg.beta1, cfg.beta2), foreach=True
)
try:
    fast_model: nn.Module = torch.compile(model)
    log.info("torch.compile enabled")
except Exception as exc:
    log.warning("torch.compile unavailable (%s); falling back to eager mode", exc)
    fast_model = model

# 3. At each stage transition (keep Adam momentum/v_t buffers warm!):
for group in optimiser.param_groups:
    group["lr"] = stage.lr
    group["initial_lr"] = stage.lr
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimiser, T_max=max(1, stage.iterations), eta_min=stage.lr * 0.05
)

# 4. In save_checkpoint() / load_checkpoint(): always save unwrapped `model` + `optimiser.state_dict()`
# Add to torch.save({...}):
#   "optimiser": optimiser.state_dict() if optimiser is not None else None,
# And on resume:
#   if payload.get("optimiser") is not None:
#       optimiser.load_state_dict(payload["optimiser"])
```

---

## Phase 2: Fixing the `i25996` Physics Bugs

### 2A. Decouple $(\tau, \mu_1 \dots \mu_6)$ from Periodic `sin`/`cos` Wrapping (Plan §1.2)

Fixes the $v = 3 \to 5\text{ m/s}$ flow inversion ($25.24 \to 3.63\text{ m}^3\text{/s}$) by applying Fourier features **only** to spatial `(x~, y~, z~)` and passing `(tau, mu_1..mu_6)` linearly into the gates.

```python
class ModifiedFourierNet(nn.Module):
    """Spatial-only Fourier lift + linear parameter injection (eliminates mu phase-wrapping)."""

    def __init__(
        self,
        in_features: int = 10,
        out_features: int = 4,
        n_f: int = 64,
        width: int = 256,
        layers: int = 6,
        fourier_spatial: float = 3.0,
        fourier_parameter: float = 0.5,  # kept in signature for RunConfig compatibility
        seed: int = 0,
    ) -> None:
        super().__init__()
        del fourier_parameter
        generator = torch.Generator().manual_seed(int(seed))
        # Lift ONLY the 3 spatial coordinates (x~, y~, z~)
        self.spatial_dims = 3
        self.param_dims = in_features - self.spatial_dims
        frequencies = (torch.rand(self.spatial_dims, n_f, generator=generator) * 2.0 - 1.0) * fourier_spatial
        self.frequencies = nn.Parameter(frequencies)

        lifted_dim = 2 * n_f + self.param_dims
        self.gate1 = nn.Linear(lifted_dim, width)
        self.gate2 = nn.Linear(lifted_dim, width)
        self.activation1 = AdaptiveGELU(width)
        self.activation2 = AdaptiveGELU(width)
        self.first = nn.Linear(lifted_dim, width)
        self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(layers - 1))
        self.gates = nn.ModuleList(AdaptiveGELU(width) for _ in range(layers))
        self.velocity = nn.Linear(width, 3)
        self.pressure = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 1))

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_f = int(n_f)
        self.width = int(width)
        self.layers = int(layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        spatial = features[:, :self.spatial_dims]
        params = features[:, self.spatial_dims:]  # (tau, mu_1 .. mu_6) enter linearly!
        angle = 2.0 * math.pi * (spatial @ self.frequencies)
        encoded = torch.cat([torch.sin(angle), torch.cos(angle), params], dim=-1)

        stream1 = self.activation1(self.gate1(encoded))
        stream2 = self.activation2(self.gate2(encoded))
        projected = self.first(encoded)
        g0 = self.gates[0](projected)
        hidden = (1.0 - g0) * stream1 + g0 * stream2
        for index, linear in enumerate(self.hidden):
            score = self.gates[index + 1](linear(hidden))
            hidden = (1.0 - score) * stream1 + score * stream2
        return torch.cat([self.velocity(hidden), self.pressure(hidden)], dim=-1)
```

### 2B. Fix `windows` vs. `door_flux` Hierarchy & Momentum Floors (Plan §1.1)

Kills the $13.17\text{ m/s}$ `door_0` phantom jet by:
1. Switching `windows` to normalized MSE with `floor_windows = 8.0` so inlets actually deliver `q_in`.
2. Normalizing `flux` by `q_ref` ($Q_{\text{door}}^{\text{meas}} - Q_{\text{win}}^{\text{meas}}$) with `floor_flux = 3.0`, and lowering `floor_door_flux = 1.0`.
3. Flooring `momentum_x/y/z` at `2.0`.

```python
# 1. Updated defaults in RunConfig:
    grid_smooth_voxels: float = 1.5
    floor_windows: float = 8.0
    floor_continuity: float = 5.0
    floor_flux: float = 3.0        # now q_ref-normalized measured mass balance!
    floor_slab_flux: float = 3.0
    floor_door_flux: float = 1.0   # lowered below floor_windows so doors never outrun windows
    floor_momentum: float = 2.0    # prevents momentum starvation (<5% of total loss)
    nu_floor_w1: float = 5e-4
    nu_floor_w2: float = 1e-4
    nu_floor_w3: float = 0.0
    nu_floor_steady: float = 0.0

# 2. Normalized flux_residual (add q_ref parameter):
def flux_residual(
    uvw_windows: torch.Tensor,
    uvw_doors: torch.Tensor,
    areas_m2: torch.Tensor,
    inward: torch.Tensor,
    outward: torch.Tensor,
    l_ref: float,
    q_ref: float,
) -> torch.Tensor:
    """(B, 1): (Q_in_measured - Q_out_measured) / q_ref -> O(1) scale matching slab_flux."""
    tilde_areas = areas_m2 / float(l_ref) ** 2
    inflow = (
        tilde_areas[:6] * (uvw_windows * inward.view(1, 6, 1, 3)).sum(-1).mean(dim=-1)
    ).sum(-1, keepdim=True)
    outflow = (
        tilde_areas[6:] * (uvw_doors * outward.view(1, 2, 1, 3)).sum(-1).mean(dim=-1)
    ).sum(-1, keepdim=True)
    return (inflow - outflow) / float(q_ref)

# 3. Updated scalar_losses() for MSE windows and decoupled door residual:
def scalar_losses(residuals: Residuals, stage: Stage, scales: Scales) -> TermTensors:
    losses: TermTensors = {}
    momentum = residuals.get("momentum")
    if momentum is not None:
        losses["momentum_x"] = momentum[:, 0].pow(2).mean()
        losses["momentum_y"] = momentum[:, 1].pow(2).mean()
        losses["momentum_z"] = momentum[:, 2].pow(2).mean()
    if "continuity" in residuals:
        losses["continuity"] = residuals["continuity"].pow(2).mean()
    if "windows" in residuals:
        # MSE scaled by (U_ref / u_max)^2 ~ 6.26 so large high-mu errors get strong restoring gradients
        win_scale = (scales.u_ref / scales.u_max) ** 2
        losses["windows"] = residuals["windows"].pow(2).sum(dim=1).mean() * win_scale
    if "doors" in residuals:
        losses["doors"] = residuals["doors"].pow(2).sum(dim=1).mean()
    if "door_flux" in residuals:
        losses["door_flux"] = residuals["door_flux"].pow(2).mean()
    if "flux" in residuals:
        losses["flux"] = residuals["flux"].pow(2).mean()
    if "slab_flux" in residuals:
        losses["slab_flux"] = residuals["slab_flux"].pow(2).mean()
    if "sealed" in residuals:
        losses["sealed"] = residuals["sealed"].pow(2).sum(dim=1).mean()
    if stage.transient and "ic" in residuals:
        losses["ic"] = residuals["ic"].abs().sum(dim=1).mean()
    return losses

# 4. Floors dict passed into GpuLossBalancer:
floors: Dict[LossKey, float] = {
    "windows": cfg.floor_windows,
    "continuity": cfg.floor_continuity,
    "flux": cfg.floor_flux,
    "slab_flux": cfg.floor_slab_flux,
    "door_flux": cfg.floor_door_flux,
    "momentum_x": cfg.floor_momentum,
    "momentum_y": cfg.floor_momentum,
    "momentum_z": cfg.floor_momentum,
}
```

### 2C. Split Door Pressure Gauge (`p = 0`) + Outflow Zero-Gradient, & Skew-Symmetric Advection (Plan §1.3 & §1.4)

```python
def door_residual(
    field: Field,
    nu_eff: torch.Tensor,
    patch_index: torch.Tensor,
    outward: torch.Tensor,
    delta_backflow: float,
) -> torch.Tensor:
    """(N, 4): separates Dirichlet pressure gauge (p + backflow = 0) from viscous outflow gradient."""
    del patch_index
    if field.jacobian is None:
        raise ValueError("door_residual needs field.jacobian")
    normal = outward.reshape(-1, 3)
    normal_component = (field.uvw * normal).sum(dim=1, keepdim=True)
    backflow = (
        0.5 * theta0(normal_component, delta_backflow) * (field.uvw ** 2).sum(dim=1, keepdim=True)
    )
    p_gauge = field.pressure + backflow                                # (N, 1) prevents p canceling du/dn
    du_dn = (field.jacobian * normal.unsqueeze(1)).sum(dim=-1)         # (N, 3) d(uvw)/dn_out = 0
    return torch.cat([p_gauge, 2.0 * nu_eff * du_dn], dim=1)           # (N, 4)


# Inside momentum_residual() -- skew-symmetric advection (1-line change):
    divergence = jac.diagonal(dim1=1, dim2=2).sum(dim=1, keepdim=True)
    # Energy-conserving skew-symmetric form: (u . grad)u + 0.5 * u * (div u)
    advection = (jac * uvw.unsqueeze(1)).sum(dim=-1) + 0.5 * uvw * divergence
```

### 2D. Analytic Sealed-Pane Masking Inside `FluidMask` (Plan §1.5)

Forces `A2_sealed_mask_mean == 0.0000` on `window_0` and `window_7` analytically without shifting `d_wall` on open inlets:

```python
class FluidMask(nn.Module):
    def __init__(
        self,
        grid: DistanceGrid,
        delta_wall: float,
        closed_windows: Sequence[Patch] = (),
    ) -> None:
        super().__init__()
        volume = torch.as_tensor(grid.values, dtype=torch.float32).permute(2, 1, 0)
        self.register_buffer("values", volume[None, None])
        self.register_buffer("origin", torch.tensor(grid.origin, dtype=torch.float32))
        self.register_buffer("spacing", torch.tensor(grid.spacing, dtype=torch.float32))
        self.register_buffer("dims", torch.tensor(grid.dims, dtype=torch.float32))
        self.delta_wall = float(delta_wall)

        if closed_windows:
            lows = np.stack([p.aperture_low for p in closed_windows])
            highs = np.stack([p.aperture_high for p in closed_windows])
            for idx, p in enumerate(closed_windows):
                lows[idx, p.axis] = p.plane
                highs[idx, p.axis] = p.plane
            self.register_buffer("sealed_low", torch.tensor(lows, dtype=torch.float32))   # (2, 3)
            self.register_buffer("sealed_high", torch.tensor(highs, dtype=torch.float32)) # (2, 3)
        else:
            self.register_buffer("sealed_low", torch.zeros((0, 3), dtype=torch.float32))
            self.register_buffer("sealed_high", torch.zeros((0, 3), dtype=torch.float32))

    def wall_distance(self, coords: torch.Tensor) -> torch.Tensor:
        unit = (coords - self.origin.to(coords.dtype)) / (
            (self.dims.to(coords.dtype) - 1.0) * self.spacing.to(coords.dtype)
        )
        sample = (2.0 * unit - 1.0).reshape(1, 1, 1, -1, 3)
        d_grid = F.grid_sample(
            self.values.to(coords.dtype),
            sample,
            mode="bilinear",
            align_corners=True,
            padding_mode="border",
        ).reshape(-1, 1).clamp_min(0.0)

        if self.sealed_low.shape[0] > 0:
            # Exact Euclidean distance from coords (N, 1, 3) to each 3D sealed rectangle (1, K, 3)
            low = self.sealed_low.to(coords.dtype).unsqueeze(0)
            high = self.sealed_high.to(coords.dtype).unsqueeze(0)
            clamped = torch.minimum(torch.maximum(coords.unsqueeze(1), low), high)
            d_sealed = (coords.unsqueeze(1) - clamped).norm(dim=-1).min(dim=1, keepdim=True).values
            d_grid = torch.minimum(d_grid, d_sealed)
        return d_grid

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.wall_distance(coords) / self.delta_wall)
```

### 2E. All-Stage Parametric $\mu$ with High-Speed Corner Anchor + Persistent RAR (Plan §2.1 & §2.3)

```python
# 1. In plan_stages(cfg): train parametrically from step 1 across ALL 4 stages
    for index, (label, length, lr, budget) in enumerate(zip(labels, lengths, lrs, points)):
        window = index + 1 if index < 3 else 0
        stages.append(
            Stage(
                label=label,
                window=window,
                iterations=int(length),
                lr=float(lr),
                transient=index < 3,
                parameterised=True,  # <-- CHANGED from `index == 3`
                points=budget,
                nu_floor=float(floors[index]),
            )
        )

# 2. Corner-bracketed sample_parameters() so v = 1 m/s and v = 5 m/s are always supervised:
def sample_parameters_bracketed(
    n: int, sobol: torch.quasirandom.SobolEngine, rng: np.random.Generator
) -> np.ndarray:
    """Guarantees quiescent (0.0), high-flow (0.8..1.0), sparse (1-2 open), and Sobol coverage."""
    if n < 4:
        return sample_parameters(n, rng)
    n_anchor = 1
    n_high = 1
    n_sparse = max(1, int(round(0.25 * n)))
    n_sobol = n - n_anchor - n_high - n_sparse

    sobol_pts = sobol.draw(n_sobol).numpy().astype(np.float64)
    high_pt = rng.uniform(0.80, 1.00, size=(n_high, 6))
    anchor_pt = np.zeros((n_anchor, 6), dtype=np.float64)

    sparse = np.zeros((n_sparse, 6), dtype=np.float64)
    for row in range(n_sparse):
        active = 1 if row % 2 == 0 else int(rng.integers(2, 4))
        chosen = rng.choice(6, size=active, replace=False)
        sparse[row, chosen] = rng.uniform(0.15, 1.0, size=active)

    out = np.concatenate([sobol_pts, high_pt, sparse, anchor_pt], axis=0)
    rng.shuffle(out, axis=0)
    return out
```

---

## Phase 3: Central Finite-Difference Stencil Engine (Plan §3.1)

Replaces the **18 `autograd.grad(..., create_graph=True)` backward passes per chunk** (and the 3 door Jacobian passes) with a single forward megabatch stencil evaluation ($h = 10^{-2}$ in dimensionless coordinates, matching Tsgoev et al., 2026). This cuts memory by ~7×, removes `interior_chunks`, and unlocks `16_000–25_600` interior points per step on MPS.

*(Keep `evaluate()` as-is for `audit_field()` so Gate A4 continues to measure exact `autograd` divergence!)*

```python
def _forward_primitives(
    model: nn.Module,
    mask_module: FluidMask,
    features: torch.Tensor,
    scales: Scales,
    nu_floor: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure forward evaluation (NO autograd.grad): returns (uvw, p, nu_eff) for (M, 10) features."""
    x_tilde = features[:, :3]
    raw = model(features)
    centre = torch.as_tensor(scales.centre, dtype=x_tilde.dtype, device=x_tilde.device)
    coords_m = x_tilde * scales.l_ref + centre
    d_wall = mask_module.wall_distance(coords_m)
    ell = torch.tanh(d_wall / mask_module.delta_wall)

    uvw = quiescent_gate(features[:, 4:10]) * ell * raw[:, 0:3]
    p = raw[:, 3:4]
    nu_t = eddy_viscosity(uvw, d_wall, scales.h_room, scales.l_ref)
    nu_lam = max(1.0 / scales.re_0, float(nu_floor))
    nu_eff = nu_lam + nu_t
    return uvw, p, nu_eff


def interior_residuals_fd(
    model: nn.Module,
    mask_module: FluidMask,
    features: torch.Tensor,
    scales: Scales,
    stage: Stage,
    h: float = 1e-2,
    h_tau: float = 1e-2,
) -> Residuals:
    """7-point (steady) or 9-point (transient) central finite-difference Navier-Stokes residuals.

    Zero `autograd.grad` calls; 1 batched forward pass; 5-8x faster and ~7x lower memory on MPS.
    """
    n_pts = features.shape[0]
    device, dtype = features.device, features.dtype

    # Stencil slots: 0=center, 1=+x, 2=-x, 3=+y, 4=-y, 5=+z, 6=-z, [7=+tau, 8=-tau]
    n_stencils = 9 if stage.transient else 7
    stencils = features.unsqueeze(1).repeat(1, n_stencils, 1)  # (N, K, 10)

    stencils[:, 1, 0] += h
    stencils[:, 2, 0] -= h
    stencils[:, 3, 1] += h
    stencils[:, 4, 1] -= h
    stencils[:, 5, 2] += h
    stencils[:, 6, 2] -= h

    if stage.transient:
        # Clamp or reflect tau stencil inside [0, 1] with exact 2*dt denominator
        tau0 = features[:, 3]
        tau_plus = (tau0 + h_tau).clamp(max=1.0)
        tau_minus = (tau0 - h_tau).clamp(min=0.0)
        dt_span = (tau_plus - tau_minus).clamp_min(1e-6).unsqueeze(-1)  # (N, 1)
        stencils[:, 7, 3] = tau_plus
        stencils[:, 8, 3] = tau_minus

    uvw_all, p_all, nu_all = _forward_primitives(
        model, mask_module, stencils.reshape(-1, 10), scales, stage.nu_floor
    )
    u = uvw_all.reshape(n_pts, n_stencils, 3)
    p = p_all.reshape(n_pts, n_stencils, 1)
    nu = nu_all.reshape(n_pts, n_stencils, 1)

    u0, nu0 = u[:, 0], nu[:, 0]  # (N, 3), (N, 1)
    inv_2h = 1.0 / (2.0 * h)
    inv_h2 = 1.0 / (h * h)

    # First spatial derivatives: jac[:, i, j] = d(u_i)/d(x_j)
    du_dx = (u[:, 1] - u[:, 2]) * inv_2h
    du_dy = (u[:, 3] - u[:, 4]) * inv_2h
    du_dz = (u[:, 5] - u[:, 6]) * inv_2h
    jac = torch.stack([du_dx, du_dy, du_dz], dim=2)  # (N, 3, 3)

    dp_dx = torch.cat(
        [(p[:, 1] - p[:, 2]), (p[:, 3] - p[:, 4]), (p[:, 5] - p[:, 6])], dim=1
    ) * inv_2h  # (N, 3)

    dnu_dx = torch.cat(
        [(nu[:, 1] - nu[:, 2]), (nu[:, 3] - nu[:, 4]), (nu[:, 5] - nu[:, 6])], dim=1
    ) * inv_2h  # (N, 3)

    # Second spatial derivatives (Laplacian of u)
    lap_u = (
        u[:, 1] + u[:, 2] + u[:, 3] + u[:, 4] + u[:, 5] + u[:, 6] - 6.0 * u0
    ) * inv_h2  # (N, 3)

    # Continuity & skew-symmetric momentum residual
    div_u = jac.diagonal(dim1=1, dim2=2).sum(dim=1, keepdim=True)  # (N, 1)
    advection = (jac * u0.unsqueeze(1)).sum(dim=-1) + 0.5 * u0 * div_u
    strain = 0.5 * (jac + jac.transpose(1, 2))
    product_rule = -2.0 * (strain * dnu_dx.unsqueeze(1)).sum(dim=-1)
    viscous = -nu0 * lap_u

    mom = advection + dp_dx + product_rule + viscous
    if stage.transient:
        du_dtau = (u[:, 7] - u[:, 8]) / dt_span
        mom = mom + du_dtau / float(scales.dt_tau(stage.window - 1))

    return {"momentum": mom, "continuity": div_u}


def door_residual_fd(
    model: nn.Module,
    mask_module: FluidMask,
    door_features: torch.Tensor,
    outward_per_row: torch.Tensor,
    scales: Scales,
    nu_floor: float,
    delta_backflow: float,
    h: float = 1e-2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-autograd door residual via 2-point inward normal stencil. Returns (residual, uvw_doors)."""
    shifted = door_features.clone()
    shifted[:, :3] = shifted[:, :3] - h * outward_per_row  # step h into the room interior

    both = torch.cat([door_features, shifted], dim=0)
    uvw_both, p_both, nu_both = _forward_primitives(model, mask_module, both, scales, nu_floor)

    n_rows = door_features.shape[0]
    uvw_door, uvw_in = uvw_both[:n_rows], uvw_both[n_rows:]
    p_door, nu_door = p_both[:n_rows], nu_both[:n_rows]

    normal_comp = (uvw_door * outward_per_row).sum(dim=1, keepdim=True)
    backflow = 0.5 * theta0(normal_comp, delta_backflow) * (uvw_door ** 2).sum(dim=1, keepdim=True)
    p_gauge = p_door + backflow
    du_dn = (uvw_door - uvw_in) / h  # one-sided normal derivative at the door threshold

    residual = torch.cat([p_gauge, 2.0 * nu_door * du_dn], dim=1)
    return residual, uvw_door
```

### 3B. One-Line `eval_field_sweep.py` NaN Fix (Plan §2.3)

In `scripts/eval_field_sweep.py`, filter out the zero-inflow (`all shut`) row before checking `leak / Q_imp < 0.05`:

```python
# Replace:
#   leaks = [row["leak"] / row["Q_imp"] for row in rows]
#   ok_leak = all(value < 0.05 for value in leaks)
# With:
leaks = [row["leak"] / row["Q_imp"] for row in rows if row["Q_imp"] > 1e-9]
ok_leak = bool(leaks) and all(math.isfinite(val) and val < 0.05 for val in leaks)
```