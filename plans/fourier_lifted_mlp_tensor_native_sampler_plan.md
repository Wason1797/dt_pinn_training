# Action Plan: Spatial-Fourier-Lifted Plain MLP + Tensor-Native Sampler

**Goal:** Cut step time by **\~4–5×** (from \~5.2–5.8 s/step down to **\~1.1–1.4 s/step**, turning a 32-hour run into \~10–12 hours) by replacing the dual-stream gated `ModifiedFourierNet` with a **Spatial-Fourier-Lifted Plain MLP** (`FourierMLP`) and moving the sampling pipeline onto the device.

**Why this compromise works:**

* Your benchmark measured **1.032 s** for 12 derivative passes on `ModifiedFourierNet` vs. **0.206 s** on a plain `6×256` MLP—the dual-stream gating (`gate1`, `gate2`, `(1 - g)*s1 + g*s2`) is the 5× bottleneck.

* Keeping the **spatial-only `sin`/`cos` lift** on `(x~, y~, z~)` preserves high-frequency spatial resolution for jets, walls, and columns, while concatenating `(tau, mu_1..mu_6)` linearly prevents sinusoidal phase-wrapping across `mu`.

* Keeping `--arch mfn` available behind a config flag lets you A/B test `fourier_mlp` vs. `mfn` on the exact same loss and batch.

## Phase 1: Add `FourierMLP` (Spatial Fourier Lift, No Dual-Stream Gates)

**Target:** `training/rans_train.py`, `tests/test_rans_network.py`, `tests/test_rans_artefacts.py`

### T1.1 Implement `FourierMLP` alongside `ModifiedFourierNet`

Add `FourierMLP` right below `ModifiedFourierNet` in `training/rans_train.py`. It keeps the exact same input/output contract (`(N, 10) -> (N, 4)`), the same spatial-only Fourier lift (`encode`), and the same split velocity/pressure heads, but replaces the dual-stream gating with standard residual-free dense layers (`1` matmul per layer instead of `4`):

```
class FourierMLP(nn.Module):
    """Spatial-only Fourier lift + plain MLP (no dual-stream gating).

    ~4-5x faster second-order autograd than ModifiedFourierNet (1 matmul per layer instead of 4),
    while preserving multi-scale spatial features and linear parameter injection for (tau, mu).
    """

    def __init__(
        self,
        in_features: int = 10,
        out_features: int = 4,
        n_f: int = 64,
        width: int = 256,
        layers: int = 6,
        fourier_spatial: float = 3.0,
        fourier_parameter: float = 0.5,  # unused; kept for signature parity
        seed: int = 0,
    ) -> None:
        super().__init__()
        del fourier_parameter
        generator = torch.Generator().manual_seed(int(seed))
        self.spatial_dims = 3
        self.param_dims = int(in_features) - self.spatial_dims
        frequencies = (
            torch.rand(self.spatial_dims, n_f, generator=generator) * 2.0 - 1.0
        ) * fourier_spatial
        self.frequencies = nn.Parameter(frequencies)

        self.encoded_width = 2 * int(n_f) + self.param_dims
        self.first = nn.Linear(self.encoded_width, width)
        self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(layers - 1))
        self.activations = nn.ModuleList(AdaptiveGELU(width) for _ in range(layers))
        self.velocity = nn.Linear(width, 3)
        self.pressure = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 1))

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_f = int(n_f)
        self.width = int(width)
        self.layers = int(layers)

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        angle = 2.0 * math.pi * (features[:, : self.spatial_dims] @ self.frequencies)
        return torch.cat(
            [torch.sin(angle), torch.cos(angle), features[:, self.spatial_dims :]], dim=-1
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.activations[0](self.first(self.encode(features)))
        for index, linear in enumerate(self.hidden):
            hidden = self.activations[index + 1](linear(hidden))
        return torch.cat([self.velocity(hidden), self.pressure(hidden)], dim=-1)

```

*Parameter count at `6×256, n_f=64`: \~380k params (down from \~453k), with **1/4 the matrix multiplies per layer** during forward and backward.*

### T1.2 Wire `arch` into `RunConfig`, `parse_args`, and Checkpoints

1. Add `arch: str = "fourier_mlp"` (`"fourier_mlp" | "mfn"`) to `RunConfig` and `--arch` to `parse_args`.

2. Add a small factory helper:

   ```
   def build_network(cfg: RunConfig, seed: int | None = None) -> nn.Module:
       cls = FourierMLP if cfg.arch == "fourier_mlp" else ModifiedFourierNet
       return cls(
           in_features=10,
           n_f=cfg.n_f,
           width=cfg.width,
           layers=cfg.layers,
           fourier_spatial=cfg.fourier_spatial,
           fourier_parameter=cfg.fourier_parameter,
           seed=cfg.seed if seed is None else int(seed),
       )
   
   ```

3. In `save_checkpoint`: record `"arch": cfg.arch` inside `"model_shape"` (and set `MODEL_ARCH = f"{cfg.arch}_v3"` or validate `saved_arch` against `cfg.arch` in `load_checkpoint`).

4. In `load_checkpoint`: rebuild `FourierMLP` or `ModifiedFourierNet` based on `payload["model_shape"].get("arch", "mfn")` so old and new checkpoints never collide silently.

5. In `main`: replace direct `ModifiedFourierNet(...)` instantiation (including `previous_model` on resume) with `build_network(cfg)`.

### T1.3 Unit Tests for Phase 1

Add to `tests/test_rans_network.py`:

* `test_fourier_mlp_shapes_and_unwrapped_parameters`: verifies `(N, 10) -> (N, 4)` output shape, `frequencies.shape == (3, n_f)`, and `torch.allclose(net.encode(x)[:, -7:], x[:, 3:])`.

* `test_fourier_mlp_checkpoint_round_trip`: saves and reloads a `FourierMLP` checkpoint via `save_checkpoint` / `load_checkpoint` and checks identical outputs.

**Gate:**

```
.venv/bin/python -m pytest -q tests/test_rans_network.py tests/test_rans_artefacts.py
.venv/bin/python training/rans_train.py --smoke --arch fourier_mlp --no-terminal-images --device mps

```

## Phase 2: Tensor-Native Device Sampler & Batch (\~7% Speedup, Zero NumPy in Hot Loop)

**Target:** `training/rans_train.py`, `tests/test_rans_sampling.py`

Currently, `make_batch()` runs in NumPy on CPU and uploads 6 static geometry tensors + \~30k feature rows to MPS every step (\~0.42 s/step). Moving the static pools and sampling onto `device` eliminates all host-to-device transfers in the training loop.

### T2.1 Precompute Static Domain & Geometry Pools on `device` Once (`DeviceDomain`)

Create a `DeviceDomain` container instantiated **once** in `main()` right after `fluid_voxels()`:

* **Static geometry arrays (uploaded once):** `inward` `(6, 3)`, `outward` `(2, 3)`, `areas_m2` `(8,)`, `aperture_low` `(8, 3)`, `aperture_high` `(8, 3)`, `in_plane` `(8, 3)` bool, plus `centre` `(3,)` and `l_ref` float.

* **Fluid domain on device:** `fluid_gpu` `(nx, ny, nz)` bool, `fluid_centres` `(N_fluid, 3)` float32, `origin` `(3,)`, `spacing` `(3,)`, `dims` `(3,)` long.

* **Opening & jet geometry on device:** `inlet_centres`, `inlet_inward`, `inlet_b1`, `inlet_b2`, `door_centres`, `open_centres`, `open_low`, `open_high`, `open_inward`, `open_ax0`, `open_ax1`, `closed_low`, `closed_high`, `closed_centres`, `closed_ax0`, `closed_ax1`.

* **Slab plane pools on device:** `slab_pools` (list of 6 `(N_plane_i, 3)` float32 tensors) and `slab_areas_tilde` `(6, 1)` float32.

* **Persistent Sobol generator:** `sobol = torch.quasirandom.SobolEngine(dimension=6, scramble=True, seed=cfg.seed)` (draws `(n_sobol, 6)` and moves only `8 × 6 = 48` floats per step).

### T2.2 Device-Side Sampling Helpers

Implement vectorized PyTorch equivalents on `DeviceDomain`:

1. `sample_interior_device(n, mix=(0.30, 0.35, 0.25, 0.10)) -> torch.Tensor`:

   * `bulk`: `torch.randint(0, len(fluid_centres), (count,), device=device)` + uniform jitter `[-0.5, 0.5] * spacing`.

   * `jets`, `doors`, `edges`: vectorized `torch.rand` / `torch.randint` / `torch.where` on `device`, filtered by `in_fluid_device(pts)` and topped up from `bulk` if short.

2. `sample_patch_device(low, high, centre, axis, n) -> torch.Tensor`: uniform draw on `(n, 3)` directly on `device`.

3. `sample_slabs_device(per_plane) -> torch.Tensor`: `torch.randint(0, len(pool_i), (per_plane,), device=device)` for each of the 6 precomputed slab pools.

4. `make_batch_device(...) -> Batch`:

   * Builds `interior`, `windows`, `doors`, `slabs`, `closed`, and `initial` directly in `float32` on `device` (no `np.repeat`, no `to_features` float64 cast, no per-step `batch_geometry` upload).

   * Accepts optional `anchors: torch.Tensor | None` on `device` for RAR.

   * Keep the original NumPy `sample_interior` / `make_batch` intact so all existing unit tests remain green.

### T2.3 Unit Tests for Phase 2

Add to `tests/test_rans_sampling.py`:

* `test_device_domain_interior_points_stay_in_fluid`: verifies `sample_interior_device(1000)` returns `(1000, 3)` on `device` with `100%` of points on fluid voxels.

* `test_make_batch_device_matches_batch_contract`: verifies every tensor shape (`interior`, `windows`, `doors`, `slabs`, `closed`, `mu`, `inward`, `outward`) matches `make_batch` and lives on `device` with `dtype=torch.float32`.

## Phase 3: Benchmark & Physicality Gate (Before Launching a Full Run)

1. **Measure the real speedup on MPS (5-step production-shaped probe):**
   Compare `--arch mfn` vs. `--arch fourier_mlp` at `6,400` interior points, `batch_mu = 8`, `192×128×64`:

   ```
   .venv/bin/python training/rans_train.py --max-iters 5 --arch mfn --tag bench_mfn --device mps --no-terminal-images
   .venv/bin/python training/rans_train.py --max-iters 5 --arch fourier_mlp --tag bench_mlp --device mps --no-terminal-images
   
   ```

   Record `s/step` from `launch.log` for both. Target: `bench_mlp` $\le$ **1.5 s/step** (\~4× faster than `bench_mfn`).

2. **Short physicality sanity check (1,000–2,000 steps):**
   Run a 1,000-step steady/transient check with `--arch fourier_mlp` and inspect `audit.json`:

   * `A1_flux_ratio` near `1.0`, `A3_quiescent_max_speed == 0.0`

   * `A4_divergence_ratio` trending downward (not stuck > 5.0)

   * `A10_monotone == 1.0` (`Q_win(0.2) < Q_win(0.5) < Q_win(1.0)`)

3. **Full suite & lint gate:**

   ```
   .venv/bin/python -m pytest -q
   uv run ruff check training/rans_train.py --select E4,E7,E9,F
   uv run ruff format --check training/rans_train.py
   
   ```