# Review & Recommendations for `2026-12-14_115507-fourier-mlp-step-cost.md`

The plan's architecture math (`382,788` parameters for `FourierMLP` at `6×256, n_f=64`, `layers + 3` linear modules, `MODEL_ARCH = "fourier_mlp_v3"`) and measurement-first structure are solid. Apply the **two blocking fixes** and **three minor cleanups** below before executing.

## 1. Execution-Blocking Bug: `DeviceDomain` Casts `in_plane` to `float32` (T2.3)

In `T2.3`, `DeviceDomain.from_geometry` casts every tensor in `batch_geometry(geometry)` to `dtype=torch.float32`:

```
key: value.to(device=device, dtype=dtype)
for key, value in batch_geometry(geometry).items()

```

`batch_geometry(geometry)["in_plane"]` is a **`torch.bool`** mask. Casting it to `float32` causes two immediate failures:

1. **Runtime crash in `frame_weight_rows`:** `torch.where(in_plane, distances, far)` raises `RuntimeError: expected condition to be a boolean tensor`.

2. **Test crash in T2.3:** `torch.allclose(domain.arrays[key].double(), cpu[key], atol=1e-9)` raises `RuntimeError: expected scalar type Double but found Bool` on `"in_plane"`.

### Fix

Preserve boolean dtypes in `DeviceDomain.from_geometry`:

```
@classmethod
def from_geometry(
    cls,
    geometry: Geometry,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> "DeviceDomain":
    return cls(
        {
            key: (
                value.to(device=device)
                if value.dtype == torch.bool
                else value.to(device=device, dtype=dtype)
            )
            for key, value in batch_geometry(geometry).items()
        }
    )

```

And update T2.3's test loop:

```
for key in ("inward", "outward", "areas_m2", "aperture_low", "aperture_high", "in_plane"):
    if cpu[key].dtype == torch.bool:
        assert torch.equal(domain.arrays[key], cpu[key]), key
    else:
        assert torch.allclose(domain.arrays[key].double(), cpu[key], atol=1e-9), key

```

## 2. `ty check` Type Mismatch in `DeviceDomain` (T2.3)

The repository enforces `uv run ty check` with zero diagnostics:

* In `main()`, `device = resolve_device(cfg.device)` returns a `str` (`"mps"`, `"cuda"`, or `"cpu"`), while `DeviceDomain.from_geometry` annotates `device: torch.device`. Change it to `device: torch.device | str` (shown above).

* Annotate `DeviceDomain.arrays` as `GeometryArrays` (or `Mapping[str, torch.Tensor]`) so `ty check` accepts `geometry_arrays = domain.arrays if domain is not None else batch_geometry(geometry)` in `make_batch`.

## 3. Minor Cleanups & Measurement Tip

1. **Test count off-by-one (T1.2 & §8):**
   Baseline is `178` passed, `T1.1` adds 1 test (`179`), and `T1.2` adds 0 new tests. Update the expected count in `T1.2` Step 4 and `§8` from `180 passed` to **`179 passed`**.

2. **Keep `origin` in `sample_interior` & pass `pool=pool` to RAR (T2.2):**

   * `origin = np.array(grid.origin)` is still used later in `sample_interior` for `ys = origin[1] + np.arange(fluid.shape[1]) * spacing[1]`—keep that line.

   * Also pass `pool=pool` to the two `sample_interior(...)` calls inside the RAR refresh block in `main()` so RAR doesn't re-run `np.argwhere(fluid)`.

3. **Sync MPS when decomposing the `1.060 s` optimiser bucket (T1.3 / Risk 8):**
   Because MPS executes kernels asynchronously, if `.hermes/probe_step_cost.py` did not call `torch.mps.synchronize()` immediately after `.backward()`, unfinished backward work can spill into the optimiser timing (especially at `clip_grad_norm_`, which forces a sync to compute the global norm). Place `torch.mps.synchronize()` around each sub-block when decomposing the optimiser bucket in `T1.3`.