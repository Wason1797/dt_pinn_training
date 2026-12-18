# Iteration-0 Non-Finite Loss — Debug & Fix Recommendations

Because `non-finite loss at iteration 0` triggers **before** `optimiser.step()` and occurs even **without** `--warm-start`, at least one of the 15 loss terms in `row` is already `NaN` or `Inf` on the first forward/residual pass.

Since the exact `forward_fields()` + `mix.detach()` math is finite on CPU (`float32`), this points to either an **MPS (Metal) higher-order autograd quirk** triggered by decoupling the branch graphs or a **local patch mismatch**.

---

## 1. Add 1-Line Diagnostic Logging (`training/train_rans_temperature.py`)

Update the non-finite check in `main()` so it prints which specific loss terms are `NaN`/`Inf`:

```python
if not np.isfinite(loss_value):
    bad = {
        k: v
        for k, v in row.items()
        if isinstance(v, float) and not np.isfinite(v)
    }
    log.error("non-finite loss at iteration %d (bad=%s); stopping", iteration, bad)
    state["stop"] = True
    break
```

---

## 2. Isolate CPU vs. MPS (2 Fast Commands)

Run a 2-step fresh smoke test on both devices:

```bash
# 1. CPU check (rules out or confirms an MPS-specific bug)
uv run python training/train_rans_temperature.py \
  --smoke --device cpu --max-iters 2 --no-terminal-images --tag dbg_cpu

# 2. MPS check (prints exact bad=... keys)
uv run python training/train_rans_temperature.py \
  --smoke --device mps --max-iters 2 --no-terminal-images --tag dbg_mps
```

---

## 3. Targeted Fixes Based on Results

### Case A — Passes on CPU, fails on MPS (`energy`, `doors`, or `momentum_*` is `NaN`)
PyTorch's MPS backend can emit `NaN` on higher-order backward passes (`create_graph=True` through `SiLU`/`GELU`) when a decoupled head has **exact-zero weights** (`temperature[-1].weight == 0` or `buoyancy_vel[-1].weight == 0`).

Try these in order:

1. **Test tiny non-zero init on `temperature[-1].weight` (and/or `buoyancy_vel[-1].weight`):**
   ```python
   nn.init.normal_(temperature_out.weight, mean=0.0, std=1e-4)
   nn.init.constant_(temperature_out.bias, TEMPERATURE_HEAD_BIAS_INIT)
   ```
   *(If `momentum_*` is the `NaN` term, also test `std=1e-4` on `buoyancy_out.weight`.)*
2. **Isolate `forward_fields` vs. `mix.detach()`:**
   - Temporarily remove `.detach()` on `mix` (keep `forward_fields`) and re-run `dbg_mps`.
   - Temporarily revert `evaluate()` to `model(linked)` (keep `mix.detach()`) and re-run `dbg_mps`.
   - Keep whichever change passes cleanly on MPS, and pair with `--interior-chunks 2` if peak memory still exceeds `26.8 GB`.

### Case B — Fails on both CPU and MPS
Inspect `git diff training/train_rans_temperature.py` around `forward_fields()` and `evaluate()`:
- Confirm `forward_fields()` returns `(uvw, self.pressure(hidden), theta)` in that exact order.
- Confirm `evaluate()` unpacks `raw_uvw, raw_pressure, theta = model.forward_fields(linked)` and computes `uvw = quiescent_gate(linked[:, 4:10]) * ell * raw_uvw` and `Field(..., pressure=raw_pressure, theta=theta)`.
- Check `bad=...` for `windows_t` (confirm `drive` is reshaped to `(batch_mu, n_windows, per_window, 1)` before `balanced_window_weights()`).

---

## 4. Verification Checklist

- [ ] `dbg_cpu` exits `0` with finite losses.
- [ ] `dbg_mps` exits `0` with finite losses.
- [ ] `uv run pytest -q` passes all tests.
- [ ] Re-run the 200-step MPS preflight (`--max-iters 50`) and confirm finite loss + peak memory below `26.8 GB`.