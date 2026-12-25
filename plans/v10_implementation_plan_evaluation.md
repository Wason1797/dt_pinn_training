# Evaluation of `2026-12-23_103658-thermal-rans-v10-msrff-causal-optimization.md`

## Verdict: Almost Ready — Fix 2 Blocking Bugs Before Executing

The plan is well-structured, TDD-clean, and mathematically verified on parameter counts, causal thresholds, and balancer budgets. However, it contains **two blocking bugs** (one `RuntimeError` in Phase 5's autograd graph and one guaranteed test failure in Phase 2) that must be patched before handing it to an implementer.

---

## 1. Blocking Bugs (Must Fix)

### Bug 1 — `T5.2` (`evaluate`): `x_tilde = xt[:, :3]` breaks `autograd.grad(p, coords)` and `autograd.grad(nu_eff, coords)`

In `T5.2`, the transient branch builds `linked` directly from `xt`:

```python
xt = features[:, :4].detach().clone().requires_grad_(True)
x_tilde = xt[:, :3]
tau = xt[:, 3:4]
derivative_leaf = xt
linked = torch.cat([xt, features[:, 4:]], dim=-1)
```

and returns `Field(coords=x_tilde, ...)`. Because `linked` was built from `xt` rather than from `x_tilde`, `x_tilde` is a **sibling** of `p` and `nu_eff` in the autograd graph (both are children of `xt`), **not** an ancestor of `p` or `nu_eff`. When `momentum_residual()` calls `torch.autograd.grad(p, coords)` or `interior_residuals()` calls `torch.autograd.grad(nu_eff.sum(), interior.coords)`, PyTorch will crash with:

```text
RuntimeError: One of the differentiated Tensors appears to not have been used in the graph.
```

**Fix (1-line change in `T5.2`):** Build `linked` from `x_tilde` and `tau` so `x_tilde` sits inside the backward graph of `p` and `nu_eff`, while `xt` remains the root leaf for the 4-column `jacobian(uvw, derivative_leaf)` and `theta_grad` passes:

```python
linked = torch.cat([x_tilde, tau, features[:, 4:]], dim=-1)
```

---

### Bug 2 — `T2.1` (`test_a_probe_speed_above_twice_u_max_is_rejected`): First assertion will raise `ValueError`

In `T2.1`:

```python
velocity = np.zeros((4, 3))
velocity[1] = [3.0, 4.0, 0.0]  # 5.0 dimensionless * u_ref
assert probe._check_probe_speed(velocity, u_ref=4.0, u_max=5.0, t_s=10.0) == pytest.approx(20.0)
```

With `u_ref = 4.0` and `u_max = 5.0`, `peak = 5.0 * 4.0 = 20.0`, which exceeds `2.0 * u_max = 10.0`. `_check_probe_speed()` will immediately raise `ValueError` on the first assertion instead of returning `20.0`.

**Fix:** Use `u_ref=1.0, u_max=5.0` for the passing case (`peak = 5.0 <= 10.0`) and `u_ref=4.0, u_max=5.0` (or `u_ref=1.0, u_max=2.0`) for the rejecting case:

```python
assert probe._check_probe_speed(velocity, u_ref=1.0, u_max=5.0, t_s=10.0) == pytest.approx(5.0)
with pytest.raises(ValueError, match="outside the fluid domain"):
    probe._check_probe_speed(velocity, u_ref=4.0, u_max=5.0, t_s=10.0)
```

---

## 2. Minor Fixes & Hygiene

1. **`T4.3` (`save_checkpoint` typing):** `save_checkpoint()` annotates `model: nn.Module`, which does not declare `fourier_scales`. Use `getattr(model, "fourier_scales", cfg.fourier_scales)` (matching `n_f`, `width`, `layers` right above it) so `ty check` does not emit a new diagnostic.
2. **`T1.2` (`causal_bin_weights` defensive masking):** In `causal_bin_weights()`, when `populated is not None`, zero out unpopulated entries before `cumsum`:
   ```python
   detached = torch.where(present, detached, torch.zeros_like(detached))
   ```
   `causal_time_weights()` already produces `0` for empty bins, so this does not affect training, but it makes `causal_bin_weights()` safe if a caller ever passes a non-zero dummy value in an unpopulated interior bin.
3. **`T6.1` & `T7.2` (`PYTHONPATH` consistency):** Section 2.1 specifies `PYTHONPATH=.` for scripts, whereas `T6.1` (`docs/build_model_docs.py`) and `T7.2` (`scripts/probe_v9_dynamics.py`) still write `PYTHONPATH=`. Use `PYTHONPATH=.` consistently.
4. **Risk #2 row-count note:** The fused derivative-free boundary pass (`windows` `6,400` + `walls` `2,000` + `slabs` `12,288` + `closed` `400`) is **`21,088` rows**, not `50k + 8k + 8k`, because `points_per_window = 6,400` is the per-step total across all `batch_mu` vectors. Memory overhead is therefore very small.

---

## 3. Verified Math & Design Checks

| Check | Result |
| --- | --- |
| **v10 trainable parameter count (`5 × 320`, `n_f = 128`, `SiLU`)** | `84,480` (`first`) + `410,880` (`4 × hidden`) + `963` (`velocity`) + `20,609` (`pressure`) + `59,649` (`temperature`) + `60,164` (`buoyancy_vel`) = **`636,745`** (exact match). |
| **Balancer floor budget without `sealed`** | `len(BALANCED_KEYS) = 12`; floor sum = `11.0 < 12` (`1.0` free budget). Valid. |
| **Causal test math (`T1.1`)** | `exp(-1.5 * 9e-4 / (2 * 5e-3)) = 0.8737` (`0.15 <= 0.8737 < 1.0`); `rans_dynamic_1` residuals (`2e-2`, `1.2e-1`) clamp cleanly to `0.15`; converged `1e-4` unlocks to `0.972`. Exact. |
| **18-pass AD equivalence (`T5.1–T5.3`)** | With the `T5.2` `linked` fix applied, `laplacian_and_div_grad()`, shared `nu_t` / `nu_grad / pr_turbulent`, and the `(N, 4)` leaf are mathematically identical to the 24-pass path. |