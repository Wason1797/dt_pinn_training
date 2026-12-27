# Review of `2026-12-27_012117-v12-coupled-scalars-pinn.md`

**Verdict: Nearly ready to execute — patch four concrete bugs (1 shape crash in production code, 3 test bugs) before starting Task 1.1.**

All twelve defects (`D1–D12`) caught against Rev 2 are valid and cleanly resolved—especially differentiating w.r.t. `field.coords` (`D2`), keeping `g(tau)` in the `tau` graph (`D10`), wiring `inference/14_inference_scalars.py` (`D5`), and filtering frozen parameters out of Adam (`D12`). Fix the four items below and the plan is ready to implement straight through Commits 1–5.

---

## 1. Four Bugs to Patch Before Coding

### Bug 1 (Production Crash) — `hess` Shape Is `(N, 3, 1)` Instead of `(N, 3)` (Task 2.1 & Task 2.2)

* **Where:** `FrozenVentilationPrior.query` (Task 2.1) and `test_vent_prior_query_spatial_derivatives_match_live_autograd` (Task 2.2).
* **Issue:** Each element of the list comprehension slices `[:, axis : axis + 1]` (shape `(N, 1)`). Calling `torch.stack(..., dim=1)` produces shape **`(N, 3, 1)`** instead of `(N, 3)`. That breaks `assert hess_m.shape == (n, 3)` in Task 2.2 and causes a shape mismatch/4D broadcast in `scalar_field_with_prior` (`hess_train + (g * hess_m).unsqueeze(1) * delta.unsqueeze(-1)`).
* **Fix:** Replace `torch.stack(..., dim=1)` with **`torch.cat(..., dim=1)`** in both `FrozenVentilationPrior.query` and `test_vent_prior_query_spatial_derivatives_match_live_autograd` (matching `field_derivatives` in `train_scalars_pinn.py`).

### Bug 2 (Test Crash) — `x` and `tau` Lack `requires_grad=True` (Task 2.5)

* **Where:** `test_scalar_field_with_prior_derivatives_match_live_autograd` (Task 2.5).
* **Issue:** `x` and `tau` are created with `torch.rand(...)` (`requires_grad=False`), then passed to `scalar_field_with_prior(..., deriv_order=2)`, `deriv_order="tau"`, and `deriv_order=1`. `torch.autograd.grad` will raise `RuntimeError` because the inputs do not require grad.
* **Fix:** Set `.requires_grad_(True)` on both `x` and `tau` **before** calling `phi0 = evaluate_initial_field(x, coeffs, basis)` (so `phi0` is also in `x`'s graph, matching `x_l`).

### Bug 3 (Test Assertion Sign Error) — Psychrometric Gradient Sign Is Positive (Task 3.1)

* **Where:** `test_psychrometric_guard_penalises_supersaturated_moisture` (Task 3.1).
* **Issue:** At row 1, `pred[1, 1] = 0.045 > x_sat(24.0) ≈ 0.0294`, so `penalty[1] = (pred[1, 1] - x_sat) / DELTA_X`. Its derivative $\partial\text{penalty} / \partial x_{\text{H}_2\text{O}}$ is **`+1.0 / DELTA_X > 0.0`**, not `< 0.0` (gradient descent *subtracts* the positive gradient to push $x_{\text{H}_2\text{O}}$ down).
* **Fix:** Change `assert float(grad[1, 1]) < 0.0` to **`assert float(grad[1, 1]) > 0.0`** (and optionally assert `float(grad[0, 1]) == 0.0`).

### Bug 4 (Test Crash) — `float()` Called on a 1D NumPy Array (Task 4.3)

* **Where:** `test_reconstructor_supports_extended_vertical_sensors_and_weights` (Task 4.3).
* **Issue:** `fitted` has shape `(3, 12)`, so `fitted[:, 11]` is a 1D array of length `3`. `abs(float(fitted[:, 11]).max())` raises `TypeError: only 0-dimensional arrays can be converted to Python scalars`.
* **Fix:** Replace with **`assert float(np.abs(fitted[:, 11]).max()) > 1e-6`**.

---

## 2. Answers to the Plan's Two Open Questions (Section 6)

* **R1 (Shared `m_v12` across $\text{CO}_2$, $x_{\text{H}_2\text{O}}$, and $T$):** Yes—keep a single shared `m_v12` across all three fields (`Le_t = 0.824`) and let `delta_net` learn the small species-specific and wall-boundary offsets. No per-field prior amplitude is needed.
* **R7 (Production `25,000`-step launch timing):** Wait for `rans_v12_base` (`36,000` steps) to finish before launching `scalars_v3_v12`. Use `outputs/2026-12-26/rans_v12_mem_bench/model_final.pth` only for the CPU `--smoke` check in Tasks 2.6 and 5.3.

---

## 3. Execution Sign-Off

* Apply Bugs 1–4 directly while executing Tasks 2.1, 2.2, 2.5, 3.1, and 4.3.
* Keep the 5-commit structure (`Commit 1`: first-order flow queries + conservative CDR drift, `Commit 2`: frozen `v12` prior across all 7 sites + exact `dTv/dz`, `Commit 3`: psychrometric guard + occupied single-window row + 3-scalar `S3`, `Commit 4`: `scalars_rff_mlp_v3` standalone checkpoints + `M`-sensor reconstructor, `Commit 5`: inference rollout + docs).
* Confirm `pytest -q` reaches `380 passed` and the CPU `--smoke` run exits `0` with `S6_t0_max_error == 0.0`, then launch `scalars_v3_v12` once `rans_v12_base/model_final.pth` is ready.