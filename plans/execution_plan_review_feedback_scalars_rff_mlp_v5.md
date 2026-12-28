# Execution Plan Review & Feedback (`2026-12-27_214710-scalars-v5-prior-free-execution.md`)

**Verdict:** **Ready to implement after fixing 1 blocking bug in `T4`** (plus 4 minor nits).

The execution plan is well-structured, disciplined on TDD and dead-code deletion (`C3`), and caught a real mathematical error in the previous handoff (`C1`: the 1-D Robin slab at $\mathrm{Bi} = 0.385, \mathrm{Fo} = 3.03$ gives **`0.7813 K`**, not `1.00 K`). Fix the one blocking bug below before running `T1`–`T9`.

---

## 1. Blocking Bug (Must Fix Before Implementing)

### `T4` (Branch 2b): `window_exchange` is a Python `list`, so `window_exchange[field : field + 1]` crashes `global_conservation_residual`
* **Where:** `T4`, Branch 2b, step 1.
* **What the plan writes:**
  ```python
  room_mean_phi = pred_bulk.mean(dim=0)
  window_exchange = [
      (window_areas_t * u_in_g[:, 0] * (phi_in_all[field][index] - room_mean_phi[field])).sum()
      for field in range(3)
  ]
  ```
  and then passes `window_exchange[field : field + 1]` into `global_conservation_residual(...)` (and again in `T5`).
* **Why it fails:** Slicing a Python `list` returns a 1-element `list` (`[tensor(...)]`), not a `(1,)` `torch.Tensor`, which raises `TypeError: unsupported operand type(s) for +: 'Tensor' and 'list'` inside `global_conservation_residual`.
* **Fix:** Wrap it in `torch.stack(...)` so `window_exchange` is a `(3,)` tensor:
  ```python
  room_mean_phi = pred_bulk.mean(dim=0)
  window_exchange = torch.stack(
      [
          (
              window_areas_t
              * u_in_g[:, 0]
              * (phi_in_all[field][index] - room_mean_phi[field])
          ).sum()
          for field in range(3)
      ]
  )
  ```
  Now `window_exchange[field : field + 1]` is a `(1,)` tensor in both `T4` and `T5`.

---

## 2. Four Minor Code & Test Nits

1. **`T1b` (`C2`) — Check `test_twelve_loss_keys_are_finite_with_gradients` with zero-init heads:**
   Zero-initializing `head_*[-1].weight` makes `dL/dW_last` non-zero on step 1, **but** `dL/dh = W_last^T @ upstream = 0`, so every trunk parameter (`u_proj`, `v_proj`, `first`, `gates`, `head_*[0]`) has exact `0.0` gradient on step 1. That is harmless for a 25,000-step run, *provided* `test_twelve_loss_keys_are_finite_with_gradients` only checks `grad is not None` / `isfinite` (and not `grad.abs().max() > 0` on trunk layers). If that test fails on step-1 trunk gradients, call `randomise_scalar_heads(model, seed=0)` inside that test (just like `T1e`).
2. **`T1c` — Keep parameter name `blob_amplitudes` (not `blob_amplitudes_m`):**
   `evaluate_scalar_model` currently names its 8th parameter `blob_amplitudes`; renaming it to `blob_amplitudes_m` will break any caller passing `blob_amplitudes=...` by keyword.
3. **`T5` vs. Risk #7 — Add the `1e-9` / `1e-3` threshold assertions to `T5`'s test:**
   Risk #7 states that `T5` tests `q_in = 1e-9` (fires) and `q_in = 1e-3` (does not), but `T5`'s snippet currently tests `0.0` and `1.0`. Adding `1e-9` and `1e-3` aligns the test with Risk #7.
4. **`T8` & `T1e` — Two tiny doc/command nits:**
   * `T8` runs `git log --oneline -6` for "the 7 commits of this plan" (`T1`–`T7`) $\to$ change `-6` to `-7`.
   * `T1e` comment in `test_inference_temperature_matches_predict_at_points` says `# both paths share evaluate_scalar_model`, whereas `T1d` calls `scalar_model(...)` directly in `inference/14_inference_scalars.py` $\to$ change comment to `# both paths share scalar_model`.

---

## 3. Strategic Watch Item (No Code Change Needed Yet — Watch on the 5k Screen)

* **Tight `S1` temperature gate (`0.7813 K ± 10%` $\implies [0.703, 0.859]\text{ K}$):**
  `C1` is a great catch — `0.7813 K` is the exact 1-D slab Robin solution for a uniform source, proving `v4`'s `1.044 K` (`+33.6%`) was a real under-cooling miss. Note two things going into the 5k screen (`Q1`):
  1. In the actual 3-D room, the 30 occupants sit at `z = 1.2 m` (`d_wall >= 0.745 m`, away from walls) rather than uniformly distributed up to the wall, so the true 3-D PDE solution may sit slightly above `0.7813 K` (likely `~0.82–0.86 K`, as Risk #2 notes).
  2. `v5` removes `m_v12`, adds isotropic `1.5` RFF in `z`, and boosts shut-room `energy_glob` by `2.9×` (`shut_accumulation_scale`), which should pull `S1_delta_temp_c` down from `1.044 K`. If the 5k screen (`--max-iters 2500`) still lands around `0.95–1.05 K` while `bc_temp` stays flat at `0.0009` (`0.5%` share), then `robin_temp_residual`'s small $L^2$ prefactor (`~0.016`) is the remaining lever.

---

## 4. Answers to Open Questions (`Q1`–`Q3`)

* **`Q1` (5k screen vs. straight to 25k):** **Run the 5k screen (`--max-iters 2500`, ~1.5 h) first.** It will immediately verify `R1` (`S2` flush dropping from `524.6` toward `< 460 ppm`), `pde_temp` spike elimination, and whether `S1_delta_temp_c` moves down toward `0.78–0.86 K` before committing 7 hours.
* **`Q2` (Accept the 1-D slab `S1` reference `0.7813 K`?):** **Yes**, with `S1_expected_temp_0d_c` (`0.7430`) and `S1_expected_temp_adiab_c` (`1.2593`) logged beside it.
* **`Q3` (Keep `S7_pass` exact `0.0` for now?):** **Yes** — keep the audit definition unchanged and judge promotion on `max_under_co2_ppm <= 3.0` and `max_under_temp_c <= 0.01`.