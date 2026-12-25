# v9 Implementation Review (`training/train_rans_temperature.py`)

## Verdict: Do Not Launch 29h Run Yet — One Blocking Bug in `causal_bin_weights()`

Phases 2–7 of the v9 plan are faithfully implemented in `training/train_rans_temperature.py` (including `width = 384`, `interior_chunks = 2` at `19.1 GB` peak, `FluidMask.potential_basis`, the v9 ansatz, and the reworked `A15` gates). However, `causal_bin_weights()` currently normalizes by the populated-bin mean, which mathematically prevents late-time bins from ever unlocking in Stages 2–4.

---

## 1. Plan Implementation Checklist

*(External workspace files—`training/potential_flow.py`, `scripts/probe_v9_dynamics.py`, `tests/*`, and `docs/build_model_docs.py`—were not attached; this review verifies `training/train_rans_temperature.py` directly.)*

| Plan Phase | Verified in `training/train_rans_temperature.py` | Status |
| --- | --- | --- |
| **Phase 2:** `FluidMask` basis & checkpointing | `potential_basis` buffer added to `FluidMask`; `potential_velocity()` matches lattice nodes to `2.98e-8` and returns `0` when empty or at $\mu = 0$; `save_checkpoint()` / `load_checkpoint()` round-trip both with and without a basis to `0.000e+00`. | Complete |
| **Phase 3:** v9 ansatz, ramps & warm start | `MODEL_ARCH = "fourier_mlp_v9_potential_causal"`; `self.velocity` zero-initialized; `correction_gate(s) = 1 - exp(-4 s)`; `evaluate()` computes $\ell \cdot (\mathbf{u}_{\text{pot}} + q_{\text{gate}} \mathbf{u}_{\text{raw}})$ (`max |u(0) - ell*u_pot| = 0`, `max |theta(0) - theta_room| = 0`, exact $\mu = 0$ quiescence, finite step-0 gradients); `boundary_residuals()` removes the velocity ramp on `windows` and `ramp_b` while keeping `startup_ramp_from_s` on `windows_t`; `warm_start_from()` rejects v8 and deletes `load_v6_into_v7` / `load_airflow_into_thermal`. | Complete |
| **Phase 4:** Causal time weighting | `CAUSAL_BINS = 16`, `CAUSAL_EPSILON_BY_STAGE = (0.5, 2.0, 5.0, 5.0)`, `causal_bin_weights` / `causal_time_weights` / `causal_min_weight`, `min_w_causal` wired into `training_step()`, `accumulate_step()`, `log.info` (22/22 format args verified), and `loss_history.csv`. | **Blocking bug (§2)** |
| **Phase 5:** `A15` measured $t = 0^+$ gates | `A15_t0_max_speed_ms` replaced by `A15_t0_inlet_ratio` and `A15_t0_flux_ratio` alongside `A15_t10_to_t300_cooling_ratio` in `AuditNumbers`, `audit_field()`, and `summarise_audit()`. | Complete |
| **Phase 6–7:** Wiring, cache & measured chunks | `RunConfig.width = 384` (`955,977` params), `interior_chunks = 2` (matched in `parse_args`), `POTENTIAL_BASIS_VERSION = 1`, `save/load/load_or_build_potential_basis`, `basis_was_cached` captured before the build call, and `basis_record` written to `geometry_manifest.json`. | Complete |

---

## 2. Blocking Issue: `causal_bin_weights()` Starves Stages 2–4

In `causal_bin_weights()`, dividing the cumulative sum `shifted` by the populated-bin mean `scale = detached[present].mean()` makes the exponent **independent of convergence**: whenever all $M_{\text{pop}}$ populated bins reach equal residual ($L_k = c$, no matter how small), `shifted[m] / scale = m`, so $w_m = e^{-\varepsilon m}$ stays frozen permanently.

Evaluating `causal_time_weights()` on actual `8,800`-point `STAGE_TIME_MIX` draws with a uniform converged residual of `1e-4`:

| Stage | $\varepsilon$ | Populated bins | `bin 0` gradient share | `bins 0–2` combined share | Top bin ($t = 15 / 75 / 300\text{ s}$) share | `min_w_causal` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 (`[0, 15] s`) | `0.5` | `6` | `30.8%` | `70.2%` | `3.19%` (`bin 5`) | `8.21e-2` |
| Stage 2 (`[0, 75] s`) | `2.0` | `11` | `81.6%` | **`99.5%`** | **`3.29e-7%`** (`bin 10`) | `2.06e-9` |
| Stage 3 (`[0, 300] s`) | `5.0` | `16` | `99.0%` | **`100.0%`** | **`6.12e-31%`** (`bin 15`) | `2.68e-33` |
| Stage 4 (`steady + replay`) | `5.0` | `16` | **`99.23%`** | **`100.0%`** | **`7.07e-30%`** (`5,931` steady pts) | `2.68e-33` |

* In **Stage 4**, `5,931` of the `8,800` interior points sit at steady $t = 300\text{ s}$ (`bin 15`), yet `99.23%` of the PDE gradient goes to the `223` points in `bin 0` and **`7.07e-30%`** goes to `bin 15`—so steady divergence (`A4`) and momentum at $t = 300\text{ s}$ receive zero interior PDE training.
* Even if `bins 0..14` converge $10\times$ lower (`1e-5`) than `bin 15` (`1e-4`), `w[15]` is still **`1.43e-21`**.
* The T8.4 acceptance gate `min_w_causal > 0.5` is **mathematically unreachable** under $\varepsilon = 5.0$ unless `bin 15` holds $> 99.1\%$ of the entire batch loss.

### Recommended Fix (Fixed-Scale Causal Weighting)

Replace the self-normalizing `mean` in `causal_bin_weights()` with a fixed target MSE scale `CAUSAL_LOSS_REF = 1e-3` (matching the `~1e-4`–`1e-3` raw PDE MSE scale of the trainer), divided by the number of populated bins so `CAUSAL_EPSILON_BY_STAGE = (0.5, 2.0, 5.0, 5.0)` keeps its intended schedule:

```python
CAUSAL_LOSS_REF = 1e-3  # target interior PDE MSE where late-time causal weights unlock toward 1.0


def causal_bin_weights(
    bin_losses: torch.Tensor, epsilon: float, populated: torch.Tensor | None = None
) -> torch.Tensor:
    """(M,) detached w_m = exp(-epsilon * sum_{k < m} L_k / (M_pop * CAUSAL_LOSS_REF)); w_0 = 1."""
    detached = bin_losses.detach()
    if populated is None:
        n_pop = max(1, int(detached.numel()))
    else:
        present = populated.to(detached.device).bool()
        n_pop = max(1, int(present.sum().item()))
    shifted = torch.zeros_like(detached)
    shifted[1:] = torch.cumsum(detached[:-1], dim=0)
    return torch.exp(
        -float(epsilon) * shifted / (float(n_pop) * CAUSAL_LOSS_REF)
    ).detach()
```

Behavior with this fix and `CAUSAL_EPSILON_BY_STAGE = (0.5, 2.0, 5.0, 5.0)`:

* **Unsolved early bins** ($L = 10^{-2}$): `w[4]` drops to `0.287` ($\varepsilon = 0.5$), `0.0067` ($\varepsilon = 2.0$), and `0.0000` ($\varepsilon = 5.0$), strictly blocking late times until early dynamics converge.
* **Converged bins** ($L = 10^{-4}$): `w[15]` smoothly unlocks to **`0.954`** ($\varepsilon = 0.5$), **`0.829`** ($\varepsilon = 2.0$), and **`0.626`** ($\varepsilon = 5.0$), so Stage 4 trains steady $t = 300\text{ s}$ cleanly and `min_w_causal > 0.5` becomes a real convergence check.
* **Test update:** Update `test_bin_weights_are_scale_free` in `tests/test_rans_v9_causal.py` to test convergence-unlocking (smaller `bin_losses` $\implies$ larger late-bin weights approaching `1.0`) instead of scale invariance.

*(Alternative if you prefer strictly scale-free weights: divide by `detached[present].sum()` instead of `.mean()` and lower `CAUSAL_EPSILON_BY_STAGE` to `(0.5, 1.0, 1.0, 0.5)` so `w[15]` stays in `[0.39, 0.63]` rather than collapsing to $10^{-33}$.)*

---

## 3. Minor Non-Blocking Cleanup Items

1. **Free the `113 MB` numpy `basis` in `main()`:** Right after `mask_module = FluidMask(..., potential_basis=basis).to(...)` (~line 6312), add `del basis` so the duplicate host array is released before training starts.
2. **Dead `v3` branch in `warm_start_from()` (~lines 5146–5153):** `if saved_arch == "fourier_mlp_v3":` is unreachable after `if saved_arch != MODEL_ARCH: raise ValueError(...)` and can be simplified to `wanted_in, wanted_out = int(model.in_features), int(model.out_features)`.
3. **Future `v9 -> v9` warm-start guards:** `save_checkpoint()` does not yet record `correction_ramp_rate` in `payload["scales"]`, and `warm_start_from()` verifies `mask_module.values` but not `potential_basis`. Safe for a fresh run; worth adding if you later warm-start `v9 -> v9`.

---

## 4. Next Steps Before Launching the 20,000-Step Run

1. Patch `causal_bin_weights()` in `training/train_rans_temperature.py` and update `tests/test_rans_v9_causal.py`.
2. Run `PYTHONPATH= .venv/bin/python -m pytest -q`.
3. Run the T7.2 calibration (`--max-iters 1500 --tag _v9_calibration`) and confirm `min_w_causal` rises smoothly across Stages 1–4 before launching the 20,000-step `rans_v9_potential` run.