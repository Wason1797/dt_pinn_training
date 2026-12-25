# Evaluation of Revised `2026-12-23_011000-v9-potential-causal-implementation_2.md`

## Verdict: Ready to Execute After 1 Single-Line Test Fix

All 6 blocking bugs and minor notes from the first review have been fixed cleanly (`_shifted()` direction, two-door union in `build_face_tables()`, populated-bin normalization in `causal_bin_weights()`, `FourierMLP` fixture in `T2.1`, causal test shapes/assertions in `T4.1`, scale-invariant `shape_distance()` + `# noqa: E402` removal in `T8.1`/`T8.2`, and `delta_wall = 0.12` in `T5.1`).

One newly added assertion in `T1.1` has an inverted sign that will fail as written; once that single line is flipped, the plan is ready to execute end-to-end.

---

## 1. One Remaining 1-Line Sign Fix (`T1.1`)

In `tests/test_potential_flow.py::test_the_gradient_basis_is_curl_free_and_satisfies_the_window_speed`:

```python
    # CURRENT (wrong sign):
    # and the flow exits through the door on the -x face: u_x > 0 there
    door_mask, _, _ = boundary_faces(fluid, origin, spacing, door)
    assert float(u[..., 0][door_mask].mean()) > 0.0
```

* **Why it will fail:** Air enters through the `+x` window in the **$-x$ direction** ($u_x < 0$) and exits through the `-x` door still moving in the **$-x$ direction** ($u_x < 0$). Outward normal at the `-x` door is $\mathbf{n}_{\text{out}} = (-1, 0, 0)$, so outward flux $\mathbf{u} \cdot \mathbf{n}_{\text{out}} = -u_x > 0$ means **`u_x < 0`**.
* **Fix:** Change `> 0.0` to `< 0.0` (i.e. `assert float(u[..., 0][door_mask].mean()) < 0.0`).

---

## 2. Verification of All Applied Fixes

| Item | Status | Verification |
| --- | --- | --- |
| `_shifted()` (`T1.3`) | Verified | `step > 0` maps `source = slice(1, None) -> target = slice(0, -1)` (`out[i] = array[i + 1]`). |
| Multi-door union (`T1.3`) | Verified | `build_face_tables()` unions masks sharing `(axis, step)` while still raising on overlapping door faces. |
| Populated-bin causal scale (`T4.2`) | Verified | `causal_bin_weights(..., populated=populated)` normalizes by `detached[present].mean()`, preventing the $2.67\times$ Stage-1 $\varepsilon$ inflation; pinned by `test_the_scale_ignores_unpopulated_bins`. |
| Checkpoint & causal tests (`T2.1`, `T4.1`) | Verified | `_tiny_model()` uses `FourierMLP`; `momentum` has 3 columns; late bin uses `10.0` vs `1.0`; `smallest` matches `weights[4]`. |
| Probe metrics & lint (`T8.1`, `T8.2`) | Verified | `shape_distance` is scale-invariant ($\|\hat{\mathbf{u}} - \hat{\mathbf{r}}\|$); `relative_distance` reported beside it; `# noqa: E402` removed by placing `training.*` imports inside `main()`. |
| `T5.1` typo | Verified | `FluidMask(grids.mask, 0.12, ...)` fixed and tested with a uniform `-y` basis. |

---

## 3. Execution Recommendations

1. **Flip the 1-line sign in `T1.1`** (`u_x < 0` at the `-x` door), then execute **Phases 0–6** in order.
2. **Commit Phase 8 (`scripts/probe_v9_dynamics.py`) before running `T7.2`** (as noted in `T7.2`) so you can run the dynamics probe immediately on `_v9_calibration/model_stage1.pth` after 1,500 steps to verify `shape_distance` and `min_w_causal` before launching the 20,000-step `rans_v9_potential` run.
3. **Answer to Q2 (coupled-scalar retrain):** Keep the coupled-scalar retrain as a **separate plan/session** after `rans_v9_potential` passes its `T8.4` acceptance table (`shape_distance > 0.25`, rising interior curl RMS, growing jet decay length, steady `A1/A4/A7/A9/A10`, and `min_w_causal > 0.5`).