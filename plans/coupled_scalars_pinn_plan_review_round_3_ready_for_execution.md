# Round 3 Evaluation: `2026-12-15_145806-coupled-scalars-pinn_3.md`

**Overall Verdict: Ready for execution.**

All physics, shape, memory-budget, and geometry blockers from Rounds 1 and 2 have been resolved cleanly (including the measured `486.8 m²` duplicate-envelope fix in `fluid_wall_area_m2` and exact sensor probing in `14_inference_scalars.py`). There are **no remaining runtime or physics blockers**.

Only **two minor `ruff check` lint issues** remain that would trip the Phase 8 `All checks passed!` gate if not handled while writing the files.

## Minor Lint Fixes (Phase 8 `ruff check` Gate)

### 1. `E402` (Module-Level Import Not at Top of File) After `sys.path.insert`

* **Locations:**
  * `training/train_scalars_pinn.py` (T1.1)
  * `scripts/eval_scalars.py` (T7.2)
  * `inference/14_inference_scalars.py` (T8.1)
* **Issue:** Placing `_REPO_ROOT = ...; sys.path.insert(0, str(_REPO_ROOT))` above `from training.train_rans_temperature import ...` and `from training.train_scalars_pinn import ...` triggers Ruff `E402` unless suppressed.
* **Fix:** Append `# noqa: E402` to the `from training...` import statements immediately following the `sys.path.insert` block in all three scripts:

```python
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from training.train_rans_temperature import (  # noqa: E402
    ...
)
from training.train_scalars_pinn import (  # noqa: E402
    ...
)
```

### 2. `F841` (Unused Local Variable `n_d`) in `compute_loss_terms`

* **Location:** `compute_loss_terms` in `training/train_scalars_pinn.py` (T6.1, door BC block).
* **Issue:** `n_d = d_points.shape[0]` is assigned but never referenced, which triggers Ruff `F841`.
* **Fix:** Delete the unused `n_d = d_points.shape[0]` line.

## Execution Sign-Off

* **Physics & Math:** Verified (conserved $C_{\text{dry}}$, $x_{\text{H}_2\text{O}}$, $T$; exact 40-spot volume normalization; Danckwerts inflow + Robin wall thermal BC + room-mean global conservation with $A_{\text{wall}} = 486.8\text{ m}^2$).
* **Tests & Gates:** 37 new tests (`20 + 13 + 4`, cumulative `251 passed`), `--smoke` properly capped at `256` interior points, and SHA-256 flow/scalar checkpoint pairing enforced.
* **Next Step:** Hand `2026-12-15_145806-coupled-scalars-pinn_3.md` plus these two lint notes to the implementing agent to execute Phases 1–9.