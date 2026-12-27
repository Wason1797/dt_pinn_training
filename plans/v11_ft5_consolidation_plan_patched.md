# v11 ft5 Consolidation Plan (Patched): Recovering v7-Level Divergence (`A4`) & Sealing Shut-Window Temperature

Target files:

* `training/train_rans_temperature.py` (HEAD `926adec` / `d86c5a5`)
* `tests/test_equation_fixes.py`
* `tests/test_rans_temperature_training.py`
* `tests/test_rans_v11_engine.py`
* `tests/test_rans_temperature_physics.py`
* `docs/build_model_docs.py` (+ rebuilt `docs/rans-thermal.html`)

Base checkpoint:

* Training machine (M5): `outputs/2026-12-25/rans_v11_ft4/model_final.pth`
* Local checkout sync: `outputs/2026-12-24/rans_v11_ft4/model_final.pth`
* Baseline metrics (`16,000` steps): `MODEL_ARCH = "fourier_mlp_v11_steady_msrff"`, `636,169` trainable params, `0.000%` shut-window leakage, `0.949–0.991` case-level delivery (`0.924–1.024` across 39 panes), `single_window2` `A4 = 1.465`, `half_open` `A4 = 0.884`, audit `A4 = 0.5466`, `fd_probe = 0.4913`.

All changes preserve `MODEL_ARCH`, network shapes (`5 × 320`), `Scales`, and all `FluidMask` state-dict buffers, so `warm_start_from()` loads `rans_v11_ft4/model_final.pth` directly.

---

## 1. Summary of Patched Changes

1. **Phase 1 — Bounded Divisors Across All Three Flow Scales (`interior_continuity_scale`, `window_velocity_scale`, `mass_balance_scale`):**
   * **`interior_continuity_scale` (`mu_mean` in `[0.25, 0.50]`):** Restores `1.0×` weight on all $\mu_{\text{mean}} \ge 0.50$ rows (`1.96×` lift at audit $\mu = 0.7$, `4.0×` lift at $\mu = 1.0$) while capping sparse rows at `4.0×` instead of `25.0×` — pulling total continuity share below `50%` while keeping `FLOOR_CONTINUITY = 2.0` and `FLOOR_WINDOWS = 2.0`.
   * **`window_velocity_scale` (`mu_max` in `[0.10, 0.50]` $\times \sqrt{f_{\text{open}}}$):** Keeps open-pane BC scaling tied to `mu_max` with floor `0.10` (protecting `all_open_mu0.1`'s `0.991` delivery against `door_flux`'s `32.8×` pull and holding constant `1/4` relative-error weight across `1..6` open windows up to $\mu = 0.50$) while capping at `0.50` (`4.0×` lift on `all_open_mu1.0`'s `0.924` pane). Retires `LOW_SPEED_SHUT_FLOOR` and `SHUT_PANE_BOOST`.
   * **`mass_balance_scale` (`q_ratio` in `[floor, 0.50]`):** Adds the `max=0.50` cap so `flux`, `door_flux`, and `slab_flux` are no longer divided down `3.0×` at `all_open_mu1.0` (`q_ratio ≈ 0.873`).
2. **Phase 2 — Single-Stage, RAR-Free `--fine-only` Schedule (`16,000` steps, `1e-4 → 1.5e-5`):**
   * Collapses `--fine-only` from two stages (`8k + 8k`) into one smooth `16,000`-step cosine (`lr = 1e-4`, `eta_min = min(lr, 1.5e-5)`, `rar = False`, `audit_every = 4_000`, `progress_every = 4_000`), eliminating the `2e-4` opener regression, the step-8k reheat/balancer spike, and persistent RAR outlier packing on the `0.12 m` shut-pane wall rind.
   * Guards `validate_resume_schedule()` so `stage_polish` and `lr_stage3` are only checked on 3-stage runs.
3. **Phase 3 — Mullion-Safe Thermal `shut_inlet_mask` (`0.05 m`), Single-Pass Graph & `win_t_scale` Parity:**
   * Uses `INLET_THERMAL_DELTA_M = 0.05` (`= delta_frame`) so `shut_inlet_mask` zeroes $(\theta - \theta_{\text{room}})$ on shut active inlets without clipping adjacent open windows across `4.4–8.4 cm` mullions ($\tanh((\text{gap} + d_x)/0.05) > \tanh(d_x / 0.05)$ for all $\text{gap} > 0$).
   * Computes `(distance, thermal_gate)` in **one** `wall_distance_and_thermal_gate()` pass at the top of `evaluate()` (with explicit `device`/`dtype` placement and strict `ndim` + `shape[-1] == n_inlets` validation before `.reshape`) so second-order spatial derivatives traverse the `(N, 6)` box-distance autograd graph once, not twice.
   * Replaces `balanced_window_weights` on `residuals["windows_t"]` with `/ win_t_scale` (`open_frac.sqrt()`) so mixed rows do not lose `50%` open-pane thermal BC weight to structural zeros.
4. **Section 3 — Unbroken Full-Run Warm-Start & Literature-Backed `fd_probe` Gate:**
   * Warm-starts both `rans_v11_ft5_calib` (`4,000` steps) and `rans_v11_ft5` (`16,000` steps) directly from `rans_v11_ft4/model_final.pth` so the 16k run executes one unbroken `1e-4 → 1.5e-5` cosine without a step-4k `6.7×` LR jump or balancer reset, and gates on macro-scale `fd_probe` ($\tilde{h} \approx 10^{-2}$) alongside pointwise AD `A4`.

---

## 2. Step-by-Step Implementation Tasks & Code Examples (Test-First)

### Phase 0 — Baseline Verification (Read-Only)

```bash
cd /Users/wb/Documents/Personal/FUAS/8_Thesis/code/pinn_training
git status --short
PYTHONPATH=. .venv/bin/python -m pytest -q
grep -n "def _box_distance\|INLET_MASK_DELTA\|def wall_distance" training/train_rans_temperature.py
```

*(Note: If `_box_distance` is currently inlined inside `FluidMask.wall_distance`, Task 3.2 includes the standalone `_box_distance` helper directly above `FluidMask`.)*

---

### Phase 1 — Bounded Divisors (`interior_continuity_scale`, `window_velocity_scale`, `mass_balance_scale`)

#### Task 1.1 — Update unit tests (RED)

In `tests/test_equation_fixes.py`, replace the four scale tests with:

```python
def test_interior_continuity_scale_uses_mu_mean_with_floor_and_cap():
    module = train_rans_temperature
    features = torch.zeros((8, 11), dtype=torch.float64)
    features[0, 3:9] = 0.5  # all-open mu 0.5 -> mu_mean 0.5 -> 1.0
    features[1, 3:9] = 0.0  # shut anchor -> guarded to 1.0
    features[2, 3:9] = torch.tensor(
        [0.6, 0.0, 0.6, 0.0, 0.6, 0.0], dtype=torch.float64
    )  # half-open -> mu_mean 0.3 -> 0.6
    features[3, 3] = 0.3  # single-window 0.3 -> mean 0.05 -> floored 0.25 -> 0.5
    features[4, 3:9] = 1.0  # all-open 1.0 -> capped at 0.50 -> 1.0
    features[5, 3:9] = 0.7  # all-open 0.7 (audit probe) -> capped -> 1.0
    features[6, 3:9] = 0.6  # all-open 0.6 -> capped -> 1.0
    features[7, 3] = 0.12  # single-window 0.12 -> mean 0.02 -> floored 0.25 -> 0.5
    scale = module.interior_continuity_scale(features)
    expected = torch.tensor(
        [1.0, 1.0, 0.6, 0.5, 1.0, 1.0, 1.0, 0.5], dtype=torch.float64
    ).reshape(-1, 1)
    assert module.CONTINUITY_MU_MEAN_FLOOR == 0.25
    assert torch.allclose(scale, expected, atol=1e-12)
    assert not scale.requires_grad


def test_window_velocity_scale_uses_the_widest_opening_and_the_open_fraction():
    module = train_rans_temperature
    features = torch.zeros((6, 11), dtype=torch.float64)
    features[0, 3] = 0.3  # one pane at 0.3 -> mu_max 0.3, 1/6 open
    features[1, 3] = 1.0  # one pane at 1.0 -> mu_max 1.0, capped at 0.50
    features[2, 3:9] = 0.0  # all-shut anchor -> 1.0
    features[3, 3], features[3, 4] = 0.3, 0.1  # two open -> mu_max 0.3, 2/6 open
    features[4, 3] = 0.06  # mu_max 0.06 -> floored to 0.10
    features[5, 3:9] = 1.0  # all six at 1.0 -> capped at 0.50, sqrt(1) = 1
    scale = module.window_velocity_scale(features)

    def expected(mu_max: float, open_count: int) -> float:
        capped = min(max(mu_max, 0.10), 0.50) / 0.5
        return capped * (open_count / 6.0) ** 0.5

    want = torch.tensor(
        [
            expected(0.3, 1),
            expected(1.0, 1),
            1.0,
            expected(0.3, 2),
            expected(0.06, 1),
            expected(1.0, 6),
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(scale.reshape(-1), want, atol=1e-12)
    assert module.WINDOW_SPEED_FLOOR == 0.10
    assert not hasattr(module, "LOW_SPEED_SHUT_FLOOR")
    assert not hasattr(module, "SHUT_PANE_BOOST")
    assert not scale.requires_grad


def test_the_open_pane_divisor_holds_a_constant_relative_error_weight():
    """A fixed relative error on imposed speed carries constant loss across 1..6 open panes
    up to mu = 0.50: (N_open / 6) * mu^2 / scale^2 == 1/4."""
    module = train_rans_temperature
    for count in (1, 2, 3, 6):
        for mu in (0.10, 0.30, 0.50):
            features = torch.zeros((1, 11), dtype=torch.float64)
            features[0, 3 : 3 + count] = mu
            scale = float(module.window_velocity_scale(features))
            assert abs((count / 6.0) * (mu**2) / (scale**2) - 0.25) < 1e-9
    all_open = torch.zeros((1, 11), dtype=torch.float64)
    all_open[0, 3:9] = 1.0
    assert torch.allclose(
        module.window_velocity_scale(all_open),
        torch.ones((1, 1), dtype=torch.float64),
        atol=1e-12,
    )


def test_mass_balance_scale_is_the_relative_inflow_with_floors_and_cap():
    module = train_rans_temperature
    q_ratio = torch.tensor([0.5, 0.1, 0.05, 0.87, 0.0], dtype=torch.float64)
    active = torch.tensor([True, True, True, True, False])
    flux = module.mass_balance_scale(q_ratio, active, module.Q_RATIO_FLOOR)
    slab = module.mass_balance_scale(q_ratio, active, module.Q_RATIO_FLOOR_SLAB)
    assert torch.allclose(
        flux, torch.tensor([1.0, 0.2, 0.16, 1.0, 1.0], dtype=torch.float64), atol=1e-12
    )
    assert torch.allclose(
        slab, torch.tensor([1.0, 0.3, 0.3, 1.0, 1.0], dtype=torch.float64), atol=1e-12
    )
```

In `tests/test_rans_v11_engine.py`, update the velocity window expectation inside `test_a_fused_boundary_pass_reproduces_the_separate_window_and_wall_residuals` to call `window_velocity_scale(batch.windows.reshape(-1, FEATURE_DIM))` (removing the second `drive_rows` argument).

Run RED proof:

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_equation_fixes.py -k "continuity_scale or window_velocity_scale or open_pane_divisor or mass_balance_scale"
```

#### Task 1.2 — Implement in `training/train_rans_temperature.py` (GREEN)

Replace the scale constants and the three scale functions (`interior_continuity_scale`, `window_velocity_scale`, `mass_balance_scale`) with:

```python
MOMENTUM_FORCE_SCALE_REF_MU = 0.5
MOMENTUM_FORCE_SCALE_FLOOR = (
    0.012  # raw force units (~0.30 * ref_scale; max ~11x squared weight)
)
CONTINUITY_MU_MEAN_FLOOR = (
    0.25  # floor on mu_mean for interior continuity: max 4x squared weight on sparse rows,
    # unit 1.0x weight on all mu_mean >= 0.50 (lifting mu = 0.7 by 1.96x and mu = 1.0 by 4x).
)
WINDOW_SPEED_FLOOR = (
    0.10  # floor on mu_max for open-pane velocity BC: 25x squared at all_open mu 0.1
    # (matching door_flux's 32.8x pull), unit 1.0x weight at mu_max >= 0.50.
)
Q_RATIO_FLOOR = 0.08  # flux/door_flux divisor floor on q_in/q_ref (6.25x, 39x squared)
Q_RATIO_FLOOR_SLAB = (
    0.15  # slab divisor floor: gentler, its MC floor scales as 1/scale^2
)


def interior_continuity_scale(features: torch.Tensor) -> torch.Tensor:
    """(N, 1) detached continuity divisor on mu_mean clamped to [0.25, 0.50], over 0.50.

    Every row with mu_mean >= 0.50 carries unit weight (1.0), sparse/low-flow rows are boosted
    at most 4x squared, and the all-shut anchor (mu_max == 0) returns 1.0.
    """
    mu_max = features[:, 3:9].amax(dim=1, keepdim=True)
    mu_mean = features[:, 3:9].mean(dim=1, keepdim=True)
    scale = (
        torch.clamp(
            mu_mean, min=CONTINUITY_MU_MEAN_FLOOR, max=MOMENTUM_FORCE_SCALE_REF_MU
        )
        / MOMENTUM_FORCE_SCALE_REF_MU
    )
    return torch.where(mu_max > 0.0, scale, torch.ones_like(scale)).detach()


def window_velocity_scale(features: torch.Tensor) -> torch.Tensor:
    """(N, 1) detached divisor for the velocity window residual, on the row's widest opening.

    Open-pane target speed scales with its own mu_k, so the divisor follows mu_max clamped to
    [0.10, 0.50] over 0.50, times sqrt(open_fraction). A fixed relative error carries constant
    loss across 1..6 open panes up to mu = 0.50, while mu >= 0.50 gets full unit weight.
    Shut panes are structurally zero in FluidMask; the all-shut anchor returns 1.0.
    """
    mu_block = features[:, 3:9]
    mu_max = mu_block.amax(dim=1, keepdim=True)
    open_fraction = (
        (mu_block > 0.0)
        .to(features.dtype)
        .mean(dim=1, keepdim=True)
        .clamp(min=1.0 / 6.0)
    )
    scale = (
        torch.clamp(mu_max, min=WINDOW_SPEED_FLOOR, max=MOMENTUM_FORCE_SCALE_REF_MU)
        / MOMENTUM_FORCE_SCALE_REF_MU
    ) * open_fraction.sqrt()
    return torch.where(mu_max > 0.0, scale, torch.ones_like(scale)).detach()


def mass_balance_scale(
    q_ratio: torch.Tensor, active: torch.Tensor, floor: float
) -> torch.Tensor:
    """(B,) detached per-row mass divisor: clamp(q_in/q_ref, floor, 0.50) / 0.50."""
    ratio = (
        torch.clamp(
            q_ratio.detach(), min=float(floor), max=MOMENTUM_FORCE_SCALE_REF_MU
        )
        / MOMENTUM_FORCE_SCALE_REF_MU
    )
    return torch.where(active, ratio, torch.ones_like(ratio))
```

And in `boundary_residuals()`, update the `residuals["windows"]` line to drop `drive`:

```python
    residuals["windows"] = window_residual(
        window_field,
        window_index,
        mu_rows,
        frame,
        batch.inward[window_index],
        scales.u_max / scales.u_ref,
    ) / window_velocity_scale(window_rows)
```

Verify & commit Phase 1:

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_equation_fixes.py tests/test_rans_v11_engine.py tests/test_rans_temperature_training.py
.venv/bin/python -m ruff format training/train_rans_temperature.py tests/test_equation_fixes.py tests/test_rans_v11_engine.py
.venv/bin/python -m ruff check training/train_rans_temperature.py tests/test_equation_fixes.py tests/test_rans_v11_engine.py --select E4,E7,E9,F
```

---

### Phase 2 — Single-Stage, RAR-Free `--fine-only` Schedule & Aligned Progress

#### Task 2.1 — Update schedule unit tests (RED)

In `tests/test_rans_temperature_training.py`, update the four `--fine-only` schedule tests:

```python
def test_plan_stages_fine_only_runs_one_rar_free_stage():
    cfg = parse_args(["--fine-only", "--lr", "3e-4", "--stage-fine", "8000"])
    stages = plan_stages(cfg)
    assert [stage.label for stage in stages] == ["fine warm-start"]
    assert [stage.iterations for stage in stages] == [8000]
    assert [stage.lr for stage in stages] == [3e-4]
    assert [stage.rar for stage in stages] == [False]
    assert [round(stage.eta_min, 12) for stage in stages] == [1.5e-5]
    assert stages[0].points.n_interior == 8800
    assert stages[0].points.n_per_slab == 1024
    tiny = plan_stages(parse_args(["--fine-only", "--lr", "1e-5"]))
    assert all(stage.eta_min <= stage.lr for stage in tiny)
    assert [
        stage.iterations
        for stage in plan_stages(parse_args(["--fine-only", "--smoke"]))
    ] == [10]


def test_max_iters_notice_counts_one_stage_when_fine_only():
    from training.train_rans_temperature import max_iters_notice

    notice = max_iters_notice(RunConfig(max_iters=4000, fine_only=True))
    assert notice is not None
    assert "1 x 4000 = 4000" in notice
    assert "12000 = 12000" in notice


def test_validate_resume_schedule_pins_the_schedule_the_checkpoint_was_launched_with():
    from dataclasses import replace as replace_cfg

    from training.train_rans_temperature import validate_resume_schedule

    saved = {
        "fine_only": True,
        "tag": "rans_v11_ft5",
        "stage_fine": 16_000,
        "max_iters": 0,
        "lr": 1e-4,
        "points_per_slab": 1024,
    }
    cfg = RunConfig(
        fine_only=True,
        tag="rans_v11_ft5",
        stage_fine=16_000,
        lr=1e-4,
        points_per_slab=1024,
    )
    validate_resume_schedule(cfg, saved)
    for field, value in (
        ("tag", "rans_temperature"),
        ("stage_fine", 12_000),
        ("max_iters", 2000),
        ("lr", 8e-5),
        ("points_per_slab", 256),
    ):
        with pytest.raises(ValueError, match=field):
            validate_resume_schedule(replace_cfg(cfg, **{field: value}), saved)
    # stage_polish and lr_stage3 belong only to the 3-stage plan
    old = dict(saved, stage_polish=8000, lr_stage3=1.2e-4)
    validate_resume_schedule(
        replace_cfg(cfg, stage_polish=12_000, lr_stage3=8e-5), old
    )
    saved3 = dict(
        saved,
        fine_only=False,
        stage_coarse=12_000,
        lr_stage1=8e-4,
        stage_polish=12_000,
        lr_stage3=8e-5,
    )
    cfg3 = replace_cfg(cfg, fine_only=False)
    validate_resume_schedule(cfg3, saved3)
    for field, value in (
        ("stage_coarse", 6_000),
        ("lr_stage1", 3e-4),
        ("stage_polish", 6_000),
        ("lr_stage3", 1e-4),
    ):
        with pytest.raises(ValueError, match=field):
            validate_resume_schedule(replace_cfg(cfg3, **{field: value}), saved3)
    validate_resume_schedule(replace_cfg(cfg, tag="anything"), {"fine_only": True})


def test_the_bare_fine_only_run_gets_the_validated_warm_start_defaults():
    cfg = parse_args(["--fine-only"])
    assert cfg.lr == 1e-4
    assert cfg.stage_fine == 16_000
    assert cfg.audit_every == 4_000
    assert cfg.progress_every == 4_000
    assert cfg.points_per_slab == 1024
    stages = plan_stages(cfg)
    assert [stage.iterations for stage in stages] == [16_000]
    assert [stage.lr for stage in stages] == [1e-4]
    assert [stage.rar for stage in stages] == [False]
    assert [round(stage.eta_min, 12) for stage in stages] == [1.5e-5]

    scratch = parse_args([])
    assert (scratch.lr, scratch.lr_stage1, scratch.lr_stage3) == (3e-4, 8e-4, 8e-5)
    assert (scratch.stage_coarse, scratch.stage_fine, scratch.stage_polish) == (
        12_000,
        12_000,
        12_000,
    )
    assert scratch.audit_every == 10_000
    assert scratch.progress_every == 5_000
    assert [stage.iterations for stage in plan_stages(scratch)] == [
        12_000,
        12_000,
        12_000,
    ]

    given = parse_args(["--fine-only", "--lr", "3e-4", "--stage-fine", "4000"])
    assert given.lr == 3e-4
    assert given.stage_fine == 4000
    assert given.audit_every == 4_000
    assert parse_args(["--fine-only", "--lr-stage1", "5e-4"]).lr == 1e-4

    ignored = parse_args(
        ["--fine-only", "--lr-stage3", "8e-5", "--stage-polish", "8000"]
    )
    assert (ignored.lr, ignored.stage_fine, ignored.stage_polish) == (
        1e-4,
        16_000,
        8000,
    )
    assert [stage.iterations for stage in plan_stages(ignored)] == [16_000]

    screen = parse_args(
        ["--fine-only", "--max-iters", "4000", "--audit-every", "2000"]
    )
    assert (screen.max_iters, screen.audit_every, screen.progress_every) == (
        4000,
        2000,
        4000,
    )
    assert [stage.iterations for stage in plan_stages(screen)] == [4000]

    smoke = parse_args(["--smoke", "--fine-only"])
    assert (
        smoke.audit_every,
        smoke.progress_every,
        smoke.points_per_slab,
        smoke.max_iters,
    ) == (40, 20, 64, 10)
```

Run RED proof:

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_rans_temperature_training.py -k "fine_only or max_iters_notice or validate_resume_schedule"
```

#### Task 2.2 — Implement in `training/train_rans_temperature.py` (GREEN)

1. Replace the `FINE_ONLY_*` constants block with:

   ```python
   FINE_ONLY_LR = 1e-4  # single warm-start cosine start rate (no 2e-4 shock, no mid-run reheat)
   FINE_ONLY_ETA_MIN = 1.5e-5  # floor above the < 6e-6 dead tail
   FINE_ONLY_STEPS = 16_000  # one unbroken fine stage
   FINE_ONLY_AUDIT_EVERY = 4_000  # audits at 4k, 8k, 12k, 16k
   FINE_ONLY_PROGRESS_EVERY = 4_000  # progress figures aligned with audits (and drawn on 4k screens)
   """The validated --fine-only regime. They are defaults, not constants: any CLI flag wins."""
   ```

2. In `parse_args()`:
   * Update `--stage-fine`, `--stage-polish`, `--audit-every`, and `--fine-only` help strings to describe the single 16,000-step RAR-free stage (`1e-4 -> 1.5e-5`, audit/progress every `4000` steps).
   * Trim `explicit`:
     ```python
     explicit = frozenset(
         name
         for name in ("lr", "stage_fine", "audit_every")
         if getattr(args, name) is not None
     )
     ```

3. Update `plan_stages()`, `max_iters_notice()`, `validate_resume_schedule()`, and `warm_start_defaults()`:

   ```python
   def plan_stages(cfg: RunConfig) -> List[Stage]:
       """The steady stages: coarse spin-up, fine resolution, fine polish -- or one fine stage."""
       coarse, fine = stage_points(cfg)
       if cfg.fine_only:
           labels = ["fine warm-start"]
           lengths = [cfg.stage_fine]
           lrs = [cfg.lr]
           points = [fine]
           uses_rar = [False]
           eta_mins: List[float | None] = [min(float(cfg.lr), FINE_ONLY_ETA_MIN)]
       else:
           labels = ["coarse spin-up", "fine resolution", "fine polish"]
           lengths = [cfg.stage_coarse, cfg.stage_fine, cfg.stage_polish]
           lrs = [cfg.lr_stage1, cfg.lr, cfg.lr_stage3]
           points = [coarse, fine, fine]
           uses_rar = [False, True, True]
           eta_mins = [None, None, None]
       if cfg.max_iters > 0:
           lengths = [cfg.max_iters] * len(labels)
       return [
           Stage(
               label=label,
               iterations=int(length),
               lr=float(lr),
               parameterised=True,
               points=budget,
               rar=use_rar,
               eta_min=eta_min,
               nu_floor=float(cfg.nu_floor),
           )
           for label, length, lr, budget, use_rar, eta_min in zip(
               labels, lengths, lrs, points, uses_rar, eta_mins
           )
       ]


   def max_iters_notice(cfg: RunConfig) -> str | None:
       """Warning text when ``max_iters`` overrides every stage length, else None."""
       if cfg.max_iters <= 0:
           return None
       planned = (
           (cfg.stage_fine,)
           if cfg.fine_only
           else (cfg.stage_coarse, cfg.stage_fine, cfg.stage_polish)
       )
       return (
           f"--max-iters {cfg.max_iters} overrides every stage length: this run is "
           f"{len(planned)} x {cfg.max_iters} = {len(planned) * cfg.max_iters} steps, not the "
           f"configured {'/'.join(str(value) for value in planned)} = {sum(planned)} schedule"
       )


   def validate_resume_schedule(
       cfg: RunConfig, saved_config: Mapping[str, object]
   ) -> None:
       """Refuse --resume when the CLI schedule disagrees with the checkpoint's config."""
       saved_fine_only = bool(saved_config.get("fine_only", False))
       if saved_fine_only != bool(cfg.fine_only):
           flag_hint = "pass --fine-only" if saved_fine_only else "omit --fine-only"
           raise ValueError(
               f"checkpoint has fine_only={saved_fine_only} while this command has "
               f"fine_only={cfg.fine_only}; {flag_hint} when resuming this run."
           )
       checked: List[Tuple[str, type]] = [
           ("tag", str),
           ("stage_fine", int),
           ("max_iters", int),
           ("lr", float),
           ("points_per_slab", int),
       ]
       if not saved_fine_only:
           checked += [
               ("stage_coarse", int),
               ("stage_polish", int),
               ("lr_stage1", float),
               ("lr_stage3", float),
           ]
       mismatches: List[str] = []
       for key, convert in checked:
           if key not in saved_config:
               continue
           saved_value = convert(saved_config[key])
           now_value = convert(getattr(cfg, key))
           same = (
               math.isclose(saved_value, now_value, rel_tol=1e-6, abs_tol=1e-12)
               if convert is float
               else saved_value == now_value
           )
           if not same:
               mismatches.append(
                   f"{key} (checkpoint={saved_value!r}, cli={now_value!r})"
               )
       if mismatches:
           raise ValueError(
               "resume CLI config differs from the checkpoint on: "
               + ", ".join(mismatches)
               + "; pass the checkpoint's flags when resuming."
           )


   def warm_start_defaults(cfg: RunConfig, explicit: FrozenSet[str]) -> RunConfig:
       """Give a --fine-only run the validated single-stage warm-start defaults."""
       if not cfg.fine_only:
           return cfg
       if "lr" not in explicit:
           cfg = replace(cfg, lr=FINE_ONLY_LR)
       if "stage_fine" not in explicit:
           cfg = replace(cfg, stage_fine=FINE_ONLY_STEPS)
       if "audit_every" not in explicit:
           cfg = replace(cfg, audit_every=FINE_ONLY_AUDIT_EVERY)
       if cfg.progress_every == RunConfig.progress_every:
           cfg = replace(cfg, progress_every=FINE_ONLY_PROGRESS_EVERY)
       return cfg
   ```

Verify & commit Phase 2:

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_rans_temperature_training.py tests/test_equation_fixes.py
.venv/bin/python -m ruff format training/train_rans_temperature.py tests/test_rans_temperature_training.py
.venv/bin/python -m ruff check training/train_rans_temperature.py tests/test_rans_temperature_training.py --select E4,E7,E9,F
```

---

### Phase 3 — Mullion-Safe `shut_inlet_mask` (`0.05 m`), Single-Pass Autograd Graph & `win_t_scale`

#### Task 3.1 — Add failing unit tests (RED)

1. Append to `tests/test_equation_fixes.py`:

   ```python
   def test_shut_inlet_thermal_gate_seals_shut_pane_without_mullion_crosstalk():
       module = train_rans_temperature
       geometry, scales, grids, _ = _thermal_scene()
       mask = module.FluidMask(
           grids.mask,
           0.12,
           closed_windows=geometry.closed_windows,
           active_inlets=geometry.inlets,
       )
       rng = np.random.default_rng(7)
       pts_w1_np = module.sample_patch(geometry.inlets[0], 24, rng)
       pts_w2_np = module.sample_patch(geometry.inlets[1], 24, rng)
       on_window1 = torch.as_tensor(pts_w1_np, dtype=torch.float64)
       on_window2 = torch.as_tensor(pts_w2_np, dtype=torch.float64)

       # window_1 shut, adjacent window_2 open across the narrow mullion
       mu_w1_shut = torch.tensor(
           [[0.0, 0.5, 0.5, 0.5, 0.5, 0.5]], dtype=torch.float64
       )
       assert float(mask.shut_inlet_mask(on_window1, mu_w1_shut).max()) == 0.0
       assert (
           float(
               mask.shut_inlet_mask(
                   on_window1, torch.zeros((1, 6), dtype=torch.float64)
               ).max()
           )
           == 0.0
       )

       # Zero mullion crosstalk: gate on open window_2 is strictly >= its 0.05 m frame taper
       target_frame_w2 = torch.as_tensor(
           module.frame_weight(pts_w2_np, geometry.inlets[1], 0.05),
           dtype=torch.float64,
       )
       gate_on_w2 = mask.shut_inlet_mask(on_window2, mu_w1_shut)
       assert bool((gate_on_w2 >= target_frame_w2 - 1e-12).all())

       live = torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.5, 0.5]], dtype=torch.float64)
       assert torch.allclose(
           mask.shut_inlet_mask(on_window1, live),
           torch.ones((len(on_window1), 1), dtype=torch.float64),
           atol=1e-9,
       )
       centre = torch.as_tensor(scales.centre, dtype=torch.float64).reshape(1, 3)
       assert torch.allclose(
           mask.shut_inlet_mask(centre, mu_w1_shut),
           torch.ones((1, 1), dtype=torch.float64),
           atol=1e-9,
       )
       assert torch.equal(
           mask.shut_inlet_mask(on_window1, None),
           torch.ones((len(on_window1), 1), dtype=torch.float64),
       )
       with pytest.raises(ValueError, match="mu must have shape"):
           mask.shut_inlet_mask(
               on_window1, torch.zeros((len(on_window1), 5), dtype=torch.float64)
           )


   def test_evaluate_holds_a_shut_window_pane_at_room_temperature_with_finite_derivatives():
       module = train_rans_temperature
       geometry, scales, grids, _ = _thermal_scene()
       mask = module.FluidMask(
           grids.mask,
           0.12,
           closed_windows=geometry.closed_windows,
           active_inlets=geometry.inlets,
       )
       torch.manual_seed(0)
       model = module.FourierMLP(n_f=8, width=16, layers=2).to(torch.float64)
       rng = np.random.default_rng(5)
       on_window2 = module.sample_patch(geometry.inlets[1], 16, rng)
       shut = np.tile([0.5, 0.0, 0.5, 0.5, 0.5, 0.5, 0.2, 0.7], (len(on_window2), 1))
       field = module.evaluate(
           model,
           mask,
           module.to_features(on_window2, shut, scales),
           scales,
           need_jacobian=True,
           need_laplacian=True,
       )
       assert torch.allclose(field.theta, field.theta_room, atol=1e-12)
       assert field.grad_theta is not None and torch.isfinite(field.grad_theta).all()
       assert field.lap_theta is not None and torch.isfinite(field.lap_theta).all()

       live = np.tile([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.2, 0.7], (len(on_window2), 1))
       open_field = module.evaluate(
           model,
           mask,
           module.to_features(on_window2, live, scales),
           scales,
           need_jacobian=False,
           need_laplacian=False,
       )
       assert float((open_field.theta - open_field.theta_room).abs().max()) > 1e-6
   ```

2. In `tests/test_rans_v11_engine.py::test_a_fused_boundary_pass_reproduces_the_separate_window_and_wall_residuals`, update the `windows_t` reference expectation (if checked there) to divide `window_thermal_residual(...)` by `win_t_scale` (`sqrt(open_frac)` guarded to `1.0` at `mu_max == 0`) instead of multiplying by `balanced_window_weights`.

3. In `tests/test_rans_temperature_physics.py`, rename `test_evaluate_computes_thermal_derivatives_and_theta_is_unmasked` to `test_evaluate_computes_thermal_derivatives_and_a_stub_mask_leaves_theta_alone`.

Run RED proof:

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_equation_fixes.py -k "shut_inlet_thermal_gate or holds_a_shut_window_pane"
```

#### Task 3.2 — Implement in `training/train_rans_temperature.py` (GREEN)

1. Add `INLET_THERMAL_DELTA_M` (and `_box_distance` if not already extracted above `FluidMask`):

   ```python
   INLET_MASK_DELTA = 1e-3
   INLET_THERMAL_DELTA_M = 0.05
   """5 cm spatial ramp (= delta_frame) for shut_inlet_mask: 0 on a shut pane, strictly above
   frame_weight across 4.4-8.4 cm window mullions so adjacent open panes are never clipped."""


   def _box_distance(
       coords: torch.Tensor, low: torch.Tensor, high: torch.Tensor
   ) -> torch.Tensor:
       """(N, K) NaN-safe Euclidean distance from coords (N, 3) to K axis-aligned boxes (1, K, 3)."""
       diff = coords.unsqueeze(1) - torch.minimum(
           torch.maximum(coords.unsqueeze(1), low), high
       )
       squared = (diff * diff).sum(dim=-1)
       return torch.where(
           squared > 0.0,
           squared.clamp_min(1e-24).sqrt(),
           torch.zeros_like(squared),
       )
   ```

2. Inside `class FluidMask`, share `_inlet_box_and_gate()` across `wall_distance_and_thermal_gate()`, `wall_distance()`, and `shut_inlet_mask()`:

   ```python
       def _inlet_box_and_gate(
           self, coords: torch.Tensor, mu: torch.Tensor
       ) -> Tuple[torch.Tensor, torch.Tensor]:
           inlet_low = _buffer(self, "inlet_low")
           n_inlets = int(inlet_low.shape[0])
           gate_mu = torch.as_tensor(mu, dtype=coords.dtype, device=coords.device)
           if gate_mu.ndim not in (1, 2) or gate_mu.shape[-1] != n_inlets:
               raise ValueError(
                   f"mu must have shape ({n_inlets},) or (N, {n_inlets}), "
                   f"got {tuple(gate_mu.shape)}"
               )
           gate_mu = gate_mu.reshape(-1, n_inlets)
           if gate_mu.shape[0] not in (1, coords.shape[0]):
               raise ValueError(
                   f"mu has {gate_mu.shape[0]} rows for {coords.shape[0]} coordinates"
               )
           low = inlet_low.to(device=coords.device, dtype=coords.dtype).unsqueeze(0)
           high = (
               _buffer(self, "inlet_high")
               .to(device=coords.device, dtype=coords.dtype)
               .unsqueeze(0)
           )
           each = _box_distance(coords, low, high)
           gate = torch.tanh(gate_mu / INLET_MASK_DELTA)
           return each, gate

       def wall_distance_and_thermal_gate(
           self, coords: torch.Tensor, mu: torch.Tensor | None = None
       ) -> Tuple[torch.Tensor, torch.Tensor]:
           """Single-pass (wall_distance [m], shut_inlet_mask [0..1]) so evaluate() builds one graph."""
           unit = (coords - self.origin.to(coords.dtype)) / (
               (self.dims.to(coords.dtype) - 1.0) * self.spacing.to(coords.dtype)
           )
           sample = (2.0 * unit - 1.0).reshape(1, 1, 1, -1, 3)
           values = F.grid_sample(
               self.values.to(coords.dtype),
               sample,
               mode="bilinear",
               align_corners=True,
               padding_mode="border",
           )
           distance = values.reshape(-1, 1).clamp_min(0.0)
           sealed_low = _buffer(self, "sealed_low")
           if sealed_low.shape[0] > 0:
               low = sealed_low.to(
                   device=coords.device, dtype=distance.dtype
               ).unsqueeze(0)
               high = (
                   _buffer(self, "sealed_high")
                   .to(device=coords.device, dtype=distance.dtype)
                   .unsqueeze(0)
               )
               each_sealed = _box_distance(coords, low, high)
               distance = torch.minimum(
                   distance, each_sealed.min(dim=1, keepdim=True).values
               )
           inlet_low = _buffer(self, "inlet_low")
           if int(inlet_low.shape[0]) > 0 and mu is not None:
               each, gate = self._inlet_box_and_gate(coords, mu)
               effective = (1.0 - gate) * each + gate * distance
               distance = torch.minimum(
                   distance, effective.min(dim=1, keepdim=True).values
               )
               per_inlet = (
                   1.0 - gate
               ) * torch.tanh(each / INLET_THERMAL_DELTA_M) + gate
               thermal_gate = per_inlet.amin(dim=1, keepdim=True)
           else:
               thermal_gate = torch.ones_like(distance)
           return distance, thermal_gate

       def wall_distance(
           self, coords: torch.Tensor, mu: torch.Tensor | None = None
       ) -> torch.Tensor:
           """(N, 3) metres in (x, y, z) -> (N, 1) metres."""
           return self.wall_distance_and_thermal_gate(coords, mu=mu)[0]

       def shut_inlet_mask(
           self, coords: torch.Tensor, mu: torch.Tensor | None
       ) -> torch.Tensor:
           """(N, 1) factor on (theta - theta_room): 0 on a shut active inlet, 1 elsewhere."""
           inlet_low = _buffer(self, "inlet_low")
           if int(inlet_low.shape[0]) == 0 or mu is None:
               return torch.ones(
                   (coords.shape[0], 1), dtype=coords.dtype, device=coords.device
               )
           each, gate = self._inlet_box_and_gate(coords, mu)
           per_inlet = (1.0 - gate) * torch.tanh(each / INLET_THERMAL_DELTA_M) + gate
           return per_inlet.amin(dim=1, keepdim=True)
   ```

3. In `evaluate()`, **replace** the existing `distance = mask_module.wall_distance(...)` and `theta_room = linked[:, 10:11]` lines (do **not** call `wall_distance` twice) right before `ell = torch.tanh(...)` and `grad_theta`:

   ```python
       centre = torch.as_tensor(scales.centre, dtype=x_tilde.dtype, device=x_tilde.device)
       coords_m = x_tilde * scales.l_ref + centre
       theta_room = linked[:, 10:11]
       if isinstance(mask_module, FluidMask):
           distance, thermal_gate = mask_module.wall_distance_and_thermal_gate(
               coords_m, mu=linked[:, 3:9]
           )
           theta = theta_room + thermal_gate * (theta - theta_room)
       else:
           distance = mask_module.wall_distance(coords_m)
       ell = torch.tanh(distance / mask_module.delta_wall)
       uvw = quiescent_gate(linked[:, 3:9]) * ell * raw_uvw
   ```

4. In `boundary_residuals()`, replace `win_t_weights = balanced_window_weights(...)` on `residuals["windows_t"]` with `/ win_t_scale`:

   ```python
       theta_in_win = batch.windows[..., 9].reshape(-1, 1)
       theta_room_win = batch.windows[..., 10].reshape(-1, 1)
       open_frac_win = (
           (window_rows[:, 3:9] > 0.0)
           .to(dtype)
           .mean(dim=1, keepdim=True)
           .clamp(min=1.0 / 6.0)
       )
       win_t_scale = torch.where(
           window_rows[:, 3:9].amax(dim=1, keepdim=True) > 0.0,
           open_frac_win.sqrt(),
           torch.ones_like(open_frac_win),
       ).detach()
       residuals["windows_t"] = (
           window_thermal_residual(
               window_field.theta, drive, theta_in_win, theta_room_win, frame
           )
           / win_t_scale
       )
   ```

Verify & commit Phase 3:

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_equation_fixes.py tests/test_rans_v11_engine.py tests/test_rans_temperature_physics.py tests/test_rans_v11_architecture.py
.venv/bin/python -m ruff format training/train_rans_temperature.py tests/test_equation_fixes.py tests/test_rans_v11_engine.py tests/test_rans_temperature_physics.py
.venv/bin/python -m ruff check training/train_rans_temperature.py tests/test_equation_fixes.py tests/test_rans_v11_engine.py tests/test_rans_temperature_physics.py --select E4,E7,E9,F
```

---

### Phase 4 — Model Docs, Full Test Gate & CPU Smoke Check

1. Update `docs/build_model_docs.py` (`rans-thermal` page):
   * Single RAR-free `--fine-only` stage (`16 000` steps, `1e-4 -> 1.5e-5`, audit and progress every `4 000` steps).
   * Bounded divisors: continuity on `&mu;<sub>mean</sub>` in `[0.25, 0.50]`, open-pane velocity BC on `&mu;<sub>max</sub>` in `[0.10, 0.50]` $\times \sqrt{N_{\text{open}}/6}$, mass terms on `q_in/q_ref` in `[floor, 0.50]`, and open-pane thermal BC divided by $\sqrt{N_{\text{open}}/6}$.
   * Mullion-safe `shut_inlet_mask` (`0.05 m` ramp) multiplying `(&theta; &minus; &theta;<sub>room</sub>)` (using `&theta;` and `&minus;` HTML entities throughout).
2. Rebuild HTML and run the full repository test & lint suite:

   ```bash
   .venv/bin/python docs/build_model_docs.py
   .venv/bin/python -m ruff format training/train_rans_temperature.py tests/test_equation_fixes.py tests/test_rans_temperature_training.py tests/test_rans_v11_engine.py tests/test_rans_temperature_physics.py docs/build_model_docs.py
   .venv/bin/python -m ruff check training/train_rans_temperature.py tests/test_equation_fixes.py tests/test_rans_temperature_training.py tests/test_rans_v11_engine.py tests/test_rans_temperature_physics.py docs/build_model_docs.py --select E4,E7,E9,F
   PYTHONPATH=. .venv/bin/python -m pytest -q
   ```

3. Run the 10-step CPU smoke + field-sweep check and clean up the temporary output directory:

   ```bash
   PYTHONPATH=. .venv/bin/python training/train_rans_temperature.py \
     --smoke --fine-only --device cpu --no-terminal-images --tag rans_v11_ft5_smoke
   grep -c "RAR refresh" outputs/$(date +%Y-%m-%d)/rans_v11_ft5_smoke/launch.log || true
   PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py \
     outputs/$(date +%Y-%m-%d)/rans_v11_ft5_smoke/model_final.pth \
     --out outputs/evals/$(date +%Y-%m-%d)_rans_v11_ft5_smoke --device cpu --no-audit || true
   rm -rf outputs/$(date +%Y-%m-%d)/rans_v11_ft5_smoke outputs/evals/$(date +%Y-%m-%d)_rans_v11_ft5_smoke
   ```

---

## 3. Execution Sequence & Literature-Backed Go / No-Go Gates

### Step 1 — 4,000-Step Screen (`rans_v11_ft5_calib`, `~1.65 h` on M5)

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft5_calib --device mps --no-terminal-images \
  --warm-start outputs/2026-12-25/rans_v11_ft4/model_final.pth \
  --fine-only --max-iters 4000 --audit-every 2000
```

*(Produces `audit_002000.json`, `audit_004000.json`, `progress/iter_004000.png`, and `model_final.pth` with 0 RAR pauses.)*

Evaluate the checkpoint and compute the exact continuity weighted share:

```bash
PYTHONPATH=. .venv/bin/python scripts/eval_rans_thermal.py \
  outputs/2026-12-25/rans_v11_ft5_calib/model_final.pth \
  --out outputs/evals/2026-12-25_rans_v11_ft5_calib --device cpu --export

.venv/bin/python -c "
import csv
rows = list(csv.DictReader(open('outputs/2026-12-25/rans_v11_ft5_calib/loss_history.csv')))
last = rows[-1]
keys = [k[2:] for k in last if k.startswith('L_')]
denom = sum(float(last[f'w_{k}']) * float(last[f'L_{k}']) for k in keys)
share = float(last['w_continuity']) * float(last['L_continuity']) / max(denom, 1e-30)
print(f'continuity weighted share {share:.1%} at iteration {last[\"iteration\"]}')
"
```

| Metric | `ft4` (`16k`) | `4k` Screen Go Gate (`ft5_calib`) | Stop / Escalate to Handoff or `v12` |
| --- | ---: | --- | --- |
| Audit `A4` ($\mu = 0.7$, pointwise AD) | `0.5466` | **`<= 0.515`** and `A4(2k) > A4(4k)` | `>= 0.535` or flat `0.535–0.546` |
| Macro-scale `fd_probe` ($\mu = 0.5$, $\tilde{h} \approx 10^{-2}$ FD) | `0.4913` (`0.4724` at 4k) | **`<= 0.460`** (on track for `<= 0.436`, `v7` parity) | `>= 0.495` |
| `all_open_mu0.5` / `mu0.6` `A4` | `0.5605` / `0.5630` | **`<= 0.51`** | `>= 0.55` |
| `all_open_mu1.0` `A4` | `0.6342` | **`<= 0.60`** | `>= 0.64` |
| `single_window2_mu0.3` / `half_open` `A4` | `1.4653` / `0.8841` | Hold **`<= 1.50`** / **`<= 0.90`** | `> 1.60` / `> 0.98` |
| `shut_abs_ratio` (all three shut cases) | `0.000%` | **`0.000%`** (structural) | Any non-zero |
| Case-level `win_over_imp` / 39-pane min delivery | `0.949–0.991` / `0.924` | **`0.94–1.03`** / min pane **`>= 0.93`** | `< 0.90` / `< 0.88` |
| Single-window `window_2` thermal BC RMS (`mu` sweep) | `0.295–0.334 °C` | **`<= 0.30 °C`** (zero mullion crosstalk) | `> 0.38 °C` |
| `continuity` weighted share (`w_c L_c / sum_j w_j L_j`) | `57.7%` | **`< 50%`** | `> 55%` |

### Step 2 — Full 16,000-Step Run (`rans_v11_ft5`, `~6.6 h` on M5, Only If Green)

Warm-start directly from **`rans_v11_ft4/model_final.pth`** (not `ft5_calib`) so the full 16,000-step run executes **one unbroken `1e-4 → 1.5e-5` cosine** with audits and progress figures at `4k / 8k / 12k / 16k` and no step-4k `6.7×` LR jump or balancer reset:

```bash
caffeinate -i .venv/bin/python training/train_rans_temperature.py \
  --tag rans_v11_ft5 --device mps --no-terminal-images \
  --warm-start outputs/2026-12-25/rans_v11_ft4/model_final.pth \
  --fine-only
```

---

## 4. Handoff to `train_scalars_pinn.py` vs. `v12` Escalation Blueprint

* **Handoff Rule:** If `rans_v11_ft5` (`16k`) lands with pointwise AD `A4` in `0.44–0.48` and macro-scale `fd_probe` in `0.40–0.43` (matching `v7 ft5`'s `0.436`) while holding `0.000%` shut leakage and `0.93–1.03` delivery, stop tuning airflow and hand `rans_v11_ft5/model_final.pth` straight to `train_scalars_pinn.py` (`FrozenFlowBackbone` queries only detached `u_flow_ms`, `nu_t`, and `shear_z2`, and is unaffected by sub-grid $\sigma = 4.0$ Fourier derivative ringing).
* **Literature-Backed `v12` From-Scratch Blueprint (only if scalar `S1–S6` audit ever exposes an advection issue):**
  1. **Geometry-informed wall-distance feature (Tsgoev et al., 2026):** Concatenate normalized `d_wall / L_ref` directly into `FourierMLP.encode()` alongside spatial Fourier features.
  2. **Modified Fourier Network (`MFN`) multiplicative skip-gates (Botarelli et al., 2025):** Replace sequential MLP hidden layers with two-branch `u_proj / v_proj` gating (`h = (1 - g) * u_gate + g * v_gate`, matching `ConditionedScalarsRFFMLP`).
  3. **Gentler upper RFF frequency band (`fourier_scales = (1.0, 2.0)`):** Halve the high-frequency Gaussian band from `4.0` to `2.0` to eliminate `60×–77×` second-order AD derivative amplification.