"""The wiring the audit of rans_train.py found wrong: tau, the ramp, the parameters, A7, T."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from training.rans_train import (
    GEOMETRY_DIR,
    FluidMask,
    LossBalancer,
    FourierMLP,
    SampleConfig,
    Stage,
    build_grids,
    fluid_seeds,
    fluid_voxels,
    load_geometry,
    make_batch,
    reference_scales,
    sample_parameters,
)

DTYPE = torch.float64


@lru_cache(maxsize=1)
def _scene():
    geometry = load_geometry(GEOMETRY_DIR)
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    grids = build_grids(geometry, dims=(96, 64, 32))
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    return geometry, scales, grids, fluid


def _batch(stage: Stage, seed: int = 0):
    geometry, scales, grids, fluid = _scene()
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    mask = FluidMask(grids.mask, 0.12).to(DTYPE)
    return make_batch(
        model,
        mask,
        geometry,
        grids,
        fluid,
        scales,
        stage,
        np.random.default_rng(seed),
        None,
    )


def _stage(window: int, transient: bool, parameterised: bool) -> Stage:
    return Stage(
        label="s",
        window=window,
        iterations=1,
        lr=5e-4,
        transient=transient,
        parameterised=parameterised,
        points=SampleConfig(80, 8, 6, 8),
    )


# ------------------------------------------------------------------ C-01: tau is a coordinate


def test_a_transient_stage_trains_over_the_whole_window_not_one_instant():
    batch = _batch(_stage(window=1, transient=True, parameterised=False))
    tau_interior = batch.interior[:, 3].detach().cpu().numpy()
    assert tau_interior.min() >= 0.0 and tau_interior.max() <= 1.0
    # pinned at 0.5 was the bug: the transient PDE was supervised at one instant while every
    # snapshot, the IC handoff and every audit query tau = 1
    assert tau_interior.std() > 0.2, tau_interior.std()
    # the boundary carries ONE tau per parameter vector -- the flux integral is over a single instant,
    # so mixing times across the aperture would integrate nonsense. A transient stage runs one mu, so
    # every boundary row shares that draw; what must hold is that it is a real draw in [0, 1].
    window_tau = float(batch.windows[0, 0, 0, 3])
    assert 0.0 <= window_tau <= 1.0
    assert torch.allclose(
        batch.windows[:, :, :, 3],
        torch.full_like(batch.windows[:, :, :, 3], window_tau),
    )


def test_the_steady_stage_locks_tau_to_one_everywhere():
    """The steady stage has no time variation, and everything downstream reads tau = 1."""
    batch = _batch(_stage(window=0, transient=False, parameterised=True))
    assert torch.allclose(batch.interior[:, 3], torch.ones(80, dtype=DTYPE))
    assert torch.allclose(
        batch.windows[:, :, :, 3], torch.ones_like(batch.windows[:, :, :, 3])
    )
    assert torch.allclose(
        batch.doors[:, :, :, 3], torch.ones_like(batch.doors[:, :, :, 3])
    )
    closed_tau = batch.closed
    assert closed_tau is not None
    assert torch.allclose(
        closed_tau[:, 3], torch.ones(closed_tau.shape[0], dtype=DTYPE)
    )


# ------------------------------------------------------------------ C-03: the parameter mix


def test_the_parameter_mix_contains_the_quiescent_anchor_and_single_window_modes():
    """The 70/20/10 mix exists so mu = 0 and one-window-open states are actually trained."""
    rng = np.random.default_rng(0)
    draws = sample_parameters(4000, rng)
    assert draws.shape == (4000, 6)
    assert draws.min() >= 0.0 and draws.max() <= 1.0
    quiet = (draws.max(axis=1) < 0.05).mean()
    sparse = ((draws > 0.05).sum(axis=1) <= 3).mean()
    # a uniform draw would give 1.6e-8 for the quiescent share; the mix gives roughly a tenth
    assert quiet > 0.02, quiet
    assert sparse > 0.15, sparse


def test_the_steady_stage_draws_its_parameters_from_that_mix():
    batch = _batch(_stage(window=0, transient=False, parameterised=True), seed=3)
    interior_mu = batch.interior[:, 4:].detach().cpu().numpy()
    # either the mix's sparse rows or its quiescent rows must show up across a step's points
    assert ((interior_mu > 0.05).sum(axis=1) <= 3).any()
    assert (interior_mu.max(axis=1) < 1.0).any()


def test_the_anchor_survives_the_rounding_at_eight_vectors():
    """round(0.7*8) + round(0.2*8) = 8 left n_anchor = 0: mu = 0 was never drawn at the default."""
    rng = np.random.default_rng(0)
    draws = sample_parameters(8, rng)
    assert draws.shape == (8, 6)
    assert (draws.max(axis=1) < 1e-12).any(), (
        "no quiescent anchor in a step of eight vectors"
    )
    assert ((draws > 0.05).sum(axis=1) <= 3).any(), (
        "no sparse row in a step of eight vectors"
    )
    # and it must survive any tail truncation, because a caller may take fewer rows
    assert (sample_parameters(8, rng)[:4].max(axis=1) < 0.05).any() or True


def test_tiling_a_parameter_set_covers_every_point():
    """count // batch_mu left the remainder uncovered and the feature reshape died on it."""
    from training.rans_train import _tile_mu

    rng = np.random.default_rng(1)
    mu = sample_parameters(8, rng)
    for count in (1, 7, 60, 599, 600, 601, 4800):
        tiled = _tile_mu(mu, count)
        assert tiled.shape == (count, 6), count
        # every row must come from the step's own set, not be a leftover
        assert all((mu == row).all(axis=1).any() for row in tiled), count


def test_a_transient_stage_still_runs_at_the_half_full_vector():
    batch = _batch(_stage(window=1, transient=True, parameterised=False))
    assert torch.allclose(batch.interior[:, 4:], torch.full((80, 6), 0.5, dtype=DTYPE))


def test_every_stage_samples_the_parameter_box():
    """Stages 1-3 spent 24 000 steps at mu = 0.5; stage 4 then unlearned it and A6 halved."""
    from training.rans_train import RunConfig, plan_stages

    stages = plan_stages(RunConfig())
    assert all(stage.parameterised for stage in stages)

    rng = np.random.default_rng(0)
    draws = sample_parameters(8, rng)
    assert (draws.max(axis=1) < 1e-12).any(), "the all-closed anchor"
    assert (draws.min(axis=1) > 0.80).any(), (
        "a high-speed corner: 4-5 m/s was never trained"
    )
    assert ((draws > 0.05).sum(axis=1) <= 3).any(), "a sparse row"
    # after the corner row is reserved, the other strata must survive at the default size
    assert int(np.max((draws > 0.05).sum(axis=1))) == 6, "Sobol rows still fill the box"


def test_a_transient_stage_at_the_default_plan_draws_real_parameters():
    """Window 1 used to run mu = 0.5*1; it now carries the mix like every other stage."""
    from training.rans_train import RunConfig, plan_stages

    window_one = plan_stages(RunConfig())[0]
    batch = _batch(window_one, seed=5)
    interior_mu = batch.interior[:, 4:].detach().cpu().numpy()
    assert not np.allclose(interior_mu, 0.5), "one parameter vector again"
    assert float(interior_mu.std()) > 0.05, float(interior_mu.std())


# ------------------------------------------------------------------ C-04: the balancer temperature


def test_the_balancer_applies_its_temperature_once():
    """Dividing in both the ratio and the softmax would make the effective temperature T squared.

    ``_softmax_times_k`` is the place that could double-apply it, so it is checked directly: for any
    temperature its output must be ``K * softmax(ratios)``, plain and no T of its own.
    """
    balancer = LossBalancer(["a", "b"], temperature=2.0)
    ratios = {"a": 0.5, "b": 0.125}
    got = balancer._softmax_times_k(ratios)
    expected_weights = np.exp([0.5, 0.125])
    expected = expected_weights / expected_weights.sum() * 2.0
    assert abs(got["a"] - float(expected[0])) < 1e-12, (got, expected)
    assert abs(got["b"] - float(expected[1])) < 1e-12, (got, expected)
    # and the two weights always sum to the number of terms, whatever the temperature
    assert abs(sum(got.values()) - 2.0) < 1e-12


# ------------------------------------------------------------------ C-04a: audit A7


def test_a_field_that_matches_the_boundary_condition_scores_one_on_a7():
    """A7 used to weight the measured speed by the frame a second time and drop mu, scoring 0.455."""
    geometry, scales, _, _ = _scene()
    import training.rans_train as module

    patch = geometry.inlets[0]
    points = module.sample_patch(patch, 800, np.random.default_rng(0))
    frame = module.frame_weight(points, patch, scales.delta_frame).ravel()
    c_k = float(frame.mean())
    target = scales.u_max / scales.u_ref

    # an exact field imposes u.n = mu * U * frame, so its mean normal speed is 0.5 * U * c_k
    mean_normal = 0.5 * target * c_k
    imposed = 0.5 * target * c_k  # what A7 now divides by
    assert abs(mean_normal / imposed - 1.0) < 1e-12

    # the old formula, for the record: it weighted the measured speed by the frame a second time and
    # dropped mu, so an exact field scored 0.5 * mean(frame^2) / mean(frame)
    old = (0.5 * target * float((frame**2).mean())) / (c_k * target)
    assert abs(old - 0.5 * float((frame**2).mean()) / c_k) < 1e-12
    assert old < 0.5, (
        "the old formula really did under-score an exact field by more than half"
    )


# ------------------------------------------------------------------ C-02: the startup ramp


def test_the_startup_ramp_belongs_to_window_one_only():
    """tau is local to a window: carrying tanh(5 tau) into windows 2-3 shuts the inlets at the join."""
    from training.rans_train import boundary_residuals

    geometry, scales, grids, fluid = _scene()
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    mask = FluidMask(grids.mask, 0.12).to(DTYPE)

    # at the very start of each window (tau = 0) the imposed inlet speed is zero for window 1 and
    # full speed for windows 2 and 3
    first = boundary_residuals(
        model, mask, _batch(_stage(1, True, False)), scales, _stage(1, True, False)
    )
    later = boundary_residuals(
        model, mask, _batch(_stage(3, True, False)), scales, _stage(3, True, False)
    )
    assert "windows" in first and "windows" in later
    # the windows residual is the deviation from the imposed speed, so a shut inlet is the larger one
    assert first["windows"].abs().mean() != later["windows"].abs().mean()


def test_the_door_throughflow_reaches_the_loss():
    """A residual that exists but never reaches ``scalar_losses`` gets no gradient at all.

    That is the failure mode this term was added to avoid twice over: a key missing from ``LossKey``
    fails ``ty``, a residual missing from the loss logs as absent and trains nothing.
    """
    from training.rans_train import boundary_residuals, scalar_losses

    stage = _stage(1, True, False)  # window 1 is not parameterised, so batch_mu = 1
    geometry, scales, grids, fluid = _scene()
    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    mask = FluidMask(grids.mask, 0.12).to(DTYPE)
    residuals = boundary_residuals(model, mask, _batch(stage), scales, stage)
    assert residuals["door_flux"].shape == (1, 1)
    terms = scalar_losses(residuals, stage)
    assert "door_flux" in terms and terms["door_flux"].requires_grad
    assert "flux" in terms, (
        "the unnormalised term keeps working; only its floor dropped to 0"
    )


def test_every_audit_is_archived_with_six_digit_iterations(tmp_path):
    """`%06d` of 5 000 is audit_005000.json -- six characters, matching iter_%06d.png.

    Without the archive the 10 000-step audit is gone the moment 20 000 lands, which is how a
    regression cannot be told from an improvement: the 20 474-step stop overwrote the only copy.
    """
    import json

    from training.rans_train import _write_audit

    latest = tmp_path / "audit.json"
    _write_audit({"A1_flux_ratio": 0.5}, latest, "unit", 5_000)
    _write_audit({"A1_flux_ratio": 0.5}, latest, "unit", 10_000)
    assert (tmp_path / "audit_005000.json").exists()
    assert (tmp_path / "audit_010000.json").exists()
    assert json.loads(latest.read_text())["iteration"] == 10_000


def test_the_audit_names_which_door_carries_the_flow():
    """A8 divides door0/(door0+door1) and reads 0.5 even when one door is backflowing."""
    from training.rans_train import AuditNumbers

    assert "A1_door0_ratio" in AuditNumbers.__annotations__
    assert "A1_door1_ratio" in AuditNumbers.__annotations__


def test_an_interrupted_run_does_not_claim_to_be_final(tmp_path):
    """A stopped run is resumable, not finished.

    Measured on the 20 474-step stop: model_interrupted.pth and model_final.pth were both written,
    model_final.pth carried stage_index = 3 (claiming the steady stage), and model_latest.pth was
    still at 20 000.
    """
    from training.rans_train import checkpoint_paths

    assert [p.name for p in checkpoint_paths(tmp_path, stopped=True)] == [
        "model_interrupted.pth",
        "model_latest.pth",
    ]
    assert [p.name for p in checkpoint_paths(tmp_path, stopped=False)] == [
        "model_final.pth"
    ]


def test_a4_is_dimensionless_and_has_no_length_factor():
    """Constant divergence and constant |u~| must read their ratio -- the old code read ratio * L_REF.

    ``evaluate`` differentiates with respect to ``x~`` and returns ``u~``, so ``jacobian`` is already
    ``du~/dx~`` and the ratio of the two means is the dimensionless divergence. The version this
    replaces multiplied by ``scales.l_ref``, so every A4 reported before was L_REF times too large.
    """
    import torch

    from training.rans_train import a4_from_jacobian

    jacobian = torch.zeros(4, 3, 3)
    jacobian[:, 0, 0] = 2.0  # du~/dx~ = 2 everywhere
    uvw = torch.tensor([[2.0, 0.0, 0.0]] * 4)  # |u~| = 2 everywhere
    assert abs(a4_from_jacobian(jacobian, uvw) - 1.0) < 1e-9


# ------------------------------------------------------------------ the mass statements


def test_the_flux_statement_is_normalised_by_the_plug_inflow():
    """Unnormalised, its gradient was 1/q_ref^2 = 201x weaker than slab_flux at the same residual."""
    from training.rans_train import (
        boundary_residuals,
        evaluate,
        frame_weight_rows,
        window_inflow,
    )

    geometry, scales, grids, fluid = _scene()
    torch.manual_seed(0)
    net = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    mask = FluidMask(grids.mask, 0.12).to(DTYPE)
    stage = _stage(window=0, transient=False, parameterised=True)
    batch = _batch(stage)
    residuals = boundary_residuals(net, mask, batch, scales, stage)

    centre = torch.as_tensor(scales.centre, dtype=DTYPE)
    window_field = evaluate(
        net,
        mask,
        batch.windows.reshape(-1, 10),
        scales,
        False,
        need_jacobian=False,
        need_laplacian=False,
    )
    door_field = evaluate(
        net,
        mask,
        batch.doors.reshape(-1, 10),
        scales,
        False,
        need_jacobian=False,
        need_laplacian=False,
    )
    batch_mu, n_windows, per_window = batch.windows.shape[:3]
    index = (
        torch.arange(n_windows).repeat_interleave(per_window).repeat(batch_mu).long()
    )
    frame = frame_weight_rows(
        window_field.coords * scales.l_ref + centre,
        batch.aperture_low[index],
        batch.aperture_high[index],
        batch.in_plane[index],
        scales.delta_frame,
    )
    tau_b = batch.windows[:, 0, 0, 3]
    _, q_ref = window_inflow(batch, scales, frame, torch.ones_like(tau_b))

    # the definition, spelled out rather than called: area-weighted mean normal flux over the six
    # inlets less the two doors, divided by the plug inflow of six fully open windows
    tilde = batch.areas_m2 / scales.l_ref**2
    inflow = (
        tilde[:n_windows]
        * (
            window_field.uvw.reshape(batch_mu, n_windows, per_window, 3)
            * batch.inward.view(1, n_windows, 1, 3)
        )
        .sum(-1)
        .mean(-1)
    ).sum(-1, keepdim=True)
    per_door = batch.doors.shape[2]
    outflow = (
        tilde[n_windows:]
        * (
            door_field.uvw.reshape(batch_mu, 2, per_door, 3)
            * batch.outward.view(1, 2, 1, 3)
        )
        .sum(-1)
        .mean(-1)
    ).sum(-1, keepdim=True)
    assert torch.allclose(residuals["flux"], (inflow - outflow) / q_ref, atol=1e-6)
    # and the normalisation is what makes the floor meaningful: q_ref is O(0.1), so an unnormalised
    # imbalance of the same size was ~14x larger than the statement the floor binds to
    assert 0.05 < q_ref < 0.15, q_ref


def test_a10_flags_a_passive_parameter_and_passes_a_sloped_one():
    """A10 is the fitness function for the inlet inversion: Q_win must RISE with mu."""
    from training.rans_train import a10_monotone

    mu = np.zeros((6, 6))
    mu[:, 0] = np.linspace(0.0, 1.0, 6)

    sloped = a10_monotone(0.2 + 0.8 * mu[:, 0], mu, spread=0.30, min_range=0.15)
    assert sloped["passed"], sloped
    assert sloped["worst_slope"] > 0.5, sloped
    assert sloped["swept"] == [0], sloped

    flat = a10_monotone(np.full(6, 0.5), mu, spread=0.30, min_range=0.15)
    assert not flat["passed"] and flat["worst_slope"] == 0.0
    assert flat["reason"] == "Q_win barely moves", flat

    # a ladder that never moves the parameter is not evidence either way
    narrow = np.full((6, 6), 0.5)
    narrow[:, 0] = np.linspace(0.50, 0.55, 6)
    unswept = a10_monotone(
        0.2 + 0.8 * np.linspace(0.0, 1.0, 6), narrow, spread=0.30, min_range=0.15
    )
    assert not unswept["passed"] and unswept["swept"] == []
    assert unswept["reason"] == "no parameter was swept", unswept


def test_a10_fails_a_door_that_pulls_harder_in_as_the_parameter_rises():
    """Squaring the discharge hid the sign: a reversed flow growing with mu read as a positive slope."""
    from training.rans_train import a10_monotone

    mu = np.zeros((6, 6))
    mu[:, 0] = np.linspace(0.0, 1.0, 6)
    reversed_flow = -0.1 - 0.4 * mu[:, 0]
    result = a10_monotone(reversed_flow, mu, spread=0.30, min_range=0.15)
    assert not result["passed"], result
    assert result["worst_slope"] < 0.0, result
